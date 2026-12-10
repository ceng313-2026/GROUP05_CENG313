#!/usr/bin/env python3
"""Build a ladder-like opponent pool from recorded ladder episodes.

For every opponent archetype seen often enough in the replay index, this
script copies the public PPO pilot (``main.py``) and gives it that
archetype's most common ladder deck.  Shared assets are linked back to the
teacher bundle so a full model is not duplicated per opponent.

The generated ``weights.json`` mirrors the observed ladder mix and can be
passed to ``tools/bench.py --opp-weights``.

Example:
    python tools/make_ladder_opps.py \
        --teacher bots/ppo_meta/ppo_dragapult \
        --out bots/ladder_opps \
        --min-games 3
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LINK_NAMES = ("cg", "ptcg", "data", "model.pt", "r2e_manifest.json")


def _resolve(value: str) -> Path:
    """Resolve a CLI path; relative paths are repo-relative like other tools."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _slug(archetype: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", archetype.lower()).strip("_")


def _load_records(pattern: str) -> list[dict]:
    """Read every record, deduplicating by episode id.

    A later duplicate carrying ``opp_deck`` replaces an older one without it;
    otherwise the first occurrence wins.
    """
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no replay files matched: {pattern}")

    records: dict[str, dict] = {}
    anonymous: list[dict] = []
    for name in files:
        path = Path(name)
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            print(f"warning: cannot read {path}: {exc}", file=sys.stderr)
            continue
        for line_no, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"warning: {path}:{line_no}: invalid JSON ({exc})", file=sys.stderr)
                continue
            episode_id = record.get("id")
            if episode_id is None:
                anonymous.append(record)
                continue
            episode_id = str(episode_id)
            old = records.get(episode_id)
            if old is None or ("opp_deck" not in old and "opp_deck" in record):
                records[episode_id] = record
    return list(records.values()) + anonymous


def _deck_key(record: dict):
    deck = record.get("opp_deck")
    if not isinstance(deck, list) or not deck:
        return None
    try:
        return tuple(sorted(deck))
    except TypeError:
        return None


def _build_opponent(teacher: Path, out: Path, slug: str, deck: list[int], meta: dict):
    bot_dir = out / slug
    bot_dir.mkdir(parents=True, exist_ok=False)

    shutil.copy2(teacher / "main.py", bot_dir / "main.py")
    for name in LINK_NAMES:
        target = teacher / name
        if target.exists():
            os.symlink(str(target.resolve()), str(bot_dir / name))

    (bot_dir / "deck.csv").write_text(
        "".join(f"{int(card)}\n" for card in deck), encoding="utf-8"
    )
    (bot_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return bot_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher", default="bots/ppo_meta/ppo_dragapult",
                    help="PPO bot bundle to copy main.py/model assets from")
    ap.add_argument("--out", default="bots/ladder_opps",
                    help="directory to (re)create with one bot per archetype")
    ap.add_argument("--min-games", type=int, default=3,
                    help="minimum deduped games for an archetype to be kept")
    ap.add_argument("--replays", default="replays/ladder_*/episodes.jsonl",
                    help="glob for episode.jsonl replay indexes")
    args = ap.parse_args()

    teacher = _resolve(args.teacher).resolve()
    out = _resolve(args.out).resolve()
    replays = str(_resolve(args.replays))

    if not (teacher / "main.py").is_file():
        raise SystemExit(f"teacher main.py not found: {teacher / 'main.py'}")
    if out == ROOT or out == teacher:
        raise SystemExit(f"refusing to overwrite {out}")

    records = _load_records(replays)
    total = len(records)

    games: Counter[str] = Counter()
    by_arch: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        archetype = record.get("archetype")
        if not archetype:
            continue
        games[archetype] += 1
        by_arch[archetype].append(record)

    # Delete only the requested output directory, then rebuild it.
    if out.exists() or out.is_symlink():
        if out.is_dir() and not out.is_symlink():
            shutil.rmtree(out)
        else:
            out.unlink()
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    opponents: dict[str, dict] = {}
    kept_games = 0
    used_slugs: set[str] = set()

    for archetype, n in sorted(games.items(), key=lambda kv: (-kv[1], kv[0])):
        if n < args.min_games:
            continue

        deck_counts: Counter = Counter()
        first_deck: dict = {}
        for record in by_arch[archetype]:
            key = _deck_key(record)
            if key is None:
                continue
            deck_counts[key] += 1
            if key not in first_deck:
                # Keep the first observed original order for this card multiset.
                first_deck[key] = list(record["opp_deck"])

        if not deck_counts:
            print(f"warning: skipping {archetype!r}: no record has opp_deck",
                  file=sys.stderr)
            continue

        top_key, top_count = max(deck_counts.items(), key=lambda kv: kv[1])
        deck = first_deck[top_key]
        deck_games = sum(deck_counts.values())
        deck_share = top_count / deck_games

        slug = _slug(archetype) or "unknown"
        if slug in used_slugs:
            suffix = 2
            while f"{slug}_{suffix}" in used_slugs:
                suffix += 1
            print(f"warning: slug collision for {archetype!r}; using {slug}_{suffix}",
                  file=sys.stderr)
            slug = f"{slug}_{suffix}"
        used_slugs.add(slug)

        meta = {
            "name": f"ladder_{slug}",
            "archetype": archetype,
            "ladder_games": n,
            "deck_share": deck_share,
        }
        bot_dir = _build_opponent(teacher, out, slug, deck, meta)

        rel_path = Path(os.path.relpath(bot_dir, ROOT)).as_posix()
        opponents[rel_path] = {
            "archetype": archetype,
            "games": n,
            "weight": 0.0,  # filled after covered_games is known
        }
        kept_games += n
        rows.append((archetype, n, n / total if total else 0.0,
                     len(deck_counts), deck_share, rel_path))

    for entry in opponents.values():
        entry["weight"] = entry["games"] / kept_games if kept_games else 0.0

    weights = {
        "source_games": total,
        "covered_games": kept_games,
        "opponents": opponents,
    }
    (out / "weights.json").write_text(
        json.dumps(weights, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"{'archetype':<32} {'games':>5} {'share':>7} {'lists':>6} {'top-list':>9}")
    print("-" * 64)
    for archetype, n, share, lists, top_share, _rel in rows:
        print(f"{archetype:<32} {n:>5} {share:>6.1%} {lists:>6} {top_share:>8.1%}")
    print(f"\n{len(rows)} opponents, {kept_games}/{total} games covered")
    print("wrote", out / "weights.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
