#!/usr/bin/env python3
"""Download a submission's public ladder episodes and summarise them by opponent archetype.

Usage: python tools/ladder_check.py <submission_id> [<submission_id> ...]
Only the newest MAX_EPISODES episodes are fetched. Replays are ~9 MB each, so every replay is
reduced to one line in replays/ladder_<id>/episodes.jsonl and then deleted; summary.json sits next to it.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import replay_meta as rm  # noqa: E402

KAGGLE = str(ROOT / ".venv" / "bin" / "kaggle")
OUR_TEAM = "Attention Is All You Mew"
MAX_EPISODES = 30


def episode_ids(sub: str) -> list[str]:
    out = subprocess.run([KAGGLE, "competitions", "episodes", sub, "--format", "csv"],
                         capture_output=True, text=True).stdout.splitlines()
    start = next((i for i, line in enumerate(out) if line.startswith("id,")), None)
    if start is None:
        return []
    return [r["id"] for r in csv.DictReader(out[start:])
            if (r.get("type") or "").endswith("PUBLIC") and (r.get("state") or "").endswith("COMPLETED")]


def summarise(sub: str) -> dict:
    out_dir = ROOT / "replays" / f"ladder_{sub}"
    out_dir.mkdir(parents=True, exist_ok=True)
    index = out_dir / "episodes.jsonl"
    records = {}
    if index.is_file():
        for line in index.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            records[rec["id"]] = rec
    for eid in episode_ids(sub)[:MAX_EPISODES]:
        if eid in records:
            continue
        path = out_dir / f"episode-{eid}-replay.json"
        subprocess.run([KAGGLE, "competitions", "replay", eid, "-p", str(out_dir), "-q"],
                       capture_output=True, text=True)
        try:
            episode = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            path.unlink(missing_ok=True)
            continue
        path.unlink(missing_ok=True)
        names, decks = rm.team_names(episode)[:2], rm.extract_decks(episode)
        ours = [i for i, n in enumerate(names) if OUR_TEAM in n]
        if len(ours) != 1 or not decks or len(decks) != 2:
            continue
        me = ours[0]
        records[eid] = {"id": eid, "opponent": names[1 - me], "archetype": rm.archetype(decks[1 - me]),
                        "won": rm.winner_index(episode) == me, "first": rm.first_player(episode) == me,
                        "opp_deck": decks[1 - me]}
        with index.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(records[eid]) + "\n")
    by_arch = defaultdict(lambda: [0, 0])
    for rec in records.values():
        by_arch[rec["archetype"]][0] += int(rec["won"])
        by_arch[rec["archetype"]][1] += 1
    wins = sum(w for w, _ in by_arch.values())
    games = sum(n for _, n in by_arch.values())
    summary = {"submission": sub, "games": games, "wins": wins,
               "by_opponent": {k: {"wins": w, "games": n} for k, (w, n) in
                               sorted(by_arch.items(), key=lambda kv: -kv[1][1])}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    for sub in sys.argv[1:]:
        s = summarise(sub)
        rate = f"{s['wins'] / s['games']:.0%}" if s["games"] else "n/a"
        print(f"== {sub}: {s['wins']}/{s['games']} won ({rate})")
        for arch, r in s["by_opponent"].items():
            print(f"   {arch:32s} {r['wins']}/{r['games']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
