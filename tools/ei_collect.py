#!/usr/bin/env python3
"""Collect expert-iteration data from the recorder bundle.

The recorder (``bots/kassadin_rec``) writes one ``<pid>_<episode>_<round>.npz``
per game/round into ``PTCG_RECORD_DIR``. This tool runs arena subprocesses
with a fresh record dir per subprocess, then patches each file's ``result``
from the arena JSON (the agent cannot know the winner; the arena stops
calling it before the result is delivered) and moves the finalized file into
``--out-dir``.

Subprocess ordering assumption: arena plays games sequentially in one
process, and ``kassadin_rec`` flushes a file when the turn counter rewinds
(a new battle) and again at exit. Sorting the files by (episode, round)
therefore maps one-to-one onto arena's flattened per-round results. Any
count mismatch means a game produced no file (or a file was lost), the
whole subprocess is dropped with a warning instead of guessing.

Opponent bots are built exactly like ``tools/search_ab.py``: ``--base``
supplies model.pt / ptcg / cg / data / main.py and only deck.csv is swapped.

Examples
--------
    # tiny smoke run: 2 decks, one proc, both seats, 2 games each
    python tools/ei_collect.py --bot bots/kassadin_rec \\
        --opp-decks decks/ppo_candidates/hydrapple_dipam.csv \\
                    decks/ppo_candidates/alakazam_1074.csv \\
        --games-per-proc 2 --procs 1 --workers 4 --out-dir data/ei/smoke

    # searched decisions (records kind=1 roots), sampled play
    python tools/ei_collect.py --bot bots/kassadin_rec \\
        --search-json bots/kassadin_search/search.json --temp 0.7 \\
        --games-per-proc 5 --procs 10 --workers 16 --out-dir data/ei/run1

    # weight the opponent mix (multiplier on --procs per deck)
    python tools/ei_collect.py --opp-weights 2 1 1 .5 .5 .5 ...
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import ei_common as ei
from search_ab import DEFAULT_OPPS, _make_bot, _slug

ARENA = ROOT / "tools" / "arena.py"
DEFAULT_BOT = ROOT / "bots" / "kassadin_rec"
DEFAULT_BASE = ROOT / "bots" / "ppo_public"


def _weights(args, n: int) -> list[float]:
    if args.opp_weights is None:
        return [1.0] * n
    if len(args.opp_weights) != n:
        raise SystemExit(f"--opp-weights has {len(args.opp_weights)} values "
                         f"for {n} opponent decks")
    if any(w < 0 for w in args.opp_weights):
        raise SystemExit("--opp-weights must be non-negative")
    return [float(w) for w in args.opp_weights]


def _procs_per_opponent(procs: int, weights: list[float]) -> list[int]:
    return [max(0, round(procs * w)) for w in weights]


def _raw_files(rec_dir: Path) -> list[Path]:
    files = []
    for path in rec_dir.glob("*.npz"):
        key = ei.parse_rec_name(path)
        if key is not None:
            files.append((key, path))
    files.sort(key=lambda kv: kv[0] + (kv[1].name,))
    return [path for _key, path in files]


def _run_cell(
    *,
    tag: str,
    recorder: Path,
    opp_dir: Path,
    opp_name: str,
    seat: int,
    games: int,
    seed: int,
    bo3: bool,
    timeout: float,
    base: Path,
    search_json: Path | None,
    temp: float,
    out_dir: Path,
    raw_root: Path,
) -> dict:
    """Run one arena subprocess and finalize its recorded games."""
    rec_dir = raw_root / f"rec_{tag}"
    rec_dir.mkdir(parents=True, exist_ok=False)
    out_json = raw_root / f"out_{tag}.json"
    bot0, bot1 = (recorder, opp_dir) if seat == 0 else (opp_dir, recorder)
    cmd = [
        sys.executable,
        str(ARENA),
        "--bot0", str(bot0),
        "--bot1", str(bot1),
        "--games", str(games),
        "--seed", str(seed),
        "--quiet",
        "--out", str(out_json),
    ]
    if bo3:
        cmd.append("--bo3")
    env = {
        **os.environ,
        "PYTHONPATH": str(base),
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        # never let a bot silently fall back to a random answer
        "PTCG_STRICT": "1",
        "PTCG_RECORD_DIR": str(rec_dir),
        # CPU-time parity per process, same as search_ab
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    env.pop("PTCG_STATS_FILE", None)
    # An inherited PTCG_SEARCH_JSON / PTCG_TEMP from the caller must not
    # silently turn the recorder into a search/sampled arm.
    env.pop("PTCG_SEARCH_JSON", None)
    if search_json is not None:
        env["PTCG_SEARCH_JSON"] = str(search_json)
    env.pop("PTCG_TEMP", None)
    if temp > 0:
        env["PTCG_TEMP"] = str(temp)

    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd, check=False, cwd=ROOT, env=env, text=True,
            capture_output=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "tag": tag, "error": "timeout",
                "seconds": time.time() - t0}
    # A game error makes arena exit 1, but the JSON (and the recordings of
    # the games that did finish) are still valid; only a missing/unreadable
    # JSON is a cell failure.
    if not out_json.exists():
        tail = (proc.stdout + proc.stderr)[-1200:]
        return {"ok": False, "tag": tag, "error": f"arena rc={proc.returncode}",
                "tail": tail, "seconds": time.time() - t0}
    try:
        data = json.loads(out_json.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"ok": False, "tag": tag, "error": f"bad arena json: {exc}",
                "seconds": time.time() - t0}

    results = ei.arena_round_results(data, seat)
    files = _raw_files(rec_dir)
    if len(files) != len(results):
        return {
            "ok": True, "ambiguous": True, "tag": tag,
            "files": len(files), "rounds": len(results),
            "matches": int(data.get("games", 0)),
            "seconds": time.time() - t0,
        }

    rows = searched = overrode = 0
    wins = losses = draws = 0
    for path, result in zip(files, results):
        try:
            game = ei.load_game(path)
        except (OSError, ValueError) as exc:
            return {"ok": False, "tag": tag,
                    "error": f"bad npz {path.name}: {exc}",
                    "seconds": time.time() - t0}
        final = out_dir / f"{tag}__{path.name}"
        ei.save_game(final, game, result=result, opp_deck=opp_name)
        n = int(game["rows"].shape[0])
        rows += n
        searched += int((game["kind"] == 1).sum())
        overrode += int(game["overrode"][game["kind"] == 1].sum())
        wins += int(result > 0)
        losses += int(result < 0)
        draws += int(result == 0)
    return {
        "ok": True, "ambiguous": False, "tag": tag,
        "games": len(files), "wins": wins, "losses": losses,
        "draws": draws, "rows": rows, "searched": searched,
        "overrode": overrode, "matches": int(data.get("games", 0)),
        "errors": int(data.get("errors", 0)),
        "seconds": time.time() - t0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect PPO expert-iteration rows with the recorder bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--bot", type=Path, default=DEFAULT_BOT,
                        help="recorder bundle (bots/kassadin_rec)")
    parser.add_argument("--search-json", type=Path, default=None,
                        help="SearchCfg JSON passed as PTCG_SEARCH_JSON so "
                             "the recorder searches (kind=1 rows)")
    parser.add_argument("--temp", type=float, default=0.0,
                        help="real-play sampling temperature (PTCG_TEMP); "
                             "0 = greedy")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE,
                        help="PPO bundle used to build the opponent bots")
    parser.add_argument("--opp-decks", nargs="+", type=Path, default=None,
                        help="opponent deck CSVs (default: the 6 meta decks)")
    parser.add_argument("--opp-weights", nargs="+", type=float, default=None,
                        help="per-deck multiplier on --procs (default 1.0)")
    parser.add_argument("--games-per-proc", type=int, default=5)
    parser.add_argument("--procs", type=int, default=1,
                        help="arena subprocesses per opponent and seat")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="final .npz directory (data/ei/<name>)")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow adding to an --out-dir that already has "
                             ".npz files")
    parser.add_argument("--bo3", action="store_true", help="best-of-three")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=3600.0,
                        help="seconds per arena subprocess")
    parser.add_argument("--keep-raw", action="store_true",
                        help="keep the temporary raw recording dir")
    args = parser.parse_args()

    if args.games_per_proc <= 0 or args.procs <= 0 or args.workers <= 0:
        raise SystemExit("--games-per-proc, --procs and --workers must be "
                         "positive")
    if args.temp < 0:
        raise SystemExit("--temp must be >= 0")

    recorder = args.bot.resolve()
    base = args.base.resolve()
    if recorder == base:
        raise SystemExit("--base must be a different bundle than --bot "
                         "(otherwise the opponent would record too)")
    for path in (recorder, base):
        for name in ("main.py", "model.pt", "deck.csv"):
            if not (path / name).exists():
                raise SystemExit(f"{path}: missing {name}")
    if not (recorder / "ptcg" / "rl" / "search_agent.py").exists():
        raise SystemExit(f"{recorder}: not a ptcg recorder bundle")

    search_json = args.search_json
    if search_json is not None:
        search_json = search_json.resolve()
        if not search_json.is_file():
            raise SystemExit(f"--search-json {search_json}: not found")

    if args.opp_decks is None:
        opp_decks = [ROOT / "decks" / "ppo_candidates" / f"{name}.csv"
                     for name in DEFAULT_OPPS]
    else:
        opp_decks = list(args.opp_decks)
    for path in opp_decks:
        if not path.is_file():
            raise SystemExit(f"{path}: not found")
    opp_decks = [p.resolve() for p in opp_decks]
    names = [p.stem for p in opp_decks]

    weights = _weights(args, len(opp_decks))
    per_opp = _procs_per_opponent(args.procs, weights)
    if sum(per_opp) == 0:
        raise SystemExit("weights/procs allocate zero subprocesses")
    tasks = []
    for oi, name in enumerate(names):
        for proc in range(per_opp[oi]):
            for seat in (0, 1):
                seed = args.seed + 100_000 * oi + 100 * proc + seat
                tasks.append({
                    "tag": (f"opp{oi:02d}_{_slug(name)}"
                            f"_p{proc}_s{seat}"),
                    "opp": oi, "seat": seat, "seed": seed,
                })
    if not tasks:
        raise SystemExit("nothing to run")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob("*.npz"))
    if existing and not args.overwrite:
        raise SystemExit(f"{out_dir} already has {len(existing)} .npz file(s);"
                         " use a fresh --out-dir or pass --overwrite")
    raw_root = Path(tempfile.mkdtemp(prefix="ei_collect_"))
    started = time.time()
    try:
        print(f"recorder {recorder}")
        print(f"base     {base}")
        print("opponents: " + ", ".join(
            f"{n} x{per_opp[i]}p" for i, n in enumerate(names)))
        unit = "matches" if args.bo3 else "games"
        print(f"grid: {len(tasks)} subprocesses x {args.games_per_proc} "
              f"{unit} = {len(tasks) * args.games_per_proc} {unit}, "
              f"{args.workers} workers" + (" (BO3)" if args.bo3 else ""))
        print(f"search: {search_json if search_json else 'off'}   "
              f"temp: {args.temp}")

        print(f"building {len(opp_decks)} opponent bots from {base}")
        opp_dirs = []
        for oi, (name, deck) in enumerate(zip(names, opp_decks)):
            opp_dirs.append(
                _make_bot(base, deck, raw_root / f"{oi:02d}_{_slug(name)}"))

        cells = []
        failures = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for task in tasks:
                fut = pool.submit(
                    _run_cell,
                    tag=task["tag"], recorder=recorder,
                    opp_dir=opp_dirs[task["opp"]],
                    opp_name=names[task["opp"]], seat=task["seat"],
                    games=args.games_per_proc, seed=task["seed"],
                    bo3=args.bo3, timeout=args.timeout, base=base,
                    search_json=search_json, temp=args.temp,
                    out_dir=out_dir, raw_root=raw_root,
                )
                futures[fut] = task
            for done, fut in enumerate(as_completed(futures), 1):
                task = futures[fut]
                try:
                    cell = fut.result()
                except Exception as exc:  # noqa: BLE001
                    cell = {"ok": False, "tag": task["tag"],
                            "error": f"{type(exc).__name__}: {exc}"}
                cells.append(cell)
                label = f"{task['tag'][:40]:40s}"
                if not cell.get("ok"):
                    failures.append(cell)
                    print(f"[{done:4d}/{len(tasks)}] {label} ERROR "
                          f"({cell.get('error')})", flush=True)
                elif cell.get("ambiguous"):
                    failures.append(cell)
                    print(f"[{done:4d}/{len(tasks)}] {label} AMBIGUOUS "
                          f"files={cell['files']} rounds={cell['rounds']} "
                          f"-> dropped", flush=True)
                else:
                    err = (f" ERR{cell['errors']}"
                           if cell.get("errors") else "")
                    print(f"[{done:4d}/{len(tasks)}] {label} "
                          f"{cell['wins']}-{cell['losses']} "
                          f"({cell['draws']}D) rows={cell['rows']} "
                          f"search={cell['searched']}{err} "
                          f"{cell['seconds']:6.1f}s", flush=True)

        good = [c for c in cells if c.get("ok") and not c.get("ambiguous")]
        games = sum(c["games"] for c in good)
        wins = sum(c["wins"] for c in good)
        losses = sum(c["losses"] for c in good)
        draws = sum(c["draws"] for c in good)
        rows = sum(c["rows"] for c in good)
        searched = sum(c["searched"] for c in good)
        overrode = sum(c["overrode"] for c in good)
        ambiguous = sum(1 for c in cells if c.get("ambiguous"))
        errors = sum(1 for c in cells if not c.get("ok"))
        game_errors = sum(int(c.get("errors", 0)) for c in good)
        elapsed = time.time() - started

        print(f"\ncompleted in {elapsed / 60:.1f} min")
        print(f"games kept: {games}  ({wins} W / {losses} L / {draws} D)")
        print(f"rows: {rows:,}  ({rows / games:.1f} per game)" if games
              else f"rows: {rows:,}")
        print(f"searched rows: {searched:,}"
              + (f"  ({searched / rows * 100:.1f}% of rows)" if rows else ""))
        print("override rate: "
              + (f"{overrode / searched * 100:.2f}% "
                 f"({overrode}/{searched})" if searched
                 else "n/a (no searched rows)"))
        print(f"subprocesses: {len(cells) - errors - ambiguous} ok, "
              f"{ambiguous} ambiguous (dropped), {errors} failed"
              + (f"   arena game errors: {game_errors}" if game_errors else ""))
        if failures:
            for cell in failures[:8]:
                print(f"  ! {cell.get('tag')}: "
                      f"{cell.get('error') or 'count mismatch'}"
                      + (f"  {cell['files']}/{cell['rounds']}"
                         if cell.get("ambiguous") else ""))
        print(f"wrote {games} files to {out_dir}")
        return 0 if not (errors or ambiguous) else 1
    finally:
        if args.keep_raw:
            print(f"kept raw recordings in {raw_root}")
        else:
            shutil.rmtree(raw_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
