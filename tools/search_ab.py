#!/usr/bin/env python3
"""A/B: search-enabled PPO (SearchAgent + SearchCfg) vs the greedy bundle.

Same-cell design: for every (opponent deck, proc, seat) the candidate and
the control are run with the SAME arena seed against the SAME opponent, so
the two arms face identical conditions apart from the search. Seat 1 swaps
bot0/bot1 and swaps the win columns back, so every opponent is played from
both sides. Caveat: tools/arena.py forwards --seed to its own RNG only
(turn order / baseline policies); the engine shuffles each battle from its
own RNG, so two processes do not replay the same game. Treat the cells as a
balanced design rather than literal game pairing, and read the CI.

Opponents are built in a temp dir exactly like ``tools/ppo_league.py`` does:
the ``--base`` bundle supplies model.pt / ptcg / cg / data / main.py and only
deck.csv is swapped for the opponent list.

Both bundles report per-decision telemetry through ``PTCG_STATS_FILE``
(main.py in bots/kassadin*): one JSON line per episode with decisions /
searched / search_s / max_s. "searched" counts decisions the search
machinery was offered a positive budget for — forced selects and gate skips
still cost time but are not free, so read it as coverage and pair it with
the mean/max seconds. The greedy control reports searched=0, which is also
the sanity check that the two arms really differ.

Examples
--------
    # default grid: 6 opponents x 10 procs x 2 seats x 5 games, 16 in flight
    python tools/search_ab.py

    # quick look at one opponent, one process
    python tools/search_ab.py --opp-decks decks/ppo_candidates/hydrapple_dipam.csv \\
        --games-per-proc 1 --procs 1 --workers 4 --out results/smoke.json

    # try another config without building a new bundle
    python tools/search_ab.py --search-json /tmp/deep.json --out results/deep.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARENA = ROOT / "tools" / "arena.py"
DEFAULT_BASE = ROOT / "bots" / "ppo_public"
DEFAULT_CAND = ROOT / "bots" / "kassadin_search"
DEFAULT_CTRL = ROOT / "bots" / "kassadin"
DEFAULT_OPPS = [
    "hydrapple_dipam",
    "mega_kangaskhan_kawatta",
    "mega_lopunny_yarki",
    "dragapult_petit",
    "dragapult_tyr",
    "alakazam_1074",
]
ARMS = ("cand", "ctrl")


def _slug(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return text or "deck"


def _make_bot(base: Path, deck: Path, dest: Path) -> Path:
    """Create a self-contained bot dir that reuses the base PPO bundle."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("model.pt", "ptcg", "cg", "data"):
        src = base / name
        if not src.exists():
            raise FileNotFoundError(f"{base}: missing {name}")
        target = dest / name
        try:
            os.symlink(src, target)
        except OSError:
            # Windows without symlink privilege: hardlink files, copy dirs.
            try:
                os.link(src, target)
            except OSError:
                if src.is_dir():
                    shutil.copytree(src, target, dirs_exist_ok=True)
                else:
                    shutil.copy2(src, target)
    (dest / "main.py").write_bytes((base / "main.py").read_bytes())
    (dest / "deck.csv").write_bytes(deck.read_bytes())
    return dest


def _read_stats(path: Path) -> dict:
    """Sum the per-episode JSON lines main.py appends to PTCG_STATS_FILE."""
    out = {"decisions": 0, "searched": 0, "search_s": 0.0, "max_s": 0.0,
           "episodes": 0}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        out["decisions"] += int(rec.get("decisions", 0))
        out["searched"] += int(rec.get("searched", 0))
        out["search_s"] += float(rec.get("search_s", 0.0))
        out["max_s"] = max(out["max_s"], float(rec.get("max_s", 0.0)))
        out["episodes"] += 1
    return out


def _run_cell(
    arm_dir: Path,
    opp_dir: Path,
    swap: bool,
    games: int,
    seed: int,
    bo3: bool,
    out_json: Path,
    stats_path: Path,
    base: Path,
    search_json: Path | None,
    timeout: float,
) -> dict:
    """One arena subprocess: the arm vs one opponent, one seat, one seed."""
    bot0, bot1 = (opp_dir, arm_dir) if swap else (arm_dir, opp_dir)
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
        "PTCG_STATS_FILE": str(stats_path),
        # the whole point of the pairing is CPU-time parity per process
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    # A config override must reach the candidate ONLY: both bundles share the
    # same main.py, which honours PTCG_SEARCH_JSON, so the control has to be
    # scrubbed or it would silently become a second search arm. The caller
    # passes search_json=None for the control arm.
    env.pop("PTCG_SEARCH_JSON", None)
    if search_json is not None:
        env["PTCG_SEARCH_JSON"] = str(search_json)

    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd, check=False, cwd=ROOT, env=env, text=True,
            capture_output=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout", "seconds": time.time() - t0,
                "stats": _read_stats(stats_path)}
    if proc.returncode != 0 or not out_json.exists():
        tail = (proc.stdout + proc.stderr)[-1500:]
        return {"ok": False, "error": f"arena rc={proc.returncode}",
                "tail": tail, "seconds": time.time() - t0,
                "stats": _read_stats(stats_path)}
    try:
        data = json.loads(out_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": f"bad json: {exc}",
                "seconds": time.time() - t0, "stats": _read_stats(stats_path)}

    wins = [int(x) for x in (data.get("wins") or [0, 0, 0])]
    arm_w, opp_w = (wins[1], wins[0]) if swap else (wins[0], wins[1])
    return {
        "ok": True,
        "wins": arm_w,
        "losses": opp_w,
        "draws": wins[2],
        "games": int(data.get("games", games)),
        "errors": int(data.get("errors", 0)),
        "seconds": time.time() - t0,
        "stats": _read_stats(stats_path),
    }


def _wr(w: int, l: int) -> float:
    return w / (w + l) if (w + l) else 0.0


def _pct(x: float) -> str:
    return f"{x * 100:6.1f}%"


def _pp(x: float) -> str:
    return f"{x * 100:+6.1f}pp"


def _cell_arm(cell: dict) -> dict:
    """Reduce a raw arena cell to the arm-side counters we aggregate."""
    if not cell.get("ok"):
        return {"ok": False, "wins": 0, "losses": 0, "draws": 0, "games": 0,
                "errors": 0, "seconds": 0.0,
                "stats": {"decisions": 0, "searched": 0, "search_s": 0.0,
                          "max_s": 0.0, "episodes": 0}}
    return {
        "ok": True,
        "wins": cell["wins"],
        "losses": cell["losses"],
        "draws": cell["draws"],
        "games": cell["games"],
        "errors": cell["errors"],
        "seconds": cell["seconds"],
        "stats": cell["stats"],
    }


def _sum_cells(cells: list[dict]) -> dict:
    tot = {"ok": True, "wins": 0, "losses": 0, "draws": 0, "games": 0,
           "errors": 0, "seconds": 0.0,
           "stats": {"decisions": 0, "searched": 0, "search_s": 0.0,
                     "max_s": 0.0, "episodes": 0}}
    for c in cells:
        if not c["ok"]:
            tot["ok"] = False
            continue
        for key in ("wins", "losses", "draws", "games", "errors"):
            tot[key] += c[key]
        tot["seconds"] += c["seconds"]
        for key in ("decisions", "searched", "search_s", "episodes"):
            tot["stats"][key] += c["stats"][key]
        tot["stats"]["max_s"] = max(tot["stats"]["max_s"], c["stats"]["max_s"])
    return tot


def _ci(deltas: list[float], rng: random.Random, n_boot: int = 4000) -> dict:
    """Normal-approx and percentile-bootstrap CIs of the mean paired delta."""
    vals = [d for d in deltas if d is not None]
    n = len(vals)
    if n < 2:
        return {"n": n, "mean": (vals[0] if vals else 0.0),
                "normal": None, "boot": None}
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    se = (var / n) ** 0.5
    boots = sorted(
        sum(vals[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    )
    return {
        "n": n,
        "mean": mean,
        "normal": [mean - 1.96 * se, mean + 1.96 * se],
        "boot": [boots[int(0.025 * n_boot)], boots[min(n_boot - 1,
                                                       int(0.975 * n_boot))]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="A/B the search-enabled PPO bundle against the greedy one",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--cand", type=Path, default=DEFAULT_CAND,
                        help="search bundle (SearchAgent + SearchCfg)")
    parser.add_argument("--ctrl", type=Path, default=DEFAULT_CTRL,
                        help="greedy control bundle (cfg=None)")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE,
                        help="PPO bundle used to build the opponent bots")
    parser.add_argument("--opp-decks", nargs="+", type=Path, default=None,
                        help="opponent deck CSVs (default: the 6 meta decks)")
    parser.add_argument("--games-per-proc", type=int, default=5,
                        help="games per arena subprocess")
    parser.add_argument("--procs", type=int, default=10,
                        help="arena subprocesses per (arm, opponent, seat)")
    parser.add_argument("--workers", type=int, default=16,
                        help="parallel arena subprocesses")
    parser.add_argument("--bo3", action="store_true", help="best-of-three")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=3600.0,
                        help="seconds per arena subprocess")
    parser.add_argument("--search-json", type=Path, default=None,
                        help="SearchCfg JSON for the candidate (PTCG_SEARCH_JSON)")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "results" / "search_ab.json")
    parser.add_argument("--keep", action="store_true",
                        help="keep the temporary opponent bots")
    args = parser.parse_args()

    if args.opp_decks is None:
        args.opp_decks = [ROOT / "decks" / "ppo_candidates" / f"{name}.csv"
                          for name in DEFAULT_OPPS]
    if args.games_per_proc <= 0 or args.procs <= 0 or args.workers <= 0:
        raise SystemExit("--games-per-proc, --procs and --workers must be positive")

    base = args.base.resolve()
    cand = args.cand.resolve()
    ctrl = args.ctrl.resolve()
    for path in (base, cand, ctrl):
        for name in ("main.py", "model.pt", "deck.csv"):
            if not (path / name).exists():
                raise SystemExit(f"{path}: missing {name}")

    search_json = args.search_json
    env_json = os.environ.get("PTCG_SEARCH_JSON")
    if search_json is None and env_json:
        search_json = Path(env_json)
    if search_json is not None:
        search_json = search_json.resolve()
        if not search_json.is_file():
            raise SystemExit(f"--search-json {search_json}: not found")
    elif not (cand / "search.json").exists() and (
            (cand / "model.pt").read_bytes()
            == (ctrl / "model.pt").read_bytes()):
        raise SystemExit(
            f"{cand} has no search.json and no --search-json was given: the "
            "candidate would be identical to the control")
    for path in args.opp_decks:
        if not path.is_file():
            raise SystemExit(f"{path}: not found")

    opp_decks = [p.resolve() for p in args.opp_decks]
    names = [p.stem for p in opp_decks]
    tmp_root = Path(tempfile.mkdtemp(prefix="search_ab_"))
    started = time.time()
    try:
        print(f"building {len(opp_decks)} opponent bots from {base}")
        opp_dirs = []
        for oi, (name, deck) in enumerate(zip(names, opp_decks)):
            opp_dirs.append(
                _make_bot(base, deck, tmp_root / f"{oi:02d}_{_slug(name)}"))

        tasks = []
        for arm, arm_dir in (("cand", cand), ("ctrl", ctrl)):
            for oi in range(len(opp_dirs)):
                for proc in range(args.procs):
                    for seat in (0, 1):
                        # Same seed for both arms = paired design.
                        seed = args.seed + 100_000 * oi + 100 * proc + seat
                        tag = (f"{arm}_{oi:02d}_{_slug(names[oi])}"
                               f"_p{proc}_s{seat}")
                        tasks.append({
                            "arm": arm,
                            "arm_dir": arm_dir,
                            "opp": oi,
                            "proc": proc,
                            "seat": seat,
                            "seed": seed,
                            "out_json": tmp_root / f"out_{tag}.json",
                            "stats": tmp_root / f"stats_{tag}.jsonl",
                        })

        games_total = len(tasks) * args.games_per_proc
        print(f"grid: {len(names)} opponents x {args.procs} procs x 2 seats x "
              f"2 arms x {args.games_per_proc} games = {games_total} games, "
              f"{args.workers} workers"
              + (" (BO3)" if args.bo3 else ""))
        print(f"temp: {tmp_root}")

        cells: dict[tuple, dict] = {}
        failures: list[dict] = []
        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for task in tasks:
                fut = pool.submit(
                    _run_cell,
                    task["arm_dir"], opp_dirs[task["opp"]],
                    task["seat"] == 1, args.games_per_proc, task["seed"],
                    args.bo3, task["out_json"], task["stats"], base,
                    search_json if task["arm"] == "cand" else None,
                    args.timeout,
                )
                futures[fut] = task
            for fut in as_completed(futures):
                task = futures[fut]
                raw = fut.result()
                done += 1
                cells[(task["arm"], task["opp"], task["proc"], task["seat"])] = raw
                label = (f"{task['arm']:4s} {names[task['opp']][:24]:24s} "
                         f"p{task['proc']:<2d} seat{task['seat']}")
                if raw.get("ok"):
                    w, l = raw["wins"], raw["losses"]
                    print(f"[{done:4d}/{len(tasks)}] {label} {w:2d}-{l:<2d} "
                          f"({_wr(w, l) * 100:5.1f}%) {raw['seconds']:7.1f}s "
                          f"search={raw['stats']['searched']}/"
                          f"{raw['stats']['decisions']}", flush=True)
                else:
                    failures.append({"arm": task["arm"], "opp": names[task["opp"]],
                                     "proc": task["proc"], "seat": task["seat"],
                                     "error": raw.get("error"),
                                     "tail": raw.get("tail", "")})
                    print(f"[{done:4d}/{len(tasks)}] {label} ERROR "
                          f"({raw.get('error')})", flush=True)

        # ---- aggregate --------------------------------------------------
        per_opponent = []
        for oi, name in enumerate(names):
            row = {"deck": str(opp_decks[oi]), "name": name}
            for arm in ARMS:
                subset = [_cell_arm(cells[(arm, oi, p, s)])
                          for p in range(args.procs) for s in (0, 1)
                          if (arm, oi, p, s) in cells]
                tot = _sum_cells(subset)
                row[arm] = {
                    "wins": tot["wins"],
                    "losses": tot["losses"],
                    "draws": tot["draws"],
                    "games": tot["games"],
                    "wr": _wr(tot["wins"], tot["losses"]),
                    "errors": tot["errors"],
                    "seconds": tot["seconds"],
                    "searched": tot["stats"]["searched"],
                    "decisions": tot["stats"]["decisions"],
                }
            row["delta"] = row["cand"]["wr"] - row["ctrl"]["wr"]
            per_opponent.append(row)

        overall_delta = sum(r["delta"] for r in per_opponent) / len(per_opponent)
        overall = {
            "cand_wr": sum(r["cand"]["wr"] for r in per_opponent) / len(per_opponent),
            "ctrl_wr": sum(r["ctrl"]["wr"] for r in per_opponent) / len(per_opponent),
            "delta": overall_delta,
        }

        # per-proc delta -> CI (paired over procs, equal weight over opponents)
        per_proc = []
        for proc in range(args.procs):
            arm_stats = {}
            for arm in ARMS:
                w = l = g = 0
                for oi in range(len(names)):
                    for seat in (0, 1):
                        c = _cell_arm(cells.get((arm, oi, proc, seat),
                                                {"ok": False}))
                        if c["ok"]:
                            w += c["wins"]
                            l += c["losses"]
                            g += c["games"]
                arm_stats[arm] = {"wins": w, "losses": l, "games": g,
                                  "wr": _wr(w, l)}
            per_proc.append({
                "proc": proc,
                "cand_wr": arm_stats["cand"]["wr"],
                "ctrl_wr": arm_stats["ctrl"]["wr"],
                "delta": arm_stats["cand"]["wr"] - arm_stats["ctrl"]["wr"],
                "games": arm_stats["cand"]["games"],
            })
        ci = _ci([p["delta"] for p in per_proc if p["games"]],
                 random.Random(args.seed))

        timing = {}
        search = {}
        for arm in ARMS:
            tot = _sum_cells([
                _cell_arm(c) for (a, _oi, _p, _s), c in cells.items() if a == arm
            ])
            timing[arm] = {
                "games": tot["games"],
                "seconds": tot["seconds"],
                "s_per_game": tot["seconds"] / tot["games"] if tot["games"] else 0.0,
            }
            st = tot["stats"]
            search[arm] = {
                "decisions": st["decisions"],
                "searched": st["searched"],
                "searched_fraction": (st["searched"] / st["decisions"]
                                      if st["decisions"] else 0.0),
                "search_s": st["search_s"],
                "mean_s_per_searched": (st["search_s"] / st["searched"]
                                        if st["searched"] else 0.0),
                "max_s": st["max_s"],
                "episodes": st["episodes"],
            }

        elapsed = time.time() - started
        n_err = sum(r[arm]["errors"] for r in per_opponent for arm in ARMS)
        n_timeout = sum(1 for f in failures if f["error"] == "timeout")

        # ---- console ----------------------------------------------------
        print(f"\ncompleted in {elapsed / 60:.1f} min  ({games_total} games, "
              f"{len(failures)} failed cells)")
        print(f"\n{'opponent':26s}{'cand W-L':>10s}{'WR':>8s}"
              f"{'ctrl W-L':>10s}{'WR':>8s}{'delta':>9s}")
        for row in per_opponent:
            c, t = row["cand"], row["ctrl"]
            cwl = f"{c['wins']}-{c['losses']}"
            twl = f"{t['wins']}-{t['losses']}"
            print(f"{row['name'][:25]:26s}{cwl:>10s}{_pct(c['wr']):>8s}"
                  f"{twl:>10s}{_pct(t['wr']):>8s}{_pp(row['delta']):>9s}")
        print(f"{'OVERALL (equal weight)':26s}{'':>10s}"
              f"{_pct(overall['cand_wr']):>8s}{'':>10s}"
              f"{_pct(overall['ctrl_wr']):>8s}{_pp(overall['delta']):>9s}")

        if ci["boot"]:
            print(f"95% CI of the delta: [{ci['boot'][0] * 100:+.1f}, "
                  f"{ci['boot'][1] * 100:+.1f}]pp bootstrap over "
                  f"{ci['n']} procs; [{ci['normal'][0] * 100:+.1f}, "
                  f"{ci['normal'][1] * 100:+.1f}]pp normal")
        else:
            print("95% CI: not enough completed procs")
        print(f"errors: {n_err}   timeouts: {n_timeout}   "
              f"failed cells: {len(failures)}")
        print(f"wall time per game: "
              f"cand {timing['cand']['s_per_game']:.1f}s "
              f"(n={timing['cand']['games']})   "
              f"ctrl {timing['ctrl']['s_per_game']:.1f}s "
              f"(n={timing['ctrl']['games']})")
        for arm in ARMS:
            s = search[arm]
            print(f"search [{arm}]: {s['searched_fraction'] * 100:5.1f}% of "
                  f"{s['decisions']} decisions searched, mean "
                  f"{s['mean_s_per_searched']:.2f}s, max {s['max_s']:.2f}s "
                  f"(total {s['search_s']:.0f}s)")

        # ---- json -------------------------------------------------------
        payload = {
            "config": {
                "cand": str(cand),
                "ctrl": str(ctrl),
                "base": str(base),
                "opp_decks": [str(p) for p in opp_decks],
                "search_json": str(search_json) if search_json else None,
                "games_per_proc": args.games_per_proc,
                "procs": args.procs,
                "workers": args.workers,
                "bo3": args.bo3,
                "seed": args.seed,
                "timeout": args.timeout,
            },
            "elapsed_seconds": elapsed,
            "games": games_total,
            "failed_cells": len(failures),
            "errors": n_err,
            "timeouts": n_timeout,
            "per_opponent": per_opponent,
            "overall": {
                **overall,
                "ci95_bootstrap": ci["boot"],
                "ci95_normal": ci["normal"],
                "ci_procs": ci["n"],
            },
            "per_proc": per_proc,
            "timing": timing,
            "search": search,
            "cells": [
                {
                    "arm": arm, "opp": names[oi], "proc": proc, "seat": seat,
                    "seed": args.seed + 100_000 * oi + 100 * proc + seat,
                    **{k: v for k, v in raw.items() if k != "tail"},
                    **({"tail": raw["tail"]} if raw.get("tail") else {}),
                }
                for (arm, oi, proc, seat), raw in sorted(cells.items())
            ],
            "failures": failures,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"\nwrote {args.out}")
        return 0 if not failures else 1
    finally:
        if args.keep:
            print(f"kept opponent bots in {tmp_root}")
        else:
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
