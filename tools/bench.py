#!/usr/bin/env python3
"""Parallel BO3 benchmark: candidate bots vs an opponent pool.

Each worker process loads bots once (the engine is a per-process singleton,
so one game runs per process at a time).  Seats alternate: half of the
matches start with ``reverse_first=False`` and half with ``True``.

Example:
    python tools/bench.py --cands bots/zipzop bots/dragapult_lean4_noai \
        --opps bots/ppo_meta/ppo_alakazam bots/ppo_meta/ppo_dragapult \
        --matches 50 --workers 8 --out results/bench_baseline.json
"""
from __future__ import annotations

import os

# One BLAS/OpenMP thread per worker: otherwise every worker's torch opens one
# thread per core and the benchmark runs ~10x slower.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_OPPS = [
    "bots/ppo_meta/ppo_alakazam",
    "bots/ppo_meta/ppo_dragapult",
    "bots/ppo_meta/ppo_mega_kangaskhan",
    "bots/ppo_meta/ppo_mega_excadrill",
    "bots/ppo_meta/ppo_lucario",
    "bots/ppo_meta/ppo_festival_lead",
    "bots/ppo_meta/ppo_garchomp",
    "bots/ppo_meta/ppo_grimmsnarl",
]

_CACHE: dict = {}


def _worker_init():
    try:
        os.nice(10)
    except OSError:
        pass
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT / "vendor"))
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def _bot(path: str):
    import arena
    if path not in _CACHE:
        _CACHE[path] = arena.load_bot(ROOT / path)
    return _CACHE[path]


def _run(job):
    cand, opp, reverse_first, idx = job
    import arena
    a, b = _bot(cand), _bot(opp)
    t0 = time.perf_counter()
    res = arena.play_match(a.agent, b.agent, a.deck, b.deck, bo3=True,
                           reverse_first=reverse_first, max_steps=5000)
    return {
        "cand": cand, "opp": opp, "reverse_first": reverse_first, "idx": idx,
        "winner": res["winner"], "wins": res["wins"], "error": res["error"],
        "seconds": time.perf_counter() - t0,
        "round_errors": [r["error"] for r in res["rounds"] if r["error"]],
    }


def wilson(k: float, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, c - h, c + h)


def _weight_value(weights: dict, opp: str) -> float:
    value = weights.get(opp, 0.0)
    if isinstance(value, dict):
        value = value.get("weight", 0.0)
    return float(value)


def summarize(rows, cands, opps, weights=None):
    if weights is not None and isinstance(weights.get("opponents"), dict):
        weights = weights["opponents"]
    out = {}
    for c in cands:
        per = {}
        tot_k = tot_n = 0
        for o in opps:
            rs = [r for r in rows if r["cand"] == c and r["opp"] == o]
            k = sum(1.0 if r["winner"] == 0 else 0.5 if r["winner"] == 2 else 0.0 for r in rs)
            n = len(rs)
            errs = sum(1 for r in rs if r["error"] or r["round_errors"])
            p, lo, hi = wilson(k, n)
            per[o] = {"n": n, "wr": p, "lo": lo, "hi": hi, "errors": errs,
                      "sec": sum(r["seconds"] for r in rs) / max(1, n)}
            tot_k += k
            tot_n += n
        p, lo, hi = wilson(tot_k, tot_n)
        out[c] = {"per_opp": per, "overall": {"n": tot_n, "wr": p, "lo": lo, "hi": hi}}
        if weights is not None:
            # Weight only opponents that actually played; renormalise over them.
            wsum = sum(_weight_value(weights, o) for o in opps if per[o]["n"] > 0)
            if wsum > 0:
                wnum = 0.0
                wvar = 0.0
                for o in opps:
                    r = per[o]
                    if r["n"] <= 0:
                        continue
                    w = _weight_value(weights, o)
                    wnum += w * r["wr"]
                    wvar += (w / wsum) ** 2 * r["wr"] * (1 - r["wr"]) / r["n"]
                out[c]["weighted"] = {"wr": wnum / wsum, "se": math.sqrt(max(0.0, wvar))}
            else:
                out[c]["weighted"] = {"wr": 0.0, "se": 0.0}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", nargs="+", required=True)
    ap.add_argument("--opps", nargs="+", default=DEFAULT_OPPS)
    ap.add_argument("--matches", type=int, default=50, help="BO3 matches per cand x opp")
    ap.add_argument("--opp-weights", type=Path, default=None,
                    help="weights.json from make_ladder_opps.py; overrides --opps")
    ap.add_argument("--total-matches", type=int, default=600,
                    help="weighted mode: nominal BO3 matches per candidate")
    ap.add_argument("--min-matches", type=int, default=20,
                    help="weighted mode: minimum BO3 matches per opponent")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cands = [str(Path(c)) for c in args.cands]
    weights = None
    if args.opp_weights:
        raw = json.loads(args.opp_weights.read_text(encoding="utf-8"))
        entries = raw.get("opponents") or {}
        weights = {str(o): _weight_value(entries, str(o)) for o in entries}
        if not weights:
            raise SystemExit(f"no opponents in {args.opp_weights}")
        opps = list(weights)
        match_counts = {o: max(args.min_matches, round(args.total_matches * weights[o]))
                        for o in opps}
    else:
        opps = [str(Path(o)) for o in args.opps]
        match_counts = {o: args.matches for o in opps}
    jobs = [(c, o, i % 2 == 1, i) for c in cands for o in opps
            for i in range(match_counts[o])]
    # Interleave so partial results cover every pairing.
    jobs.sort(key=lambda j: (j[3], j[0], j[1]))

    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        futs = [ex.submit(_run, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            try:
                rows.append(f.result())
            except Exception as exc:  # noqa: BLE001
                print("job failed:", exc, flush=True)
            if n % max(1, len(jobs) // 20) == 0:
                print(f"{n}/{len(jobs)} done, {time.time() - t0:.0f}s", flush=True)

    summ = summarize(rows, cands, opps, weights)
    for c, s in summ.items():
        o = s["overall"]
        print(f"\n== {c}: {o['wr']*100:.1f}% [{o['lo']*100:.1f}, {o['hi']*100:.1f}] n={o['n']}")
        if weights is not None:
            w = s["weighted"]
            print(f"   weighted (ladder mix): {w['wr']*100:.1f}% ± {1.96*w['se']*100:.1f}")
        for opp, r in s["per_opp"].items():
            suffix = f" w={_weight_value(weights, opp):.3f}" if weights is not None else ""
            print(f"   {Path(opp).name:<28} {r['wr']*100:5.1f}% [{r['lo']*100:4.1f}, {r['hi']*100:4.1f}]"
                  f" n={r['n']} err={r['errors']} {r['sec']:.1f}s/match{suffix}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": summ, "rows": rows, "matches": args.matches}
        if weights is not None:
            payload["weights"] = weights
            payload["match_counts"] = match_counts
        args.out.write_text(json.dumps(payload, indent=1))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
