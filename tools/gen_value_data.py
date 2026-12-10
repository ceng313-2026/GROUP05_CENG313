#!/usr/bin/env python3
"""Generate end-of-turn value training data by playing bot-vs-bot games.

At every turn boundary (first decision of a new turn) we record the public
features of the board from the perspective of the player who just ended
their turn, then label each row with whether that player won the game.

Example:
    python tools/gen_value_data.py --a bots/ppo_meta/ppo_dragapult \
        --b bots/ppo_meta/ppo_alakazam bots/ppo_meta/ppo_lucario \
        --games 200 --workers 12 --out data/value/ppo_drag.npz
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_CACHE: dict = {}
_TABLES: dict = {}


def _init():
    try:
        os.nice(10)
    except OSError:
        pass
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT / "vendor"))
    sys.path.insert(0, str(ROOT / "bots" / "zipzop_ts"))
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def _bot(path):
    import arena
    if path not in _CACHE:
        _CACHE[path] = arena.load_bot(ROOT / path)
    return _CACHE[path]


def _tables():
    if not _TABLES:
        from cg.api import all_attack, all_card_data
        _TABLES["c"] = {c.cardId: c for c in all_card_data()}
        _TABLES["a"] = {a.attackId: a for a in all_attack()}
    return _TABLES["c"], _TABLES["a"]


def _run(job):
    a_path, b_path, reverse, idx = job
    import arena
    import value_features as VF
    from cg.api import to_observation_class
    ct, at = _tables()
    a, b = _bot(a_path), _bot(b_path)
    rows = []  # (feat, me)
    last = {"turn": None}

    def wrap(agent):
        def _f(obs):
            try:
                cur = obs.get("current")
                if cur is not None and obs.get("select") is not None:
                    t = int(cur["turn"])
                    if t != last["turn"]:
                        if last["turn"] is not None and t > 0:
                            me = 1 - int(cur["yourIndex"])
                            o = to_observation_class(obs)
                            rows.append((VF.features(o, me, ct, at), me, t))
                        last["turn"] = t
            except Exception:
                pass
            return agent(obs)
        return _f

    for ag in (a.agent, b.agent):
        try:
            ag({"select": None, "current": None, "logs": [], "search_begin_input": None})
        except Exception:
            pass
    res = arena.play_game(wrap(a.agent), wrap(b.agent), a.deck, b.deck, reverse, 5000)
    w = res["winner"]
    if w not in (0, 1) or res["error"]:
        return None
    feats = np.stack([r[0] for r in rows]) if rows else np.zeros((0, VF.DIM), np.float32)
    me = np.array([r[1] for r in rows], np.int8)
    turn = np.array([r[2] for r in rows], np.int16)
    won = (me == w).astype(np.int8)
    # seat 0 = bot a; seat 1 = bot b
    return {"x": feats, "me": me, "won": won, "turn": turn,
            "a": a_path, "b": b_path, "game": idx}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--games", type=int, default=100, help="games per a x b pair")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    jobs = [(a, b, i % 2 == 1, i) for a in args.a for b in args.b if a != b for i in range(args.games)]
    jobs.sort(key=lambda j: j[3])
    X, ME, WON, TURN, A, B, G = [], [], [], [], [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
        futs = [ex.submit(_run, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as exc:  # noqa: BLE001
                print("job failed", exc, flush=True)
                continue
            if r is None or len(r["x"]) == 0:
                continue
            k = len(r["x"])
            X.append(r["x"]); ME.append(r["me"]); WON.append(r["won"]); TURN.append(r["turn"])
            A += [r["a"]] * k; B += [r["b"]] * k; G += [f'{r["a"]}|{r["b"]}|{r["game"]}'] * k
            if n % max(1, len(jobs) // 20) == 0:
                print(f"{n}/{len(jobs)} {time.time()-t0:.0f}s rows={sum(len(x) for x in X)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, x=np.concatenate(X), me=np.concatenate(ME), won=np.concatenate(WON),
                        turn=np.concatenate(TURN), a=np.array(A), b=np.array(B), game=np.array(G))
    print("wrote", args.out, sum(len(x) for x in X), "rows")


if __name__ == "__main__":
    main()
