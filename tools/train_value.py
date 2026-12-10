#!/usr/bin/env python3
"""Train the end-of-turn value model and export it for NumPy inference.

Group split by game (no leakage between turns of the same game).  Compares a
logistic regression, a small MLP and a gradient-boosting reference, then
exports the chosen NumPy-friendly model (logreg or mlp) as an .npz that
bots/zipzop_ts/value_model.py can load.

Example:
    python tools/train_value.py --data data/value/ppo_pool.npz \
        --out bots/zipzop_ts/value_model.npz --export mlp
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bots" / "zipzop_ts"))
sys.path.insert(0, str(ROOT / "vendor"))
from value_features import DIM, NAMES  # noqa: E402


def load(paths):
    xs, ys, gs, ts = [], [], [], []
    for p in paths:
        d = np.load(p)
        if d["x"].shape[1] != DIM:
            raise SystemExit(f"{p}: feature dim {d['x'].shape[1]} != {DIM}; regenerate")
        xs.append(d["x"]); ys.append(d["won"]); ts.append(d["turn"])
        gs.append(np.array([f"{p}|{g}" for g in d["game"]]))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), np.concatenate(ts)


def report(name, y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    print(f"{name:<8} AUC={roc_auc_score(y, p):.3f}  logloss={log_loss(y, p):.3f}  "
          f"brier={brier_score_loss(y, p):.3f}  acc={((p > .5) == y).mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "bots/zipzop_ts/value_model.npz")
    ap.add_argument("--export", choices=["logreg", "mlp"], default="mlp")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--drop", nargs="*", default=[],
                    help="feature names to exclude (e.g. ones that reward passivity)")
    args = ap.parse_args()

    x, y, g, t = load(args.data)
    keep = np.array([i for i, n in enumerate(NAMES) if n not in set(args.drop)])
    x = x[:, keep]
    kept_names = [NAMES[i] for i in keep]
    print("rows", len(y), "games", len(set(g)), "win rate", y.mean().round(3))
    tr, va = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(x, y, g))
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    z = (x - mu) / sd

    lr = LogisticRegression(C=1.0, max_iter=2000).fit(z[tr], y[tr])
    report("logreg", y[va], lr.predict_proba(z[va])[:, 1])
    mlp = MLPClassifier((args.hidden,), alpha=1e-3, max_iter=300, early_stopping=True,
                        random_state=0).fit(z[tr], y[tr])
    report("mlp", y[va], mlp.predict_proba(z[va])[:, 1])
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05).fit(x[tr], y[tr])
    report("hgb", y[va], gb.predict_proba(x[va])[:, 1])

    for lo, hi in ((1, 4), (5, 8), (9, 99)):
        m = (t[va] >= lo) & (t[va] <= hi)
        if m.sum() > 50 and len(set(y[va][m])) == 2:
            report(f"t{lo}-{hi}", y[va][m], mlp.predict_proba(z[va][m])[:, 1])

    coef = lr.coef_[0]
    top = np.argsort(-np.abs(coef))[:15]
    print("top logreg weights:", ", ".join(f"{kept_names[i]}={coef[i]:+.2f}" for i in top))

    # Refit the exported model on all rows.
    if args.export == "logreg":
        m = LogisticRegression(C=1.0, max_iter=2000).fit(z, y)
        np.savez(args.out, kind="logreg", mu=mu, sd=sd, w=m.coef_[0], b=m.intercept_,
                 names=np.array(NAMES), keep=keep)
    else:
        m = MLPClassifier((args.hidden,), alpha=1e-3, max_iter=300, early_stopping=True,
                          random_state=0).fit(z, y)
        np.savez(args.out, kind="mlp", mu=mu, sd=sd, w1=m.coefs_[0], b1=m.intercepts_[0],
                 w2=m.coefs_[1][:, 0], b2=m.intercepts_[1], names=np.array(NAMES), keep=keep)
    print("exported", args.export, "->", args.out)


if __name__ == "__main__":
    main()
