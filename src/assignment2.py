"""Tables and plots for assignment2_solution.ipynb (inputs: docs/assignment2/tables/)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TABLES = Path(__file__).resolve().parents[1] / "docs" / "assignment2" / "tables"


def load_bench(path: str | Path = TABLES / "arif_bench.csv") -> pd.DataFrame:
    """One row per (benchmark run, bot, opponent) with the BO3 win rate."""
    return pd.read_csv(path)


def ladder_mix(bench: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Ladder-weighted win rate in % with a 95% half-width, pooled over the runs in each group.

    Matches against the same opponent are pooled first, then the opponents are combined with
    their ladder weights: score = sum(w * p), variance = sum(w^2 * p * (1 - p) / n).
    """
    data = bench.assign(wins=bench["n"] * bench["win_rate"])
    cells = data.groupby([*by, "opponent"], sort=False).agg(
        wins=("wins", "sum"), n=("n", "sum"), weight=("weight", "first")).reset_index()
    p = cells["wins"] / cells["n"]
    cells["score"] = cells["weight"] * p
    cells["var"] = cells["weight"] ** 2 * p * (1 - p) / cells["n"]
    out = cells.groupby(by, sort=False).agg(score=("score", "sum"), var=("var", "sum"), matches=("n", "sum"))
    out["runs"] = bench.groupby(by, sort=False)["run"].nunique()
    out["ladder_mix_%"] = (100 * out["score"]).round(1)
    out["ci95_±"] = (196 * np.sqrt(out["var"])).round(1)
    return out[["ladder_mix_%", "ci95_±", "matches", "runs"]].sort_values("ladder_mix_%", ascending=False)


def by_opponent(bench: pd.DataFrame, bots: list[str]) -> pd.DataFrame:
    """Pooled win rate in % per opponent (rows, by ladder weight) and bot (columns)."""
    data = bench[bench["bot"].isin(bots)].assign(wins=lambda d: d["n"] * d["win_rate"])
    cells = data.groupby(["opponent", "bot"])[["wins", "n"]].sum()
    table = (100 * cells["wins"] / cells["n"]).unstack()[bots]
    order = data.groupby("opponent")["weight"].first().sort_values(ascending=False)
    table.insert(0, "ladder_weight_%", 100 * order)
    return table.loc[order.index].round(1)


def plot_scores(table: pd.DataFrame, title: str, reference: float | None = None, ax=None):
    """Horizontal bars of ``ladder_mix`` output with 95% intervals."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 0.45 * len(table) + 1.4))
    data = table.iloc[::-1]
    ax.barh(data.index, data["ladder_mix_%"], xerr=data["ci95_±"], color="#4C72B0", ecolor="#333333", capsize=3)
    if reference is not None:
        ax.axvline(reference, color="#C44E52", linestyle="--", label=f"teacher ({reference:.1f}%)")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_xlabel("BO3 win rate on the ladder mix (%)")
    ax.set_title(title)
    return ax.figure, ax
