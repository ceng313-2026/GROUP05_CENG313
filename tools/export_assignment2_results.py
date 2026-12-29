#!/usr/bin/env python3
"""Reduce the git-ignored benchmark files to the small CSVs read by assignment2_solution.ipynb.

Usage: python tools/export_assignment2_results.py
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assignment2" / "tables"
LAD_RUN = ROOT / "experiments" / "student2_lad" / "run"


def write(name: str, rows: list[dict]) -> None:
    with open(OUT / name, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def bench_rows() -> list[dict]:
    rows = []
    for path in sorted((ROOT / "results").glob("bench_*.json")):
        data = json.loads(path.read_text())
        if not data.get("weights"):
            continue
        for bot, summary in data["summary"].items():
            for opp, cell in summary["per_opp"].items():
                pool, name = Path(opp).parent.name, Path(opp).name
                rows.append({"run": path.stem.removeprefix("bench_"), "pool": pool, "bot": Path(bot).name,
                             "opponent": name, "weight": round(data["weights"][opp], 6), "n": cell["n"],
                             "win_rate": round(cell["wr"], 6), "errors": cell["errors"],
                             "sec_per_match": round(cell["sec"], 2)})
    return rows


def dagger_rows() -> list[dict]:
    rows = []
    for line in (LAD_RUN / "progress.md").read_text().split("## summary")[-1].splitlines():
        cells = [c.strip().rstrip("%") for c in line.strip("|").split("|")]
        if len(cells) == 12 and re.fullmatch(r"\d+", cells[0]):
            rows.append({"round": cells[0], "beta": cells[1], "games": cells[2], "samples": cells[3],
                         "top1": cells[6], "top3": cells[7]})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write("arif_bench.csv", bench_rows())
    write("arif_dagger_rounds.csv", dagger_rows())


if __name__ == "__main__":
    main()
