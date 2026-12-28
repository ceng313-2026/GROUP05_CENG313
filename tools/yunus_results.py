"""Rebuild the Section 5 BO3 table from local arena logs (standard library only)."""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/assignment2/tables/yunus_bo3.csv"
# A control is listed once per sample, even if used for several comparisons.
RUNS = [
    ("Screen", "canopy/lopunny_repeat", "PPO Lopunny"),
    ("Screen", "canopy/gale", "Gale v1"),
    ("V2", "gale_v2/v1", "Gale v1"),
    ("V2", "gale_v2/release", "Gale v2"),
    ("V3", "gale_v3/base", "Gale v1"),
    ("V3", "gale_v3/release", "Always specialist"),
    ("V3", "gale_v3/adapt", "Gale v3"),
    ("Wisp", "wisp/base", "Plain"),
    ("Wisp", "wisp/release", "Full"),
    ("Wisp", "wisp/final", "Selective"),
    ("Wisp", "wisp/ember", "Moltres"),
]


def summarize(path):
    counts = defaultdict(lambda: [0, 0, 0, 0])
    seen = set()
    rows = json.loads(path.read_text())
    if len({row[0] for row in rows}) != 1:
        raise ValueError(f"Expected one candidate in {path}")
    for row in rows:
        _, opponent, match_id, winner = row[:4]
        if (opponent, match_id) in seen:
            raise ValueError(f"Duplicate match in {path}")
        seen.add((opponent, match_id))
        # Winner 0 is our bot, 1 the opponent and 2 a draw. Arena errors
        # override the recorded winner, including step-limit forfeits.
        invalid = winner not in (0, 1, 2) or (len(row) > 9 and row[9])
        counts[opponent][3 if invalid else winner] += 1
    return counts


def main():
    rows = []
    for pool, run, agent in RUNS:
        counts = summarize(ROOT / "build" / (run + ".json"))
        for opponent, totals in sorted(counts.items()):
            rows.append([pool, agent, opponent, *totals])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["pool", "agent", "opponent", "wins", "losses", "draws", "excluded"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
