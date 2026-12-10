"""End-to-end local smoke test for the distillation pipeline.

Runs, on CPU and with a handful of games:

1. 8 teacher games (beta=1) against two opponent decks,
2. one training epoch -> model1,
3. 4 DAgger games (beta=0.5) using model1's NumPy export,
4. one warm-started training epoch over both shards -> model2,
5. 2 BO3 matches per opponent vs the same two decks.

    .venv/bin/python kaggle/student/cli_smoke.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDENT = ROOT / "kaggle" / "student"
for _path in (STUDENT, ROOT / "tools", ROOT / "vendor"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from datagen import generate  # noqa: E402
from evaluate import evaluate  # noqa: E402
from train import train  # noqa: E402

BUNDLE = ROOT / "bots" / "ppo_meta" / "ppo_dragapult"
MY_DECK = BUNDLE / "deck.csv"
OPPONENTS = {
    "alakazam": ROOT / "bots" / "ppo_meta" / "ppo_alakazam" / "deck.csv",
    "lucario": ROOT / "bots" / "ppo_meta" / "ppo_lucario" / "deck.csv",
}
OUT = ROOT / "experiments" / "student_smoke"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    teacher_shard = OUT / "teacher_shard.npz"
    dagger_shard = OUT / "dagger_shard.npz"
    model1_dir = OUT / "model1"
    model2_dir = OUT / "model2"

    print("== 1/5: teacher games (beta=1) ==", flush=True)
    teacher_stats = generate(
        teacher_shard,
        teacher_dir=BUNDLE,
        my_deck=MY_DECK,
        opp_decks=OPPONENTS,
        games=8,
        beta=1.0,
        workers=2,
        seed=0,
    )
    print("datagen stats:", teacher_stats, flush=True)

    print("== 2/5: train model1 (1 epoch) ==", flush=True)
    metrics1 = train(
        [teacher_shard],
        model1_dir,
        epochs=1,
        batch=256,
        seed=0,
    )
    print(
        f"model1: best_epoch={metrics1['best_epoch']} "
        f"val_loss={metrics1['best_val_loss']:.4f}",
        flush=True,
    )

    print("== 3/5: DAgger games (beta=0.5) ==", flush=True)
    dagger_stats = generate(
        dagger_shard,
        teacher_dir=BUNDLE,
        my_deck=MY_DECK,
        opp_decks=OPPONENTS,
        games=4,
        beta=0.5,
        student_npz=model1_dir / "student.npz",
        workers=2,
        seed=1,
    )
    print("dagger stats:", dagger_stats, flush=True)

    print("== 4/5: warm-started train on both shards (1 epoch) ==", flush=True)
    metrics2 = train(
        [teacher_shard, dagger_shard],
        model2_dir,
        epochs=1,
        batch=256,
        seed=0,
        init_state=model1_dir / "student.pt",
    )
    print(
        f"model2: best_epoch={metrics2['best_epoch']} "
        f"val_loss={metrics2['best_val_loss']:.4f}",
        flush=True,
    )

    print("== 5/5: evaluate model2 (2 BO3 matches per opponent) ==", flush=True)
    report = evaluate(
        model2_dir / "student.npz",
        teacher_dir=BUNDLE,
        my_deck=MY_DECK,
        opp_decks=OPPONENTS,
        matches=2,
        workers=2,
        seed=0,
        out_json=OUT / "eval.json",
    )
    overall = report["student"]["overall"]
    print(
        f"smoke done: student overall {overall['win_rate']:.1%} "
        f"(n={overall['n']}, errors={overall['errors']})",
        flush=True,
    )
    print(f"artifacts: {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
