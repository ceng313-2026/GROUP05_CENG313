#!/usr/bin/env bash
# Build the private Kaggle dataset used by kaggle/student_distill.ipynb.
#
# Usage:
#   bash tools/make_kaggle_dataset.sh            # build only -> build/kaggle_kit/
#   bash tools/make_kaggle_dataset.sh --upload   # build + create/version the private dataset
#
# Contents (competition engine files are competition-use-only: keep the dataset PRIVATE):
#   student/      our package (featurizer, net, datagen, train, evaluate, ...)
#   student_bot/  final bot entry point (main.py) for the pipeline's final/
#   tools/        arena.py (game loop)
#   vendor/cg/    engine SDK (Linux x86-64 library only)
#   teacher/      public PPO bundle used as teacher/opponent (model + ptcg package)
#   decks/        deck lists (student deck + opponent decks)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/build/kaggle_kit"
DATASET_ID="${KAGGLE_DATASET_ID:-arifdayi/transformew-student-kit}"
TEACHER="$ROOT/bots/ppo_meta/ppo_dragapult"
OPPS=(alakazam dragapult mega_kangaskhan lucario festival_lead garchomp grimmsnarl)

rm -rf "$OUT"
mkdir -p "$OUT"/{student,student_bot,tools,vendor/cg,teacher,decks}

# Our package (no tests, no caches).
rsync -a --exclude '__pycache__' --exclude 'tests' "$ROOT/kaggle/student/" "$OUT/student/"
# Final bot entry point. The pipeline copies student.npz, featurizer.py,
# policy_np.py, decide.py and deck.csv next to it.
cp "$ROOT/bots/student/main.py" "$OUT/student_bot/main.py"
cp "$ROOT/tools/arena.py" "$OUT/tools/"

# Engine SDK: python files + Linux library.
cp "$ROOT"/vendor/cg/*.py "$ROOT/vendor/cg/libcg.so" "$OUT/vendor/cg/"

# Teacher bundle without its own cg copy (vendor/cg is used) and caches.
rsync -a --exclude '__pycache__' --exclude 'cg' "$TEACHER/" "$OUT/teacher/"

# Decks.
cp "$TEACHER/deck.csv" "$OUT/decks/student_dragapult.csv"
for o in "${OPPS[@]}"; do
  cp "$ROOT/bots/ppo_meta/ppo_$o/deck.csv" "$OUT/decks/opp_$o.csv"
done

cat > "$OUT/dataset-metadata.json" <<JSON
{
  "title": "TransforMew student kit",
  "id": "$DATASET_ID",
  "licenses": [{"name": "other"}]
}
JSON

echo "built $OUT ($(du -sh "$OUT" | cut -f1))"

if [ "${1:-}" = "--upload" ]; then
  KAGGLE="${KAGGLE:-$ROOT/.venv/bin/kaggle}"
  if "$KAGGLE" datasets status "$DATASET_ID" >/dev/null 2>&1; then
    "$KAGGLE" datasets version -p "$OUT" -r zip -m "update $(date -Is)"
  else
    # New datasets are private unless --public is passed.
    "$KAGGLE" datasets create -p "$OUT" -r zip
  fi
fi
