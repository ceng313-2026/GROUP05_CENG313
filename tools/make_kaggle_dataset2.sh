#!/usr/bin/env bash
# Build the private Kaggle dataset used by the student v2 pipeline.
#
# Usage:
#   bash tools/make_kaggle_dataset2.sh            # build only -> build/kaggle_kit2/
#   bash tools/make_kaggle_dataset2.sh --upload   # build + create/version the private dataset
#
# Contents (competition engine files are competition-use-only: keep the dataset PRIVATE):
#   student/      our v2 package (tracker, featurizer, cards.npz, net, datagen, ...)
#   student_bot/  final bot entry point (main.py) for the pipeline's final/
#   tools/        arena.py (game loop)
#   vendor/cg/    engine SDK (Linux x86-64 library only)
#   teacher/      public PPO bundle used as teacher/opponent (model + ptcg package)
#   decks/        deck lists (student deck + every usable public-PPO opponent deck)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${KIT_OUT:-$ROOT/build/kaggle_kit2}"
DATASET_ID="${KAGGLE_DATASET_ID:-arifdayi/transformew-student-kit2}"
TEACHER="$ROOT/bots/ppo_meta/ppo_dragapult"
# Student deck (default: the teacher's list). Override with STUDENT_DECK=<csv>.
STUDENT_DECK="${STUDENT_DECK:-$TEACHER/deck.csv}"

# Every public-PPO opponent deck except the broken mega_excadrill bundle.
OPPS=()
for dir in "$ROOT"/bots/ppo_meta/ppo_*/; do
  name="$(basename "$dir")"
  name="${name#ppo_}"
  [ "$name" = "mega_excadrill" ] && continue
  [ -f "$dir/deck.csv" ] || continue
  OPPS+=("$name")
done

rm -rf "$OUT"
mkdir -p "$OUT"/{student,student_bot,tools,vendor/cg,teacher,decks}

# Our package (no tests, no caches). cards.npz is the static card table the
# featurizer loads from its own directory.
rsync -a --exclude '__pycache__' --exclude 'tests' "$ROOT/kaggle/student2/" "$OUT/student/"
if [ ! -f "$OUT/student/cards.npz" ]; then
  echo "error: kaggle/student2/cards.npz is missing (the featurizer needs it)" >&2
  exit 1
fi
# Final bot entry point. The pipeline copies student.npz, cards.npz, tracker.py,
# featurizer.py, policy_np.py, decide.py and deck.csv next to it.
cp "$ROOT/bots/student2/main.py" "$OUT/student_bot/main.py"
cp "$ROOT/tools/arena.py" "$OUT/tools/"

# Engine SDK: python files + Linux library.
cp "$ROOT"/vendor/cg/*.py "$ROOT/vendor/cg/libcg.so" "$OUT/vendor/cg/"

# Teacher bundle without its own cg copy (vendor/cg is used) and caches.
rsync -a --exclude '__pycache__' --exclude 'cg' "$TEACHER/" "$OUT/teacher/"

# Decks.
cp "$STUDENT_DECK" "$OUT/decks/student_dragapult.csv"
for o in "${OPPS[@]}"; do
  cp "$ROOT/bots/ppo_meta/ppo_$o/deck.csv" "$OUT/decks/opp_$o.csv"
done

# Ladder Hydrapple list (public bot = teacher model + this deck), see STATUS.md.
cp "$ROOT/decks/ladder_hydrapple.csv" "$OUT/decks/opp_hydrapple.csv"
# Ladder Kangaskhan list with Crustle/Dwebble (blocks damage from ex attacks).
cp "$ROOT/decks/ladder_kangaskhan_crustle.csv" "$OUT/decks/opp_ladder_kangaskhan_crustle.csv"

# Most common ladder list per archetype that differs from the kit decks
# (built by tools/make_ladder_opps.py from ladder replays).
for a in mega_kangaskhan mega_lopunny dragapult alakazam slowking_kangaskhan mega_lucario marnie_s_grimmsnarl; do
  cp "$ROOT/bots/ladder_opps/$a/deck.csv" "$OUT/decks/opp_ladder_$a.csv"
done

cat > "$OUT/dataset-metadata.json" <<JSON
{
  "title": "TransforMew student kit2",
  "id": "$DATASET_ID",
  "licenses": [{"name": "other"}]
}
JSON

echo "built $OUT ($(du -sh "$OUT" | cut -f1)) with ${#OPPS[@]} opponent decks"

if [ "${1:-}" = "--upload" ]; then
  KAGGLE="${KAGGLE:-$ROOT/.venv/bin/kaggle}"
  if "$KAGGLE" datasets status "$DATASET_ID" >/dev/null 2>&1; then
    "$KAGGLE" datasets version -p "$OUT" -r zip -m "update $(date -Is)"
  else
    # New datasets are private unless --public is passed.
    "$KAGGLE" datasets create -p "$OUT" -r zip
  fi
fi
