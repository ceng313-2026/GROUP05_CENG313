#!/usr/bin/env bash
# Refresh bots/student/ from kaggle/student/ and a trained student.npz.
# Usage: bash tools/make_student_bot.sh path/to/student.npz [deck.csv]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NPZ="${1:?usage: $0 student.npz [deck.csv]}"
DECK="${2:-$ROOT/bots/ppo_meta/ppo_dragapult/deck.csv}"
BOT="$ROOT/bots/student"
cp "$ROOT"/kaggle/student/{featurizer.py,policy_np.py,decide.py} "$BOT/"
cp "$NPZ" "$BOT/student.npz"
cp "$DECK" "$BOT/deck.csv"
echo "bots/student refreshed from $NPZ"
