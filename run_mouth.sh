#!/usr/bin/env bash
# run_mouth.sh - same as run_mouth.bat, for Linux / macOS.
# Usage (repo root):  bash run_mouth.sh
# Settings can be overridden, e.g.:  EPOCHS=5 CAMERA=1 bash run_mouth.sh
set -e
cd "$(dirname "$0")"

DATA=${DATA:-data/mouth/mod}
SPLIT=${SPLIT:-data/mouth/mod/split_v1}
MODEL=${MODEL:-models/mouth_mod_v1}
REPORT=${REPORT:-reports/mouth_mod}
EPOCHS=${EPOCHS:-30}
CAMERA=${CAMERA:-0}
PY=${PY:-python3}

[ -d "$DATA" ] || { echo "ERROR: dataset folder $DATA not found. Put the MOD dataset there first."; exit 1; }

echo; echo "[1/5] Installing packages..."
[ "${SKIP_INSTALL:-0}" = 1 ] || "$PY" -m pip install -r requirements.txt

echo; echo "[2/5] Inspecting the dataset..."
"$PY" scripts/inspect_dataset.py "$DATA" --out "$REPORT"

echo; echo "[3/5] Making the leakage-free split..."
"$PY" scripts/make_group_split.py "$DATA" --out "$SPLIT" --invariant --crop 0.8

echo; echo "[4/5] Training the model (this takes a while)..."
"$PY" src/mouth/train_classifier.py --data "$DATA" --split "$SPLIT/split.csv" --out "$MODEL" --epochs "$EPOCHS"

echo
echo "Done. Results:"
echo "  dataset report : $REPORT/report.txt"
echo "  split summary  : $SPLIT/split_summary.txt   (Leaking pairs must be 0)"
echo "  test results   : $MODEL/test_report.txt"
echo "  model          : $MODEL/best.pt"

[ "${SKIP_LIVE:-0}" = 1 ] && exit 0
echo; read -r -p "[5/5] Plug in the endoscope and press Enter for the live demo (Ctrl+C to skip)... "
"$PY" src/mouth/live_demo.py --model "$MODEL/best.pt" --camera "$CAMERA"
