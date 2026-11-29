#!/usr/bin/env bash
# run_mouth.sh - same as run_mouth.bat, for Linux / macOS.
# Usage (repo root):  bash run_mouth.sh
# Finished steps are skipped; FORCE=1 redoes everything.
# Settings can be overridden, e.g.:  EPOCHS=5 CAMERA=1 bash run_mouth.sh
set -e
cd "$(dirname "$0")"

DATA=${DATA:-data/mouth/mod}
SPLIT=${SPLIT:-data/mouth/mod/split_v1}
REPORT=${REPORT:-reports/mouth_mod}
MODEL7=${MODEL7:-models/mouth_mod_v1}
MODELC=${MODELC:-models/mouth_mod_v2_cancer_merged}
BLEED_DATA=${BLEED_DATA:-data/bleeding/yolo}
BLEED_MODEL=${BLEED_MODEL:-models/bleeding_v1}
EPOCHS=${EPOCHS:-30}
BLEED_EPOCHS=${BLEED_EPOCHS:-40}
CAMERA=${CAMERA:-0}
FORCE=${FORCE:-0}
PY=${PY:-python3}
WCE_ARGS=${WCE_ARGS:---download}   # e.g. WCE_ARGS="--wce /path/to/extracted" to skip the download

todo() { [ "$FORCE" = 1 ] || [ ! -e "$1" ] || { echo "  already done, skipping"; return 1; }; }

[ -d "$DATA" ] || { echo "ERROR: dataset folder $DATA not found. Put the MOD dataset there first."; exit 1; }

echo; echo "[1/8] Installing packages..."
[ "${SKIP_INSTALL:-0}" = 1 ] || "$PY" -m pip install -r requirements.txt

echo; echo "[2/8] Inspecting the MOD dataset..."
if todo "$REPORT/report.txt"; then "$PY" scripts/inspect_dataset.py "$DATA" --out "$REPORT"; fi

echo; echo "[3/8] Making the leakage-free split..."
if todo "$SPLIT/split.csv"; then "$PY" scripts/make_group_split.py "$DATA" --out "$SPLIT" --invariant --crop 0.8; fi

echo; echo "[4/8] Training the 7-class disease model..."
if todo "$MODEL7/best.pt"; then
  "$PY" src/mouth/train_classifier.py --data "$DATA" --split "$SPLIT/split.csv" --out "$MODEL7" --epochs "$EPOCHS"; fi

echo; echo "[5/8] Training the 6-class disease model (MC + OC merged into cancer)..."
if todo "$MODELC/best.pt"; then
  "$PY" src/mouth/train_classifier.py --data "$DATA" --split "$SPLIT/split.csv" --out "$MODELC" --epochs "$EPOCHS" \
    --merge MC,OC=cancer; fi

echo; echo "[6/8] Building the bleeding dataset (WCEBleedGen)..."
# shellcheck disable=SC2086
if todo "$BLEED_DATA/data.yaml"; then "$PY" scripts/prepare_bleeding_data.py $WCE_ARGS --out "$BLEED_DATA"; fi

echo; echo "[7/8] Training the bleeding detector (YOLO)..."
if todo "$BLEED_MODEL/best.pt"; then
  "$PY" src/bleeding/train_detector.py --data "$BLEED_DATA/data.yaml" --out "$BLEED_MODEL" --epochs "$BLEED_EPOCHS"; fi

echo
echo "Done. Results:"
echo "  7-class model  : $MODEL7/test_report.txt"
echo "  6-class model  : $MODELC/test_report.txt   (cancer merged)"
echo "  bleeding data  : $BLEED_DATA/summary.txt"
echo "  bleeding model : $BLEED_MODEL/test_report.txt"

[ "${SKIP_LIVE:-0}" = 1 ] && exit 0
echo; read -r -p "[8/8] Plug in the endoscope and press Enter for the live demo (Ctrl+C to skip)... "
"$PY" src/mouth/live_demo.py --model "$MODELC/best.pt" --bleed-model "$BLEED_MODEL/best.pt" --camera "$CAMERA"
