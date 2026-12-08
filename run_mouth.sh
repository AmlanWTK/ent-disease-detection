#!/usr/bin/env bash
# run_mouth.sh - same as run_mouth.bat, for Linux / macOS.
# Usage (repo root):  bash run_mouth.sh
# Finished steps are skipped; FORCE=1 redoes everything.
# Settings can be overridden, e.g.:  EPOCHS=5 CAMERA=1 bash run_mouth.sh
# Every model gets its own folder; see docs/MODEL_LOG.md for why each exists.
set -e
cd "$(dirname "$0")"

DATA=${DATA:-data/mouth/mod}
SPLIT=${SPLIT:-data/mouth/mod/split_v1}
REPORT=${REPORT:-reports/mouth_mod}
MODEL7=${MODEL7:-models/mouth_mod_v1}
MODELC=${MODELC:-models/mouth_mod_v2_cancer_merged}
MODEL3=${MODEL3:-models/mouth_mod_v3_ensemble}
MODEL4=${MODEL4:-models/mouth_mod_v4_ensemble}
MODEL5=${MODEL5:-models/mouth_mod_v5_dinov2}
MODEL6=${MODEL6:-models/mouth_mod_v6_external}
MODEL_V7=${MODEL_V7:-models/mouth_mod_v7_dinov2_base}
MODEL_V8=${MODEL_V8:-models/mouth_mod_v8_dinov2_base_336}
MODEL_V9=${MODEL_V9:-models/mouth_mod_v9_dinov2_base_x10}
MODEL_V10=${MODEL_V10:-models/mouth_mod_v10_rangsit_olp}
OLP_SOURCES=${OLP_SOURCES:-data/external/sources_olp.csv}   # v10: Rangsit lichen planus photos
OLP_CAP=${OLP_CAP:-80}
EXTERNAL=${EXTERNAL:-data/external}
BLEED_DATA=${BLEED_DATA:-data/bleeding/yolo}
BLEED_MODEL=${BLEED_MODEL:-models/bleeding_v1}
BLEED_MODEL2=${BLEED_MODEL2:-models/bleeding_v2}
BLEED_MODEL3=${BLEED_MODEL3:-models/bleeding_v3_mouth}
BLEED_DATA2=${BLEED_DATA2:-data/bleeding/yolo_v2}
BLEED_MODEL4=${BLEED_MODEL4:-models/bleeding_v4_mouth}   # v3 got no mouth bleeding boxes; v4 = fixed importer
BLEED_DATA3=${BLEED_DATA3:-data/bleeding/yolo_v3}
BLEED_MODEL5=${BLEED_MODEL5:-models/bleeding_v5_mouth640}
BLEED_GUM=${BLEED_GUM:-data/external/roboflow_bleedinggum}   # Roboflow YOLO export with mouth bleeding boxes
BLEED_CLASSES=${BLEED_CLASSES:-BleedingGum}
EPOCHS=${EPOCHS:-30}
BLEED_EPOCHS=${BLEED_EPOCHS:-40}
BLEED2_EPOCHS=${BLEED2_EPOCHS:-60}
V3_ARGS=${V3_ARGS:---arch efficientnet_b0 --img 320 --folds 5 --freeze-epochs 2 --mix 0.5 --tta}
V4_ARGS=${V4_ARGS:---folds 5 --tta}
V5_ARGS=${V5_ARGS:---arch dinov2_small --lr 3e-4 --backbone-lr-mult 0.1 --folds 5 --tta}
V7_ARGS=${V7_ARGS:---arch dinov2_base --lr 3e-4 --backbone-lr-mult 0.1 --folds 5 --tta}
V8_ARGS=${V8_ARGS:---arch dinov2_base --img 336 --grad-checkpoint --lr 3e-4 --backbone-lr-mult 0.1 --folds 5 --tta}
V9_ARGS=${V9_ARGS:---arch dinov2_base --lr 3e-4 --backbone-lr-mult 0.1 --folds 5 --repeats 2 --tta}
V6_ARGS=${V6_ARGS:-$V5_ARGS}   # v6 = v5 recipe (the best so far) + external photos
CAMERA=${CAMERA:-0}
FORCE=${FORCE:-0}
PY=${PY:-python3}
WCE_ARGS=${WCE_ARGS:---download}   # e.g. WCE_ARGS="--wce /path/to/extracted" to skip the download

todo() { [ "$FORCE" = 1 ] || [ ! -e "$1" ] || { echo "  already done, skipping"; return 1; }; }

[ -d "$DATA" ] || { echo "ERROR: dataset folder $DATA not found. Put the MOD dataset there first."; exit 1; }

echo; echo "[1/22] Installing packages..."
[ "${SKIP_INSTALL:-0}" = 1 ] || "$PY" -m pip install -r requirements.txt
"$PY" -c "import torch; print('  GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none - training runs on the CPU')"

echo; echo "[2/22] Inspecting the MOD dataset..."
if todo "$REPORT/report.txt"; then "$PY" scripts/inspect_dataset.py "$DATA" --out "$REPORT"; fi

echo; echo "[3/22] Making the leakage-free split..."
if todo "$SPLIT/split.csv"; then "$PY" scripts/make_group_split.py "$DATA" --out "$SPLIT" --invariant --crop 0.8; fi

echo; echo "[4/22] Disease model v1 (7 classes, baseline)..."
if todo "$MODEL7/best.pt"; then
  "$PY" src/mouth/train_classifier.py --data "$DATA" --split "$SPLIT/split.csv" --out "$MODEL7" --epochs "$EPOCHS" \
    --note "7-class baseline"; fi

echo; echo "[5/22] Disease model v2 (MC + OC merged into cancer)..."
if todo "$MODELC/best.pt"; then
  "$PY" src/mouth/train_classifier.py --data "$DATA" --split "$SPLIT/split.csv" --out "$MODELC" --epochs "$EPOCHS" \
    --merge MC,OC=cancer --note "MC+OC merged into cancer"; fi

echo; echo "[6/22] Disease model v3 (ensemble, EfficientNet-B0 320px, two-stage, MixUp/CutMix, flip TTA)..."
# shellcheck disable=SC2086
if todo "$MODEL3/best.pt"; then
  "$PY" src/mouth/train_classifier.py --data "$DATA" --split "$SPLIT/split.csv" --out "$MODEL3" --epochs "$EPOCHS" \
    --merge MC,OC=cancer $V3_ARGS --note "ensemble + B0@320 + two-stage + mix + TTA against overfitting"; fi

echo; echo "[7/22] Disease model v4 (v2 recipe as a 5-model ensemble + flip TTA)..."
# shellcheck disable=SC2086
if todo "$MODEL4/best.pt"; then
  "$PY" src/mouth/train_classifier.py --data "$DATA" --split "$SPLIT/split.csv" --out "$MODEL4" --epochs "$EPOCHS" \
    --merge MC,OC=cancer $V4_ARGS --note "v2 recipe + 5-model ensemble + TTA (keep only what helped in v3)"; fi

echo; echo "[8/22] Disease model v5 (DINOv2-small, 5-model ensemble + flip TTA; GPU recommended)..."
# shellcheck disable=SC2086
if todo "$MODEL5/best.pt"; then
  "$PY" src/mouth/train_classifier.py --data "$DATA" --split "$SPLIT/split.csv" --out "$MODEL5" --epochs "$EPOCHS" \
    --merge MC,OC=cancer $V5_ARGS --note "v4 recipe with DINOv2-small instead of MobileNetV3 (stronger pretrained features)"; fi

echo; echo "[9/22] Importing external photos ($EXTERNAL/sources.csv; copies of MOD photos are removed)..."
if [ -f "$EXTERNAL/sources.csv" ]; then
  "$PY" scripts/import_external.py --data "$DATA" --split "$SPLIT/split.csv" --external "$EXTERNAL" --out "$DATA/split_v2"
else echo "  no $EXTERNAL/sources.csv yet - skipping"; fi

echo; echo "[10/22] Disease model v6 (v5 recipe + external photos for training only)..."
# shellcheck disable=SC2086
if [ ! -f "$DATA/split_v2/split.csv" ]; then echo "  no imported data - skipping"
elif todo "$MODEL6/best.pt"; then
  "$PY" src/mouth/train_classifier.py --data "$DATA" --split "$DATA/split_v2/split.csv" --out "$MODEL6" --epochs "$EPOCHS" \
    --merge MC,OC=cancer $V6_ARGS --note "v5 recipe (DINOv2) + external photos (train only)"; fi

echo; echo "[11/22] Disease model v7 (v5 recipe with the bigger DINOv2-base network; GPU)..."
# shellcheck disable=SC2086
if todo "$MODEL_V7/best.pt"; then
  "$PY" src/mouth/train_classifier.py --data "$DATA" --split "$SPLIT/split.csv" --out "$MODEL_V7" --epochs "$EPOCHS" \
    --merge MC,OC=cancer $V7_ARGS --note "v5 recipe with DINOv2-base (86M) instead of DINOv2-small (22M)"; fi

echo; echo "[12/22] Disease model v8 (v7 at 336 px instead of 224 px: more detail; GPU)..."
# shellcheck disable=SC2086
if todo "$MODEL_V8/best.pt"; then
  "$PY" src/mouth/train_classifier.py --data "$DATA" --split "$SPLIT/split.csv" --out "$MODEL_V8" --epochs "$EPOCHS" \
    --merge MC,OC=cancer $V8_ARGS --note "v7 recipe at 336 px instead of 224 px (finer lesion texture)"; fi

echo; echo "[13/22] Disease model v9 (v7 recipe as a 10-model ensemble: 5 folds x 2 repeats; GPU)..."
# shellcheck disable=SC2086
if todo "$MODEL_V9/best.pt"; then
  "$PY" src/mouth/train_classifier.py --data "$DATA" --split "$SPLIT/split.csv" --out "$MODEL_V9" --epochs "$EPOCHS" \
    --merge MC,OC=cancer $V9_ARGS --note "v7 recipe as a 10-model ensemble (5 folds x 2 repeats with reshuffled folds)"; fi

echo; echo "[14/22] Disease model v10 (v7 recipe + up to $OLP_CAP Rangsit lichen planus photos, training only)..."
if [ ! -f "$OLP_SOURCES" ]; then
  echo "  skipped: no $OLP_SOURCES (see README, Disease v10)"
elif todo "$MODEL_V10/best.pt"; then
  [ -f "$DATA/split_v3/split.csv" ] || "$PY" scripts/import_external.py --data "$DATA" --split "$SPLIT/split.csv" \
    --external "$EXTERNAL" --sources "$OLP_SOURCES" --max-per-class "$OLP_CAP" --out "$DATA/split_v3"
  # shellcheck disable=SC2086
  "$PY" src/mouth/train_classifier.py --data "$DATA" --split "$DATA/split_v3/split.csv" --out "$MODEL_V10" --epochs "$EPOCHS" \
    --merge MC,OC=cancer $V7_ARGS --note "v7 recipe + up to $OLP_CAP Rangsit OLP photos (train only, capped to avoid the v6 source shortcut)"
fi

echo; echo "[15/22] Cancer boost for v2, v4-v10 (fewer missed cancers, no retraining)..."
for M in "$MODELC" "$MODEL4" "$MODEL5" "$MODEL6" "$MODEL_V7" "$MODEL_V8" "$MODEL_V9" "$MODEL_V10"; do
  [ -f "$M/best.pt" ] || continue
  echo "  $M"
  if todo "$M/cancer_boost.json"; then "$PY" src/mouth/tune_cancer.py --model "$M/best.pt"; fi
done

echo; echo "[16/22] Building the bleeding dataset (WCEBleedGen)..."
# shellcheck disable=SC2086
if todo "$BLEED_DATA/data.yaml"; then "$PY" scripts/prepare_bleeding_data.py $WCE_ARGS --out "$BLEED_DATA"; fi

echo; echo "[17/22] Bleeding detector v1 (YOLO11n)..."
if todo "$BLEED_MODEL/best.pt"; then
  "$PY" src/bleeding/train_detector.py --data "$BLEED_DATA/data.yaml" --out "$BLEED_MODEL" --epochs "$BLEED_EPOCHS" \
    --note "first detector"; fi

echo; echo "[18/22] Bleeding detector v2 (more epochs from v1 + tuned alarm)..."
if todo "$BLEED_MODEL2/best.pt"; then
  "$PY" src/bleeding/train_detector.py --data "$BLEED_DATA/data.yaml" --out "$BLEED_MODEL2" --model "$BLEED_MODEL/best.pt" \
    --epochs "$BLEED2_EPOCHS" --optimizer AdamW --lr0 0.0003 --warmup-epochs 1 \
    --note "continued from v1 (mAP still rising) + tuned alarm"; fi

echo; echo "[19/22] Bleeding detector v4 (WCEBleedGen + mouth bleeding photos incl. polygon labels, fine-tuned from v2)..."
if [ ! -f "$BLEED_GUM/data.yaml" ]; then
  echo "  skipped: no Roboflow export in $BLEED_GUM (see README, Bleeding v3/v4)"
elif todo "$BLEED_MODEL4/best.pt"; then
  [ -f "$BLEED_DATA3/data.yaml" ] || "$PY" scripts/prepare_bleeding_data.py $WCE_ARGS --add-yolo "$BLEED_GUM" \
    --bleed-classes "$BLEED_CLASSES" --keep-split "$BLEED_DATA" --out "$BLEED_DATA3"
  "$PY" src/bleeding/train_detector.py --data "$BLEED_DATA3/data.yaml" --out "$BLEED_MODEL4" --model "$BLEED_MODEL2/best.pt" \
    --epochs "$BLEED2_EPOCHS" --optimizer AdamW --lr0 0.0003 --warmup-epochs 1 --compare "$BLEED_MODEL2/best.pt" \
    --note "v3 idea with mouth bleeding boxes actually imported (polygon labels -> boxes); WCE splits unchanged"
fi

echo; echo "[20/22] Bleeding detector v5 (v4 + 640 px, mouth bleeding photos shown 5x, alarm tuned on mouth photos)..."
if [ ! -f "$BLEED_DATA3/data.yaml" ]; then
  echo "  skipped: needs step 18 first"
elif todo "$BLEED_MODEL5/best.pt"; then
  "$PY" src/bleeding/train_detector.py --data "$BLEED_DATA3/data.yaml" --out "$BLEED_MODEL5" --model "$BLEED_MODEL4/best.pt" \
    --imgsz 640 --batch 16 --epochs "$BLEED2_EPOCHS" --optimizer AdamW --lr0 0.0003 --warmup-epochs 1 \
    --oversample-bleeding roboflow_bleedinggum=5 --tune-source roboflow_bleedinggum --compare "$BLEED_MODEL4/best.pt" \
    --note "v4 at 640 px, mouth bleeding photos x5, alarm tuned on mouth val photos"
fi

echo; echo "[paper] Leak experiment: audit + the same model on 4 splits x 7/6 classes (finished runs are skipped)..."
if [ "${PAPER:-1}" = 1 ]; then
  # shellcheck disable=SC2086
  "$PY" scripts/leak_experiment.py --data "$DATA" --split "$SPLIT/split.csv" --epochs "$EPOCHS" ${LEAK_ARGS:-}
  echo; echo "[sweep] 4 networks x 3 seeds on the released MOD (folders vs regrouped) + our split (~5 h the first time; SWEEP=0 skips)..."
  if [ "${SWEEP:-1}" = 1 ]; then "$PY" scripts/arch_sweep.py --data "$DATA" --epochs "$EPOCHS"; else echo "  skipped: SWEEP=0"; fi
  "$PY" scripts/paper_figures.py
else echo "  skipped: PAPER=0"; fi

echo; echo "[external] External test on the Sri Lankan oral photos in data/external/zenodo_oral_cancer (Zenodo 10664056; inference only, cached; EXT_TEST=0 skips)..."
if [ "${EXT_TEST:-1}" != 1 ]; then echo "  skipped: EXT_TEST=0"
elif [ ! -f data/external/zenodo_oral_cancer/Imagewise_Data.csv ]; then echo "  skipped: no data/external/zenodo_oral_cancer/Imagewise_Data.csv"
else "$PY" scripts/external_eval.py --mod "$DATA" --split "$SPLIT/split.csv" || echo "  external test FAILED - see above; the rest of the run continues"; fi

echo; echo "[stats] Paper statistics: per-image predictions of every disease model (once), then intervals, McNemar, abstention..."
for M in models/mouth_mod_*; do
  [ -f "$M/best.pt" ] || continue
  if [ -f "$M/test_predictions.csv" ] && { [ -f "$M/oof_predictions.csv" ] || [ ! -d "$M/fold1" ]; }; then continue; fi
  "$PY" src/mouth/predict_test.py --model "$M/best.pt"
done
"$PY" scripts/paper_stats.py

echo; echo "[21/22] Collecting results into docs/model_results.md and picking the best models..."
"$PY" scripts/model_results.py --pick
"$PY" scripts/archive_results.py
LIVE_DISEASE="$MODELC/best.pt"; LIVE_BLEED="$BLEED_MODEL/best.pt"
[ -f models/live_disease.txt ] && LIVE_DISEASE=$(cat models/live_disease.txt)
[ -f models/live_bleeding.txt ] && LIVE_BLEED=$(cat models/live_bleeding.txt)

echo
echo "Done. Results:"
echo "  all models     : docs/model_results.md   (why each model exists: docs/MODEL_LOG.md)"
echo "  disease v3     : $MODEL3/test_report.txt"
echo "  disease v4     : $MODEL4/test_report.txt"
echo "  disease v5     : $MODEL5/test_report.txt"
echo "  disease v7     : $MODEL_V7/test_report.txt"
echo "  disease v8     : $MODEL_V8/test_report.txt"
echo "  results archive: results/INDEX.md  (save on GitHub: git add results docs/model_results.md && git commit -m \"Results archive\" && git push)"
echo "  disease v9     : $MODEL_V9/test_report.txt"
echo "  disease v10    : $MODEL_V10/test_report.txt"
echo "  disease v6     : $MODEL6/test_report.txt"
echo "  cancer boost   : cancer_boost_report.txt in each disease model folder"
echo "  bleeding v2    : $BLEED_MODEL2/test_report.txt"
echo "  bleeding v4     : $BLEED_MODEL4/test_report.txt"
echo "  bleeding v5     : $BLEED_MODEL5/test_report.txt"
echo "  paper leak test: results/paper/leak/leak_table.md  (audit: results/paper/leak/audit.txt)"
echo "  paper sweep    : results/paper/sweep/sweep_table.md  (4 networks x 3 seeds)"
echo "  external test  : results/paper/external/zenodo/external_table.md  (Sri Lanka, Zenodo 10664056)"
echo "  paper stats    : results/paper/stats/stats.md  (intervals, McNemar, abstention, coverage.png)"
echo "  live demo uses : $LIVE_DISEASE + $LIVE_BLEED"

[ "${SKIP_LIVE:-0}" = 1 ] && exit 0
echo; read -r -p "[22/22] Plug in the endoscope and press Enter for the live demo (Ctrl+C to skip)... "
"$PY" src/mouth/live_demo.py --model "$LIVE_DISEASE" --bleed-model "$LIVE_BLEED" --camera "$CAMERA"
