@echo off
REM ============================================================
REM  run_mouth.bat - runs the whole mouth pipeline, one step after another.
REM  Usage (PowerShell, repo root):  .\run_mouth.bat
REM
REM  Steps that are already done are SKIPPED (their output exists).
REM  To redo everything set FORCE=1 below (or delete the output folder of a step).
REM  Every model gets its own folder; see docs\MODEL_LOG.md for why each exists.
REM
REM  Before running: put the Kaggle MOD dataset in data\mouth\mod\
REM ============================================================

set DATA=data\mouth\mod
set SPLIT=data\mouth\mod\split_v1
set REPORT=reports\mouth_mod
set MODEL7=models\mouth_mod_v1
set MODELC=models\mouth_mod_v2_cancer_merged
set MODEL3=models\mouth_mod_v3_ensemble
set MODEL4=models\mouth_mod_v4_ensemble
set MODEL5=models\mouth_mod_v5_dinov2
set MODEL6=models\mouth_mod_v6_external
set MODEL_V7=models\mouth_mod_v7_dinov2_base
set MODEL_V8=models\mouth_mod_v8_dinov2_base_336
set MODEL_V9=models\mouth_mod_v9_dinov2_base_x10
set MODEL_V10=models\mouth_mod_v10_rangsit_olp
REM v10 = v7 recipe + Rangsit lichen planus photos (data\external\sources_olp.csv), at most OLP_CAP of them
set OLP_SOURCES=data\external\sources_olp.csv
set OLP_CAP=80
set EXTERNAL=data\external
REM v6 = v5 recipe (DINOv2, the best so far) + external photos
set V6_ARGS=--arch dinov2_small --lr 3e-4 --backbone-lr-mult 0.1 --folds 5 --tta
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set BLEED_DATA=data\bleeding\yolo
set BLEED_MODEL=models\bleeding_v1
set BLEED_MODEL2=models\bleeding_v2
set BLEED_MODEL3=models\bleeding_v3_mouth
set BLEED_DATA2=data\bleeding\yolo_v2
REM v3 got no mouth bleeding boxes (polygon labels were skipped); v4 = same idea with the fixed importer
set BLEED_MODEL4=models\bleeding_v4_mouth
set BLEED_DATA3=data\bleeding\yolo_v3
set BLEED_MODEL5=models\bleeding_v5_mouth640
REM Roboflow export (YOLO format) with mouth bleeding boxes; BLEED_CLASSES = its class name(s) that mean bleeding
set BLEED_GUM=data\external\roboflow_bleedinggum
set BLEED_CLASSES=BleedingGum
set EPOCHS=30
set BLEED_EPOCHS=40
set BLEED2_EPOCHS=60
set CAMERA=0
set FORCE=0
REM PAPER=1 runs the leak experiment for the paper (scripts\leak_experiment.py, models in models\paper_leak)
set PAPER=1
REM TRAIN_WORKERS=2 uses fewer data-loading processes (each takes ~1-2 GB of RAM/page file; fixes "WinError 1455: paging file too small")
REM GPU_MEM_FRACTION=0.55 caps each training run at 55% of the GPU memory (shared GPU; PowerShell: $env:GPU_MEM_FRACTION="0.55"; .\run_mouth.bat)
REM SWEEP=0 skips the paper's architecture x seed sweep (scripts\arch_sweep.py, models in models\paper_sweep, ~5 h)
REM EXT_TEST=0 skips the external test on the Sri Lankan Zenodo photos (runs only if data\external\zenodo_oral_cancer\Imagewise_Data.csv exists)

cd /d "%~dp0"

if not exist "%DATA%" (
    echo ERROR: dataset folder "%DATA%" not found. Put the MOD dataset there first.
    pause
    exit /b 1
)

echo.
echo [1/22] Installing packages...
python -m pip install -r requirements.txt || goto :fail
python -c "import torch; print('  GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE - training runs on the CPU. For the NVIDIA GPU install the CUDA build of torch, see README')"

echo.
echo [2/22] Inspecting the MOD dataset...
if not "%FORCE%"=="1" if exist "%REPORT%\report.txt" (echo   already done, skipping & goto :done2)
python scripts\inspect_dataset.py "%DATA%" --out "%REPORT%" || goto :fail
:done2

echo.
echo [3/22] Making the leakage-free split...
if not "%FORCE%"=="1" if exist "%SPLIT%\split.csv" (echo   already done, skipping & goto :done3)
python scripts\make_group_split.py "%DATA%" --out "%SPLIT%" --invariant --crop 0.8 || goto :fail
:done3

echo.
echo [4/22] Disease model v1 (7 classes, baseline)...
if not "%FORCE%"=="1" if exist "%MODEL7%\best.pt" (echo   already done, skipping & goto :done4)
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODEL7%" --epochs %EPOCHS% --note "7-class baseline" || goto :fail
:done4

echo.
echo [5/22] Disease model v2 (MC + OC merged into "cancer")...
if not "%FORCE%"=="1" if exist "%MODELC%\best.pt" (echo   already done, skipping & goto :done5)
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODELC%" --epochs %EPOCHS% --merge MC,OC=cancer --note "MC+OC merged into cancer" || goto :fail
:done5

echo.
echo [6/22] Disease model v3 (5-model ensemble, EfficientNet-B0 320px, two-stage, MixUp/CutMix, flip TTA; ~2 h on CPU)...
if not "%FORCE%"=="1" if exist "%MODEL3%\best.pt" (echo   already done, skipping & goto :done6)
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODEL3%" --epochs %EPOCHS% --merge MC,OC=cancer --arch efficientnet_b0 --img 320 --folds 5 --freeze-epochs 2 --mix 0.5 --tta --note "ensemble + B0@320 + two-stage + mix + TTA against overfitting" || goto :fail
:done6

echo.
echo [7/22] Disease model v4 (v2 recipe as a 5-model ensemble + flip TTA; ~40 min on CPU)...
if not "%FORCE%"=="1" if exist "%MODEL4%\best.pt" (echo   already done, skipping & goto :done7)
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODEL4%" --epochs %EPOCHS% --merge MC,OC=cancer --folds 5 --tta --note "v2 recipe + 5-model ensemble + TTA (keep only what helped in v3)" || goto :fail
:done7

echo.
echo [8/22] Disease model v5 (DINOv2-small, 5-model ensemble + flip TTA; GPU recommended)...
if not "%FORCE%"=="1" if exist "%MODEL5%\best.pt" (echo   already done, skipping & goto :done8)
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODEL5%" --epochs %EPOCHS% --merge MC,OC=cancer --arch dinov2_small --lr 3e-4 --backbone-lr-mult 0.1 --folds 5 --tta --note "v4 recipe with DINOv2-small instead of MobileNetV3 (stronger pretrained features)" || goto :fail
:done8

echo.
echo [9/22] Importing external photos (data\external\sources.csv; copies of MOD photos are removed)...
if not exist "%EXTERNAL%\sources.csv" (echo   no %EXTERNAL%\sources.csv yet - skipping. See docs\mouth_dataset_survey.md & goto :done9)
python scripts\import_external.py --data "%DATA%" --split "%SPLIT%\split.csv" --external "%EXTERNAL%" --out "%DATA%\split_v2" || goto :fail
:done9

echo.
echo [10/22] Disease model v6 (v5 recipe + external photos for training only)...
if not exist "%DATA%\split_v2\split.csv" (echo   no imported data - skipping & goto :done10)
if not "%FORCE%"=="1" if exist "%MODEL6%\best.pt" (echo   already done, skipping. Delete %MODEL6% to retrain with new data & goto :done10)
python src\mouth\train_classifier.py --data "%DATA%" --split "%DATA%\split_v2\split.csv" --out "%MODEL6%" --epochs %EPOCHS% --merge MC,OC=cancer %V6_ARGS% --note "v5 recipe (DINOv2) + external photos (train only)" || goto :fail
:done10

echo.
echo [11/22] Disease model v7 (v5 recipe with the bigger DINOv2-base network; GPU, ~15 min)...
if not "%FORCE%"=="1" if exist "%MODEL_V7%\best.pt" (echo   already done, skipping & goto :done11)
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODEL_V7%" --epochs %EPOCHS% --merge MC,OC=cancer --arch dinov2_base --lr 3e-4 --backbone-lr-mult 0.1 --folds 5 --tta --note "v5 recipe with DINOv2-base (86M) instead of DINOv2-small (22M)" || goto :fail
:done11

echo.
echo [12/22] Disease model v8 (v7 at 336 px instead of 224 px: more detail; GPU, ~20-30 min)...
if not "%FORCE%"=="1" if exist "%MODEL_V8%\best.pt" (echo   already done, skipping & goto :done12)
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODEL_V8%" --epochs %EPOCHS% --merge MC,OC=cancer --arch dinov2_base --img 336 --grad-checkpoint --lr 3e-4 --backbone-lr-mult 0.1 --folds 5 --tta --note "v7 recipe at 336 px instead of 224 px (finer lesion texture)" || goto :fail
:done12

echo.
echo [13/22] Disease model v9 (v7 recipe as a 10-model ensemble: 5 folds x 2 repeats; GPU, ~30 min)...
if not "%FORCE%"=="1" if exist "%MODEL_V9%\best.pt" (echo   already done, skipping & goto :done_v9)
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODEL_V9%" --epochs %EPOCHS% --merge MC,OC=cancer --arch dinov2_base --lr 3e-4 --backbone-lr-mult 0.1 --folds 5 --repeats 2 --tta --note "v7 recipe as a 10-model ensemble (5 folds x 2 repeats with reshuffled folds)" || goto :fail
:done_v9

echo.
echo [14/22] Disease model v10 (v7 recipe + up to %OLP_CAP% Rangsit lichen planus photos, training only; GPU, ~20 min)...
if not exist "%OLP_SOURCES%" (echo   skipped: no %OLP_SOURCES% - see README, Disease v10& goto :done_v10)
if not "%FORCE%"=="1" if exist "%MODEL_V10%\best.pt" (echo   already done, skipping & goto :done_v10)
if not exist "%DATA%\split_v3\split.csv" python scripts\import_external.py --data "%DATA%" --split "%SPLIT%\split.csv" --external "%EXTERNAL%" --sources "%OLP_SOURCES%" --max-per-class %OLP_CAP% --out "%DATA%\split_v3" || goto :fail
python src\mouth\train_classifier.py --data "%DATA%" --split "%DATA%\split_v3\split.csv" --out "%MODEL_V10%" --epochs %EPOCHS% --merge MC,OC=cancer --arch dinov2_base --lr 3e-4 --backbone-lr-mult 0.1 --folds 5 --tta --note "v7 recipe + up to %OLP_CAP% Rangsit OLP photos (train only, capped to avoid the v6 source shortcut)" || goto :fail
:done_v10

echo.
echo [15/22] Cancer boost for v2, v4-v10 (fewer missed cancers, no retraining; a few minutes each)...
set BOOST_FAIL=
for %%M in ("%MODELC%" "%MODEL4%" "%MODEL5%" "%MODEL6%" "%MODEL_V7%" "%MODEL_V8%" "%MODEL_V9%" "%MODEL_V10%") do call :boost "%%~M"
if defined BOOST_FAIL goto :fail

echo.
echo [16/22] Downloading WCEBleedGen (166 MB, CC BY 4.0) and building the bleeding dataset...
if not "%FORCE%"=="1" if exist "%BLEED_DATA%\data.yaml" (echo   already done, skipping & goto :done14)
python scripts\prepare_bleeding_data.py --download --out "%BLEED_DATA%" || goto :fail
:done14

echo.
echo [17/22] Bleeding detector v1 (YOLO11n, slow on CPU)...
if not "%FORCE%"=="1" if exist "%BLEED_MODEL%\best.pt" (echo   already done, skipping & goto :done15)
python src\bleeding\train_detector.py --data "%BLEED_DATA%\data.yaml" --out "%BLEED_MODEL%" --epochs %BLEED_EPOCHS% --note "first detector" || goto :fail
:done15

echo.
echo [18/22] Bleeding detector v2 (60 more epochs from v1 + alarm threshold tuned on val; ~2 h on CPU)...
if not "%FORCE%"=="1" if exist "%BLEED_MODEL2%\best.pt" (echo   already done, skipping & goto :done16)
python src\bleeding\train_detector.py --data "%BLEED_DATA%\data.yaml" --out "%BLEED_MODEL2%" --model "%BLEED_MODEL%\best.pt" --epochs %BLEED2_EPOCHS% --optimizer AdamW --lr0 0.0003 --warmup-epochs 1 --note "continued from v1 (mAP still rising) + tuned alarm" || goto :fail
:done16

echo.
echo [19/22] Bleeding detector v4 (WCEBleedGen + mouth bleeding photos incl. polygon labels, fine-tuned from v2; GPU, ~20 min)...
if not exist "%BLEED_GUM%\data.yaml" (echo   skipped: no Roboflow export in %BLEED_GUM% - see README, Bleeding v3/v4& goto :done_b3)
if not "%FORCE%"=="1" if exist "%BLEED_MODEL4%\best.pt" (echo   already done, skipping & goto :done_b3)
if not exist "%BLEED_DATA3%\data.yaml" python scripts\prepare_bleeding_data.py --download --add-yolo "%BLEED_GUM%" --bleed-classes "%BLEED_CLASSES%" --keep-split "%BLEED_DATA%" --out "%BLEED_DATA3%" || goto :fail
python src\bleeding\train_detector.py --data "%BLEED_DATA3%\data.yaml" --out "%BLEED_MODEL4%" --model "%BLEED_MODEL2%\best.pt" --epochs %BLEED2_EPOCHS% --optimizer AdamW --lr0 0.0003 --warmup-epochs 1 --compare "%BLEED_MODEL2%\best.pt" --note "v3 idea with mouth bleeding boxes actually imported (polygon labels -> boxes); WCE splits unchanged" || goto :fail
:done_b3

echo.
echo [20/22] Bleeding detector v5 (v4 + 640 px, mouth bleeding photos shown 5x, alarm tuned on mouth photos; GPU, ~40 min)...
if not exist "%BLEED_DATA3%\data.yaml" (echo   skipped: needs step 18 first& goto :done_b5)
if not "%FORCE%"=="1" if exist "%BLEED_MODEL5%\best.pt" (echo   already done, skipping & goto :done_b5)
python src\bleeding\train_detector.py --data "%BLEED_DATA3%\data.yaml" --out "%BLEED_MODEL5%" --model "%BLEED_MODEL4%\best.pt" --imgsz 640 --batch 16 --epochs %BLEED2_EPOCHS% --optimizer AdamW --lr0 0.0003 --warmup-epochs 1 --oversample-bleeding roboflow_bleedinggum=5 --tune-source roboflow_bleedinggum --compare "%BLEED_MODEL4%\best.pt" --note "v4 at 640 px, mouth bleeding photos x5, alarm tuned on mouth val photos" || goto :fail
:done_b5

echo.
echo [paper] Leak experiment: audit of the shipped MOD folders + the same model on 4 splits (+2 on the augmented release in data\mouth\mod_released, if present) x 7/6 classes (GPU, ~2 h the first time; finished runs are skipped)...
if not "%PAPER%"=="1" (echo   skipped: PAPER=0& goto :done_paper)
python scripts\leak_experiment.py --data "%DATA%" --split "%SPLIT%\split.csv" --epochs %EPOCHS% || goto :fail
echo.
echo [sweep] 4 networks x 3 seeds on the released MOD (folders vs regrouped) + our split (~5 h the first time; finished runs are skipped; set SWEEP=0 to skip)...
if "%SWEEP%"=="0" (echo   skipped: SWEEP=0) else (python scripts\arch_sweep.py --data "%DATA%" --epochs %EPOCHS% || goto :fail)
python scripts\paper_figures.py || goto :fail
:done_paper

echo.
echo [external] External test on the Sri Lankan oral photos in data\external\zenodo_oral_cancer (Zenodo 10664056; inference only, cached)...
if "%EXT_TEST%"=="0" (echo   skipped: EXT_TEST=0& goto :done_ext)
if not exist "data\external\zenodo_oral_cancer\Imagewise_Data.csv" (echo   skipped: no data\external\zenodo_oral_cancer\Imagewise_Data.csv& goto :done_ext)
python scripts\external_eval.py --mod "%DATA%" --split "%SPLIT%\split.csv"
if errorlevel 1 echo   external test FAILED - see the message above; the rest of the run continues
:done_ext

echo.
echo [stats] Paper statistics: per-image predictions of every disease model (once), then intervals, McNemar tests, abstention...
set PRED_FAIL=
for /d %%M in (models\mouth_mod_*) do call :preds "%%M"
if defined PRED_FAIL goto :fail
python scripts\paper_stats.py || goto :fail

echo.
echo [21/22] Collecting results into docs\model_results.md and picking the best models...
python scripts\model_results.py --pick || goto :fail
python scripts\archive_results.py || goto :fail
set LIVE_DISEASE=%MODELC%\best.pt
set LIVE_BLEED=%BLEED_MODEL%\best.pt
if exist models\live_disease.txt set /p LIVE_DISEASE=<models\live_disease.txt
if exist models\live_bleeding.txt set /p LIVE_BLEED=<models\live_bleeding.txt

echo.
echo ============================================================
echo  Done. Results:
echo    all models      : docs\model_results.md   (why each model exists: docs\MODEL_LOG.md)
echo    disease v3      : %MODEL3%\test_report.txt
echo    disease v4      : %MODEL4%\test_report.txt
echo    disease v5      : %MODEL5%\test_report.txt
echo    disease v7      : %MODEL_V7%\test_report.txt
echo    disease v8      : %MODEL_V8%\test_report.txt
echo    disease v9      : %MODEL_V9%\test_report.txt
echo    disease v10     : %MODEL_V10%\test_report.txt   (import: %DATA%\split_v3\import_summary.txt)
echo    disease v6      : %MODEL6%\test_report.txt   (import: %DATA%\split_v2\import_summary.txt)
echo    cancer boost    : cancer_boost_report.txt in each disease model folder
echo    bleeding v2     : %BLEED_MODEL2%\test_report.txt
echo    bleeding v4     : %BLEED_MODEL4%\test_report.txt   (data: %BLEED_DATA3%\summary.txt)
echo    bleeding v5     : %BLEED_MODEL5%\test_report.txt
echo    live demo uses  : %LIVE_DISEASE%  +  %LIVE_BLEED%
echo.
echo    Results of every model are copied to results\ (INDEX.md = all versions). To save them on GitHub, run:
echo    paper leak test : results\paper\leak\leak_table.md   (audit: results\paper\leak\audit.txt)
echo    paper sweep     : results\paper\sweep\sweep_table.md   (4 networks x 3 seeds)
echo    external test   : results\paper\external\zenodo\external_table.md   (Sri Lanka, Zenodo 10664056)
echo    paper stats     : results\paper\stats\stats.md   (intervals, McNemar, abstention, coverage.png)
echo.
echo      git add results docs\model_results.md
echo      git commit -m "Results archive"
echo      git push
echo ============================================================
echo.
echo [22/22] Live endoscope demo (disease + bleeding). Plug in the camera, then press a key (close this window to skip).
pause
python src\mouth\live_demo.py --model "%LIVE_DISEASE%" --bleed-model "%LIVE_BLEED%" --camera %CAMERA%
exit /b 0

:fail
echo.
echo *** A step failed - see the error above. ***
pause
exit /b 1

:preds
REM per-image test / out-of-fold predictions of one model folder (skipped if already there)
if not exist "%~1\best.pt" exit /b 0
if exist "%~1\test_predictions.csv" if exist "%~1\oof_predictions.csv" exit /b 0
if exist "%~1\test_predictions.csv" if not exist "%~1\fold1" exit /b 0
python src\mouth\predict_test.py --model "%~1\best.pt" || set PRED_FAIL=1
exit /b 0

:boost
REM cancer boost for one model folder (skipped if the model does not exist or is already done)
if not exist "%~1\best.pt" exit /b 0
if not "%FORCE%"=="1" if exist "%~1\cancer_boost.json" (echo   %~1: already done, skipping& exit /b 0)
python src\mouth\tune_cancer.py --model "%~1\best.pt" || set BOOST_FAIL=1
exit /b 0
