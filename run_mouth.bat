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
set BLEED_DATA=data\bleeding\yolo
set BLEED_MODEL=models\bleeding_v1
set BLEED_MODEL2=models\bleeding_v2
set EPOCHS=30
set BLEED_EPOCHS=40
set BLEED2_EPOCHS=60
set CAMERA=0
set FORCE=0

cd /d "%~dp0"

if not exist "%DATA%" (
    echo ERROR: dataset folder "%DATA%" not found. Put the MOD dataset there first.
    pause
    exit /b 1
)

echo.
echo [1/13] Installing packages...
python -m pip install -r requirements.txt || goto :fail

echo.
echo [2/13] Inspecting the MOD dataset...
if not "%FORCE%"=="1" if exist "%REPORT%\report.txt" (echo   already done, skipping & goto :done2)
python scripts\inspect_dataset.py "%DATA%" --out "%REPORT%" || goto :fail
:done2

echo.
echo [3/13] Making the leakage-free split...
if not "%FORCE%"=="1" if exist "%SPLIT%\split.csv" (echo   already done, skipping & goto :done3)
python scripts\make_group_split.py "%DATA%" --out "%SPLIT%" --invariant --crop 0.8 || goto :fail
:done3

echo.
echo [4/13] Disease model v1 (7 classes, baseline)...
if not "%FORCE%"=="1" if exist "%MODEL7%\best.pt" (echo   already done, skipping & goto :done4)
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODEL7%" --epochs %EPOCHS% --note "7-class baseline" || goto :fail
:done4

echo.
echo [5/13] Disease model v2 (MC + OC merged into "cancer")...
if not "%FORCE%"=="1" if exist "%MODELC%\best.pt" (echo   already done, skipping & goto :done5)
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODELC%" --epochs %EPOCHS% --merge MC,OC=cancer --note "MC+OC merged into cancer" || goto :fail
:done5

echo.
echo [6/13] Disease model v3 (5-model ensemble, EfficientNet-B0 320px, two-stage, MixUp/CutMix, flip TTA; ~2 h on CPU)...
if not "%FORCE%"=="1" if exist "%MODEL3%\best.pt" (echo   already done, skipping & goto :done6)
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODEL3%" --epochs %EPOCHS% --merge MC,OC=cancer --arch efficientnet_b0 --img 320 --folds 5 --freeze-epochs 2 --mix 0.5 --tta --note "ensemble + B0@320 + two-stage + mix + TTA against overfitting" || goto :fail
:done6

echo.
echo [7/13] Disease model v4 (v2 recipe as a 5-model ensemble + flip TTA; ~40 min on CPU)...
if not "%FORCE%"=="1" if exist "%MODEL4%\best.pt" (echo   already done, skipping & goto :done7)
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODEL4%" --epochs %EPOCHS% --merge MC,OC=cancer --folds 5 --tta --note "v2 recipe + 5-model ensemble + TTA (keep only what helped in v3)" || goto :fail
:done7

echo.
echo [8/13] Cancer boost for v2 and v4 (fewer missed cancers, no retraining; a few minutes)...
if not "%FORCE%"=="1" if exist "%MODEL4%\cancer_boost.json" (echo   already done, skipping & goto :done8)
python src\mouth\tune_cancer.py --model "%MODELC%\best.pt" || goto :fail
python src\mouth\tune_cancer.py --model "%MODEL4%\best.pt" || goto :fail
:done8

echo.
echo [9/13] Downloading WCEBleedGen (166 MB, CC BY 4.0) and building the bleeding dataset...
if not "%FORCE%"=="1" if exist "%BLEED_DATA%\data.yaml" (echo   already done, skipping & goto :done9)
python scripts\prepare_bleeding_data.py --download --out "%BLEED_DATA%" || goto :fail
:done9

echo.
echo [10/13] Bleeding detector v1 (YOLO11n, slow on CPU)...
if not "%FORCE%"=="1" if exist "%BLEED_MODEL%\best.pt" (echo   already done, skipping & goto :done10)
python src\bleeding\train_detector.py --data "%BLEED_DATA%\data.yaml" --out "%BLEED_MODEL%" --epochs %BLEED_EPOCHS% --note "first detector" || goto :fail
:done10

echo.
echo [11/13] Bleeding detector v2 (60 more epochs from v1 + alarm threshold tuned on val; ~2 h on CPU)...
if not "%FORCE%"=="1" if exist "%BLEED_MODEL2%\best.pt" (echo   already done, skipping & goto :done11)
python src\bleeding\train_detector.py --data "%BLEED_DATA%\data.yaml" --out "%BLEED_MODEL2%" --model "%BLEED_MODEL%\best.pt" --epochs %BLEED2_EPOCHS% --optimizer AdamW --lr0 0.0003 --warmup-epochs 1 --note "continued from v1 (mAP still rising) + tuned alarm" || goto :fail
:done11

echo.
echo [12/13] Collecting results into docs\model_results.md and picking the best models...
python scripts\model_results.py --pick || goto :fail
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
echo    cancer boost    : %MODELC%\cancer_boost_report.txt  and  %MODEL4%\cancer_boost_report.txt
echo    bleeding v2     : %BLEED_MODEL2%\test_report.txt
echo    live demo uses  : %LIVE_DISEASE%  +  %LIVE_BLEED%
echo ============================================================
echo.
echo [13/13] Live endoscope demo (disease + bleeding). Plug in the camera, then press a key (close this window to skip).
pause
python src\mouth\live_demo.py --model "%LIVE_DISEASE%" --bleed-model "%LIVE_BLEED%" --camera %CAMERA%
exit /b 0

:fail
echo.
echo *** A step failed - see the error above. ***
pause
exit /b 1
