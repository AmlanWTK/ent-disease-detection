@echo off
REM ============================================================
REM  run_mouth.bat - runs the whole mouth pipeline, one step after another.
REM  Usage (PowerShell, repo root):  .\run_mouth.bat
REM
REM  Steps that are already done are SKIPPED (their output exists).
REM  To redo everything set FORCE=1 below (or delete the output folder of a step).
REM
REM  Before running: put the Kaggle MOD dataset in data\mouth\mod\
REM ============================================================

set DATA=data\mouth\mod
set SPLIT=data\mouth\mod\split_v1
set REPORT=reports\mouth_mod
set MODEL7=models\mouth_mod_v1
set MODELC=models\mouth_mod_v2_cancer_merged
set BLEED_DATA=data\bleeding\yolo
set BLEED_MODEL=models\bleeding_v1
set EPOCHS=30
set BLEED_EPOCHS=40
set CAMERA=0
set FORCE=0

cd /d "%~dp0"

if not exist "%DATA%" (
    echo ERROR: dataset folder "%DATA%" not found. Put the MOD dataset there first.
    pause
    exit /b 1
)

echo.
echo [1/8] Installing packages...
python -m pip install -r requirements.txt || goto :fail

echo.
echo [2/8] Inspecting the MOD dataset...
if not "%FORCE%"=="1" if exist "%REPORT%\report.txt" (echo   already done, skipping & goto :done2)
python scripts\inspect_dataset.py "%DATA%" --out "%REPORT%" || goto :fail
:done2

echo.
echo [3/8] Making the leakage-free split...
if not "%FORCE%"=="1" if exist "%SPLIT%\split.csv" (echo   already done, skipping & goto :done3)
python scripts\make_group_split.py "%DATA%" --out "%SPLIT%" --invariant --crop 0.8 || goto :fail
:done3

echo.
echo [4/8] Training the 7-class disease model...
if not "%FORCE%"=="1" if exist "%MODEL7%\best.pt" (echo   already done, skipping & goto :done4)
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODEL7%" --epochs %EPOCHS% || goto :fail
:done4

echo.
echo [5/8] Training the 6-class disease model (MC + OC merged into "cancer")...
if not "%FORCE%"=="1" if exist "%MODELC%\best.pt" (echo   already done, skipping & goto :done5)
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODELC%" --epochs %EPOCHS% --merge MC,OC=cancer || goto :fail
:done5

echo.
echo [6/8] Downloading WCEBleedGen (166 MB, CC BY 4.0) and building the bleeding dataset...
if not "%FORCE%"=="1" if exist "%BLEED_DATA%\data.yaml" (echo   already done, skipping & goto :done6)
python scripts\prepare_bleeding_data.py --download --out "%BLEED_DATA%" || goto :fail
:done6

echo.
echo [7/8] Training the bleeding detector (YOLO, slow on CPU)...
if not "%FORCE%"=="1" if exist "%BLEED_MODEL%\best.pt" (echo   already done, skipping & goto :done7)
python src\bleeding\train_detector.py --data "%BLEED_DATA%\data.yaml" --out "%BLEED_MODEL%" --epochs %BLEED_EPOCHS% || goto :fail
:done7

echo.
echo ============================================================
echo  Done. Results:
echo    7-class model   : %MODEL7%\test_report.txt
echo    6-class model   : %MODELC%\test_report.txt   (cancer merged)
echo    bleeding data   : %BLEED_DATA%\summary.txt
echo    bleeding model  : %BLEED_MODEL%\test_report.txt
echo ============================================================
echo.
echo [8/8] Live endoscope demo (disease + bleeding). Plug in the camera, then press a key (close this window to skip).
pause
python src\mouth\live_demo.py --model "%MODELC%\best.pt" --bleed-model "%BLEED_MODEL%\best.pt" --camera %CAMERA%
exit /b 0

:fail
echo.
echo *** A step failed - see the error above. ***
pause
exit /b 1
