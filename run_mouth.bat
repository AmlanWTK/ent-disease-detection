@echo off
REM ============================================================
REM  run_mouth.bat - runs the whole MOD pipeline, one step after another.
REM  Usage: double-click it, or in a terminal at the repo root type:  run_mouth.bat
REM
REM  Before running: put the Kaggle MOD dataset in data\mouth\mod\
REM  Change the settings below if your paths / camera differ.
REM ============================================================

set DATA=data\mouth\mod
set SPLIT=data\mouth\mod\split_v1
set MODEL=models\mouth_mod_v1
set REPORT=reports\mouth_mod
set EPOCHS=30
set CAMERA=0

cd /d "%~dp0"

if not exist "%DATA%" (
    echo ERROR: dataset folder "%DATA%" not found. Put the MOD dataset there first.
    pause
    exit /b 1
)

echo.
echo [1/5] Installing packages...
python -m pip install -r requirements.txt || goto :fail

echo.
echo [2/5] Inspecting the dataset...
python scripts\inspect_dataset.py "%DATA%" --out "%REPORT%" || goto :fail

echo.
echo [3/5] Making the leakage-free split...
python scripts\make_group_split.py "%DATA%" --out "%SPLIT%" --invariant --crop 0.8 || goto :fail

echo.
echo [4/5] Training the model (this takes a while)...
python src\mouth\train_classifier.py --data "%DATA%" --split "%SPLIT%\split.csv" --out "%MODEL%" --epochs %EPOCHS% || goto :fail

echo.
echo ============================================================
echo  Done. Results:
echo    dataset report : %REPORT%\report.txt
echo    split summary  : %SPLIT%\split_summary.txt   (Leaking pairs must be 0)
echo    test results   : %MODEL%\test_report.txt
echo    model          : %MODEL%\best.pt
echo ============================================================
echo.
echo [5/5] Live endoscope demo. Plug in the camera, then press a key (close this window to skip).
pause
python src\mouth\live_demo.py --model "%MODEL%\best.pt" --camera %CAMERA%
exit /b 0

:fail
echo.
echo *** A step failed - see the error above. ***
pause
exit /b 1
