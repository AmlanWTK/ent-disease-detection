@echo off
REM run_after.bat - Runs the remaining paper experiments, then commits and pushes results\ to GitHub by itself.
REM   1. the missing sweep runs   2. external test on the Sri Lankan Zenodo photos
REM   3. patient-leak replication on the Zenodo photos   4. paper figures
REM Waits until the GPU has 5 GB free before each GPU step (MIN_FREE_GB changes that). Logs: results\paper\logs\
REM Usage (PowerShell, repo root):  .\run_after.bat
REM Do not run git pull or run_mouth.bat while this is running.
cd /d "%~dp0"
if "%TRAIN_WORKERS%"=="" set TRAIN_WORKERS=2
if "%GPU_MEM_FRACTION%"=="" set GPU_MEM_FRACTION=0.55
python scripts\run_and_push.py %*
if errorlevel 1 (echo.& echo Something failed or was not pushed: see the summary above and results\paper\logs\) else (echo.& echo All done and pushed to GitHub.)
