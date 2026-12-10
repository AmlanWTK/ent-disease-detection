@echo off
REM Split v1c (professor review, issue 1): every verified copy group kept inside one partition.
REM Retrains the main results on split v1c. In PowerShell run it as:  .\run_v1c.bat
REM Resumable: stop it any time (Ctrl+C or close the window) and run it again. Finished models are skipped and
REM the model that was training continues from its last finished epoch (--resume, state saved every epoch).
REM A second window pushes the results (no images, no weights) to the branch pc-v1c-results every hour.
cd /d %~dp0
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
if exist logs\v1c_done.flag del logs\v1c_done.flag
start "v1c auto-push (leave open)" python scripts\push_loop.py --every 3600

echo [1/3] Build split v1c and the regrouped release on it...
python scripts\make_split_v1c.py || goto :fail

echo [2/3] Final model v9 (10-model DINOv2-base ensemble) on split v1c...
if exist models\mouth_mod_v9c_dinov2_base_x10\metrics.json (echo   already done, skipping & goto :done2)
python src\mouth\train_classifier.py --data data\mouth\mod --split data\mouth\mod\split_v1c\split.csv --out models\mouth_mod_v9c_dinov2_base_x10 --epochs 30 --merge MC,OC=cancer --arch dinov2_base --lr 3e-4 --backbone-lr-mult 0.1 --folds 5 --repeats 2 --tta --resume --note "v9 recipe on split v1c (verified copies kept together)" || goto :fail
:done2

echo [3/3] Four networks x three seeds on the regrouped release and the photo split, v1c...
python scripts\arch_sweep.py --protocols rel_shipped,rel_v1c,honest_v1c --results results\paper\sweep_v1c --train-args "--resume" || goto :fail

echo All v1c runs finished. The auto-push window makes a final push and closes.
type nul > logs\v1c_done.flag
goto :eof
:fail
echo FAILED - paste the output above. Running .\run_v1c.bat again resumes where it stopped.
exit /b 1
