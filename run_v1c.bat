@echo off
REM Split v1c (professor review, issue 1): every verified copy group kept inside one partition.
REM Retrains the main results on split v1c. Finished runs are skipped, so it can be stopped and restarted.
REM Run from the repo root on the PC:  run_v1c.bat
cd /d %~dp0
set PYTHONIOENCODING=utf-8

echo [1/3] Build split v1c and the regrouped release on it...
python scripts\make_split_v1c.py || goto :fail

echo [2/3] Final model v9 (10-model DINOv2-base ensemble) on split v1c...
if exist models\mouth_mod_v9c_dinov2_base_x10\metrics.json (echo   already done, skipping & goto :done2)
python src\mouth\train_classifier.py --data data\mouth\mod --split data\mouth\mod\split_v1c\split.csv --out models\mouth_mod_v9c_dinov2_base_x10 --epochs 30 --merge MC,OC=cancer --arch dinov2_base --lr 3e-4 --backbone-lr-mult 0.1 --folds 5 --repeats 2 --tta --note "v9 recipe on split v1c (verified copies kept together)" || goto :fail
:done2

echo [3/3] Four networks x three seeds on the regrouped release and the photo split, v1c...
python scripts\arch_sweep.py --protocols rel_shipped,rel_v1c,honest_v1c --results results\paper\sweep_v1c || goto :fail

echo All v1c runs finished. Push results\paper\sweep_v1c and models\mouth_mod_v9c_dinov2_base_x10\metrics.json etc.
goto :eof
:fail
echo FAILED - paste the output above
exit /b 1
