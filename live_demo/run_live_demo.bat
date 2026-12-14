@echo off
REM ============================================================
REM  run_live_demo.bat - live camera demo of the mouth classifier in the browser.
REM  RESEARCH DEMO - NOT A DIAGNOSIS.
REM  Usage (PowerShell, repo root):  .\live_demo\run_live_demo.bat
REM  Extra options are passed on, e.g.:
REM     .\live_demo\run_live_demo.bat --members 5
REM     .\live_demo\run_live_demo.bat --model models\mouth_mod_v7_dinov2_base\best.pt
REM     .\live_demo\run_live_demo.bat --no-model        (camera check only)
REM  Stop with Ctrl+C in this window.
REM ============================================================
cd /d "%~dp0.."
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
python live_demo\server.py %*
if errorlevel 1 pause
