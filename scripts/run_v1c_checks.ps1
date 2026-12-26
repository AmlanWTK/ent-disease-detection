# run_v1c_checks.ps1 - Split-v1c checks for the third review (protocol: docs/v1c_external_protocol.md).
#   1. trains two 6-class DINOv2-base models on split v1c (seed 42, leak-experiment recipe), about 40 min
#   2. scores them and v9c on the Sri Lankan photos (scripts/external_eval.py, unchanged), about 20 min
#   3. cross-validation with v1c groups, DINOv2-base only, 15 short runs, about 1-2 h
#   4. commits and pushes the results (scores and image names only) to pc-v1c-results
# Finished steps are skipped when run again.
#
# Usage, in PowerShell at the repo root, after "git pull --no-edit origin mouth-pipeline":
#   powershell -ExecutionPolicy Bypass -NoExit -File scripts\run_v1c_checks.ps1
# To run next to another project's GPU job (as v9c was trained), add:  -Share   (optionally -GpuMemFraction 0.45)
#   training is capped at that share of GPU memory (default 0.55, about 5.5 GB on the 3080); cross-validation waits
#   for free GPU memory by itself. The other job is never touched.

param([switch]$Share, [double]$GpuMemFraction = 0.55)

Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONUNBUFFERED = "1"   # show Python output as it comes

function Run($name, [scriptblock]$cmd) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    & $cmd | Out-Host
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name (exit $LASTEXITCODE)" -ForegroundColor Red; return $false }
    return $true
}

function Done($dir) { (Test-Path "$dir\metrics.json") -and (Test-Path "$dir\test_predictions.csv") }

function Main {
    $py = Get-Process -Name python, py -ErrorAction SilentlyContinue
    if ($Share) {
        $env:GPU_MEM_FRACTION = "$GpuMemFraction"
        Write-Host "Sharing the GPU: training capped at $GpuMemFraction of GPU memory; $(@($py).Count) other Python processes left running." -ForegroundColor Yellow
        nvidia-smi --query-gpu=memory.used,memory.total --format=csv | Out-Host
    } elseif ($py) {
        Write-Host "Python is running (PID: $($py.Id -join ', ')). Wait for it, or rerun with -Share to run next to it." -ForegroundColor Red
        return
    }
    git merge-base --is-ancestor bc02204 HEAD 2>$null
    if ($LASTEXITCODE -eq 0) { Write-Host "Old (pre-purge) history present: stop and ask." -ForegroundColor Red; return }

    $data = "data\mouth\mod"
    $v9c = "models\mouth_mod_v9c_dinov2_base_x10"
    if (-not (Test-Path $v9c)) { Write-Host "v9c model not found at $v9c - stop and ask." -ForegroundColor Red; return }
    foreach ($p in "honest_v1c", "rel_v1c") {
        if (-not (Test-Path "data\mouth\leak_experiment\$p.csv")) {
            Write-Host "Split file data\mouth\leak_experiment\$p.csv not found - stop and ask." -ForegroundColor Red; return
        }
    }

    # 1. two 6-class models on split v1c
    foreach ($p in "honest_v1c", "rel_v1c") {
        $out = "models\paper_leak_v1c\${p}_6cls"
        if (Done $out) { Write-Host "`n$out already trained, skipping" -ForegroundColor DarkGray; continue }
        $ok = Run "Train ${p}_6cls" { py -3.11 src/mouth/train_classifier.py --data $data --split "data\mouth\leak_experiment\$p.csv" --out $out --arch dinov2_base --epochs 30 --lr 3e-4 --backbone-lr-mult 0.1 --merge "MC,OC=cancer" --seed 42 --note "v1c external check (docs/v1c_external_protocol.md): $p, 6 classes" }
        if (-not $ok) { return }
    }

    # 2. external test of v9c and the two new models
    if (-not (Test-Path "results\paper\external\zenodo_v1c\external.json")) {
        $ok = Run "External test (v9c, honest_v1c_6cls, rel_v1c_6cls)" { py -3.11 scripts/external_eval.py --mod $data --models $v9c models\paper_leak_v1c\honest_v1c_6cls models\paper_leak_v1c\rel_v1c_6cls --out results\paper\external\zenodo_v1c }
        if (-not $ok) { return }
    }

    # 3. cross-validation with v1c groups
    $ok = Run "Cross-validation, v1c groups (DINOv2-base)" { py -3.11 scripts/cv_benchmark.py --data $data --split "$data\split_v1c\split.csv" --archs dinov2_base --repeats 3 --out results\paper\cv_benchmark_v1c --models models\cv_benchmark_v1c --work data\mouth\cv_benchmark_v1c }
    if (-not $ok) { return }

    # copy the new models' MOD test results next to the others
    foreach ($p in "honest_v1c", "rel_v1c") {
        $dst = "results\paper\leak_v1c_6cls\runs\${p}_6cls"
        New-Item -ItemType Directory -Force -Path $dst | Out-Null
        foreach ($f in "metrics.json", "test_predictions.csv", "test_report.txt", "history.csv") {
            if (Test-Path "models\paper_leak_v1c\${p}_6cls\$f") { Copy-Item "models\paper_leak_v1c\${p}_6cls\$f" $dst -Force }
        }
    }

    # 4. commit and push
    if (-not (Run "Add results" { git add -f results/paper/external/zenodo_v1c results/paper/cv_benchmark_v1c results/paper/leak_v1c_6cls })) { return }
    if (-not (Run "Commit" { git commit -m "Split-v1c checks: external test of v9c and v1c models, cross-validation with v1c groups" })) { return }
    if (-not (Run "Push" { git push origin HEAD:pc-v1c-results })) { return }
    Write-Host "`nAll done. External table:" -ForegroundColor Green
    Get-Content results/paper/external/zenodo_v1c/external_table.md | Select-Object -First 25
    Write-Host "`nCross-validation:" -ForegroundColor Green
    Get-Content results/paper/cv_benchmark_v1c/cv_benchmark.md | Select-Object -First 15
}

Main
