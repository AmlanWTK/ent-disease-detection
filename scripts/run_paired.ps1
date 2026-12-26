# run_paired.ps1 - Paired patient-leak test on the Sri Lankan photos (scripts/zenodo_leak_paired.py).
# Checks, runs the 6 trainings (about 3-4 h; finished runs are skipped on restart), then commits and pushes
# the results (image names and scores only) to pc-v1c-results.
#
# Usage, in PowerShell at the repo root, after "git pull --no-edit origin mouth-pipeline":
#   powershell -ExecutionPolicy Bypass -NoExit -File scripts\run_paired.ps1

Set-Location (Split-Path -Parent $PSScriptRoot)

function Run($name, [scriptblock]$cmd) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name (exit $LASTEXITCODE)" -ForegroundColor Red; return $false }
    return $true
}

function Main {
    $py = Get-Process -Name python, py -ErrorAction SilentlyContinue
    if ($py) {
        Write-Host "Python is running (PID: $($py.Id -join ', ')). Finish or stop that run first." -ForegroundColor Red
        return
    }
    git merge-base --is-ancestor bc02204 HEAD 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "This copy still has the old (pre-purge) history. Reset first (only if all PC work is pushed):" -ForegroundColor Red
        Write-Host "  git checkout -B pc-local origin/pc-v1c-results" -ForegroundColor Yellow
        return
    }
    if (-not (Run "Check splits" { py -3.11 scripts/zenodo_leak_paired.py --splits-only })) { return }
    if (-not (Run "Paired runs (3-4 h)" { py -3.11 scripts/zenodo_leak_paired.py }))        { return }
    if (-not (Run "Add results" { git add -f results/paper/zenodo_leak_paired }))           { return }
    if (-not (Run "Commit" { git commit -m "Paired patient-leak results (Sri Lankan, fixed test photographs)" })) { return }
    if (-not (Run "Push" { git push origin HEAD:pc-v1c-results }))                          { return }
    Write-Host "`nAll done. Table:" -ForegroundColor Green
    Get-Content results/paper/zenodo_leak_paired/zenodo_leak_paired_table.md
}

Main
