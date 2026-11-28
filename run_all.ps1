# One-command reproduction / re-check of the whole project.
#   powershell -ExecutionPolicy Bypass -File D:\RL\run_all.ps1            # verify only (uses the shipped trained model)
#   powershell -ExecutionPolicy Bypass -File D:\RL\run_all.ps1 -Retrain   # re-tune PID + retrain PPO from scratch (~1 h CPU)
param([switch]$Retrain, [string]$Matlab = "C:\Program Files\MATLAB\MATLAB\R2025b\bin\matlab.exe")
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Push-Location (Join-Path $root "python")
try {
    if ($Retrain) {
        python tune_pid.py
        python -u train.py --run final --steps 30e6 --eval_every 1e6 --env_cfg ..\config\rl_config.json
        python export_policy.py --model ..\models\final\best.zip
    }
    Write-Host "=== [1/3] Python evaluation (RL vs PID) ===" -ForegroundColor Cyan
    python evaluate.py
    if ($LASTEXITCODE -ne 0) { throw "python evaluate.py failed" }
    Write-Host "=== [2/3] MATLAB comparison script ===" -ForegroundColor Cyan
    & $Matlab -batch "cd('$root\matlab'); run_comparison"
    if ($LASTEXITCODE -ne 0) { throw "MATLAB run_comparison failed" }
    Write-Host "=== [3/3] Simulink model ===" -ForegroundColor Cyan
    & $Matlab -batch "addpath('$root\matlab'); cd('$root\matlab\simulink'); run_simulink('waypoints')"
    if ($LASTEXITCODE -ne 0) { throw "Simulink run failed" }
    Write-Host "All done. Figures in $root\results" -ForegroundColor Green
} finally { Pop-Location }
