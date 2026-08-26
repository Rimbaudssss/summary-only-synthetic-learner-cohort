param(
    [string]$Python = "python",
    [string]$RunTag = "",
    [int]$TabDDPMTrainingSteps = 5000,
    [int]$TabDDPMBatchSize = 1024,
    [int]$TabDDPMNumTimesteps = 1000
)

# LEGACY PROVENANCE ONLY: this standalone runner predates canonical card
# references. The historical implementation remains below but must not run.
throw "Legacy TabDDPM-only runner is disabled; use scripts/run_main_local.ps1."

$ErrorActionPreference = "Stop"
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
Set-Location -LiteralPath $repoRoot

if (-not $RunTag) {
    $RunTag = "{0}_tabddpm_reference5" -f (Get-Date -Format "yyyyMMdd_HHmmss")
}
$runRoot = Join-Path $repoRoot ("outputs\{0}" -f $RunTag)
$env:PYTHONPATH = $repoRoot
$env:MPLBACKEND = "Agg"
$env:OMP_NUM_THREADS = "16"
$env:MKL_NUM_THREADS = "16"
$env:OPENBLAS_NUM_THREADS = "16"
$env:NUMEXPR_NUM_THREADS = "16"

$seeds = @("0", "1", "2", "3", "4")

function Invoke-Python {
    param([string[]]$Arguments)
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE`: $($Arguments -join ' ')"
    }
}

New-Item -ItemType Directory -Force -Path $runRoot | Out-Null
Write-Output "[INFO] output_root=$runRoot"
Write-Output "[INFO] seeds=$($seeds -join ' ')"
Write-Output "[INFO] method=tabddpm"
Write-Output "[INFO] tabddpm_training_steps=$TabDDPMTrainingSteps"
Write-Output "[INFO] tabddpm_batch_size=$TabDDPMBatchSize"
Write-Output "[INFO] tabddpm_num_timesteps=$TabDDPMNumTimesteps"

Invoke-Python -Arguments @(
    "-c",
    "import importlib.metadata as metadata; import torch; print('[INFO] synthyverse=' + metadata.version('synthyverse')); print('[INFO] torch=' + torch.__version__); device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable'; print('[INFO] cuda_device=' + device); assert torch.cuda.is_available(), 'CUDA is required for TabDDPM'"
)

$datasetArguments = @(
    @{ Name = "uci"; Output = "uci_s4_tabddpm_reference"; Extra = @("--uci_subject", "both", "--uci_task", "early") },
    @{ Name = "oulad"; Output = "oulad_s4_tabddpm_reference"; Extra = @("--oulad_weeks", "4", "8", "12") },
    @{ Name = "mooc"; Output = "mooc_s4_tabddpm_reference"; Extra = @("--mooc_sample_n", "50000", "--mooc_seed", "42") }
)

foreach ($dataset in $datasetArguments) {
    Write-Output "[INFO] phase=s4_tabddpm_reference dataset=$($dataset.Name)"
    $arguments = @(
        "run_experiment.py", "--dataset", $dataset.Name
    ) + $dataset.Extra + @(
        "--summary_levels", "S4",
        "--methods", "tabddpm",
        "--include_oracles",
        "--tabddpm_training_steps", "$TabDDPMTrainingSteps",
        "--tabddpm_batch_size", "$TabDDPMBatchSize",
        "--tabddpm_num_timesteps", "$TabDDPMNumTimesteps",
        "--model", "logistic",
        "--min_cell", "10",
        "--seeds"
    ) + $seeds + @(
        "--output_dir", (Join-Path $runRoot $dataset.Output)
    )
    Invoke-Python -Arguments $arguments
}

Write-Output "[INFO] TabDDPM five-seed reference experiment completed"
