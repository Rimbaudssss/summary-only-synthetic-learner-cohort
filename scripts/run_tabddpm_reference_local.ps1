param(
    [string]$Python = "python",
    [int]$OracleEpochs = 300,
    [int]$TabDDPMTrainingSteps = 5000,
    [int]$TabDDPMBatchSize = 1024,
    [int]$TabDDPMNumTimesteps = 1000,
    [int]$PrivacyBatchSize = 128
)

$ErrorActionPreference = "Stop"
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
Set-Location -LiteralPath $repoRoot

$outputsRoot = Join-Path $repoRoot "outputs"
$runRoot = Join-Path $outputsRoot ".main.incomplete"
$canonicalRoot = Join-Path $outputsRoot "main"
$env:PYTHONPATH = $repoRoot
$env:MPLBACKEND = "Agg"
$env:OMP_NUM_THREADS = "16"
$env:MKL_NUM_THREADS = "16"
$env:OPENBLAS_NUM_THREADS = "16"
$env:NUMEXPR_NUM_THREADS = "16"

$seeds = @("0", "1", "2")
$models = @("logistic", "mlp", "lightgbm")

function Invoke-Python {
    param([string[]]$Arguments)
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE`: $($Arguments -join ' ')"
    }
}

if (-not (Test-Path -LiteralPath $runRoot -PathType Container)) {
    throw "Missing assembled main-run staging directory: $runRoot"
}

$requiredPhases = @(
    "uci_summary_grid",
    "uci_s4_raw_references",
    "oulad_summary_grid",
    "oulad_s4_raw_references",
    "mooc_summary_grid",
    "mooc_s4_raw_references"
)
foreach ($phase in $requiredPhases) {
    $phasePath = Join-Path $runRoot $phase
    if (-not (Test-Path -LiteralPath $phasePath -PathType Container)) {
        throw "Missing assembled three-seed phase: $phasePath"
    }
}
foreach ($manifestName in @("preserved_cards.json", "llm_validation_manifest.json")) {
    $manifestPath = Join-Path $runRoot $manifestName
    if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
        throw "Missing assembled protocol manifest: $manifestPath"
    }
}

$datasetArguments = @(
    @{
        Name = "uci"
        Output = "uci_s4_tabddpm_reference"
        Summary = "uci_summary_grid"
        Extra = @("--uci_subject", "both", "--uci_task", "early")
    },
    @{
        Name = "oulad"
        Output = "oulad_s4_tabddpm_reference"
        Summary = "oulad_summary_grid"
        Extra = @("--oulad_weeks", "8")
    },
    @{
        Name = "mooc"
        Output = "mooc_s4_tabddpm_reference"
        Summary = "mooc_summary_grid"
        Extra = @("--mooc_sample_n", "50000", "--mooc_seed", "42")
    }
)

foreach ($dataset in $datasetArguments) {
    $outputPath = Join-Path $runRoot $dataset.Output
    if (Test-Path -LiteralPath $outputPath) {
        throw "Refusing to append to an existing TabDDPM phase: $outputPath"
    }
}

Write-Output "[INFO] staging_output_root=$runRoot"
Write-Output "[INFO] canonical_output_root=$canonicalRoot"
Write-Output "[INFO] seeds=$($seeds -join ' ')"
Write-Output "[INFO] models=$($models -join ' ')"
Write-Output "[INFO] method=tabddpm"
Write-Output "[INFO] tabddpm_training_steps=$TabDDPMTrainingSteps"
Write-Output "[INFO] tabddpm_batch_size=$TabDDPMBatchSize"
Write-Output "[INFO] tabddpm_num_timesteps=$TabDDPMNumTimesteps"

Invoke-Python -Arguments @(
    "-c",
    "import importlib.metadata as metadata; import torch; print('[INFO] synthyverse=' + metadata.version('synthyverse')); print('[INFO] torch=' + torch.__version__); device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable'; print('[INFO] cuda_device=' + device); assert torch.cuda.is_available(), 'CUDA is required for TabDDPM'"
)

foreach ($dataset in $datasetArguments) {
    Write-Output "[INFO] phase=s4_tabddpm_reference dataset=$($dataset.Name)"
    $outputPath = Join-Path $runRoot $dataset.Output
    $cardPath = Join-Path (Join-Path $runRoot $dataset.Summary) "cards"
    $arguments = @(
        "run_experiment.py", "--dataset", $dataset.Name
    ) + $dataset.Extra + @(
        "--summary_levels", "S4",
        "--methods", "tabddpm",
        "--include_oracles",
        "--oracle_epochs", "$OracleEpochs",
        "--tabddpm_training_steps", "$TabDDPMTrainingSteps",
        "--tabddpm_batch_size", "$TabDDPMBatchSize",
        "--tabddpm_num_timesteps", "$TabDDPMNumTimesteps",
        "--models"
    ) + $models + @(
        "--min_cell", "10",
        "--seeds"
    ) + $seeds + @(
        "--compute_privacy",
        "--save_synthetic",
        "--privacy_batch_size", "$PrivacyBatchSize",
        "--card_reference_dir", $cardPath,
        "--output_dir", $outputPath
    )
    Invoke-Python -Arguments $arguments
    Invoke-Python -Arguments @(
        "-B",
        "scripts/retain_experiment_seeds.py",
        $outputPath,
        "--seeds",
        "0",
        "1",
        "2"
    )
}

Invoke-Python -Arguments @("scripts/build_result_outputs.py", "--root", $runRoot)
Invoke-Python -Arguments @(
    "-B",
    "scripts/audit_clean_run.py",
    $runRoot,
    "--oracle-epochs",
    "$OracleEpochs"
)
Invoke-Python -Arguments @("scripts/manage_main_output.py", "publish")
Write-Output "[INFO] output_root=$canonicalRoot"
Write-Output "[INFO] learner-disjoint three-seed main experiment completed"
