param(
    [string]$Python = "python",
    [int]$OracleEpochs = 300,
    [int]$TabDDPMTrainingSteps = 5000,
    [int]$TabDDPMBatchSize = 1024,
    [int]$TabDDPMNumTimesteps = 1000,
    [int]$PrivacyBatchSize = 1024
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

$seeds = @("0", "1", "2", "3", "4")
$summaryMethods = @("independent", "outcome_conditioned", "ipf", "summit")
$rawReferenceMethods = @("ctgan", "tvae", "tabddpm")
$privacyMethods = @("independent", "outcome_conditioned", "ipf", "summit", "ctgan", "tvae")

function Invoke-Python {
    param([string[]]$Arguments)
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE`: $($Arguments -join ' ')"
    }
}

Write-Output "[INFO] staging_output_root=$runRoot"
Write-Output "[INFO] canonical_output_root=$canonicalRoot"
Write-Output "[INFO] seeds=$($seeds -join ' ')"
Write-Output "[INFO] summary_methods=$($summaryMethods -join ' ')"
Write-Output "[INFO] raw_reference_methods=$($rawReferenceMethods -join ' ')"
Write-Output "[INFO] privacy_methods=$($privacyMethods -join ' ')"
Write-Output "[INFO] oracle_epochs=$OracleEpochs"
Write-Output "[INFO] tabddpm_training_steps=$TabDDPMTrainingSteps"
Write-Output "[INFO] tabddpm_batch_size=$TabDDPMBatchSize"
Write-Output "[INFO] tabddpm_num_timesteps=$TabDDPMNumTimesteps"
Write-Output "[INFO] privacy_batch_size=$PrivacyBatchSize"

Invoke-Python -Arguments @(
    "-c",
    "import importlib.metadata as metadata; import sdv, torch; print('[INFO] sdv=' + sdv.__version__); print('[INFO] synthyverse=' + metadata.version('synthyverse')); print('[INFO] torch=' + torch.__version__); device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable'; print('[INFO] cuda_device=' + device); assert torch.cuda.is_available(), 'CUDA is required'"
)

Invoke-Python -Arguments @("scripts/manage_main_output.py", "prepare")

$datasetArguments = @(
    @{ Name = "uci"; SummaryOut = "uci_summary_grid"; PrivacyOut = "uci_s4_raw_references"; TabDDPMOut = "uci_s4_tabddpm_reference"; Extra = @("--uci_subject", "both", "--uci_task", "early") },
    @{ Name = "oulad"; SummaryOut = "oulad_summary_grid"; PrivacyOut = "oulad_s4_raw_references"; TabDDPMOut = "oulad_s4_tabddpm_reference"; Extra = @("--oulad_weeks", "4", "8", "12") },
    @{ Name = "mooc"; SummaryOut = "mooc_summary_grid"; PrivacyOut = "mooc_s4_raw_references"; TabDDPMOut = "mooc_s4_tabddpm_reference"; Extra = @("--mooc_sample_n", "50000", "--mooc_seed", "42") }
)

foreach ($dataset in $datasetArguments) {
    Write-Output "[INFO] phase=summary_grid dataset=$($dataset.Name)"
    $arguments = @(
        "run_experiment.py", "--dataset", $dataset.Name, "--process"
    ) + $dataset.Extra + @(
        "--summary_levels", "S1", "S2", "S3", "S4",
        "--methods"
    ) + $summaryMethods + @(
        "--model", "logistic", "--min_cell", "10", "--seeds"
    ) + $seeds + @(
        "--output_dir", (Join-Path $runRoot $dataset.SummaryOut)
    )
    Invoke-Python -Arguments $arguments
}

Invoke-Python -Arguments @("scripts/audit_numeric_reference_parity.py", $runRoot)

foreach ($dataset in $datasetArguments) {
    Write-Output "[INFO] phase=s4_privacy dataset=$($dataset.Name)"
    $arguments = @(
        "run_experiment.py", "--dataset", $dataset.Name
    ) + $dataset.Extra + @(
        "--summary_levels", "S4", "--methods"
    ) + $privacyMethods + @(
        "--include_oracles", "--oracle_epochs", "$OracleEpochs",
        "--model", "logistic", "--min_cell", "10", "--seeds"
    ) + $seeds + @(
        "--compute_privacy", "--privacy_batch_size", "$PrivacyBatchSize",
        "--card_reference_dir", (Join-Path (Join-Path $runRoot $dataset.SummaryOut) "cards"),
        "--output_dir", (Join-Path $runRoot $dataset.PrivacyOut)
    )
    Invoke-Python -Arguments $arguments
}

foreach ($dataset in $datasetArguments) {
    Write-Output "[INFO] phase=s4_tabddpm_reference dataset=$($dataset.Name)"
    $arguments = @(
        "run_experiment.py", "--dataset", $dataset.Name
    ) + $dataset.Extra + @(
        "--summary_levels", "S4", "--methods", "tabddpm",
        "--include_oracles",
        "--tabddpm_training_steps", "$TabDDPMTrainingSteps",
        "--tabddpm_batch_size", "$TabDDPMBatchSize",
        "--tabddpm_num_timesteps", "$TabDDPMNumTimesteps",
        "--model", "logistic", "--min_cell", "10", "--seeds"
    ) + $seeds + @(
        "--card_reference_dir", (Join-Path (Join-Path $runRoot $dataset.SummaryOut) "cards"),
        "--output_dir", (Join-Path $runRoot $dataset.TabDDPMOut)
    )
    Invoke-Python -Arguments $arguments
}

Invoke-Python -Arguments @("scripts/build_paper_outputs.py", "--root", $runRoot)
Invoke-Python -Arguments @("-B", "scripts/audit_clean_run.py", $runRoot, "--oracle-epochs", "$OracleEpochs")
Invoke-Python -Arguments @("scripts/manage_main_output.py", "publish")
Write-Output "[INFO] output_root=$canonicalRoot"
Write-Output "[INFO] learner-disjoint five-seed main experiment completed"
