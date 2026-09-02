param(
    [string]$Python = "python",
    [int]$OracleEpochs = 300,
    [int]$PrivacyBatchSize = 128,
    [string]$LlmRoot = ""
)

$ErrorActionPreference = "Stop"
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
Set-Location -LiteralPath $repoRoot

$stageRoot = Join-Path $repoRoot "outputs\.privacy_compact.incomplete"
$cardsRoot = Join-Path $repoRoot "outputs\main"
$env:PYTHONPATH = $repoRoot
$env:MPLBACKEND = "Agg"
$env:OMP_NUM_THREADS = "16"
$env:MKL_NUM_THREADS = "16"
$env:OPENBLAS_NUM_THREADS = "16"
$env:NUMEXPR_NUM_THREADS = "16"

$seeds = @("0", "1", "2")
$models = @("logistic", "mlp", "lightgbm")
$methods = @(
    "independent", "outcome_conditioned", "ipf", "conditional_moments",
    "censored_entropy", "summit", "llm_chatgpt", "llm_deepseek", "llm_grok",
    "ctgan", "tvae"
)
if ([string]::IsNullOrWhiteSpace($LlmRoot)) {
    $LlmRoot = Join-Path $repoRoot "LLM\synthetic_data"
}

function Test-CompletePhase {
    param(
        [string]$Path,
        [int]$ExpectedModelRows,
        [int]$ExpectedResultRows,
        [int]$ExpectedPrivacyRows,
        [int]$ExpectedRuntimeRows,
        [int]$ExpectedSyntheticFiles,
        [int]$ExpectedManifestRows
    )

    $modelPath = Join-Path $Path "tables\model_metrics.csv"
    $privacyPath = Join-Path $Path "tables\privacy_metrics.csv"
    $resultsPath = Join-Path $Path "tables\results_long.csv"
    $runtimePath = Join-Path $Path "tables\runtime_metrics.csv"
    $samplesPath = Join-Path $Path "synthetic_samples"
    $manifestPath = Join-Path $Path "card_references.json"
    if (-not (
        (Test-Path -LiteralPath $modelPath -PathType Leaf) -and
        (Test-Path -LiteralPath $privacyPath -PathType Leaf) -and
        (Test-Path -LiteralPath $resultsPath -PathType Leaf) -and
        (Test-Path -LiteralPath $runtimePath -PathType Leaf) -and
        (Test-Path -LiteralPath $samplesPath -PathType Container) -and
        (Test-Path -LiteralPath $manifestPath -PathType Leaf)
    )) {
        return $false
    }

    $model = @(Import-Csv -LiteralPath $modelPath)
    $privacy = @(Import-Csv -LiteralPath $privacyPath)
    $results = @(Import-Csv -LiteralPath $resultsPath)
    $runtime = @(Import-Csv -LiteralPath $runtimePath)
    $samples = @(Get-ChildItem -LiteralPath $samplesPath -Filter "*.csv.gz" -File)
    $manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding utf8 | ConvertFrom-Json
    if (
        $model.Count -ne $ExpectedModelRows -or
        $privacy.Count -ne $ExpectedPrivacyRows -or
        $results.Count -ne $ExpectedResultRows -or
        $runtime.Count -ne $ExpectedRuntimeRows -or
        $samples.Count -ne $ExpectedSyntheticFiles -or
        $manifest.Count -ne $ExpectedManifestRows
    ) {
        return $false
    }

    $badModel = @($model | Where-Object { $_.evaluation_status -ne "ok" })
    $badResults = @($results | Where-Object { $_.evaluation_status -ne "ok" })
    $badPrivacy = @(
        $privacy | Where-Object {
            $_.target_support_status -ne "ok" -or
            [int]$_.group_overlap_count -ne 0
        }
    )
    $badRuntime = @($runtime | Where-Object { $_.runtime_status -ne "ok" })
    return (
        $badModel.Count -eq 0 -and
        $badResults.Count -eq 0 -and
        $badPrivacy.Count -eq 0 -and
        $badRuntime.Count -eq 0
    )
}

function Invoke-PrivacyPhase {
    param(
        [string]$Dataset,
        [string]$OutputName,
        [string]$SummaryName,
        [string[]]$DatasetArguments,
        [int]$ExpectedModelRows,
        [int]$ExpectedResultRows,
        [int]$ExpectedPrivacyRows,
        [int]$ExpectedRuntimeRows,
        [int]$ExpectedSyntheticFiles,
        [int]$ExpectedManifestRows
    )

    $outputPath = Join-Path $stageRoot $OutputName
    if (Test-CompletePhase $outputPath $ExpectedModelRows $ExpectedResultRows $ExpectedPrivacyRows $ExpectedRuntimeRows $ExpectedSyntheticFiles $ExpectedManifestRows) {
        Write-Output "[SKIP] complete privacy phase: $Dataset"
        return
    }
    if (Test-Path -LiteralPath $outputPath) {
        throw "Incomplete privacy phase already exists; refusing to append: $outputPath"
    }

    $arguments = @(
        "run_experiment.py", "--dataset", $Dataset
    ) + $DatasetArguments + @(
        "--summary_levels", "S4",
        "--methods"
    ) + $methods + @(
        "--include_oracles",
        "--oracle_epochs", "$OracleEpochs",
        "--models"
    ) + $models + @(
        "--min_cell", "10",
        "--seeds"
    ) + $seeds + @(
        "--compute_privacy",
        "--save_synthetic",
        "--privacy_batch_size", "$PrivacyBatchSize",
        "--llm_root", $LlmRoot,
        "--card_reference_dir", (Join-Path (Join-Path $cardsRoot $SummaryName) "cards"),
        "--output_dir", $outputPath
    )

    Write-Output "[START] privacy phase: $Dataset"
    & $Python @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Privacy phase failed with exit code $LASTEXITCODE`: $Dataset"
    }
    if (-not (Test-CompletePhase $outputPath $ExpectedModelRows $ExpectedResultRows $ExpectedPrivacyRows $ExpectedRuntimeRows $ExpectedSyntheticFiles $ExpectedManifestRows)) {
        throw "Privacy phase finished without the complete expected contract: $Dataset"
    }
    Write-Output "[DONE] privacy phase: $Dataset"
}

if (-not (Test-Path -LiteralPath $stageRoot -PathType Container)) {
    New-Item -ItemType Directory -Path $stageRoot | Out-Null
}
if (-not (Test-Path -LiteralPath $cardsRoot -PathType Container)) {
    throw "Canonical compact cards are missing: $cardsRoot"
}

Write-Output "[INFO] compact privacy staging root=$stageRoot"
Write-Output "[INFO] methods=$($methods -join ' ')"
Write-Output "[INFO] models=$($models -join ' ')"
Write-Output "[INFO] seeds=$($seeds -join ' ')"
Write-Output "[INFO] oracle_epochs=$OracleEpochs"
Write-Output "[INFO] privacy_batch_size=$PrivacyBatchSize"

Invoke-PrivacyPhase `
    -Dataset "uci" `
    -OutputName "uci_s4_raw_references" `
    -SummaryName "uci_summary_grid" `
    -DatasetArguments @("--uci_subject", "both", "--uci_task", "early") `
    -ExpectedModelRows 144 `
    -ExpectedResultRows 132 `
    -ExpectedPrivacyRows 33 `
    -ExpectedRuntimeRows 36 `
    -ExpectedSyntheticFiles 33 `
    -ExpectedManifestRows 3

Invoke-PrivacyPhase `
    -Dataset "oulad" `
    -OutputName "oulad_s4_raw_references" `
    -SummaryName "oulad_summary_grid" `
    -DatasetArguments @("--oulad_weeks", "8") `
    -ExpectedModelRows 144 `
    -ExpectedResultRows 132 `
    -ExpectedPrivacyRows 33 `
    -ExpectedRuntimeRows 36 `
    -ExpectedSyntheticFiles 33 `
    -ExpectedManifestRows 3

Invoke-PrivacyPhase `
    -Dataset "mooc" `
    -OutputName "mooc_s4_raw_references" `
    -SummaryName "mooc_summary_grid" `
    -DatasetArguments @("--mooc_sample_n", "50000", "--mooc_seed", "42") `
    -ExpectedModelRows 144 `
    -ExpectedResultRows 132 `
    -ExpectedPrivacyRows 33 `
    -ExpectedRuntimeRows 36 `
    -ExpectedSyntheticFiles 33 `
    -ExpectedManifestRows 3

Write-Output "[COMPLETE] all compact-S4 privacy phases finished successfully"
