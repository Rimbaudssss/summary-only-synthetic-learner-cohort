param(
    [string]$Python = "python",
    [int]$OracleEpochs = 300,
    [int]$TabDDPMTrainingSteps = 5000,
    [int]$TabDDPMBatchSize = 1024,
    [int]$TabDDPMNumTimesteps = 1000,
    [int]$PrivacyBatchSize = 1024,
    [string]$OracleSyntheticCache = "outputs/main",
    [switch]$RetrainRawOracles,
    [switch]$ResumeFromRawOracles
)

$ErrorActionPreference = "Stop"
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
Set-Location -LiteralPath $repoRoot

$outputsRoot = Join-Path $repoRoot "outputs"
$runRoot = Join-Path $outputsRoot ".main.incomplete"
$canonicalRoot = Join-Path $outputsRoot "main"
$llmRoot = Join-Path $repoRoot "LLM\synthetic_data"
$oracleCacheRoot = [System.IO.Path]::GetFullPath((Join-Path $repoRoot $OracleSyntheticCache))
$workingCacheRoot = Join-Path $runRoot ".synthetic_cache"
$phaseWorkRoot = Join-Path $runRoot ".phase_work"
$env:PYTHONPATH = $repoRoot
$env:MPLBACKEND = "Agg"
$env:OMP_NUM_THREADS = "16"
$env:MKL_NUM_THREADS = "16"
$env:OPENBLAS_NUM_THREADS = "16"
$env:NUMEXPR_NUM_THREADS = "16"

$seeds = @("0", "1", "2")
$downstreamModels = @("logistic", "mlp", "lightgbm")
$localSummaryMethods = @(
    "independent",
    "outcome_conditioned",
    "ipf",
    "conditional_moments",
    "censored_entropy",
    "summit"
)
$numericAttributionMethod = "summit_numeric_ablation"
$llmMethods = @("llm_chatgpt", "llm_deepseek", "llm_grok")
$summaryMethods = $localSummaryMethods + $llmMethods
$privacyMethods = $summaryMethods + @("ctgan", "tvae")

$datasetArguments = @(
    @{ Name = "uci"; Instance = "uci_both_early"; SummaryOut = "uci_summary_grid"; PrivacyOut = "uci_s4_raw_references"; TabDDPMOut = "uci_s4_tabddpm_reference"; Extra = @("--uci_subject", "both", "--uci_task", "early") },
    @{ Name = "oulad"; Instance = "oulad_week8"; SummaryOut = "oulad_summary_grid"; PrivacyOut = "oulad_s4_raw_references"; TabDDPMOut = "oulad_s4_tabddpm_reference"; Extra = @("--oulad_weeks", "8") },
    @{ Name = "mooc"; Instance = "mooc_harvardx_day28_50k"; SummaryOut = "mooc_summary_grid"; PrivacyOut = "mooc_s4_raw_references"; TabDDPMOut = "mooc_s4_tabddpm_reference"; Extra = @("--mooc_sample_n", "50000", "--mooc_seed", "42") }
)

$auditProtocolArguments = @(
    "--oracle-epochs", "$OracleEpochs",
    "--tabddpm-training-steps", "$TabDDPMTrainingSteps",
    "--tabddpm-batch-size", "$TabDDPMBatchSize",
    "--tabddpm-num-timesteps", "$TabDDPMNumTimesteps",
    "--privacy-batch-size", "$PrivacyBatchSize"
)

$managedResetPaths = @(
    $workingCacheRoot,
    $phaseWorkRoot,
    (Join-Path $runRoot "paper")
)
foreach ($dataset in $datasetArguments) {
    $managedResetPaths += @(
        (Join-Path $runRoot $dataset.PrivacyOut),
        (Join-Path $runRoot $dataset.TabDDPMOut),
        (Join-Path $workingCacheRoot $dataset.Instance),
        (Join-Path $phaseWorkRoot $dataset.PrivacyOut),
        (Join-Path $phaseWorkRoot $dataset.TabDDPMOut)
    )
}

function Invoke-Python {
    param([string[]]$Arguments)
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE`: $($Arguments -join ' ')"
    }
}

function Invoke-PhaseMetadataNormalization {
    param(
        [string]$MetadataRoot,
        [string]$Phase,
        [string]$CardRoot = ""
    )
    $arguments = @(
        "-B", "scripts/card_reference_integrity.py",
        "--root", $MetadataRoot,
        "--phase", $Phase
    )
    if (-not [string]::IsNullOrWhiteSpace($CardRoot)) {
        $arguments += @("--card-root", $CardRoot)
    }
    Invoke-Python -Arguments $arguments
}

function Test-PhaseMetadataNormalization {
    param(
        [string]$MetadataRoot,
        [string]$Phase,
        [string]$CardRoot = ""
    )
    try {
        Invoke-PhaseMetadataNormalization `
            -MetadataRoot $MetadataRoot `
            -Phase $Phase `
            -CardRoot $CardRoot | ForEach-Object { Write-Host $_ }
        return $true
    } catch {
        Write-Warning "Phase metadata normalization failed for phase=$Phase`: $($_.Exception.Message)"
        return $false
    }
}

function Assert-ManagedResetPath {
    param([string]$Path)
    $resolvedPath = [System.IO.Path]::GetFullPath($Path)
    $resolvedRunRoot = [System.IO.Path]::GetFullPath($runRoot)
    $allowed = @($managedResetPaths | ForEach-Object { [System.IO.Path]::GetFullPath($_) })
    if ($resolvedPath -notin $allowed) {
        throw "Refusing to reset non-allowlisted staging path: $resolvedPath"
    }
    $runPrefix = $resolvedRunRoot.TrimEnd([System.IO.Path]::DirectorySeparatorChar) + [System.IO.Path]::DirectorySeparatorChar
    if (-not $resolvedPath.StartsWith($runPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to reset path outside staging root: $resolvedPath"
    }
    $cursor = $resolvedPath
    while ($cursor.StartsWith($runPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        if (Test-Path -LiteralPath $cursor) {
            $item = Get-Item -LiteralPath $cursor -Force
            if (-not $item.PSIsContainer) {
                throw "Managed staging path is not a directory: $cursor"
            }
            if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Refusing to manage linked staging directory: $cursor"
            }
        }
        $cursor = Split-Path -Parent $cursor
        if ($cursor -eq $resolvedRunRoot) {
            break
        }
    }
}

function Remove-ManagedDirectory {
    param([string]$Path)
    Assert-ManagedResetPath -Path $Path
    if (Test-Path -LiteralPath $Path) {
        Remove-Item -LiteralPath $Path -Recurse -Force
    }
}

function Ensure-PlainDirectory {
    param([string]$Path)
    if (Test-Path -LiteralPath $Path) {
        $item = Get-Item -LiteralPath $Path -Force
        if (-not $item.PSIsContainer -or ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Expected a plain directory: $Path"
        }
    } else {
        New-Item -ItemType Directory -Path $Path | Out-Null
    }
}

function Test-AuditedPhase {
    param(
        [string]$AuditRoot,
        [string]$Phase,
        [switch]$SkipGlobalMetadata
    )
    $arguments = @(
        "-B", "scripts/audit_multimodel_run.py", $AuditRoot,
        "--phase", $Phase
    ) + $auditProtocolArguments
    if ($SkipGlobalMetadata) {
        $arguments += "--skip-global-metadata"
    }
    $auditOutput = @(& $Python @arguments 2>&1)
    $auditExitCode = $LASTEXITCODE
    foreach ($line in $auditOutput) {
        Write-Host $line
    }
    return ($auditExitCode -eq 0)
}

function Assert-AuditedPhase {
    param(
        [string]$AuditRoot,
        [string]$Phase,
        [switch]$SkipGlobalMetadata
    )
    if (-not (Test-AuditedPhase -AuditRoot $AuditRoot -Phase $Phase -SkipGlobalMetadata:$SkipGlobalMetadata)) {
        throw "Exact completion audit failed for phase=$Phase under $AuditRoot"
    }
}

function Assert-OracleCache {
    foreach ($dataset in $datasetArguments) {
        $sources = @(
            @{ Directory = $dataset.PrivacyOut; Methods = @("ctgan", "tvae") },
            @{ Directory = $dataset.TabDDPMOut; Methods = @("tabddpm") }
        )
        foreach ($source in $sources) {
            $sourcePhase = Join-Path $oracleCacheRoot $source.Directory
            if (-not (Test-Path -LiteralPath $sourcePhase -PathType Container)) {
                throw "Missing raw-oracle source phase: $sourcePhase"
            }
            foreach ($requiredFile in @(
                "run_config.json",
                "card_references.json",
                "tables\model_metrics.csv",
                "tables\runtime_metrics.csv"
            )) {
                $requiredPath = Join-Path $sourcePhase $requiredFile
                if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
                    throw "Raw-oracle source phase lacks provenance input: $requiredPath"
                }
            }
            foreach ($method in $source.Methods) {
                foreach ($seed in $seeds) {
                    $name = "$($dataset.Instance)_seed${seed}_S4_${method}.csv.gz"
                    $path = Join-Path (Join-Path $sourcePhase "synthetic_samples") $name
                    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
                        throw "Missing saved raw-oracle cohort: $path. Re-run with -RetrainRawOracles to fit CTGAN/TVAE/TabDDPM."
                    }
                }
            }
        }
    }
}

function Wait-ForRawOracleGpu {
    param(
        [int]$MaximumUsedMiB = 4096,
        [int]$PollSeconds = 30
    )
    if (-not $RetrainRawOracles) {
        return
    }
    $nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
    if (-not $nvidiaSmi) {
        throw "nvidia-smi is required for the raw-oracle GPU memory gate"
    }
    while ($true) {
        $memoryLine = & $nvidiaSmi.Source `
            "--query-gpu=memory.used,memory.total" `
            "--format=csv,noheader,nounits" 2>$null | Select-Object -First 1
        # Under Windows/WDDM, nvidia-smi can emit a complete, parseable row while
        # reporting a stale/non-zero native exit code after a previous unsupported
        # process-memory query.  The data row, not LASTEXITCODE, is authoritative.
        if (-not $memoryLine) {
            Write-Warning (
                "Transient nvidia-smi memory query failure; raw-oracle training " +
                "remains paused and will retry in ${PollSeconds}s"
            )
            Start-Sleep -Seconds $PollSeconds
            continue
        }
        $parts = @($memoryLine -split "," | ForEach-Object { $_.Trim() })
        $usedMiB = 0
        $totalMiB = 0
        $validMemory = (
            $parts.Count -eq 2 -and
            [int]::TryParse($parts[0], [ref]$usedMiB) -and
            [int]::TryParse($parts[1], [ref]$totalMiB)
        )
        if (-not $validMemory) {
            Write-Warning (
                "Unparseable nvidia-smi memory response '$memoryLine'; raw-oracle " +
                "training remains paused and will retry in ${PollSeconds}s"
            )
            Start-Sleep -Seconds $PollSeconds
            continue
        }
        $processes = @(
            & $nvidiaSmi.Source `
                "--query-compute-apps=pid,used_gpu_memory" `
                "--format=csv,noheader,nounits" 2>$null
        )
        $processSummary = if ($processes.Count) {
            ($processes -join "; ")
        } else {
            "none"
        }
        Write-Output (
            "[INFO] raw-oracle GPU gate used=${usedMiB}MiB/" +
            "${totalMiB}MiB threshold=${MaximumUsedMiB}MiB processes=$processSummary"
        )
        if ($usedMiB -le $MaximumUsedMiB) {
            break
        }
        Start-Sleep -Seconds $PollSeconds
    }
}

Write-Output "[INFO] staging_output_root=$runRoot"
Write-Output "[INFO] canonical_output_root=$canonicalRoot"
Write-Output "[INFO] replicate_seeds=$($seeds -join ' ')"
Write-Output "[INFO] downstream_models=$($downstreamModels -join ' ')"
Write-Output "[INFO] summary_methods=$($summaryMethods -join ' ')"
Write-Output "[INFO] privacy_methods=$($privacyMethods -join ' ')"
Write-Output "[INFO] retrain_raw_oracles=$RetrainRawOracles"
Write-Output "[INFO] resume_from_raw_oracles=$ResumeFromRawOracles"

Invoke-Python -Arguments @(
    "-c",
    "import importlib.metadata as metadata; import lightgbm, sdv, torch; print('[INFO] lightgbm=' + lightgbm.__version__); print('[INFO] sdv=' + sdv.__version__); print('[INFO] synthyverse=' + metadata.version('synthyverse')); print('[INFO] torch=' + torch.__version__); device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable'; print('[INFO] cuda_device=' + device); assert torch.cuda.is_available(), 'CUDA is required'"
)
Invoke-Python -Arguments @(
    "scripts/validate_llm_synthetic.py",
    "--experiment_root", $canonicalRoot,
    "--llm_root", $llmRoot
)
if (-not $RetrainRawOracles) {
    Assert-OracleCache
}

if ($ResumeFromRawOracles) {
    if (-not (Test-Path -LiteralPath $runRoot -PathType Container)) {
        throw "Cannot resume: staging root does not exist: $runRoot"
    }
    foreach ($dataset in $datasetArguments) {
        Invoke-PhaseMetadataNormalization `
            -MetadataRoot $runRoot `
            -Phase $dataset.SummaryOut
    }
    Invoke-Python -Arguments (@(
        "-B", "scripts/audit_multimodel_run.py", $runRoot, "--phase",
        "uci_summary_grid", "oulad_summary_grid", "mooc_summary_grid"
    ) + $auditProtocolArguments)
    Write-Output "[INFO] exact summary/Card/LLM audit passed; completed raw phases may now be reused"
} else {
    Invoke-Python -Arguments @("scripts/manage_main_output.py", "prepare")
    Invoke-Python -Arguments @("scripts/stage_preserved_cards.py")
    Invoke-Python -Arguments @(
        "scripts/validate_llm_synthetic.py",
        "--experiment_root", $runRoot,
        "--llm_root", $llmRoot,
        "--manifest", (Join-Path $runRoot "llm_validation_manifest.json")
    )
    Copy-Item -LiteralPath (Join-Path $repoRoot "docs/RESULTS_README.md") -Destination (Join-Path $runRoot "README.md")

    foreach ($dataset in $datasetArguments) {
        Write-Output "[INFO] phase=summary_grid dataset=$($dataset.Name)"
        $summaryRoot = Join-Path $runRoot $dataset.SummaryOut
        $datasetSummaryMethods = @($localSummaryMethods)
        if ($dataset.Name -in @("oulad", "mooc")) {
            $datasetSummaryMethods += $numericAttributionMethod
        }
        $datasetSummaryMethods += $llmMethods
        $arguments = @(
            "-B", "run_experiment.py", "--dataset", $dataset.Name
        ) + $dataset.Extra + @(
            "--summary_levels", "S1", "S2", "S3", "S4",
            "--methods"
        ) + $datasetSummaryMethods + @(
            "--models"
        ) + $downstreamModels + @(
            "--min_cell", "10", "--seeds"
        ) + $seeds + @(
            "--save_synthetic",
            "--llm_root", $llmRoot,
            "--card_reference_dir", (Join-Path $summaryRoot "cards"),
            "--output_dir", $summaryRoot
        )
        Invoke-Python -Arguments $arguments
        Invoke-PhaseMetadataNormalization `
            -MetadataRoot $runRoot `
            -Phase $dataset.SummaryOut
    }

    Invoke-Python -Arguments (@(
        "-B", "scripts/audit_multimodel_run.py", $runRoot, "--phase",
        "uci_summary_grid", "oulad_summary_grid", "mooc_summary_grid"
    ) + $auditProtocolArguments)
}

foreach ($dataset in $datasetArguments) {
    Write-Output "[INFO] phase=s4_privacy dataset=$($dataset.Name)"
    $phaseOutput = Join-Path $runRoot $dataset.PrivacyOut
    if ($ResumeFromRawOracles -and (Test-Path -LiteralPath $phaseOutput)) {
        $metadataReady = Test-PhaseMetadataNormalization `
            -MetadataRoot $runRoot `
            -Phase $dataset.PrivacyOut
        if ($metadataReady -and (Test-AuditedPhase -AuditRoot $runRoot -Phase $dataset.PrivacyOut -SkipGlobalMetadata)) {
            Write-Output "[INFO] phase=reuse dataset=$($dataset.Name) output=$($dataset.PrivacyOut) audit=passed"
            continue
        }
        Write-Warning "Discarding only failed phase=$($dataset.PrivacyOut); completed audited phases are preserved"
        Remove-ManagedDirectory -Path $phaseOutput
    }

    Wait-ForRawOracleGpu
    Ensure-PlainDirectory -Path $workingCacheRoot
    Ensure-PlainDirectory -Path $phaseWorkRoot
    $summarySamples = Join-Path (Join-Path $runRoot $dataset.SummaryOut) "synthetic_samples"
    $datasetCache = Join-Path $workingCacheRoot $dataset.Instance
    $phaseWorkOutput = Join-Path $phaseWorkRoot $dataset.PrivacyOut
    Remove-ManagedDirectory -Path $datasetCache
    Remove-ManagedDirectory -Path $phaseWorkOutput
    New-Item -ItemType Directory -Path $datasetCache | Out-Null
    foreach ($method in $summaryMethods) {
        foreach ($seed in $seeds) {
            $name = "$($dataset.Instance)_seed${seed}_S4_${method}.csv.gz"
            Copy-Item -LiteralPath (Join-Path $summarySamples $name) -Destination (Join-Path $datasetCache $name)
        }
    }
    if (-not $RetrainRawOracles) {
        $oracleSourcePhase = Join-Path $oracleCacheRoot $dataset.PrivacyOut
        Invoke-Python -Arguments (@(
            "-B", "scripts/stage_oracle_cache.py",
            "--source-phase", $oracleSourcePhase,
            "--destination-dir", $datasetCache,
            "--dataset-instance", $dataset.Instance,
            "--methods", "ctgan", "tvae",
            "--seeds"
        ) + $seeds + @(
            "--reference-summary-level", "S4"
        ))
    }

    $arguments = @(
        "-B", "run_experiment.py", "--dataset", $dataset.Name
    ) + $dataset.Extra + @(
        "--summary_levels", "S4", "--methods"
    ) + $privacyMethods + @(
        "--include_oracles", "--require_complete_oracles",
        "--oracle_epochs", "$OracleEpochs",
        "--models"
    ) + $downstreamModels + @(
        "--min_cell", "10", "--seeds"
    ) + $seeds + @(
        "--save_synthetic",
        "--compute_privacy", "--privacy_batch_size", "$PrivacyBatchSize",
        "--llm_root", $llmRoot,
        "--card_reference_dir", (Join-Path (Join-Path $runRoot $dataset.SummaryOut) "cards"),
        "--output_dir", $phaseWorkOutput
    )
    if ($RetrainRawOracles) {
        $arguments += @("--synthetic_cache_dir", $datasetCache)
    } else {
        $arguments += @("--synthetic_input_dir", $datasetCache)
    }
    Invoke-Python -Arguments $arguments
    Assert-AuditedPhase -AuditRoot $phaseWorkRoot -Phase $dataset.PrivacyOut -SkipGlobalMetadata
    if (Test-Path -LiteralPath $phaseOutput) {
        throw "Refusing to promote over an existing phase directory: $phaseOutput"
    }
    Move-Item -LiteralPath $phaseWorkOutput -Destination $phaseOutput
    Invoke-PhaseMetadataNormalization `
        -MetadataRoot $runRoot `
        -Phase $dataset.PrivacyOut
    Assert-AuditedPhase -AuditRoot $runRoot -Phase $dataset.PrivacyOut -SkipGlobalMetadata
    Write-Output "[INFO] phase=promoted dataset=$($dataset.Name) output=$($dataset.PrivacyOut) audit=passed"
}

foreach ($dataset in $datasetArguments) {
    Write-Output "[INFO] phase=s4_tabddpm_reference dataset=$($dataset.Name)"
    $phaseOutput = Join-Path $runRoot $dataset.TabDDPMOut
    if ($ResumeFromRawOracles -and (Test-Path -LiteralPath $phaseOutput)) {
        $metadataReady = Test-PhaseMetadataNormalization `
            -MetadataRoot $runRoot `
            -Phase $dataset.TabDDPMOut
        if ($metadataReady -and (Test-AuditedPhase -AuditRoot $runRoot -Phase $dataset.TabDDPMOut -SkipGlobalMetadata)) {
            Write-Output "[INFO] phase=reuse dataset=$($dataset.Name) output=$($dataset.TabDDPMOut) audit=passed"
            continue
        }
        Write-Warning "Discarding only failed phase=$($dataset.TabDDPMOut); completed audited phases are preserved"
        Remove-ManagedDirectory -Path $phaseOutput
    }

    Wait-ForRawOracleGpu
    Ensure-PlainDirectory -Path $workingCacheRoot
    Ensure-PlainDirectory -Path $phaseWorkRoot
    $tabddpmCache = Join-Path $workingCacheRoot $dataset.Instance
    $phaseWorkOutput = Join-Path $phaseWorkRoot $dataset.TabDDPMOut
    Remove-ManagedDirectory -Path $tabddpmCache
    Remove-ManagedDirectory -Path $phaseWorkOutput
    New-Item -ItemType Directory -Path $tabddpmCache | Out-Null
    if (-not $RetrainRawOracles) {
        $tabddpmSourcePhase = Join-Path $oracleCacheRoot $dataset.TabDDPMOut
        Invoke-Python -Arguments (@(
            "-B", "scripts/stage_oracle_cache.py",
            "--source-phase", $tabddpmSourcePhase,
            "--destination-dir", $tabddpmCache,
            "--dataset-instance", $dataset.Instance,
            "--methods", "tabddpm",
            "--seeds"
        ) + $seeds + @(
            "--reference-summary-level", "S4"
        ))
    }
    $arguments = @(
        "-B", "run_experiment.py", "--dataset", $dataset.Name
    ) + $dataset.Extra + @(
        "--summary_levels", "S4", "--methods", "tabddpm",
        "--include_oracles", "--require_complete_oracles",
        "--tabddpm_training_steps", "$TabDDPMTrainingSteps",
        "--tabddpm_batch_size", "$TabDDPMBatchSize",
        "--tabddpm_num_timesteps", "$TabDDPMNumTimesteps",
        "--models"
    ) + $downstreamModels + @(
        "--min_cell", "10", "--seeds"
    ) + $seeds + @(
        "--save_synthetic",
        "--compute_privacy", "--privacy_batch_size", "$PrivacyBatchSize",
        "--card_reference_dir", (Join-Path (Join-Path $runRoot $dataset.SummaryOut) "cards"),
        "--output_dir", $phaseWorkOutput
    )
    if (-not $RetrainRawOracles) {
        $arguments += @("--synthetic_input_dir", $tabddpmCache)
    }
    Invoke-Python -Arguments $arguments
    Assert-AuditedPhase -AuditRoot $phaseWorkRoot -Phase $dataset.TabDDPMOut -SkipGlobalMetadata
    if (Test-Path -LiteralPath $phaseOutput) {
        throw "Refusing to promote over an existing phase directory: $phaseOutput"
    }
    Move-Item -LiteralPath $phaseWorkOutput -Destination $phaseOutput
    Invoke-PhaseMetadataNormalization `
        -MetadataRoot $runRoot `
        -Phase $dataset.TabDDPMOut
    Assert-AuditedPhase -AuditRoot $runRoot -Phase $dataset.TabDDPMOut -SkipGlobalMetadata
    Write-Output "[INFO] phase=promoted dataset=$($dataset.Name) output=$($dataset.TabDDPMOut) audit=passed"
}

Remove-ManagedDirectory -Path $workingCacheRoot
Remove-ManagedDirectory -Path $phaseWorkRoot

Remove-ManagedDirectory -Path (Join-Path $runRoot "paper")
Invoke-Python -Arguments @("scripts/build_paper_outputs.py", "--root", $runRoot)
Invoke-Python -Arguments (@("-B", "scripts/audit_multimodel_run.py", $runRoot) + $auditProtocolArguments)
Invoke-Python -Arguments @(
    "-B", "scripts/audit_clean_run.py", $runRoot,
    "--oracle-epochs", "$OracleEpochs"
)
Invoke-Python -Arguments @("scripts/manage_main_output.py", "publish")
Write-Output "[INFO] output_root=$canonicalRoot"
Write-Output "[INFO] learner-disjoint three-seed multimodel main experiment completed"
