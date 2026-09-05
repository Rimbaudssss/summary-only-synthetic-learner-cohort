<#
.SYNOPSIS
Refresh and atomically publish the two frozen development-activity experiments.

.DESCRIPTION
Runs alert-list overlap and pipeline-selection transfer serially against the
canonical main experiment. Each experiment is written to a sibling staging
directory, audited before publication, renamed into place with a retained
previous-results backup, and audited again after publication. The script does
not rebuild figures outside these experiment directories and does not modify
the manuscript.
#>

param(
    [string]$Python = "python",
    [string]$MainRoot = "outputs/main",
    [string]$CanonicalModelMetrics = "",
    [string]$RunId = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
Set-Location -LiteralPath $repoRoot

if ([string]::IsNullOrWhiteSpace($RunId)) {
    $RunId = "{0}_pid{1}" -f (Get-Date -Format "yyyyMMdd_HHmmss"), $PID
}
if ($RunId -notmatch '^[A-Za-z0-9][A-Za-z0-9_.-]*$') {
    throw "RunId may contain only letters, digits, periods, underscores, and hyphens: $RunId"
}

function Resolve-RepositoryPath {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Label
    )

    if ([System.IO.Path]::IsPathRooted($Path)) {
        $resolved = [System.IO.Path]::GetFullPath($Path)
    } else {
        $resolved = [System.IO.Path]::GetFullPath((Join-Path $repoRoot $Path))
    }
    $prefix = $repoRoot.TrimEnd(
        [System.IO.Path]::DirectorySeparatorChar,
        [System.IO.Path]::AltDirectorySeparatorChar
    ) + [System.IO.Path]::DirectorySeparatorChar
    if (
        $resolved -ne $repoRoot -and
        -not $resolved.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)
    ) {
        throw "$Label must remain inside the repository: $resolved"
    }
    return $resolved
}

function Get-RepositoryRelativePath {
    param([Parameter(Mandatory = $true)][string]$Path)

    $resolved = Resolve-RepositoryPath -Path $Path -Label "Path"
    $prefix = $repoRoot.TrimEnd(
        [System.IO.Path]::DirectorySeparatorChar,
        [System.IO.Path]::AltDirectorySeparatorChar
    ) + [System.IO.Path]::DirectorySeparatorChar
    return $resolved.Substring($prefix.Length).Replace("\", "/")
}

function Assert-Condition {
    param(
        [Parameter(Mandatory = $true)][bool]$Condition,
        [Parameter(Mandatory = $true)][string]$Message
    )

    if (-not $Condition) {
        throw $Message
    }
}

function Assert-File {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Label
    )

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Missing $Label`: $Path"
    }
}

function Assert-PlainDirectory {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Label
    )

    if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
        throw "Missing $Label`: $Path"
    }
    $item = Get-Item -LiteralPath $Path -Force
    if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "$Label must not be a linked directory: $Path"
    }
}

function Get-Sha256 {
    param([Parameter(Mandatory = $true)][string]$Path)

    Assert-File -Path $Path -Label "file to hash"
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Invoke-Python {
    param([Parameter(Mandatory = $true)][string[]]$Arguments)

    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE`: $($Arguments -join ' ')"
    }
}

function Assert-StringSequence {
    param(
        [Parameter(Mandatory = $true)][AllowEmptyCollection()][object[]]$Actual,
        [Parameter(Mandatory = $true)][AllowEmptyCollection()][object[]]$Expected,
        [Parameter(Mandatory = $true)][string]$Label
    )

    $actualText = (@($Actual | ForEach-Object { [string]$_ }) -join [char]31)
    $expectedText = (@($Expected | ForEach-Object { [string]$_ }) -join [char]31)
    if ($actualText -cne $expectedText) {
        throw "$Label mismatch. Observed=[$($Actual -join ', ')]; expected=[$($Expected -join ', ')]"
    }
}

function Assert-StringSet {
    param(
        [Parameter(Mandatory = $true)][AllowEmptyCollection()][object[]]$Actual,
        [Parameter(Mandatory = $true)][AllowEmptyCollection()][object[]]$Expected,
        [Parameter(Mandatory = $true)][string]$Label
    )

    $actualSorted = @($Actual | ForEach-Object { [string]$_ } | Sort-Object -CaseSensitive)
    $expectedSorted = @($Expected | ForEach-Object { [string]$_ } | Sort-Object -CaseSensitive)
    Assert-StringSequence -Actual $actualSorted -Expected $expectedSorted -Label $Label
}

function Convert-ToFiniteDouble {
    param(
        [Parameter(Mandatory = $true)][object]$Value,
        [Parameter(Mandatory = $true)][string]$Label
    )

    try {
        $parsed = [double]::Parse(
            [string]$Value,
            [System.Globalization.NumberStyles]::Float,
            [System.Globalization.CultureInfo]::InvariantCulture
        )
    } catch {
        throw "$Label is not numeric: $Value"
    }
    if ([double]::IsNaN($parsed) -or [double]::IsInfinity($parsed)) {
        throw "$Label is not finite: $Value"
    }
    return $parsed
}

function Assert-CsvRowCount {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][int]$Expected
    )

    Assert-File -Path $Path -Label "CSV artifact"
    $rows = @(Import-Csv -LiteralPath $Path)
    if ($rows.Count -ne $Expected) {
        throw "CSV row-count mismatch for $Path`: $($rows.Count) != $Expected"
    }
    return $rows
}

function Assert-NoDuplicateRows {
    param(
        [Parameter(Mandatory = $true)][AllowEmptyCollection()][object[]]$Rows,
        [Parameter(Mandatory = $true)][string[]]$Columns,
        [Parameter(Mandatory = $true)][string]$Label
    )

    $seen = @{}
    foreach ($row in $Rows) {
        $parts = foreach ($column in $Columns) {
            [string]$row.PSObject.Properties[$column].Value
        }
        $key = $parts -join [char]31
        if ($seen.ContainsKey($key)) {
            throw "Duplicate $Label row: $($parts -join ', ')"
        }
        $seen[$key] = $true
    }
}

function Get-FileSnapshot {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string[]]$RelativePaths
    )

    $snapshot = [ordered]@{}
    foreach ($relativePath in $RelativePaths) {
        $path = Join-Path $Root $relativePath
        $snapshot[$relativePath] = Get-Sha256 -Path $path
    }
    return $snapshot
}

function Assert-SnapshotMatches {
    param(
        [Parameter(Mandatory = $true)][System.Collections.IDictionary]$Expected,
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$Label
    )

    foreach ($relativePath in $Expected.Keys) {
        $path = Join-Path $Root ([string]$relativePath)
        $observed = Get-Sha256 -Path $path
        if ($observed -cne [string]$Expected[$relativePath]) {
            throw "$Label hash mismatch: $path"
        }
    }
}

$mainRootPath = Resolve-RepositoryPath -Path $MainRoot -Label "MainRoot"
if ([string]::IsNullOrWhiteSpace($CanonicalModelMetrics)) {
    $canonicalMetricsPath = Join-Path $mainRootPath "paper\supp_tables\raw_model_metrics.csv"
} else {
    $canonicalMetricsPath = Resolve-RepositoryPath `
        -Path $CanonicalModelMetrics `
        -Label "CanonicalModelMetrics"
}
$canonicalMetricsPath = [System.IO.Path]::GetFullPath($canonicalMetricsPath)

$alertScript = Join-Path $repoRoot "tests\alert_list_overlap\run_alert_list_overlap.py"
$alertProtocol = Join-Path $repoRoot "tests\alert_list_overlap\protocol.json"
$alertParent = Join-Path $repoRoot "tests\alert_list_overlap"
$alertCanonical = Join-Path $alertParent "results"
$alertStage = Join-Path $alertParent ".results.incomplete.$RunId"
$alertPrevious = Join-Path $alertParent ".results.previous.$RunId"

$pipelineScript = Join-Path $repoRoot "tests\pipeline_selection_transfer\run_pipeline_selection.py"
$pipelineProtocol = Join-Path $repoRoot "tests\pipeline_selection_transfer\protocol.json"
$pipelineParent = Join-Path $repoRoot "tests\pipeline_selection_transfer"
$pipelineCanonical = Join-Path $pipelineParent "results"
$pipelineStage = Join-Path $pipelineParent ".results.incomplete.$RunId"
$pipelinePrevious = Join-Path $pipelineParent ".results.previous.$RunId"

$datasets = @("uci", "oulad", "mooc")
$levels = @("S1", "S2", "S3", "S4")
$seeds = @(0, 1, 2)
$models = @("logistic", "mlp", "lightgbm")
$datasetLayout = [ordered]@{
    uci = @{ Instance = "uci_both_early"; Run = "uci_summary_grid"; Label = "UCI" }
    oulad = @{ Instance = "oulad_week8"; Run = "oulad_summary_grid"; Label = "OULAD" }
    mooc = @{ Instance = "mooc_harvardx_day28_50k"; Run = "mooc_summary_grid"; Label = "MOOC" }
}
$processedRelativePaths = @(
    "uci_both_early.csv",
    "uci_both_early.meta.json",
    "oulad_week8.csv",
    "oulad_week8.meta.json",
    "mooc_harvardx_day28_50k.csv",
    "mooc_harvardx_day28_50k.meta.json"
)
$processedRoot = Join-Path $repoRoot "data\processed"

$alertOutputNames = @(
    "alert_overlap_metrics.csv",
    "alert_overlap_summary.csv",
    "alert_overlap_macro_by_seed.csv",
    "alert_overlap_macro_summary.csv",
    "score_reproduction_audit.csv",
    "table_alert_overlap_summary.tex"
)
$alertFigureNames = @(
    "figures\fig_01_alert_list_overlap.pdf",
    "figures\fig_01_alert_list_overlap.png"
)
$alertArtifactNames = @("manifest.json") + $alertOutputNames + $alertFigureNames

$pipelineOutputNames = @(
    "candidate_grid.csv",
    "candidate_scores.csv",
    "selection_metrics.csv",
    "selection_summary.csv",
    "table_pipeline_selection_summary.tex"
)
$pipelineFigureNames = @(
    "figures\fig_01_pipeline_selection_transfer.pdf",
    "figures\fig_01_pipeline_selection_transfer.png",
    "figures\fig_02_s3_candidate_transfer.pdf",
    "figures\fig_02_s3_candidate_transfer.png"
)
$pipelineArtifactNames = @("manifest.json") + $pipelineOutputNames + $pipelineFigureNames

function Get-ExpectedSyntheticPaths {
    $paths = @()
    $mainRelative = Get-RepositoryRelativePath -Path $mainRootPath
    foreach ($dataset in $datasets) {
        $layout = $datasetLayout[$dataset]
        foreach ($seed in $seeds) {
            foreach ($level in $levels) {
                $paths += (
                    "$mainRelative/$($layout.Run)/synthetic_samples/" +
                    "$($layout.Instance)_seed${seed}_${level}_summit.csv.gz"
                )
            }
        }
    }
    return $paths
}

$expectedSyntheticPaths = @(Get-ExpectedSyntheticPaths)
$expectedProcessedPaths = @(
    $processedRelativePaths | ForEach-Object { "data/processed/$($_.Replace('\', '/'))" }
)
$expectedAlertInputPaths = @(
    $expectedProcessedPaths +
    $expectedSyntheticPaths +
    (Get-RepositoryRelativePath -Path $canonicalMetricsPath) +
    (Get-RepositoryRelativePath -Path $alertProtocol)
)

function Assert-AlertResults {
    param([Parameter(Mandatory = $true)][string]$ResultRoot)

    Assert-PlainDirectory -Path $ResultRoot -Label "alert-overlap result directory"
    Invoke-Python -Arguments @(
        "-B", $alertScript,
        "--output-dir", $ResultRoot,
        "--verify-existing"
    )

    $manifestPath = Join-Path $ResultRoot "manifest.json"
    Assert-File -Path $manifestPath -Label "alert-overlap manifest"
    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    Assert-Condition `
        -Condition ([string]$manifest.protocol_version -ceq "alert-list-overlap-v1") `
        -Message "Unexpected alert-overlap protocol version"
    Assert-Condition `
        -Condition ([bool]$manifest.complete_frozen_run) `
        -Message "Alert-overlap manifest is not a complete frozen run"
    Assert-Condition `
        -Condition ([string]$manifest.protocol_sha256 -ceq (Get-Sha256 -Path $alertProtocol)) `
        -Message "Alert-overlap protocol hash mismatch"
    Assert-Condition `
        -Condition ([string]$manifest.canonical_model_metrics_sha256 -ceq (Get-Sha256 -Path $canonicalMetricsPath)) `
        -Message "Alert-overlap canonical model-metric hash mismatch"
    Assert-StringSequence -Actual @($manifest.datasets) -Expected $datasets -Label "Alert datasets"
    Assert-StringSequence -Actual @($manifest.summary_levels) -Expected $levels -Label "Alert levels"
    Assert-StringSequence -Actual @($manifest.replicate_seeds) -Expected $seeds -Label "Alert seeds"
    Assert-StringSequence -Actual @($manifest.model_families) -Expected $models -Label "Alert models"

    $capacities = @($manifest.review_capacities | ForEach-Object {
        Convert-ToFiniteDouble -Value $_ -Label "Alert review capacity"
    })
    Assert-Condition `
        -Condition ($capacities.Count -eq 2 -and [math]::Abs($capacities[0] - 0.1) -le 1e-14 -and [math]::Abs($capacities[1] - 0.2) -le 1e-14) `
        -Message "Alert review capacities do not match the frozen protocol"

    $manifestInputPaths = @($manifest.inputs | ForEach-Object { [string]$_.path })
    Assert-Condition -Condition ($manifestInputPaths.Count -eq 44) -Message "Alert manifest must bind 44 inputs"
    Assert-StringSet -Actual $manifestInputPaths -Expected $expectedAlertInputPaths -Label "Alert input paths"

    Assert-StringSet `
        -Actual @($manifest.outputs.PSObject.Properties.Name) `
        -Expected $alertOutputNames `
        -Label "Alert output manifest"
    Assert-StringSet `
        -Actual @($manifest.figures.PSObject.Properties.Name) `
        -Expected @("fig_01_alert_list_overlap.pdf", "fig_01_alert_list_overlap.png") `
        -Label "Alert figure manifest"

    $audit = $manifest.audit
    foreach ($check in @(
        @{ Name = "expected_analysis_cells"; Value = 108 },
        @{ Name = "observed_analysis_cells"; Value = 108 },
        @{ Name = "expected_metric_rows"; Value = 216 },
        @{ Name = "observed_metric_rows"; Value = 216 },
        @{ Name = "expected_score_reproduction_rows"; Value = 135 },
        @{ Name = "observed_score_reproduction_rows"; Value = 135 }
    )) {
        Assert-Condition `
            -Condition ([int]$audit.PSObject.Properties[$check.Name].Value -eq [int]$check.Value) `
            -Message "Alert audit count mismatch: $($check.Name)"
    }
    Assert-Condition -Condition ([bool]$audit.split_fingerprint_match) -Message "Alert split fingerprints do not match"
    Assert-Condition -Condition ([bool]$audit.all_metric_identities_passed) -Message "Alert metric identities did not pass"
    $maxAurocError = Convert-ToFiniteDouble -Value $audit.maximum_auroc_reproduction_error -Label "Maximum AUROC reproduction error"
    $maxAuprcError = Convert-ToFiniteDouble -Value $audit.maximum_auprc_reproduction_error -Label "Maximum AUPRC reproduction error"
    $maxTop10Error = Convert-ToFiniteDouble -Value $audit.maximum_top10_recall_reproduction_error -Label "Maximum Recall-at-10 reproduction error"
    Assert-Condition -Condition ($maxAurocError -le 0.001) -Message "Alert AUROC reproduction tolerance exceeded"
    Assert-Condition -Condition ($maxAuprcError -le 0.001) -Message "Alert AUPRC reproduction tolerance exceeded"
    Assert-Condition -Condition ($maxTop10Error -le 1e-12) -Message "Alert Recall-at-10 reproduction tolerance exceeded"

    $metrics = @(Assert-CsvRowCount -Path (Join-Path $ResultRoot "alert_overlap_metrics.csv") -Expected 216)
    [void](Assert-CsvRowCount -Path (Join-Path $ResultRoot "alert_overlap_summary.csv") -Expected 288)
    [void](Assert-CsvRowCount -Path (Join-Path $ResultRoot "alert_overlap_macro_by_seed.csv") -Expected 72)
    [void](Assert-CsvRowCount -Path (Join-Path $ResultRoot "alert_overlap_macro_summary.csv") -Expected 96)
    $scoreAudit = @(Assert-CsvRowCount -Path (Join-Path $ResultRoot "score_reproduction_audit.csv") -Expected 135)
    Assert-NoDuplicateRows `
        -Rows $metrics `
        -Columns @("dataset_key", "summary_level", "seed", "downstream_model", "review_capacity") `
        -Label "alert metric"
    foreach ($row in $metrics) {
        Assert-Condition `
            -Condition ([string]$row.split_strategy -ceq "learner_group_disjoint") `
            -Message "Alert metric contains a non-learner-disjoint split"
        foreach ($column in @(
            "equal_size_overlap",
            "jaccard_similarity",
            "chance_overlap_exact",
            "normalized_excess_overlap"
        )) {
            [void](Convert-ToFiniteDouble -Value $row.PSObject.Properties[$column].Value -Label "Alert $column")
        }
    }
    foreach ($row in $scoreAudit) {
        Assert-Condition `
            -Condition ([string]$row.test_group_fingerprint -ceq [string]$row.canonical_test_group_fingerprint) `
            -Message "Alert score-reproduction split fingerprint mismatch"
    }
}

function Assert-PipelineResults {
    param([Parameter(Mandatory = $true)][string]$ResultRoot)

    Assert-PlainDirectory -Path $ResultRoot -Label "pipeline-selection result directory"
    $manifestPath = Join-Path $ResultRoot "manifest.json"
    Assert-File -Path $manifestPath -Label "pipeline-selection manifest"
    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    Assert-Condition `
        -Condition ([string]$manifest.protocol_version -ceq "pipeline-selection-transfer-v1") `
        -Message "Unexpected pipeline-selection protocol version"
    Assert-Condition `
        -Condition ([string]$manifest.protocol_sha256 -ceq (Get-Sha256 -Path $pipelineProtocol)) `
        -Message "Pipeline-selection protocol hash mismatch"
    Assert-StringSequence -Actual @($manifest.datasets) -Expected $datasets -Label "Pipeline datasets"
    Assert-StringSequence -Actual @($manifest.seeds) -Expected $seeds -Label "Pipeline seeds"
    Assert-StringSequence -Actual @($manifest.summary_levels) -Expected $levels -Label "Pipeline levels"
    Assert-Condition -Condition ([int]$manifest.n_candidates -eq 12) -Message "Pipeline candidate count mismatch"
    Assert-Condition -Condition ([int]$manifest.cv_folds -eq 3) -Message "Pipeline CV-fold count mismatch"
    Assert-Condition -Condition ([int]$manifest.candidate_score_rows -eq 432) -Message "Pipeline score-row count mismatch"
    Assert-Condition -Condition ([int]$manifest.selection_rows -eq 36) -Message "Pipeline selection-row count mismatch"

    $manifestInputPaths = @($manifest.inputs | ForEach-Object { [string]$_.path })
    Assert-Condition -Condition ($manifestInputPaths.Count -eq 36) -Message "Pipeline manifest must bind 36 inputs"
    Assert-StringSet -Actual $manifestInputPaths -Expected $expectedSyntheticPaths -Label "Pipeline input paths"
    foreach ($entry in $manifest.inputs) {
        $inputPath = Resolve-RepositoryPath -Path ([string]$entry.path) -Label "Pipeline input"
        Assert-File -Path $inputPath -Label "pipeline input"
        Assert-Condition `
            -Condition ((Get-Item -LiteralPath $inputPath).Length -eq [long]$entry.size_bytes) `
            -Message "Pipeline input size mismatch: $inputPath"
        Assert-Condition `
            -Condition ((Get-Sha256 -Path $inputPath) -ceq [string]$entry.sha256) `
            -Message "Pipeline input hash mismatch: $inputPath"
    }
    Assert-StringSet `
        -Actual @($manifest.outputs.PSObject.Properties.Name) `
        -Expected $pipelineOutputNames `
        -Label "Pipeline output manifest"
    foreach ($name in $pipelineOutputNames) {
        $path = Join-Path $ResultRoot $name
        $expectedHash = [string]$manifest.outputs.PSObject.Properties[$name].Value
        Assert-Condition `
            -Condition ((Get-Sha256 -Path $path) -ceq $expectedHash) `
            -Message "Pipeline output hash mismatch: $path"
    }
    foreach ($name in $pipelineFigureNames) {
        $path = Join-Path $ResultRoot $name
        Assert-File -Path $path -Label "pipeline figure"
        Assert-Condition `
            -Condition ((Get-Item -LiteralPath $path).Length -gt 0) `
            -Message "Pipeline figure is empty: $path"
    }

    $grid = @(Assert-CsvRowCount -Path (Join-Path $ResultRoot "candidate_grid.csv") -Expected 12)
    $candidateRows = @(Assert-CsvRowCount -Path (Join-Path $ResultRoot "candidate_scores.csv") -Expected 432)
    $selectionRows = @(Assert-CsvRowCount -Path (Join-Path $ResultRoot "selection_metrics.csv") -Expected 36)
    $summaryRows = @(Assert-CsvRowCount -Path (Join-Path $ResultRoot "selection_summary.csv") -Expected 84)

    $protocol = Get-Content -LiteralPath $pipelineProtocol -Raw | ConvertFrom-Json
    $expectedCandidateIds = @($protocol.candidates | ForEach-Object { [string]$_.candidate_id })
    Assert-StringSequence `
        -Actual @($grid | Sort-Object { [int]$_.candidate_order } | ForEach-Object { [string]$_.candidate_id }) `
        -Expected $expectedCandidateIds `
        -Label "Pipeline candidate grid"
    Assert-NoDuplicateRows -Rows $candidateRows -Columns @("dataset_key", "seed", "summary_level", "candidate_id") -Label "candidate score"
    Assert-NoDuplicateRows -Rows $selectionRows -Columns @("dataset_key", "seed", "summary_level") -Label "selection"
    Assert-NoDuplicateRows -Rows $summaryRows -Columns @("dataset", "summary_level", "metric") -Label "selection summary"

    Assert-StringSet -Actual @($candidateRows | ForEach-Object { $_.dataset_key } | Select-Object -Unique) -Expected $datasets -Label "Candidate datasets"
    Assert-StringSet -Actual @($candidateRows | ForEach-Object { $_.summary_level } | Select-Object -Unique) -Expected $levels -Label "Candidate levels"
    Assert-StringSet -Actual @($candidateRows | ForEach-Object { $_.seed } | Select-Object -Unique) -Expected @("0", "1", "2") -Label "Candidate seeds"
    Assert-StringSet -Actual @($candidateRows | ForEach-Object { $_.candidate_id } | Select-Object -Unique) -Expected $expectedCandidateIds -Label "Candidate IDs"

    $protocolHash = Get-Sha256 -Path $pipelineProtocol
    foreach ($row in $candidateRows) {
        $layout = $datasetLayout[[string]$row.dataset_key]
        Assert-Condition -Condition ($null -ne $layout) -Message "Unknown pipeline dataset: $($row.dataset_key)"
        Assert-Condition -Condition ([string]$row.dataset_instance -ceq [string]$layout.Instance) -Message "Pipeline dataset-instance mismatch"
        Assert-Condition -Condition ([string]$row.dataset -ceq [string]$layout.Label) -Message "Pipeline dataset label mismatch"
        Assert-Condition -Condition ([string]$row.split_strategy -ceq "learner_group_disjoint") -Message "Pipeline contains a non-learner-disjoint split"
        Assert-Condition -Condition ([int]$row.cv_folds -eq 3) -Message "Pipeline row has the wrong CV-fold count"
        Assert-Condition -Condition ([string]$row.protocol_sha256 -ceq $protocolHash) -Message "Pipeline row protocol hash mismatch"
        foreach ($column in @(
            "synthetic_cv_auroc",
            "synthetic_cv_auroc_sd",
            "synthetic_cv_auprc",
            "real_holdout_auroc",
            "real_holdout_auprc"
        )) {
            $value = Convert-ToFiniteDouble -Value $row.PSObject.Properties[$column].Value -Label "Pipeline $column"
            if ($column -ne "synthetic_cv_auroc_sd") {
                Assert-Condition -Condition ($value -ge 0.0 -and $value -le 1.0) -Message "Pipeline $column is outside [0,1]"
            } else {
                Assert-Condition -Condition ($value -ge 0.0) -Message "Pipeline CV standard deviation is negative"
            }
        }
    }

    foreach ($dataset in $datasets) {
        foreach ($seed in $seeds) {
            foreach ($level in $levels) {
                $group = @($candidateRows | Where-Object {
                    [string]$_.dataset_key -ceq $dataset -and
                    [int]$_.seed -eq $seed -and
                    [string]$_.summary_level -ceq $level
                })
                Assert-Condition -Condition ($group.Count -eq 12) -Message "Incomplete candidate cell: $dataset seed=$seed level=$level"
                Assert-StringSet -Actual @($group | ForEach-Object { $_.candidate_id }) -Expected $expectedCandidateIds -Label "Candidate cell"
            }
        }
    }

    foreach ($row in $selectionRows) {
        foreach ($column in @("spearman_rank_correlation", "selection_regret", "top3_pipeline_agreement")) {
            [void](Convert-ToFiniteDouble -Value $row.PSObject.Properties[$column].Value -Label "Selection $column")
        }
        $regret = Convert-ToFiniteDouble -Value $row.selection_regret -Label "Selection regret"
        $overlapCount = [int]$row.top3_overlap_count
        $agreement = Convert-ToFiniteDouble -Value $row.top3_pipeline_agreement -Label "Top-three agreement"
        $selectedAuroc = Convert-ToFiniteDouble -Value $row.selected_real_auroc -Label "Selected real AUROC"
        $oracleAuroc = Convert-ToFiniteDouble -Value $row.oracle_real_auroc -Label "Oracle real AUROC"
        Assert-Condition -Condition ([int]$row.n_candidates -eq 12) -Message "Selection row candidate count mismatch"
        Assert-Condition -Condition ($regret -ge -1e-12) -Message "Selection regret is negative"
        Assert-Condition -Condition ($overlapCount -in @(0, 1, 2, 3)) -Message "Top-three overlap is outside its support"
        Assert-Condition -Condition ([math]::Abs($agreement - ($overlapCount / 3.0)) -le 1e-12) -Message "Top-three agreement identity failed"
        Assert-Condition -Condition ([math]::Abs($regret - ($oracleAuroc - $selectedAuroc)) -le 1e-12) -Message "Selection-regret identity failed"
    }

    $expectedSummaryMetrics = @(
        "spearman_rank_correlation",
        "selection_regret",
        "top3_pipeline_agreement",
        "real_rank_of_selected",
        "selected_family_matches_oracle",
        "selected_within_001_of_oracle",
        "candidate_real_auroc_spread"
    )
    Assert-StringSet `
        -Actual @($summaryRows | ForEach-Object { $_.metric } | Select-Object -Unique) `
        -Expected $expectedSummaryMetrics `
        -Label "Pipeline summary metrics"
    foreach ($row in $summaryRows) {
        Assert-Condition -Condition ([int]$row.n_replicates -eq 3) -Message "Pipeline summary must use three replicates"
        foreach ($column in @("mean", "sd", "minimum", "maximum")) {
            [void](Convert-ToFiniteDouble -Value $row.PSObject.Properties[$column].Value -Label "Pipeline summary $column")
        }
    }

    $rawMetrics = @(Import-Csv -LiteralPath $canonicalMetricsPath)
    foreach ($dataset in $datasets) {
        $instance = [string]$datasetLayout[$dataset].Instance
        foreach ($seed in $seeds) {
            $observedFingerprints = @(
                $candidateRows |
                    Where-Object { [string]$_.dataset_key -ceq $dataset -and [int]$_.seed -eq $seed } |
                    ForEach-Object { [string]$_.test_group_fingerprint } |
                    Select-Object -Unique
            )
            $canonicalRows = @($rawMetrics | Where-Object {
                [string]$_.dataset_instance -ceq $instance -and
                [int]$_.seed -eq $seed -and
                [string]$_.evaluation_status -ceq "ok"
            })
            $canonicalFingerprints = @(
                $canonicalRows |
                    ForEach-Object { [string]$_.test_group_fingerprint } |
                    Select-Object -Unique
            )
            Assert-Condition `
                -Condition ($observedFingerprints.Count -eq 1 -and $canonicalFingerprints.Count -eq 1) `
                -Message "Split fingerprint is not unique for $dataset seed=$seed"
            Assert-Condition `
                -Condition ($observedFingerprints[0] -ceq $canonicalFingerprints[0]) `
                -Message "Pipeline/main split fingerprint mismatch for $dataset seed=$seed"
            Assert-Condition `
                -Condition (-not ($canonicalRows | Where-Object { [string]$_.split_strategy -cne "learner_group_disjoint" })) `
                -Message "Canonical metrics contain a non-learner-disjoint split for $dataset seed=$seed"
        }
    }
}

foreach ($path in @($alertScript, $alertProtocol, $pipelineScript, $pipelineProtocol, $canonicalMetricsPath)) {
    Assert-File -Path $path -Label "development-refresh prerequisite"
}
Assert-PlainDirectory -Path $mainRootPath -Label "canonical main experiment"
Assert-PlainDirectory -Path $processedRoot -Label "processed-data directory"
foreach ($relativePath in $processedRelativePaths) {
    Assert-File -Path (Join-Path $processedRoot $relativePath) -Label "processed-data input"
}
foreach ($relativePath in $expectedSyntheticPaths) {
    Assert-File -Path (Resolve-RepositoryPath -Path $relativePath -Label "SUMMIT cohort") -Label "SUMMIT cohort"
}
foreach ($path in @($alertStage, $pipelineStage, $alertPrevious, $pipelinePrevious)) {
    if (Test-Path -LiteralPath $path) {
        throw "Refusing to overwrite an existing staging or backup path: $path"
    }
}
if ((Split-Path -Parent $alertStage) -cne (Split-Path -Parent $alertCanonical)) {
    throw "Alert staging and canonical directories must be siblings"
}
if ((Split-Path -Parent $pipelineStage) -cne (Split-Path -Parent $pipelineCanonical)) {
    throw "Pipeline staging and canonical directories must be siblings"
}

$env:PYTHONPATH = $repoRoot
$env:MPLBACKEND = "Agg"
$processedSnapshot = Get-FileSnapshot -Root $processedRoot -RelativePaths $processedRelativePaths

Write-Host "[1/6] Running alert-list overlap into $alertStage"
Invoke-Python -Arguments @(
    "-B", $alertScript,
    "--root", $mainRootPath,
    "--canonical-model-metrics", $canonicalMetricsPath,
    "--protocol", $alertProtocol,
    "--output-dir", $alertStage,
    "--datasets", "uci", "oulad", "mooc",
    "--levels", "S1", "S2", "S3", "S4",
    "--seeds", "0", "1", "2",
    "--models", "logistic", "mlp", "lightgbm"
)
Assert-SnapshotMatches -Expected $processedSnapshot -Root $processedRoot -Label "Processed input after alert-overlap"
Assert-AlertResults -ResultRoot $alertStage

Write-Host "[2/6] Running pipeline-selection transfer into $pipelineStage"
Invoke-Python -Arguments @(
    "-B", $pipelineScript,
    "--root", $mainRootPath,
    "--protocol", $pipelineProtocol,
    "--output-dir", $pipelineStage,
    "--datasets", "uci", "oulad", "mooc",
    "--seeds", "0", "1", "2",
    "--levels", "S1", "S2", "S3", "S4",
    "--cv-folds", "3"
)

Write-Host "[3/6] Rechecking both staged result sets and all bound inputs"
Assert-SnapshotMatches -Expected $processedSnapshot -Root $processedRoot -Label "Processed input after pipeline-selection"
Assert-AlertResults -ResultRoot $alertStage
Assert-PipelineResults -ResultRoot $pipelineStage
$alertStageSnapshot = Get-FileSnapshot -Root $alertStage -RelativePaths $alertArtifactNames
$pipelineStageSnapshot = Get-FileSnapshot -Root $pipelineStage -RelativePaths $pipelineArtifactNames

Write-Host "[4/6] Publishing validated result directories by sibling rename"
$alertBackedUp = $false
$pipelineBackedUp = $false
$alertPublished = $false
$pipelinePublished = $false
try {
    if (Test-Path -LiteralPath $alertCanonical) {
        Assert-PlainDirectory -Path $alertCanonical -Label "existing alert-overlap result directory"
        Move-Item -LiteralPath $alertCanonical -Destination $alertPrevious
        $alertBackedUp = $true
    }
    if (Test-Path -LiteralPath $pipelineCanonical) {
        Assert-PlainDirectory -Path $pipelineCanonical -Label "existing pipeline-selection result directory"
        Move-Item -LiteralPath $pipelineCanonical -Destination $pipelinePrevious
        $pipelineBackedUp = $true
    }

    Move-Item -LiteralPath $alertStage -Destination $alertCanonical
    $alertPublished = $true
    Move-Item -LiteralPath $pipelineStage -Destination $pipelineCanonical
    $pipelinePublished = $true

    Write-Host "[5/6] Repeating freshness, hash, row, and fingerprint checks after publication"
    Assert-SnapshotMatches -Expected $processedSnapshot -Root $processedRoot -Label "Processed input after publication"
    Assert-SnapshotMatches -Expected $alertStageSnapshot -Root $alertCanonical -Label "Published alert-overlap artifact"
    Assert-SnapshotMatches -Expected $pipelineStageSnapshot -Root $pipelineCanonical -Label "Published pipeline-selection artifact"
    Assert-AlertResults -ResultRoot $alertCanonical
    Assert-PipelineResults -ResultRoot $pipelineCanonical
} catch {
    $publicationFailure = $_
    Write-Warning "Publication or post-publication verification failed; restoring prior canonical directories."

    if ($pipelinePublished -and (Test-Path -LiteralPath $pipelineCanonical) -and -not (Test-Path -LiteralPath $pipelineStage)) {
        Move-Item -LiteralPath $pipelineCanonical -Destination $pipelineStage
        $pipelinePublished = $false
    }
    if ($pipelineBackedUp -and (Test-Path -LiteralPath $pipelinePrevious) -and -not (Test-Path -LiteralPath $pipelineCanonical)) {
        Move-Item -LiteralPath $pipelinePrevious -Destination $pipelineCanonical
        $pipelineBackedUp = $false
    }
    if ($alertPublished -and (Test-Path -LiteralPath $alertCanonical) -and -not (Test-Path -LiteralPath $alertStage)) {
        Move-Item -LiteralPath $alertCanonical -Destination $alertStage
        $alertPublished = $false
    }
    if ($alertBackedUp -and (Test-Path -LiteralPath $alertPrevious) -and -not (Test-Path -LiteralPath $alertCanonical)) {
        Move-Item -LiteralPath $alertPrevious -Destination $alertCanonical
        $alertBackedUp = $false
    }
    throw $publicationFailure
}

Write-Host "[6/6] Development refresh passed. Manuscript artifacts were not changed."
Write-Host "Published alert-overlap results: $alertCanonical"
Write-Host "Published pipeline-selection results: $pipelineCanonical"
if ($alertBackedUp) {
    Write-Host "Retained previous alert-overlap results: $alertPrevious"
}
if ($pipelineBackedUp) {
    Write-Host "Retained previous pipeline-selection results: $pipelinePrevious"
}
Write-Host "No previous backup was deleted. Rebuild figures and the manuscript explicitly after reviewing these results."
