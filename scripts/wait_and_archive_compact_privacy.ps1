param(
    [Parameter(Mandatory = $true)]
    [int]$FinalizerPid
)

$ErrorActionPreference = "Stop"
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$outputsRoot = [System.IO.Path]::GetFullPath((Join-Path $repoRoot "outputs"))
$privacyStage = [System.IO.Path]::GetFullPath(
    (Join-Path $outputsRoot ".privacy_compact.incomplete")
)
$finalizerLog = "C:\Users\Administrator\AppData\Local\Temp\compact_privacy_finalize_20260824.stdout.log"
$archiveRoot = [System.IO.Path]::GetFullPath(
    "C:\Users\Administrator\AppData\Local\Temp\compact_privacy_source_20260824"
)

$finalizer = Get-Process -Id $FinalizerPid -ErrorAction SilentlyContinue
if ($null -ne $finalizer) {
    Wait-Process -Id $FinalizerPid
}

$published = (
    (Test-Path -LiteralPath $finalizerLog -PathType Leaf) -and
    (Select-String `
        -LiteralPath $finalizerLog `
        -SimpleMatch "[COMPLETE] compact-S4 privacy result audited and published" `
        -Quiet)
)
if (-not $published) {
    throw "Privacy publication did not complete; staging was retained for diagnosis."
}

$expected = @(
    "uci_summary_grid",
    "oulad_summary_grid",
    "mooc_summary_grid",
    "uci_s4_raw_references",
    "oulad_s4_raw_references",
    "mooc_s4_raw_references"
)
$mainRoot = Join-Path $outputsRoot "main"
$missing = @($expected | Where-Object { -not (Test-Path -LiteralPath (Join-Path $mainRoot $_) -PathType Container) })
if ($missing.Count -gt 0) {
    throw "Published privacy root is incomplete; staging was retained. Missing: $($missing -join ', ')"
}

$insideOutputs = $privacyStage.StartsWith(
    $outputsRoot + [System.IO.Path]::DirectorySeparatorChar,
    [System.StringComparison]::OrdinalIgnoreCase
)
$tempParent = [System.IO.Path]::GetFullPath("C:\Users\Administrator\AppData\Local\Temp")
$insideTemp = $archiveRoot.StartsWith(
    $tempParent + [System.IO.Path]::DirectorySeparatorChar,
    [System.StringComparison]::OrdinalIgnoreCase
)
if (-not $insideOutputs -or -not $insideTemp) {
    throw "Refusing to move an unverified staging or archive path."
}
if (-not (Test-Path -LiteralPath $privacyStage -PathType Container)) {
    throw "Expected privacy staging is missing: $privacyStage"
}
if (Test-Path -LiteralPath $archiveRoot) {
    throw "Privacy archive destination already exists: $archiveRoot"
}

Move-Item -LiteralPath $privacyStage -Destination $archiveRoot
Write-Output "[COMPLETE] privacy staging archived at $archiveRoot"
