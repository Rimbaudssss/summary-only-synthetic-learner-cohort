param(
    [Parameter(Mandatory = $true)]
    [int]$DriverPid,
    [string]$Python = "python",
    [int]$OracleEpochs = 300
)

$ErrorActionPreference = "Stop"
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
Set-Location -LiteralPath $repoRoot

$privacyStage = [System.IO.Path]::GetFullPath(
    (Join-Path $repoRoot "outputs\.privacy_compact.incomplete")
)
$driverLog = Join-Path $privacyStage "logs\driver.stdout.log"

$driver = Get-Process -Id $DriverPid -ErrorAction SilentlyContinue
if ($null -ne $driver) {
    Wait-Process -Id $DriverPid
}

if (-not (Test-Path -LiteralPath $driverLog -PathType Leaf)) {
    throw "Privacy driver log is missing: $driverLog"
}
$completed = Select-String `
    -LiteralPath $driverLog `
    -SimpleMatch "[COMPLETE] all compact-S4 privacy phases finished successfully" `
    -Quiet
if (-not $completed) {
    throw "Privacy driver exited without the success sentinel; canonical main was not changed."
}

& $Python scripts/finalize_privacy_main.py --oracle-epochs "$OracleEpochs"
if ($LASTEXITCODE -ne 0) {
    throw "Privacy finalizer failed with exit code $LASTEXITCODE; canonical rollback rules were preserved."
}

Write-Output "[COMPLETE] compact-S4 privacy phases audited and staged"
Write-Output "[NEXT] run scripts/run_tabddpm_reference_local.ps1 to complete, audit, and publish the full nine-phase main result"
