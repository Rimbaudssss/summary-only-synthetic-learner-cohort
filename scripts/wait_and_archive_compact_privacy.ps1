param(
    [Parameter(Mandatory = $true)]
    [int]$FinalizerPid
)

$ErrorActionPreference = "Stop"
throw (
    "This helper is retired: compact privacy completion now produces an unpublished " +
    "six-phase staging tree. Complete and publish the full nine-phase experiment with " +
    "scripts/run_tabddpm_reference_local.ps1 before archiving source artifacts."
)
