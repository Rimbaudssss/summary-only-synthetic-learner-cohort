$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskPython = (Get-Command python -ErrorAction Stop).Source
Set-Location -LiteralPath $taskRoot

& $taskPython -B scripts/run_whitebox_attacks.py --resume
if ($LASTEXITCODE -ne 0) { throw 'White-box refit/evaluation failed; publication was not updated.' }
& $taskPython -B scripts/audit_whitebox_attacks.py
if ($LASTEXITCODE -ne 0) { throw 'White-box audit failed; publication was not updated.' }
& $taskPython -B scripts/build_privacy_supplement.py
if ($LASTEXITCODE -ne 0) { throw 'Privacy table build failed.' }

Write-Output 'WHITEBOX EVALUATION, AUDIT AND PRIVACY TABLES COMPLETE'
