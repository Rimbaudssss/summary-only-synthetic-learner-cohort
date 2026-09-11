$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskPython = (Get-Command python -ErrorAction Stop).Source
Set-Location -LiteralPath $taskRoot

& $taskPython -B scripts/run_whitebox_attacks.py --resume
if ($LASTEXITCODE -ne 0) { throw 'White-box refit/evaluation failed; publication was not updated.' }
& $taskPython -B scripts/audit_whitebox_attacks.py
if ($LASTEXITCODE -ne 0) { throw 'White-box audit failed; publication was not updated.' }
& $taskPython -B scripts/build_privacy_supplement.py
if ($LASTEXITCODE -ne 0) { throw 'Privacy figure build failed.' }

$taskBuild = Join-Path $taskRoot '.venv/privacy-latex-build'
New-Item -ItemType Directory -Force -Path $taskBuild | Out-Null
Push-Location (Join-Path $taskRoot 'paper/lak2027/official_template')
try {
    & pdflatex -interaction=nonstopmode -halt-on-error -jobname=privacy_appendix "-output-directory=$taskBuild" supplement.tex
    if ($LASTEXITCODE -ne 0) { throw 'Supplement first LaTeX pass failed.' }
    & pdflatex -interaction=nonstopmode -halt-on-error -jobname=privacy_appendix "-output-directory=$taskBuild" supplement.tex
    if ($LASTEXITCODE -ne 0) { throw 'Supplement second LaTeX pass failed.' }
} finally {
    Pop-Location
}
Copy-Item -LiteralPath (Join-Path $taskBuild 'privacy_appendix.pdf') -Destination (Join-Path $taskRoot 'paper/lak2027/draft/figures/supplement.pdf') -Force
Write-Output 'WHITEBOX AND PRIVACY APPENDIX COMPLETE'
