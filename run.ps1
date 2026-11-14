# Dry-Bin Guard: Windows PowerShell wrapper around tasks.py
#   .\run.ps1 setup | test | export | demo | report | doctor | all
#   .\run.ps1 triage --images DIR --labels CSV --taxonomy taxonomies\wet_dry.json
# If scripts are blocked:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
$py = $null
if (Test-Path ".venv\Scripts\python.exe") { $py = @(".venv\Scripts\python.exe") }
elseif (Get-Command py -ErrorAction SilentlyContinue) { $py = @("py", "-3") }
elseif (Get-Command python -ErrorAction SilentlyContinue) { $py = @("python") }
else {
    Write-Host "Python not found - installing Python 3.12 with winget..."
    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    Write-Host "Close and reopen PowerShell, then run .\run.ps1 setup again."
    exit 1
}
if ($args.Count -eq 0) { $rest = @("all") } else { $rest = $args }
$exe = $py[0]
$pre = @()
if ($py.Count -gt 1) { $pre = $py[1..($py.Count - 1)] }
& $exe @pre tasks.py @rest
exit $LASTEXITCODE
