<#
.SYNOPSIS
    Launch Audio GT Studio Streamlit app.
#>
param(
    [int]$Port = 8502,
    [switch]$Headless,
    [string]$PythonPath = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if ($PythonPath -and (Test-Path $PythonPath)) {
    $Python = $PythonPath
} elseif (Test-Path (Join-Path $Root ".venv\Scripts\python.exe")) {
    $Python = Join-Path $Root ".venv\Scripts\python.exe"
} else {
    $Python = "python"
}

$argsList = @("-m", "streamlit", "run", "app.py", "--server.port", "$Port")
if ($Headless) {
    $argsList += "--server.headless=true"
}

Write-Host "Starting Audio GT Studio on http://127.0.0.1:$Port using $Python" -ForegroundColor Cyan
& $Python @argsList
