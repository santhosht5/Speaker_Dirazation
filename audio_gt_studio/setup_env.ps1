<#
.SYNOPSIS
    Create a dedicated Python 3.12 virtual environment and install dependencies for Audio GT Studio.
#>
param(
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment in .venv..." -ForegroundColor Cyan
    & $PythonExe -m venv .venv
}

$VenvPy = ".\.venv\Scripts\python.exe"
& $VenvPy -m pip install --upgrade pip
& $VenvPy -m pip install -r requirements.txt

Write-Host "Setup complete. Launch the app with: .\run_app.ps1" -ForegroundColor Green
