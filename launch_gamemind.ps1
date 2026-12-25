# Offline launcher for GameMind: Last Charge (FastAPI backend + Next.js Mission Control UI)
$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$VenvPython = Join-Path $ScriptDir ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment not found at $VenvPython. Run: python -m venv .venv && .\.venv\Scripts\python.exe -m pip install -r requirements.lock"
}

& $VenvPython -m gamemind @args
