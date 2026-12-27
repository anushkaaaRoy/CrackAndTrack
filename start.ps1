$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { python -m venv .venv }
& .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$PSScriptRoot\backend'; ..\.venv\Scripts\Activate.ps1; uvicorn app.main:app --reload --port 8000"
Set-Location frontend
if (-not (Test-Path node_modules)) { npm install }
npm run dev
