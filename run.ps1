# Start the Challenge Concierge on http://127.0.0.1:8000
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".venv")) {
    python -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements.txt
}
if (Test-Path ".env") {
    Get-Content .env | Where-Object { $_ -match '^\s*([A-Z_]+)\s*=\s*([^#]*)' } | ForEach-Object {
        $v = $Matches[2].Trim(); if ($v) { Set-Item -Path "env:$($Matches[1])" -Value $v }
    }
}
.\.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
