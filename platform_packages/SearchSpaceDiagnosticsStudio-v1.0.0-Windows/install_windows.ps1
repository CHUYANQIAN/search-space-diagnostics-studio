$ErrorActionPreference = "Stop"

function Find-RepoRoot {
  $dir = Split-Path -Parent $MyInvocation.MyCommand.Path
  while ($dir -and -not (Test-Path (Join-Path $dir "run_app.py"))) {
    $parent = Split-Path -Parent $dir
    if ($parent -eq $dir) { break }
    $dir = $parent
  }
  if (-not (Test-Path (Join-Path $dir "run_app.py"))) {
    throw "Cannot find run_app.py. Run this script from the project tree or release package."
  }
  return $dir
}

$Root = Find-RepoRoot
Set-Location $Root

python - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit("Python 3.10+ is required.")
print("Python", sys.version.split()[0])
PY

if (-not (Test-Path ".venv")) {
  python -m venv .venv
}

.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_app.py --check-only --no-install

Write-Host ""
Write-Host "Windows setup completed."
Write-Host "Start with: .\platform_packages\SearchSpaceDiagnosticsStudio-v1.0.0-Windows\start_windows.bat"
