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

if (Test-Path ".venv\Scripts\python.exe") {
  .\.venv\Scripts\python.exe run_app.py
} else {
  python run_app.py
}
