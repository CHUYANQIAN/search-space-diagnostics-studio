#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SCRIPT_DIR"
while [[ "$ROOT" != "/" && ! -f "$ROOT/run_app.py" ]]; do
  ROOT="$(dirname "$ROOT")"
done

if [[ ! -f "$ROOT/run_app.py" ]]; then
  echo "Cannot find run_app.py. Run this script from the project tree or release package."
  exit 1
fi

cd "$ROOT"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3.10+ is required. Debian/Ubuntu: sudo apt install python3 python3-venv python3-pip"
  exit 1
fi

python3 - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit("Python 3.10+ is required.")
print("Python", sys.version.split()[0])
PY

if [[ ! -d ".venv" ]]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_app.py --check-only --no-install

echo
echo "Linux setup completed."
echo "Start with: ./platform_packages/SearchSpaceDiagnosticsStudio-v1.0.0-Linux/start_linux.sh"
