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
if [[ -x ".venv/bin/python" ]]; then
  .venv/bin/python run_app.py
else
  python3 run_app.py
fi
