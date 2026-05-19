#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3.10+ is required. Install python3 and python3-venv with your package manager."
  exit 1
fi

python3 run_app.py
