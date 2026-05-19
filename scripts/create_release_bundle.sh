#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

VERSION="${1:-v1.0.0}"
python scripts/create_platform_packages.py --version "${VERSION}"
