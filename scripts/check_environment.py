from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements.txt"

REQUIRED_MODULES = {
    "streamlit": "streamlit",
    "pandas": "pandas",
    "numpy": "numpy",
    "scikit-learn": "sklearn",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "plotly": "plotly",
    "openpyxl": "openpyxl",
    "joblib": "joblib",
    "jinja2": "jinja2",
}

ADVANCED_MODULES = {
    "shap": "shap",
    "optuna": "optuna",
    "SALib": "SALib",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
}

OPTIONAL_MODULES = {
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Check or install the local Python environment.")
    parser.add_argument("--install", action="store_true", help="Install missing required dependencies.")
    parser.add_argument("--optional", action="store_true", help="Also report optional advanced diagnostics packages.")
    args = parser.parse_args()

    print(f"Python: {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        print("ERROR: Python 3.10+ is required.")
        return 1

    missing = report("Required dependencies", REQUIRED_MODULES)
    advanced_missing = report("Advanced dependencies", ADVANCED_MODULES)
    if (missing or advanced_missing) and args.install:
        print("Installing dependencies from requirements.txt ...")
        code = subprocess.call([sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS)], cwd=str(ROOT))
        if code != 0:
            return code
        missing = report("Required dependencies after install", REQUIRED_MODULES)
        advanced_missing = report("Advanced dependencies after install", ADVANCED_MODULES)

    if args.optional:
        report("Optional dependencies", OPTIONAL_MODULES)

    if missing:
        print("Missing required packages remain. Run: python scripts/check_environment.py --install")
        return 1
    if advanced_missing:
        print("Advanced packages missing:", ", ".join(advanced_missing))
    print("Environment is ready.")
    return 0


def report(title: str, modules: dict[str, str]) -> list[str]:
    print(f"\n{title}")
    print("-" * len(title))
    missing = []
    for package_name, module_name in modules.items():
        ok = importlib.util.find_spec(module_name) is not None
        print(f"{package_name:14} {'OK' if ok else 'MISSING'}")
        if not ok:
            missing.append(package_name)
    return missing


if __name__ == "__main__":
    raise SystemExit(main())
