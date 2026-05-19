from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "requirements.txt"
APP = ROOT / "app.py"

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Check environment and launch Search Space Diagnostics Studio.")
    parser.add_argument("--no-install", action="store_true", help="Only check dependencies; do not install missing packages.")
    parser.add_argument("--check-only", action="store_true", help="Check environment and exit without launching Streamlit.")
    parser.add_argument("--port", type=int, default=None, help="Optional Streamlit server port.")
    args = parser.parse_args()

    if sys.version_info < (3, 10):
        print("Python 3.10+ is required. Current:", sys.version.split()[0])
        return 1

    report_dependency_status("Base dependencies", REQUIRED_MODULES)
    report_dependency_status("Advanced dependencies", ADVANCED_MODULES)
    missing = missing_required_modules(include_advanced=True)
    if missing:
        print("Missing packages:", ", ".join(missing))
        if args.no_install:
            print("Run: python -m pip install -r requirements.txt")
            return 1
        if not REQUIREMENTS.exists():
            print(f"Cannot find {REQUIREMENTS}")
            return 1
        print("Installing missing dependencies from requirements.txt ...")
        code = subprocess.call([sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS)], cwd=str(ROOT))
        if code != 0:
            print("Dependency installation failed.")
            return code

    missing_after_install = missing_required_modules(include_advanced=True)
    if missing_after_install:
        print("Dependencies are still missing:", ", ".join(missing_after_install))
        return 1

    print("Environment check passed.")
    if args.check_only:
        return 0

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP),
        "--browser.gatherUsageStats",
        "false",
        "--client.toolbarMode",
        "minimal",
    ]
    if args.port is not None:
        command.extend(["--server.port", str(args.port)])
    return subprocess.call(command, cwd=str(ROOT))


def missing_required_modules(include_advanced: bool = False) -> list[str]:
    missing: list[str] = []
    modules = dict(REQUIRED_MODULES)
    if include_advanced:
        modules.update(ADVANCED_MODULES)
    for package_name, module_name in modules.items():
        if importlib.util.find_spec(module_name) is None:
            missing.append(package_name)
    return missing


def report_dependency_status(title: str, modules: dict[str, str]) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    for package_name, module_name in modules.items():
        available = importlib.util.find_spec(module_name) is not None
        print(f"{package_name:12} {'available' if available else 'missing'}")


if __name__ == "__main__":
    raise SystemExit(main())
