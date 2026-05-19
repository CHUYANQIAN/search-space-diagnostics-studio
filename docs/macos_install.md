# macOS Setup / macOS 安装

## Quick Start

```bash
git clone https://github.com/qianchuyan409019/search-space-diagnostics-studio
cd search_space_diagnostics_studio
chmod +x scripts/install_macos.sh start_macos.command start.sh
./scripts/install_macos.sh
./start_macos.command
```

If macOS blocks the `.command` file, right-click it, choose Open, then confirm.

## Requirements

- macOS 12+
- Python 3.10+
- pip

Recommended Python install:

```bash
brew install python
```

## Manual Run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_app.py --check-only
python run_app.py
```

## Notes

- `scripts/install_macos.sh` creates `.venv`.
- `start_macos.command` launches the app through `run_app.py`.
- Full dependencies include SHAP, Optuna, SALib, XGBoost, LightGBM, and CatBoost.
- If installation of heavy ML packages fails, try upgrading pip first.
