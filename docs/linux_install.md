# Linux Setup / Linux 安装

## Quick Start

```bash
git clone https://github.com/qianchuyan409019/search-space-diagnostics-studio
cd search_space_diagnostics_studio
chmod +x scripts/install_linux.sh start_linux.sh start.sh
./scripts/install_linux.sh
./start_linux.sh
```

## Debian / Ubuntu Prerequisites

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip
```

## Fedora Prerequisites

```bash
sudo dnf install python3 python3-pip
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

## Headless Server

```bash
python run_app.py --port 8501
```

Then open:

```text
http://localhost:8501
```

## Notes

- Full dependencies include SHAP, Optuna, SALib, XGBoost, LightGBM, and CatBoost.
- Some Linux distributions may require build tools for scientific Python wheels.
- The app stores runtime projects under `data/projects/`, which is ignored by Git by default.
