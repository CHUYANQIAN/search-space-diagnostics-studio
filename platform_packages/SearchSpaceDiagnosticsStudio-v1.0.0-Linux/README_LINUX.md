# Search Space Diagnostics Studio v1.0.0 - Linux

Repository:

```text
https://github.com/qianchuyan409019/search-space-diagnostics-studio
```

## Requirements

- Python 3.10+
- python3-venv
- pip

Debian / Ubuntu:

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip
```

## Install

From the project or package root:

```bash
chmod +x platform_packages/SearchSpaceDiagnosticsStudio-v1.0.0-Linux/install_linux.sh
./platform_packages/SearchSpaceDiagnosticsStudio-v1.0.0-Linux/install_linux.sh
```

If this folder has been copied to a release package root:

```bash
chmod +x install_linux.sh start_linux.sh
./install_linux.sh
```

## Start

```bash
./platform_packages/SearchSpaceDiagnosticsStudio-v1.0.0-Linux/start_linux.sh
```

For remote/headless servers:

```bash
python run_app.py --port 8501
```
