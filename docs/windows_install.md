# Windows Setup / Windows 安装

## Quick Start

```powershell
git clone https://github.com/qianchuyan409019/search-space-diagnostics-studio
cd search-space-diagnostics-studio
python run_app.py --check-only
python run_app.py
```

You can also use:

```bat
start.bat
```

## Platform Package

Windows-specific wrapper:

```text
platform_packages/SearchSpaceDiagnosticsStudio-v1.0.0-Windows/
```

Install with:

```powershell
powershell -ExecutionPolicy Bypass -File .\platform_packages\SearchSpaceDiagnosticsStudio-v1.0.0-Windows\install_windows.ps1
```

Start with:

```bat
platform_packages\SearchSpaceDiagnosticsStudio-v1.0.0-Windows\start_windows.bat
```

## Requirements

- Windows 10 or 11
- Python 3.10+
- pip

## Notes

- The installer creates `.venv`.
- Runtime projects are stored under `data/projects/`.
- Runtime data is ignored by Git.
