# Search Space Diagnostics Studio v1.0.0 - Windows

Repository:

```text
https://github.com/qianchuyan409019/search-space-diagnostics-studio
```

## Requirements

- Windows 10 or 11
- Python 3.10+
- PowerShell 5+

## Install

From the project or package root:

```powershell
powershell -ExecutionPolicy Bypass -File .\platform_packages\SearchSpaceDiagnosticsStudio-v1.0.0-Windows\install_windows.ps1
```

If this folder has been copied to a release package root:

```powershell
powershell -ExecutionPolicy Bypass -File .\install_windows.ps1
```

## Start

```bat
start_windows.bat
```

or:

```powershell
powershell -ExecutionPolicy Bypass -File .\start_windows.ps1
```

## Notes

- The installer creates `.venv`.
- Runtime projects are stored under `data/projects/`.
- Do not commit private project data to GitHub.
