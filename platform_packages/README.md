# Platform Packages / 平台封装

This directory contains three platform-specific wrappers for the same open-source codebase.

本目录将同一套开源源码按平台封装成三个入口版本。

## Packages / 封装版本

```text
SearchSpaceDiagnosticsStudio-v1.0.0-Windows/
SearchSpaceDiagnosticsStudio-v1.0.0-macOS/
SearchSpaceDiagnosticsStudio-v1.0.0-Linux/
```

Each package contains:

- platform-specific install script
- platform-specific start script
- platform-specific README

The wrappers can be used in place, or copied into a generated release bundle.

To generate full platform release folders and archives:

```bash
python scripts/create_platform_packages.py --version v1.0.0
```

Outputs are written to `dist/`, which is ignored by Git.
