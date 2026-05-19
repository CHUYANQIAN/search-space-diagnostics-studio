# GitHub Open Source Release Guide / GitHub 开源发布指南

## Recommended Repository Settings

- Visibility: Public
- License: MIT
- Default branch: `main`
- Enable Issues
- Enable Discussions if you want community Q&A
- Enable GitHub Actions

## Suggested First Release

Tag:

```text
v1.0.0
```

Release title:

```text
Search Space Diagnostics Studio v1.0.0
```

Release notes:

```markdown
Initial open-source release.

Highlights:
- Trial Data Diagnostics
- Custom Fitness Sampling
- Raw Dataset Search Profiler
- Data Quality Module
- Model-level and Hyperparameter-level diagnosis
- Plugin Center
- Rule-based Interpretation Engine
- Markdown / HTML / JSON report export
- macOS, Linux, and Windows launch scripts
- Separate platform package wrappers under `platform_packages/`
```

## Platform Packages

Generate release folders and zip archives:

```bash
python scripts/create_platform_packages.py --version v1.0.0
```

Expected package names:

```text
SearchSpaceDiagnosticsStudio-v1.0.0-Windows.zip
SearchSpaceDiagnosticsStudio-v1.0.0-macOS.zip
SearchSpaceDiagnosticsStudio-v1.0.0-Linux.zip
```

## Files To Keep In Git

Keep:

- source code
- `data/sample_data/`
- `templates/plugins/`
- sample plugins
- docs
- `.github/`
- `.gitkeep` files

Do not commit:

- `data/projects/` runtime projects
- `data/uploads/`
- `outputs/`
- `.venv/`
- logs
- cache folders

The current `.gitignore` is already configured for these runtime artifacts.

## Before Publishing Checklist

- Run `python run_app.py --check-only --no-install`
- Run `python -m compileall app.py core diagnostics interpretation visualizations scripts run_app.py`
- Start the app once with `python run_app.py`
- Confirm sample data can complete diagnosis
- Confirm README screenshots or examples are current if you add images
- Repository URL is configured as `https://github.com/qianchuyan409019/search-space-diagnostics-studio`

## Maintainer Details To Decide

- Confirm GitHub Discussions are enabled if you want community Q&A
- Confirm GitHub Security Advisories are enabled
- Add optional release screenshots if desired
- Review `docs/open_source_audit.md`
