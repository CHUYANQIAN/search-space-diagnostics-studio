# Open Source Readiness Audit / 开源发布检查

Repository:

```text
https://github.com/qianchuyan409019/search-space-diagnostics-studio
```

Release:

```text
v1.0.0
```

## Completed

- LICENSE is MIT and attributed to 钱楚琰 (CHUYAN QIAN).
- `pyproject.toml` version is `1.0.0`.
- `CITATION.cff` uses QIAN / CHUYAN as the primary author.
- `SECURITY.md` recommends GitHub Security Advisories, Issues, and optional Discussions.
- `.gitignore` excludes runtime data, checkpoints, logs, caches, virtual environments, and release `dist/`.
- `requirements.txt` contains the full install set.
- `requirements-optional.txt` contains advanced ML/diagnostics dependencies.
- README installation instructions include Windows, macOS, and Linux.
- Sample datasets are synthetic and contain no personal information.
- Plugin templates are included under `templates/plugins/`.
- Sample plugins are included under `plugins/`.
- No hardcoded local machine paths were found in tracked source/docs.
- No direct email contact is prominently exposed.
- Platform wrappers are separated under `platform_packages/`.
- Generated release archives are created under `dist/` and ignored by Git.

## Verification Commands

```bash
python -m compileall app.py core diagnostics interpretation visualizations scripts run_app.py
python run_app.py --check-only --no-install
python scripts/create_platform_packages.py --version v1.0.0
```

## Notes

- `data/projects/` is ignored by Git and should not be manually uploaded.
- `outputs/` and `logs/` are ignored except `.gitkeep`.
- `dist/` is ignored because release archives are generated artifacts.
