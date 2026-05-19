# Contributing To Search Space Diagnostics Studio

Thank you for considering a contribution.

## Development Setup

```bash
git clone https://github.com/qianchuyan409019/search-space-diagnostics-studio
cd search_space_diagnostics_studio
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_app.py --check-only
```

## Local Checks

```bash
python -m compileall app.py core diagnostics interpretation visualizations scripts run_app.py
python run_app.py --check-only --no-install
```

## Contribution Areas

- diagnostics methods
- plugin templates
- visualization plugins
- documentation
- sample datasets
- tests and smoke checks
- UI usability and bilingual copy

## Plugin Contributions

Plugin examples and templates live in:

```text
plugins/
templates/plugins/
```

If you contribute a plugin, include:

- clear name
- supported task type
- dependency notes
- expected inputs and outputs
- safe failure behavior

## Pull Request Guidelines

- Keep changes focused.
- Do not commit runtime project data under `data/projects/`.
- Do not commit `.venv`, logs, generated outputs, or private datasets.
- Update README or docs when behavior changes.
- Explain any new dependency.

## Security

This project supports local Python plugins and custom fitness functions. Never submit plugins that execute hidden network calls, destructive filesystem operations, or credential access.
