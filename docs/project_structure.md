# Project Structure / 项目结构

```text
search_space_diagnostics_studio/
  app.py
  run_app.py
  requirements.txt
  requirements-optional.txt
  README.md
  LICENSE
  core/
  diagnostics/
  interpretation/
  visualizations/
  plugins/
  platform_packages/
  templates/plugins/
  data/sample_data/
  data/projects/
  outputs/
  scripts/
  docs/
  .github/
```

## Key Directories

### core/

Project management, data loading, preprocessing, data quality, raw dataset profiling, plugin infrastructure, report generation, task state, sampling, and metric/model registries.

### diagnostics/

Search-space diagnostics: importance, interactions, problem-type detection, layered model/hyperparameter diagnosis, budget advice, and confidence estimation.

### interpretation/

Rule-based chart and result interpretation engine.

### visualizations/

Plotly and matplotlib chart helpers.

### plugins/

Global plugin directory. Sample plugins are included here.

### platform_packages/

Separate Windows, macOS, and Linux release wrappers for v1.0.0.

### templates/plugins/

Downloadable plugin templates shown in Plugin Center.

### data/sample_data/

Small sample dataset and sample objective function for demos.

### data/projects/

Runtime project data. Ignored by Git except `.gitkeep`.

### outputs/

Runtime global outputs/logs. Ignored by Git except `.gitkeep`.

### docs/

Human-readable install guides, option reference, release guide, and architecture notes.
