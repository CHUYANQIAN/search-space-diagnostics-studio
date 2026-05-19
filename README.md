# Search Space Diagnostics Studio

中文名：搜索空间诊断工作台

[![CI](https://github.com/qianchuyan409019/search-space-diagnostics-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/qianchuyan409019/search-space-diagnostics-studio/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-v1.0.0-blue.svg)](https://github.com/qianchuyan409019/search-space-diagnostics-studio/releases/tag/v1.0.0)

Repository: https://github.com/qianchuyan409019/search-space-diagnostics-studio

Search Space Diagnostics Studio is a local Streamlit application for diagnosing optimization problems, hyperparameter search spaces, and low-cost model profiling experiments. It estimates which parameters, model families, and hyperparameters are worth searching further. It does not guarantee the best parameter values.

搜索空间诊断工作台是一个本地 Streamlit 工具，用于诊断优化问题、超参数搜索空间和低成本模型探测实验。系统估计“哪些参数、模型族、超参数更值得继续搜索”，但不保证找到最佳参数。

## Installation / 安装

Base and full dependencies are listed in `requirements.txt`.

```bash
cd search_space_diagnostics_studio
pip install -r requirements.txt
```

Advanced packages are also listed separately for reference:

```bash
pip install -r requirements-optional.txt
```

Environment check:

```bash
python run_app.py --check-only
python scripts/check_environment.py --install
```

`run_app.py --check-only` reports:

- shap available / missing
- optuna available / missing
- SALib available / missing
- xgboost available / missing
- lightgbm available / missing
- catboost available / missing

## Run / 运行

```bash
streamlit run app.py
```

Recommended launcher:

```bash
python run_app.py
```

Use a custom port:

```bash
python run_app.py --port 8502
```

Platform-specific setup:

- Windows: see `docs/windows_install.md`, or run `start.bat`
- macOS: see `docs/macos_install.md`, or run `./scripts/install_macos.sh` then `./start_macos.command`
- Linux: see `docs/linux_install.md`, or run `./scripts/install_linux.sh` then `./start_linux.sh`

Platform package wrappers:

- `platform_packages/SearchSpaceDiagnosticsStudio-v1.0.0-Windows/`
- `platform_packages/SearchSpaceDiagnosticsStudio-v1.0.0-macOS/`
- `platform_packages/SearchSpaceDiagnosticsStudio-v1.0.0-Linux/`

Generate clean platform release archives:

```bash
python scripts/create_platform_packages.py --version v1.0.0
```

Beginner option guide:

- `docs/system_option_reference.md`
- The app sidebar and each page include beginner-friendly help panels.

Open-source release guide:

- `docs/github_release_guide.md`
- `docs/project_structure.md`

## Main Modes / 主要模式

The Problem Input page is mutually exclusive. Choose one major path.

1. Trial Data Diagnostics  
   You already have sampled trial data with parameter columns and a fitness/target column.

2. Custom Fitness Sampling  
   You define an `objective(params)` function. The app samples the search variables, executes the objective locally, saves `generated_samples.csv`, then runs diagnostics.

3. Raw Dataset Search Profiler  
   You only have a raw ML dataset. The app must first run low-cost profiling trials, generate `trial_results.csv`, then feed that fitness data into diagnostics. The system cannot infer hyperparameter value directly from raw data without profiling trials.

## Trial Data Diagnostics

Upload CSV or Excel data such as:

```csv
learning_rate,batch_size,depth,augmentation_strength,fitness
0.001,32,4,0.5,0.91
```

Then select:

- search variable columns
- fitness / target column
- maximize or minimize
- categorical columns
- seed / trial / group columns
- excluded columns

Outputs include `parameter_search_value.csv`, `problem_diagnosis.json`, `interaction_pairs.csv`, `budget_advice.csv`, and reports.

## Custom Fitness Sampling

Define variables:

- `float`: lower, upper, linear/log
- `integer`: lower, upper
- `categorical`: comma-separated values

Provide Python code:

```python
def objective(params):
    learning_rate = params["learning_rate"]
    batch_size = params["batch_size"]
    return fitness
```

Sampling supports:

- random
- latin_hypercube
- sobol
- halton
- custom sampler plugins

Sampling results are saved incrementally to:

```text
data/projects/{project_name}/input/generated_samples.csv
```

Each row includes variables, `fitness`, `status`, `error_message`, `runtime`, and `sample_id`. Existing `sample_id` values are skipped when resuming.

Security note: custom fitness executes local Python code. Only run code you trust. The app does not execute code remotely and does not delete user files automatically.

## Raw Dataset Search Profiler

Upload a raw CSV or Excel dataset, then select:

- target column
- task type: auto, classification, regression
- metric: accuracy, f1, roc_auc, r2, rmse, mae, or metric plugins
- candidate models: Logistic Regression, Random Forest, ExtraTrees, SVM, KNN, XGBoost, LightGBM, CatBoost, MLP, and model plugins
- trials_per_model, cv_folds, random_seed, test_size

Every trial is saved immediately to:

```text
data/projects/{project_name}/raw_dataset/trial_results.csv
```

`trial_results.csv` contains:

- `raw_metric_value`
- `metric_name`
- `metric_direction`
- `normalized_fitness`
- `fitness`

For accuracy, f1, roc_auc, and r2, `fitness = raw_metric_value`. For rmse and mae, `raw_metric_value` remains a positive error, while `fitness = -raw_metric_value` so all downstream diagnostics can use a maximize convention. RMSE/MAE themselves are not negative.

## Data Quality Module / 数据质量模块

The Data Quality page can serve Trial Data, Custom Fitness generated data, and Raw Dataset profiling data.

Supported checks:

- missing value counts and rates by column
- row missingness distribution
- high-missing column and row warnings
- numeric imputation: none, mean, median, KNN imputation
- categorical imputation: none, most_frequent, unknown category
- missing indicators
- outlier detection: IQR, z-score, Isolation Forest
- outlier handling: mark only, remove rows, winsorize, clip

The default outlier action is `mark only`; the app does not delete outliers by default.

Outputs:

```text
data/projects/{project_name}/data_quality/data_quality_config.json
data/projects/{project_name}/data_quality/data_quality_report.json
data/projects/{project_name}/data_quality/clean_data.csv
```

Raw Dataset Search Profiler and Trial Data Diagnostics prefer `clean_data.csv` when enabled.

## Layered Diagnosis / 分层诊断

Raw Dataset mode produces two additional result files:

```text
data/projects/{project_name}/outputs/model_level_search_value.csv
data/projects/{project_name}/outputs/hyperparameter_level_search_value.csv
```

Model-level fields include:

- model_name
- trial_count
- mean_fitness
- best_fitness
- std_fitness
- stability_score
- improvement_potential
- model_search_value_score
- confidence_label
- recommendation
- preliminary_interpretation
- detailed_interpretation

Hyperparameter-level analysis is computed within each model family. It does not mix unrelated hyperparameters across different models.

## Confidence / 置信度

Each search value result includes confidence. Confidence considers:

- sample size
- surrogate model quality
- agreement between methods
- parameter variation
- missingness penalty

Confidence labels:

- very low
- low
- medium
- high

Search value and confidence should be read together. A high search value with low confidence means “promising but not yet reliable.”

## Plugin Center / 插件中心

The Plugin Center supports global plugins under:

```text
plugins/
```

and project-level plugins under:

```text
data/projects/{project_name}/plugins/
```

Loading order:

1. global plugins
2. current project plugins
3. project plugins override global plugins with the same name

Uploaded project plugins are disabled by default. Plugin errors are written to:

```text
logs/plugin_errors.log
```

Security note: plugins execute local Python or Jinja2 code. Only enable trusted plugins.

Supported plugin types:

- analysis methods
- models
- metrics
- samplers
- search spaces
- preprocessing
- problem rules
- visualizations
- report templates
- recommendation rules
- search value formulas
- interpretations

Downloadable templates are available in:

```text
templates/plugins/
```

Sample plugins are included in:

```text
plugins/analysis_methods/
plugins/models/
plugins/metrics/
plugins/interpretations/
plugins/report_templates/
```

## Search Value Formula / 搜索价值公式

The default weighted formula is:

```text
search_value_score =
0.35 * importance_score
+ 0.25 * sensitivity_score
+ 0.25 * interaction_score
+ 0.10 * stability_score
+ 0.05 * confidence_score
- noise_penalty_weight * noise_score
```

You can edit weights in the UI or provide a formula plugin. Changing the formula can recompute scores without rerunning profiling trials.

## Interpretation Engine / 解读引擎

The app generates rule-based interpretations without requiring an LLM.

Two levels are produced:

- preliminary interpretation: short, action-oriented, for non-technical users
- detailed interpretation: method evidence, confidence, limitations, and risks

Outputs:

```text
data/projects/{project_name}/outputs/interpretations/chart_interpretations.json
data/projects/{project_name}/outputs/interpretations/result_interpretations.json
data/projects/{project_name}/outputs/interpretations/preliminary_summary.md
data/projects/{project_name}/outputs/interpretations/detailed_summary.md
```

Users can regenerate interpretations without rerunning diagnostics.

## Reports / 报告

Exported reports include:

- Markdown: `diagnosis_report.md`
- HTML: `diagnosis_report.html`
- JSON: `diagnosis_report.json`

Reports include search value results, problem types, layered Raw Dataset results, interactions, budget advice, recommendations, and interpretations.

Custom Jinja2 report templates are supported through Plugin Center.

## Resume / 断点恢复

Project state is saved to:

```text
data/projects/{project_name}/state/task_state.json
```

The app tracks:

- data_uploaded
- data_quality_done
- profiling_done
- diagnosis_done
- interpretation_done
- completed_methods
- last_completed_step

Sampling and profiling both support resume by skipping completed `sample_id` or `trial_id` values.

## Limitations / 局限性

- The system estimates search value; it does not guarantee optimal parameters.
- Raw Dataset mode must run profiling trials before diagnostics.
- Search value is not a causal conclusion.
- Results are unreliable with too little data.
- Sampling bias affects all conclusions.
- Low surrogate R2 or low method agreement reduces confidence.
- Rule-based interpretations may miss domain-specific nuance.
- Custom code plugins and objective functions must be reviewed by the user.
- Uploaded images are supplemental in this version and are listed in reports but not analyzed.
