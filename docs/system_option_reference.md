# System And Option Reference / 系统与选项说明

This file explains every major page and option in Search Space Diagnostics Studio for beginners.

本文件面向初学者解释 Search Space Diagnostics Studio 中每个主要页面和关键选项的作用、适用范围和注意事项。

## Page Guide / 页面说明

### Project Setup / 项目设置

Create or load a local project. A project stores input data, configuration, checkpoints, outputs, reports, plugins, and task state.

创建或加载本地项目。项目会保存输入数据、配置、断点、输出、报告、插件和任务状态。

Use when:

- starting a new diagnosis
- resuming an old project
- preparing a project folder for GitHub-friendly reproducible work

### Problem Input / 问题输入

Choose one mutually exclusive input path.

选择一种互斥输入路径。

- Trial Data Diagnostics: you already have parameter combinations and fitness values.
- Custom Fitness Sampling: you provide `objective(params)` and the system samples variables.
- Raw Dataset Search Profiler: you only have a raw ML dataset; the system runs profiling trials first.

Important: Raw Dataset mode cannot infer hyperparameter value directly from raw data. It must first generate `trial_results.csv`.

### Data Quality / 数据质量

Diagnose missingness and outliers, then optionally create `clean_data.csv`.

诊断缺失值和离群值，并可生成 `clean_data.csv`。

Use before profiling or diagnosis when:

- data has missing values
- data has suspicious extreme values
- you want repeatable preprocessing stored in project config

### Plugin Center / 插件中心

Manage extension plugins.

管理扩展插件。

Supported plugins:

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
- interpretations
- search value formulas

Security note: plugins execute local Python or Jinja2 code. Uploaded plugins are disabled by default. Review code before enabling.

### Variable Selection / 变量选择

Select the diagnostic columns:

- search variables
- fitness / target
- categorical variables
- seed columns
- trial/group columns
- excluded columns

变量选择决定后续诊断“看哪些参数”和“以哪个 fitness/target 为目标”。

### Analysis Methods / 分析方法

Select methods and resume/re-run behavior.

选择分析方法和断点策略。

Core methods:

- Random Forest importance
- ExtraTrees importance
- Permutation importance
- Mutual information
- Correlation analysis

Advanced methods:

- SHAP importance / interaction
- fANOVA-style importance
- Morris / Sobol sensitivity

This page also controls the Search Value Formula. You can adjust weights or select a formula plugin.

### Run Diagnosis / 运行诊断

Runs the full pipeline:

1. read data
2. preprocess
3. train surrogate model
4. compute importance
5. compute interactions
6. detect problem type
7. generate budget advice
8. export report

### Results Dashboard / 结果面板

Review outputs in tabs:

- Overview
- Data Quality
- Problem Type
- Model-level Search Value
- Hyperparameter-level Search Value
- Interactions
- Budget Advice
- Charts
- Interpretations
- Raw Trial Results

Preliminary interpretation is for fast decisions. Detailed interpretation is for method evidence and caveats.

### Export Report / 导出报告

Download reports and result files:

- Markdown
- HTML
- JSON
- CSV tables

You can choose a custom Jinja2 report template and regenerate reports from current results.

## Option Guide / 关键选项说明

### Language / 语言

Switch UI display language. This does not rerun sampling, profiling, or diagnosis.

切换 UI 语言，不会重新运行采样、profiling 或诊断。

### Project name / 项目名

The project name becomes a local folder name under `data/projects/`. Use a short English name if you plan to share examples.

项目名会成为 `data/projects/` 下的文件夹名。若准备分享样例，建议使用短英文名。

### Input mode / 输入模式

Modes are mutually exclusive:

- existing trial data
- custom fitness function
- raw dataset profiler

Only one is required to diagnose a search space.

### Target column / 目标列

In Trial Data mode, this is usually `fitness`. In Raw Dataset mode, this is the ML target variable.

在 Trial Data 中通常是 `fitness`；在 Raw Dataset 中是机器学习目标变量。

### Objective direction / 优化方向

- maximize: larger is better
- minimize: smaller is better

RMSE/MAE remain positive in `raw_metric_value`; `fitness` may be negative only to unify maximize-style diagnostics.

### Categorical columns / 分类变量列

Select columns such as optimizer, model_name, kernel, max_features, or other category-like parameters.

选择 optimizer、model_name、kernel、max_features 等类别型参数。

### Seed columns / Seed 列

Use for random seed sensitivity. Do not treat seed as a normal tunable parameter unless that is your explicit research goal.

用于识别随机性或 seed 敏感性。除非研究目标明确，否则不要把 seed 当普通搜索参数。

### Trial / group columns / Trial 或分组列

Use for repeated experiments, fold IDs, runs, or group-level variance.

用于重复实验、fold、run 或 group 方差分析。

### Excluded columns / 排除列

Exclude logs, file paths, notes, raw status, error messages, or columns that leak the answer.

排除日志、文件路径、备注、状态、错误信息或泄漏目标的信息列。

### Missingness thresholds / 缺失阈值

Default is 0.4. A column or row above this rate is marked high-missing.

默认 0.4。超过该比例的列或行会被标记为高缺失。

### Imputation / 缺失值插补

Numeric:

- none
- mean
- median
- KNN imputation

Categorical:

- none
- most_frequent
- unknown category

KNN is more expensive but may preserve local structure.

### Outlier method / 离群值方法

- IQR: robust and easy to explain
- Z-score: useful for approximately normal numeric columns
- Isolation Forest: useful for multivariate anomaly detection

### Outlier action / 离群值处理

- mark only: safest default
- remove rows: destructive to rows, use carefully
- winsorize: cap extremes by quantile-like behavior
- clip: clip values to detected bounds

The app does not remove outliers by default.

### Sampling method / 采样方法

- random: simple baseline
- latin_hypercube: better coverage for continuous spaces
- sobol / halton: low-discrepancy exploration
- plugin sampler: advanced custom strategy

### n_samples / 采样数量

More samples improve reliability but increase objective runtime.

样本越多越可靠，但运行越慢。

### Candidate models / 候选模型

Raw Dataset profiling models. Start small if the dataset is large.

Raw Dataset 的候选模型。数据大时建议先少选模型。

### Metric / 指标

Classification:

- accuracy
- f1
- roc_auc

Regression:

- r2
- rmse
- mae

Custom metric plugins can add more metrics.

### trials_per_model / 每模型 trial 数

More trials provide better model-level and hyperparameter-level diagnosis. Very small values are only preliminary.

每个模型 trial 越多，分层诊断越可靠。太少只能做初步判断。

### cv_folds / 交叉验证折数

Higher folds are more stable but slower. For small data, 2-5 is usually enough.

折数越高越稳但越慢，小数据一般 2-5 足够。

### test_size / 测试集比例

Used when train/test split is needed. Common values are 0.2-0.3.

用于 train/test split，常见值 0.2-0.3。

### Search Value Formula / 搜索价值公式

Combines importance, sensitivity, interaction, stability, confidence, and optional noise penalty.

综合重要性、敏感性、交互、稳定性、置信度和噪声惩罚。

Search value is not an optimal parameter prediction. It estimates where the next search budget may be more useful.

### Confidence label / 置信度

- very low
- low
- medium
- high

High search value with low confidence means “potentially useful, but verify first.”

### Report template / 报告模板

Choose default report output or a custom Jinja2 template. If a custom template fails, the app falls back to the default HTML report.

选择默认报告或自定义 Jinja2 模板。模板失败时回退默认 HTML 报告。

## Safety / 安全提示

- Custom fitness functions execute local Python code.
- Plugins execute local Python or Jinja2 code.
- Only run trusted code.
- The app is local-first and does not require network execution.
- It does not automatically delete user files.

## Interpretation Rule / 解读原则

- Search value estimates which parameters deserve more search budget.
- Confidence estimates how much you can trust the current result.
- Raw Dataset mode must produce profiling trials before diagnosis.
- Low data volume, biased sampling, noisy objectives, and low surrogate R2 reduce reliability.
