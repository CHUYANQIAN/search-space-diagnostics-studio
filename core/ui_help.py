from __future__ import annotations


def choose(language: str, zh: str, en: str) -> str:
    return zh if language == "zh" else en


PAGE_HELP = {
    "project_setup": {
        "zh": "创建或加载一个本地项目。项目会保存上传数据、配置、checkpoint、诊断输出和报告。适合开始新分析或恢复旧分析。",
        "en": "Create or load a local project. A project stores uploads, configs, checkpoints, outputs, and reports. Use this to start or resume work.",
    },
    "problem_input": {
        "zh": "选择互斥输入模式：已有 trial 数据、自定义 fitness 自动采样，或 Raw Dataset profiling。三者只需要选一种即可进行诊断。",
        "en": "Choose one mutually exclusive input mode: existing trial data, custom fitness sampling, or raw dataset profiling. Only one is needed for diagnosis.",
    },
    "data_quality": {
        "zh": "检查并处理缺失值和离群值，生成 clean_data.csv。适合在 profiling 或诊断前提高数据可靠性。",
        "en": "Inspect and handle missing values and outliers, producing clean_data.csv. Use it before profiling or diagnostics to improve reliability.",
    },
    "plugin_center": {
        "zh": "管理本地插件。插件可以扩展模型、指标、采样、分析方法、解释和报告模板。只启用可信插件。",
        "en": "Manage local plugins. Plugins extend models, metrics, samplers, analysis methods, interpretations, and report templates. Enable trusted plugins only.",
    },
    "variable_selection": {
        "zh": "选择哪些列是搜索变量、哪一列是 fitness/target，以及分类列、seed/trial/group 和排除列。",
        "en": "Select search variable columns, the fitness/target column, categorical columns, seed/trial/group columns, and excluded columns.",
    },
    "analysis_methods": {
        "zh": "选择诊断方法、断点恢复策略，以及搜索价值公式权重。可只重算 search value，不必重新跑 profiling。",
        "en": "Select diagnostic methods, resume strategy, and search-value formula weights. You can recalculate search value without rerunning profiling.",
    },
    "run_diagnosis": {
        "zh": "执行完整诊断流程：读取数据、预处理、训练 surrogate、计算重要性/交互、判断问题类型、生成预算和报告。",
        "en": "Run the full diagnosis: read data, preprocess, train surrogate, compute importance/interactions, detect problem types, generate budgets and reports.",
    },
    "results_dashboard": {
        "zh": "查看诊断结果、分层结果、图表、解释、推荐和 raw trial results。初步解读默认展开，详细解读默认折叠。",
        "en": "Review diagnosis results, layered results, charts, interpretations, recommendations, and raw trial results. Preliminary interpretation is open by default.",
    },
    "export_report": {
        "zh": "下载 Markdown、HTML、JSON、CSV 报告，也可以选择自定义 Jinja2 报告模板后重新生成报告。",
        "en": "Download Markdown, HTML, JSON, and CSV reports. You can choose a custom Jinja2 report template and regenerate reports.",
    },
}


OPTION_HELP = {
    "language": {
        "zh": "随时切换中文或英文显示。切换语言不会重跑采样、profiling 或诊断。",
        "en": "Switch Chinese or English display at any time. Language switching does not rerun sampling, profiling, or diagnosis.",
    },
    "project_name": {
        "zh": "项目名会成为本地文件夹名。建议使用英文、数字、下划线，便于上传 GitHub 或迁移。",
        "en": "The project name becomes the local folder name. English letters, numbers, and underscores are easiest to migrate.",
    },
    "input_mode": {
        "zh": "输入模式互斥。已有 fitness/trial 数据选 Trial Data；只有 objective 函数选 Custom Fitness；只有原始 ML 数据集选 Raw Dataset。",
        "en": "Input modes are mutually exclusive. Use Trial Data for existing fitness/trials, Custom Fitness for objective functions, and Raw Dataset for raw ML datasets.",
    },
    "target_column": {
        "zh": "要预测或评估的目标列。在 trial 数据中通常是 fitness；在原始数据集中是模型训练目标。",
        "en": "The target to predict or evaluate. In trial data this is usually fitness; in raw datasets it is the ML target.",
    },
    "objective_direction": {
        "zh": "maximize 表示越大越好；minimize 表示越小越好。RMSE/MAE 会保留原始正误差，同时转换 fitness 便于统一诊断。",
        "en": "maximize means larger is better; minimize means smaller is better. RMSE/MAE keep positive raw errors while fitness is converted for unified diagnostics.",
    },
    "categorical_columns": {
        "zh": "分类变量会被编码后进入模型。优化器、模型名、类别型超参数通常应该勾选。",
        "en": "Categorical variables are encoded before modeling. Optimizer, model name, and categorical hyperparameters should usually be selected.",
    },
    "seed_columns": {
        "zh": "seed 列用于识别随机性或 seed 敏感问题，不作为普通搜索变量解释。",
        "en": "Seed columns help detect randomness or seed sensitivity and are not interpreted as ordinary search variables.",
    },
    "group_columns": {
        "zh": "trial/group 列用于分组方差或重复实验识别，适合有多次重复实验的数据。",
        "en": "Trial/group columns identify grouped or repeated experiments and help estimate group variance.",
    },
    "excluded_columns": {
        "zh": "排除不应进入诊断的列，例如备注、路径、日志、状态和错误信息。",
        "en": "Exclude columns that should not enter diagnostics, such as notes, paths, logs, status, and error messages.",
    },
    "n_samples": {
        "zh": "自动采样次数。样本越多诊断越稳定，但 objective 运行时间也越长。",
        "en": "Number of automatic samples. More samples improve reliability but increase objective runtime.",
    },
    "sampling_method": {
        "zh": "random 简单稳妥；latin_hypercube 覆盖更均匀；sobol/halton 适合低成本探索；插件策略适合高级用户。",
        "en": "random is simple; latin_hypercube improves coverage; sobol/halton are useful for low-cost exploration; plugin strategies are advanced.",
    },
    "trials_per_model": {
        "zh": "Raw Dataset 每个候选模型运行多少个探测 trial。太少只能做初步判断。",
        "en": "How many profiling trials to run per candidate model. Very small values only support preliminary conclusions.",
    },
    "cv_folds": {
        "zh": "交叉验证折数。折数越高越稳但更慢；小数据集建议 2-5。",
        "en": "Cross-validation folds. More folds are steadier but slower; 2-5 is practical for small datasets.",
    },
    "test_size": {
        "zh": "不用交叉验证时的测试集比例。常用 0.2-0.3。",
        "en": "Test split ratio when cross-validation is not used. Common values are 0.2-0.3.",
    },
    "candidate_models": {
        "zh": "要参与 profiling 的模型族。选择太多会增加运行时间；初学者可先选 Random Forest、ExtraTrees、KNN。",
        "en": "Model families to profile. More models take longer; beginners can start with Random Forest, ExtraTrees, and KNN.",
    },
    "metric_name": {
        "zh": "评价模型表现的指标。分类常用 accuracy/f1/roc_auc；回归常用 r2/rmse/mae。",
        "en": "Metric for model performance. Classification often uses accuracy/f1/roc_auc; regression often uses r2/rmse/mae.",
    },
    "high_missing_column_threshold": {
        "zh": "列缺失率超过该阈值会被标记为高缺失列。默认 0.4。",
        "en": "Columns above this missing-rate threshold are flagged as high-missing. Default is 0.4.",
    },
    "high_missing_row_threshold": {
        "zh": "行缺失率超过该阈值会被标记为高缺失行。默认 0.4。",
        "en": "Rows above this missing-rate threshold are flagged as high-missing. Default is 0.4.",
    },
    "numeric_imputation": {
        "zh": "数值缺失值插补方式。mean/median 简单快速，KNN 更复杂但可能更贴近局部结构。",
        "en": "Numeric missing-value imputation. mean/median are simple; KNN is more complex and may preserve local structure.",
    },
    "categorical_imputation": {
        "zh": "分类缺失值插补方式。unknown category 会显式保留“未知”类别。",
        "en": "Categorical missing-value imputation. unknown category keeps missingness as an explicit category.",
    },
    "outlier_method": {
        "zh": "离群值检测方式。IQR 稳健易懂；Z-score 适合近似正态；Isolation Forest 适合多变量异常。",
        "en": "Outlier detection method. IQR is robust and interpretable; Z-score suits near-normal data; Isolation Forest handles multivariate anomalies.",
    },
    "outlier_action": {
        "zh": "离群值处理方式。默认 mark only，不删除数据。remove rows/winsorize/clip 会改变数据。",
        "en": "Outlier handling. Default is mark only. remove rows/winsorize/clip modify the data.",
    },
    "analysis_methods": {
        "zh": "多种方法越一致，结论越可信。可选高级方法依赖 shap/optuna/SALib。",
        "en": "Agreement across methods increases trust. Advanced methods depend on shap/optuna/SALib.",
    },
    "run_mode": {
        "zh": "选择继续上次进度、全部重跑，或只重跑部分方法。适合长任务恢复。",
        "en": "Resume previous progress, rerun everything, or rerun selected methods. Useful for long tasks.",
    },
    "search_value_formula": {
        "zh": "控制 search_value_score 如何综合重要性、敏感性、交互、稳定性和置信度。",
        "en": "Controls how search_value_score combines importance, sensitivity, interaction, stability, and confidence.",
    },
    "plugin_upload": {
        "zh": "上传插件后默认禁用。请检查代码后再启用，因为插件会执行本地 Python/Jinja2 代码。",
        "en": "Uploaded plugins are disabled by default. Review code before enabling because plugins execute local Python/Jinja2 code.",
    },
    "report_template": {
        "zh": "选择默认报告或自定义 Jinja2 模板。模板错误时会回退默认报告。",
        "en": "Choose the default report or a custom Jinja2 template. Template failures fall back to the default report.",
    },
}


def page_help(page_key: str, language: str) -> str:
    item = PAGE_HELP.get(page_key, {})
    return item.get(language) or item.get("en") or ""


def option_help(option_key: str, language: str) -> str:
    item = OPTION_HELP.get(option_key, {})
    return item.get(language) or item.get("en") or ""


def option_reference_markdown() -> str:
    lines = ["# UI Option Reference / UI 选项说明", ""]
    lines.append("## Pages / 页面")
    for key, item in PAGE_HELP.items():
        lines.append(f"### {key}")
        lines.append(f"- 中文：{item['zh']}")
        lines.append(f"- English: {item['en']}")
    lines.append("")
    lines.append("## Options / 选项")
    for key, item in OPTION_HELP.items():
        lines.append(f"### {key}")
        lines.append(f"- 中文：{item['zh']}")
        lines.append(f"- English: {item['en']}")
    lines.append("")
    lines.append("## Beginner Reading Rule / 初学者阅读建议")
    lines.append("- Search value estimates where to spend the next search budget; it is not the best parameter.")
    lines.append("- Confidence tells you how much to trust the estimate under the current data.")
    lines.append("- Raw Dataset mode must run profiling trials before any hyperparameter-value diagnosis.")
    lines.append("- Custom Python code and plugins should only be used when trusted.")
    return "\n".join(lines) + "\n"
