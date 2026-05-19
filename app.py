from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from core import data_loader
from core.checkpoint_manager import save_checkpoint
from core.objective_function_manager import (
    DEFAULT_OBJECTIVE_TEMPLATE,
    SECURITY_WARNING,
    load_objective_from_path,
    save_objective_code,
)
from core.metric_manager import CLASSIFICATION_METRICS, REGRESSION_METRICS, infer_task_type, valid_metrics
from core.model_registry import available_model_options, model_availability
from core.custom_model_plugin import load_plugin_specs, save_plugin_upload
from core.plugin_manager import (
    PLUGIN_ERROR_LOG,
    PLUGIN_TYPE_LABELS,
    PLUGIN_TYPES,
    ensure_plugin_dirs,
    log_plugin_error,
    scan_plugins,
    set_plugin_enabled,
    upload_plugin,
)
from core.plugin_registry import (
    get_analysis_plugins,
    get_interpretation_plugins,
    get_preprocessing_plugins,
    get_report_template_records,
    get_sampler_plugins,
    get_search_value_formula_plugins,
    get_visualization_plugins,
)
from core.recommendation_engine import generate_recommendations
from core.search_value_formula import DEFAULT_WEIGHTS, apply_search_value_formula, load_formula_config, save_formula_config
from core.task_state_manager import load_task_state, mark_step
from core.ui_help import option_help, option_reference_markdown, page_help
from core.data_quality import (
    analyze_missingness,
    apply_data_quality,
    clean_data_path,
    detect_outliers,
    load_data_quality_config,
    save_data_quality_outputs,
    should_use_clean_data,
)
from core.preprocessing import prepare_dataset
from core.project_manager import (
    SAMPLE_DATA_DIR,
    copy_sample_to_project,
    create_project,
    ensure_project_dirs,
    list_projects,
    list_uploaded_images,
    load_json,
    load_project_config,
    save_json,
    save_uploaded_image,
    update_project_config,
)
from core.raw_dataset_profiler import (
    build_raw_dataset_variable_config,
    load_raw_dataset,
    profiling_summary,
    raw_dataset_dir,
    run_raw_dataset_profiling,
    save_raw_dataset_upload,
)
from core.report_generator import generate_reports
from core.sampler import clean_variable_definitions, run_sampling
from diagnostics.budget_advisor import BUDGET_NOTE, generate_budget_advice
from diagnostics.interaction_analyzer import compute_pairwise_interactions
from diagnostics.problem_type_detector import detect_problem_types
from diagnostics.custom_problem_rules import apply_custom_problem_rules
from diagnostics.search_value_analyzer import (
    OPTIONAL_METHODS,
    REQUIRED_METHODS,
    build_parameter_search_value_table,
    compute_importance_methods,
    train_surrogate_model,
)
from diagnostics.confidence_estimator import add_confidence_to_value_table
from diagnostics.layered_diagnostics import compute_hyperparameter_level_search_value, compute_model_level_search_value
from interpretation.interpretation_engine import generate_interpretations, load_interpretations
from visualizations import plots


st.set_page_config(
    page_title="Search Space Diagnostics Studio",
    page_icon="🔎",
    layout="wide",
)


PAGE_ORDER = [
    "project_setup",
    "problem_input",
    "data_quality",
    "plugin_center",
    "variable_selection",
    "analysis_methods",
    "run_diagnosis",
    "results_dashboard",
    "export_report",
]

PAGE_TITLES = {
    "project_setup": ("项目设置", "Project Setup"),
    "problem_input": ("问题输入", "Problem Input"),
    "data_quality": ("数据质量", "Data Quality"),
    "plugin_center": ("插件中心", "Plugin Center"),
    "variable_selection": ("变量选择", "Variable Selection"),
    "analysis_methods": ("分析方法", "Analysis Methods"),
    "run_diagnosis": ("运行诊断", "Run Diagnosis"),
    "results_dashboard": ("结果面板", "Results Dashboard"),
    "export_report": ("导出报告", "Export Report"),
}

PAGE_TITLES.update(
    {
        "project_setup": ("项目设置", "Project Setup"),
        "problem_input": ("问题输入", "Problem Input"),
        "data_quality": ("数据质量", "Data Quality"),
        "plugin_center": ("插件中心", "Plugin Center"),
        "variable_selection": ("变量选择", "Variable Selection"),
        "analysis_methods": ("分析方法", "Analysis Methods"),
        "run_diagnosis": ("运行诊断", "Run Diagnosis"),
        "results_dashboard": ("结果面板", "Results Dashboard"),
        "export_report": ("导出报告", "Export Report"),
    }
)

INPUT_MODE_LABELS = {
    "table": ("上传 CSV / Excel 数据表", "Upload CSV / Excel table"),
    "custom_fitness": ("自定义 fitness 函数并自动采样", "Custom fitness function with auto sampling"),
    "raw_dataset": ("原始数据集搜索画像", "Raw Dataset Search Profiler"),
}

PROBLEM_INPUT_MODE_LABELS = {
    "trial_data": ("Trial Data Diagnostics：已有 trial / fitness 数据", "Trial Data Diagnostics: existing trial / fitness data"),
    "raw_dataset": ("Raw Dataset Search Profiler：原始机器学习数据集", "Raw Dataset Search Profiler: raw ML dataset"),
}

RUN_MODE_LABELS = {
    "resume": ("继续上次进度", "Resume previous progress"),
    "rerun_all": ("重新运行全部", "Rerun everything"),
    "rerun_methods": ("只重新运行某些方法", "Rerun selected methods only"),
    "resample_only": ("只重新采样", "Resample only"),
    "use_generated": ("使用已有 generated_samples.csv 直接诊断", "Use existing generated_samples.csv directly"),
}

STEP_LABELS = {
    "read_data": ("读取数据", "Read data"),
    "preprocess": ("预处理", "Preprocess"),
    "train_surrogate": ("训练 surrogate model", "Train surrogate model"),
    "importance": ("计算参数重要性", "Compute parameter importance"),
    "interactions": ("计算参数交互", "Compute parameter interactions"),
    "problem_type": ("判断问题类型", "Detect problem types"),
    "budget": ("生成预算建议", "Generate budget advice"),
    "export": ("导出报告", "Export report"),
}

PROBLEM_TYPE_EN = {
    "低敏感搜索空间": "Low-sensitivity search space",
    "高敏感搜索空间": "High-sensitivity search space",
    "崎岖 / 不稳定搜索空间": "Rugged / unstable search space",
    "高交互搜索空间": "High-interaction search space",
    "稀疏重要搜索空间": "Sparse-importance search space",
    "噪声 / seed 敏感搜索空间": "Noisy / seed-sensitive search space",
    "平滑 / 稳定搜索空间": "Smooth / stable search space",
    "混合型搜索空间": "Mixed search space",
}

RECOMMENDATION_ZH = {
    "fine search": "精细搜索",
    "coarse search": "粗粒度搜索",
    "freeze or deprioritize": "冻结或降低优先级",
    "joint search with another parameter": "与其他参数联合搜索",
    "collect more data": "收集更多数据",
    "prioritize this model family": "优先搜索该模型族",
    "keep as baseline": "保留为基线",
    "deprioritize": "降低优先级",
    "collect more trials": "收集更多 trial",
    "unstable, verify with more seeds": "不稳定，建议增加 seed 验证",
    "no variation": "无取值变化，无法判断",
}

JOINT_RECOMMENDATION_ZH = {
    "joint search recommended": "建议联合搜索",
    "independent or coarse joint check": "可独立搜索或做粗略联合检查",
}


def main() -> None:
    init_state()
    render_sidebar()
    page = st.session_state["current_page"]
    render_page_help_panel(page)

    if page == "project_setup":
        page_project_setup()
    elif page == "problem_input":
        page_problem_input()
    elif page == "data_quality":
        page_data_quality()
    elif page == "plugin_center":
        page_plugin_center()
    elif page == "variable_selection":
        page_variable_selection()
    elif page == "analysis_methods":
        page_analysis_methods()
    elif page == "run_diagnosis":
        page_run_diagnosis()
    elif page == "results_dashboard":
        page_results_dashboard()
    else:
        page_export_report()


def init_state() -> None:
    st.session_state.setdefault("current_project", None)
    st.session_state.setdefault("language", "zh")
    st.session_state.setdefault("current_page", "project_setup")


def current_lang() -> str:
    return st.session_state.get("language", "zh")


def text_pair(zh: str, en: str) -> str:
    return f"{zh} / {en}" if current_lang() == "zh" else f"{en} / {zh}"


def text_only(zh: str, en: str) -> str:
    return zh if current_lang() == "zh" else en


def render_sidebar() -> None:
    st.sidebar.title("Search Space Diagnostics Studio")
    st.sidebar.caption(text_pair("搜索空间诊断工作台", "Search Space Diagnostics Studio"))

    language_label = st.sidebar.selectbox(
        "语言 / Language",
        ["中文", "English"],
        index=0 if current_lang() == "zh" else 1,
        help=option_help("language", current_lang()),
    )
    st.session_state["language"] = "zh" if language_label == "中文" else "en"

    project = st.session_state.get("current_project")
    if project:
        st.sidebar.success(text_pair(f"当前项目：{project}", f"Current project: {project}"))

    current_page = st.session_state.get("current_page", "project_setup")
    if current_page not in PAGE_ORDER:
        current_page = "project_setup"
    current_index = PAGE_ORDER.index(current_page)
    selected_page = st.sidebar.radio(
        text_pair("工作流", "Workflow"),
        PAGE_ORDER,
        index=current_index,
        format_func=lambda key: f"{PAGE_ORDER.index(key) + 1}. {text_pair(*PAGE_TITLES[key])}",
    )
    st.session_state["current_page"] = selected_page
    with st.sidebar.expander(text_pair("当前页面说明", "Current Page Help"), expanded=True):
        st.write(page_help(selected_page, current_lang()))
        st.caption(text_pair("提示：把鼠标停留在带 ? 的控件上，可查看选项用途和适用范围。", "Tip: hover over controls with ? to see purpose and recommended usage."))
    show_global_limitations()


def current_project_or_stop() -> str:
    project = st.session_state.get("current_project")
    if not project:
        st.warning(text_pair("请先在项目设置页面创建或加载项目。", "Create or load a project first in Project Setup."))
        st.stop()
    ensure_project_dirs(project)
    return project


def render_page_help_panel(page_key: str) -> None:
    help_text = page_help(page_key, current_lang())
    if not help_text:
        return
    with st.expander(text_pair("新手说明：当前页面做什么？", "Beginner Guide: What is this page for?"), expanded=False):
        st.write(help_text)
        st.caption(text_pair("更完整的页面和选项说明见 docs/system_option_reference.md。", "For the full page and option guide, see docs/system_option_reference.md."))
        st.download_button(
            text_pair("下载完整选项说明", "Download full option guide"),
            data=option_reference_markdown(),
            file_name="system_option_reference.md",
            mime="text/markdown",
            key=f"download_option_reference_{page_key}",
        )


def show_global_limitations() -> None:
    with st.sidebar.expander(text_pair("局限性与安全", "Limitations and safety"), expanded=False):
        st.write(text_pair("系统估计的是搜索价值，不保证找到最佳参数。", "The system estimates search value; it does not guarantee the best parameters."))
        st.write(text_pair("数据太少时结论不可靠。", "Conclusions are unreliable when data is too small."))
        st.write(text_pair("采样偏差会影响诊断结果。", "Sampling bias affects diagnostic results."))
        st.write(text_pair("自定义 fitness 会执行本地 Python 代码，只能运行可信代码。", "Custom fitness executes local Python code; only run trusted code."))
        st.write(text_pair("图像输入第一版只作为补充材料，不参与正式诊断。", "Images are supplemental in v1 and are not analyzed."))


def page_project_setup() -> None:
    st.title(text_pair("项目设置", "Project Setup"))
    st.write(text_pair("创建新项目或加载已有项目。每个项目都会保存 input、config、checkpoints、outputs。", "Create a new project or load an existing one. Each project stores input, config, checkpoints, and outputs."))

    left, right = st.columns(2)
    with left:
        st.subheader(text_pair("创建项目", "Create project"))
        name = st.text_input(text_pair("项目名", "Project name"), value="demo_search_space")
        description = st.text_area(text_pair("描述（选填）", "Description (optional)"), value="", height=100)
        if st.button(text_pair("创建 / 打开项目", "Create / Open Project"), type="primary"):
            try:
                config = create_project(name, description)
                st.session_state["current_project"] = config["project_name"]
                st.success(text_pair(f"项目已创建/打开：{config['project_name']}", f"Project created/opened: {config['project_name']}"))
            except Exception as exc:
                st.error(text_pair(f"创建项目失败：{exc}", f"Failed to create project: {exc}"))

    with right:
        st.subheader(text_pair("加载项目", "Load project"))
        projects = list_projects()
        if projects:
            selected = st.selectbox(text_pair("已有项目", "Existing projects"), projects)
            if st.button(text_pair("加载选中项目", "Load Selected Project")):
                st.session_state["current_project"] = selected
                st.success(text_pair(f"已加载项目：{selected}", f"Loaded project: {selected}"))
        else:
            st.info(text_pair("暂无已有项目。", "No existing projects yet."))

    project = st.session_state.get("current_project")
    if project:
        paths = ensure_project_dirs(project)
        config = load_project_config(project)
        st.divider()
        st.subheader(text_pair("项目状态", "Project status"))
        st.json(config)
        st.write(text_pair("项目路径：", "Project path:"), str(paths["root"]))


def page_data_quality() -> None:
    st.title(text_pair("数据质量", "Data Quality"))
    project = current_project_or_stop()
    paths = ensure_project_dirs(project)
    st.caption(
        text_pair(
            "该模块可服务 Raw Dataset Search Profiler，也可服务 Trial Data Diagnostics。处理后的 clean_data.csv 会在后续流程中优先使用。",
            "This module serves both Raw Dataset Search Profiler and Trial Data Diagnostics. The generated clean_data.csv is preferred by later steps.",
        )
    )

    source_options = available_quality_sources(project)
    if not source_options:
        st.info(text_pair("请先在 Problem Input 页面上传数据或生成 trial 数据。", "Upload data or generate trials in Problem Input first."))
        return
    selected_label = st.selectbox(text_pair("数据来源", "Data source"), list(source_options.keys()))
    source = source_options[selected_label]
    df = pd.read_csv(source["path"])
    st.write(text_pair("当前数据路径：", "Current data path:"), str(source["path"]))
    preview_dataframe(df)
    preprocessing_plugins = get_preprocessing_plugins(project)
    preprocessing_names = ["built-in"] + [record.name for record, _ in preprocessing_plugins]
    preprocessing_pipeline = st.selectbox(
        text_pair("预处理 pipeline", "Preprocessing pipeline"),
        preprocessing_names,
        index=0,
        help=text_pair(
            "本地 Python 插件会执行代码，请只使用可信插件。",
            "Local Python preprocessing plugins execute code. Use only trusted plugins.",
        ),
    )

    st.subheader(text_pair("1. 缺失值诊断", "1. Missingness diagnostics"))
    c1, c2 = st.columns(2)
    with c1:
        high_missing_column_threshold = st.slider(
            text_pair("高缺失列阈值", "High-missing-column threshold"),
            min_value=0.0,
            max_value=1.0,
            value=float(load_data_quality_config(project).get("high_missing_column_threshold", 0.4)),
            step=0.05,
            help=option_help("high_missing_column_threshold", current_lang()),
        )
    with c2:
        high_missing_row_threshold = st.slider(
            text_pair("高缺失行阈值", "High-missing-row threshold"),
            min_value=0.0,
            max_value=1.0,
            value=float(load_data_quality_config(project).get("high_missing_row_threshold", 0.4)),
            step=0.05,
            help=option_help("high_missing_row_threshold", current_lang()),
        )
    missing = analyze_missingness(df, high_missing_column_threshold, high_missing_row_threshold)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(text_pair("总行数", "Rows"), missing["n_rows"])
    m2.metric(text_pair("总列数", "Columns"), missing["n_columns"])
    m3.metric(text_pair("高缺失列", "High-missing columns"), len(missing["high_missing_columns"]))
    m4.metric(text_pair("高缺失行", "High-missing rows"), len(missing["high_missing_rows"]))
    st.dataframe(missing["column_missing"], use_container_width=True)
    st.bar_chart(missing["row_missing_rates"])
    drop_high_missing_columns = st.checkbox(text_pair("删除缺失率超过阈值的列", "Drop columns above missingness threshold"), value=False)
    drop_high_missing_rows = st.checkbox(text_pair("删除缺失率超过阈值的行", "Drop rows above missingness threshold"), value=False)

    st.subheader(text_pair("2. 缺失值插补", "2. Missing value imputation"))
    c1, c2, c3 = st.columns(3)
    with c1:
        numeric_imputation = st.selectbox(text_pair("数值列插补", "Numeric imputation"), ["none", "mean", "median", "KNN imputation"], index=0, help=option_help("numeric_imputation", current_lang()))
    with c2:
        categorical_imputation = st.selectbox(text_pair("分类列插补", "Categorical imputation"), ["none", "most_frequent", "unknown category"], index=0, help=option_help("categorical_imputation", current_lang()))
    with c3:
        add_missing_indicator = st.checkbox(text_pair("添加缺失指示列", "Add missing indicators"), value=False)

    st.subheader(text_pair("3. 离群值诊断与处理", "3. Outlier diagnostics and handling"))
    c1, c2, c3 = st.columns(3)
    with c1:
        outlier_method = st.selectbox(text_pair("离群值方法", "Outlier method"), ["iqr", "zscore", "isolation_forest"], index=0, help=option_help("outlier_method", current_lang()))
    with c2:
        z_threshold = st.number_input("z_threshold", min_value=1.0, max_value=10.0, value=3.0, step=0.5)
    with c3:
        outlier_action = st.selectbox(
            text_pair("处理方式", "Handling action"),
            ["mark only", "remove rows", "winsorize", "clip"],
            index=0,
            help=option_help("outlier_action", current_lang()),
        )
    outliers = detect_outliers(df, method=outlier_method, z_threshold=z_threshold)
    st.metric(text_pair("被标记为 outlier 的行数", "Rows marked as outliers"), outliers["outlier_row_count"])
    st.dataframe(outliers["summary"], use_container_width=True)
    if not outliers["summary"].empty:
        selected_numeric = st.selectbox(text_pair("查看数值列分布", "Inspect numeric distribution"), outliers["numeric_columns"])
        if selected_numeric:
            st.plotly_chart(plots.target_distribution(df, selected_numeric), use_container_width=True)
    if outlier_action != "mark only":
        st.warning(
            text_pair(
                f"该操作会影响约 {outliers['outlier_row_count']} 行。默认不会删除离群值，请确认后再应用。",
                f"This action may affect about {outliers['outlier_row_count']} rows. Outliers are not removed by default; confirm before applying.",
            )
        )

    use_clean_data = st.checkbox(text_pair("后续流程优先使用 clean_data.csv", "Prefer clean_data.csv in later steps"), value=True)
    config = {
        "source_path": str(source["path"]),
        "apply_to_mode": source["mode"],
        "use_clean_data": use_clean_data,
        "high_missing_column_threshold": high_missing_column_threshold,
        "high_missing_row_threshold": high_missing_row_threshold,
        "drop_high_missing_columns": drop_high_missing_columns,
        "drop_high_missing_rows": drop_high_missing_rows,
        "numeric_imputation": numeric_imputation,
        "categorical_imputation": categorical_imputation,
        "add_missing_indicator": add_missing_indicator,
        "outlier_method": outlier_method,
        "z_threshold": z_threshold,
        "outlier_action": outlier_action,
        "preprocessing_pipeline": preprocessing_pipeline,
    }

    if st.button(text_pair("应用数据质量处理", "Apply data quality processing"), type="primary"):
        result = None
        if preprocessing_pipeline != "built-in":
            plugin_map = {record.name: module for record, module in preprocessing_plugins}
            try:
                clean_df, metadata = plugin_map[preprocessing_pipeline].preprocess(df, source.get("target_column", ""), config=config)
                result = {"clean_data": clean_df, "report": {"pipeline": preprocessing_pipeline, "metadata": metadata}}
            except Exception as exc:
                log_plugin_error(project, "preprocessing", preprocessing_pipeline, exc)
                st.warning(text_pair(f"插件预处理失败，已回退内置处理：{exc}", f"Plugin preprocessing failed, falling back to built-in processing: {exc}"))
        if result is None:
            result = apply_data_quality(df, config)
        saved = save_data_quality_outputs(project, result["clean_data"], config, result["report"])
        mark_step(project, "data_quality")
        st.success(text_pair(f"处理完成，已保存：{saved['clean_data']}", f"Processing complete. Saved: {saved['clean_data']}"))
        st.subheader(text_pair("处理后预览", "Preview after processing"))
        preview_dataframe(result["clean_data"])
        with st.expander(text_pair("数据质量报告", "Data quality report")):
            st.json(result["report"])

    clean_path = clean_data_path(project)
    if clean_path.exists():
        st.subheader(text_pair("已存在 clean_data.csv", "Existing clean_data.csv"))
        preview_dataframe(pd.read_csv(clean_path))


def available_quality_sources(project: str) -> dict[str, dict[str, Any]]:
    paths = ensure_project_dirs(project)
    sources: dict[str, dict[str, Any]] = {}
    table_path = paths["input"] / "raw_data.csv"
    if table_path.exists():
        sources[text_pair("Trial table raw_data.csv", "Trial table raw_data.csv")] = {"path": table_path, "mode": "table"}
    generated_path = paths["input"] / "generated_samples.csv"
    if generated_path.exists():
        sources[text_pair("Generated samples", "Generated samples")] = {"path": generated_path, "mode": "custom_fitness"}
    raw_path = raw_dataset_dir(project) / "raw_data.csv"
    if raw_path.exists():
        sources[text_pair("Raw dataset raw_data.csv", "Raw dataset raw_data.csv")] = {"path": raw_path, "mode": "raw_dataset"}
    diagnostic_path = raw_dataset_dir(project) / "diagnostic_trial_data.csv"
    if diagnostic_path.exists():
        sources[text_pair("Raw dataset diagnostic trial data", "Raw dataset diagnostic trial data")] = {"path": diagnostic_path, "mode": "raw_dataset"}
    return sources


def page_plugin_center() -> None:
    st.title(text_pair("插件中心", "Plugin Center"))
    project = current_project_or_stop()
    ensure_plugin_dirs(project)
    st.warning(
        text_pair(
            "插件会执行本地 Python / 模板代码。请只启用自己信任的插件；上传后的项目级插件默认 disabled。",
            "Plugins execute local Python/template code. Only enable trusted plugins; uploaded project plugins are disabled by default.",
        )
    )
    with st.expander(text_pair("任务状态 / Resume State", "Task State / Resume State")):
        st.json(load_task_state(project))
    tabs = st.tabs([PLUGIN_TYPE_LABELS.get(kind, kind) for kind in PLUGIN_TYPES])
    for tab, plugin_type in zip(tabs, PLUGIN_TYPES):
        with tab:
            _render_plugin_type(project, plugin_type)


def _render_plugin_type(project: str, plugin_type: str) -> None:
    label = PLUGIN_TYPE_LABELS.get(plugin_type, plugin_type)
    st.subheader(label)
    uploaded = st.file_uploader(
        text_pair(f"上传 {label} 插件", f"Upload {label} plugin"),
        type=_plugin_upload_types(plugin_type),
        key=f"upload_{plugin_type}",
    )
    if uploaded and st.button(text_pair("保存插件（默认禁用）", "Save plugin (disabled by default)"), key=f"save_plugin_{plugin_type}"):
        saved = upload_plugin(project, plugin_type, uploaded)
        st.success(text_pair(f"插件已保存：{saved}", f"Plugin saved: {saved}"))
        st.rerun()

    records = scan_plugins(project, plugin_type=plugin_type)
    if records:
        rows = [
            {
                "name": record.name,
                "scope": record.scope,
                "status": record.status,
                "enabled": record.enabled,
                "overrides": "global" if record.overrides_global else "",
                "path": str(record.path),
                "error": record.error,
            }
            for record in records
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        for record in records:
            enabled = st.toggle(
                f"{record.name} [{record.scope}]",
                value=bool(record.enabled),
                key=f"toggle_{plugin_type}_{record.scope}_{record.name}",
                help=str(record.path),
            )
            if enabled != bool(record.enabled):
                set_plugin_enabled(project, plugin_type, record.scope, record.name, enabled)
                st.rerun()
    else:
        st.info(text_pair("暂无插件。", "No plugins found."))

    template_path = _plugin_template_path(plugin_type)
    if template_path.exists():
        st.download_button(
            text_pair("下载模板", "Download template"),
            data=template_path.read_bytes(),
            file_name=template_path.name,
            mime="text/plain",
            key=f"template_{plugin_type}",
        )
        with st.expander(text_pair("模板预览", "Template preview")):
            st.code(template_path.read_text(encoding="utf-8")[:6000])
    if PLUGIN_ERROR_LOG.exists():
        with st.expander(text_pair("插件错误日志", "Plugin error log")):
            st.code(PLUGIN_ERROR_LOG.read_text(encoding="utf-8")[-8000:])


def _plugin_upload_types(plugin_type: str) -> list[str]:
    if plugin_type in {"search_spaces", "problem_rules"}:
        return ["py", "json"] if plugin_type == "problem_rules" else ["json"]
    if plugin_type == "report_templates":
        return ["html", "md", "j2", "jinja", "jinja2"]
    return ["py"]


def _plugin_template_path(plugin_type: str) -> Path:
    mapping = {
        "analysis_methods": "analysis_method_template.py",
        "models": "model_plugin_template.py",
        "metrics": "metric_plugin_template.py",
        "samplers": "sampler_plugin_template.py",
        "search_spaces": "search_space_template.json",
        "preprocessing": "preprocessing_plugin_template.py",
        "problem_rules": "problem_rule_template.py",
        "visualizations": "visualization_plugin_template.py",
        "report_templates": "report_template.html",
        "recommendation_rules": "recommendation_template.py",
        "interpretations": "interpretation_template.py",
        "search_value_formulas": "search_value_formula_template.py",
    }
    return Path(__file__).resolve().parent / "templates" / "plugins" / mapping.get(plugin_type, "")


def page_problem_input() -> None:
    st.title(text_pair("问题输入", "Problem Input"))
    project = current_project_or_stop()
    paths = ensure_project_dirs(project)
    config = load_project_config(project)

    st.info(
        text_pair(
            "系统不能直接从原始数据凭空判断超参数价值。Raw Dataset 模式会先运行小规模 profiling trials，得到 fitness 数据后再调用现有搜索空间诊断。",
            "The system cannot infer hyperparameter value from raw data alone. Raw Dataset mode first runs small profiling trials, then feeds fitness data into the existing diagnostics.",
        )
    )

    current_input_mode = config.get("input_mode", "table")
    default_problem_mode = "raw_dataset" if current_input_mode == "raw_dataset" else "trial_data"
    problem_mode = st.radio(
        text_pair("选择一种大模式（互斥）", "Choose one major mode (mutually exclusive)"),
        ["trial_data", "raw_dataset"],
        index=0 if default_problem_mode == "trial_data" else 1,
        format_func=lambda key: text_pair(*PROBLEM_INPUT_MODE_LABELS[key]),
        horizontal=True,
    )

    with st.container(border=True):
        if problem_mode == "raw_dataset":
            render_raw_dataset_profiler(project, paths)
        else:
            st.subheader(text_pair("Trial Data Diagnostics", "Trial Data Diagnostics"))
            st.caption(
                text_pair(
                    "这里处理已经有 fitness/trial results 的情况；CSV trial 和自定义 fitness 采样是互斥子选项，选一个即可。",
                    "This handles cases where fitness/trial results already exist; uploaded trial CSV and custom fitness sampling are mutually exclusive sub-options.",
                )
            )
            sub_mode = st.radio(
                text_pair("Trial 数据来源（互斥）", "Trial data source (mutually exclusive)"),
                ["table", "custom_fitness"],
                index=0 if current_input_mode != "custom_fitness" else 1,
                format_func=lambda key: text_pair(*INPUT_MODE_LABELS[key]),
                horizontal=True,
            )
            if sub_mode == "table":
                render_table_input(project, paths)
            else:
                render_custom_fitness_input(project, paths)


def render_raw_dataset_profiler(project: str, paths: dict[str, Any]) -> None:
    st.subheader(text_pair("Raw Dataset Search Profiler", "Raw Dataset Search Profiler"))
    st.caption(
        text_pair(
            "上传原始机器学习数据集后，系统会先运行低成本模型探测，生成 trial_results.csv，再把 trial 结果交给现有诊断模块。",
            "Upload a raw ML dataset; the system runs low-cost profiling trials, writes trial_results.csv, then sends those trials into the existing diagnostics.",
        )
    )

    st.markdown(f"**{text_pair('必填 1：上传原始数据集', 'Required 1: Upload raw dataset')}**")
    uploaded = st.file_uploader(
        text_pair("CSV / Excel 原始数据集", "CSV / Excel raw dataset"),
        type=["csv", "xlsx", "xls"],
        key="raw_dataset_upload",
    )
    if uploaded is not None and st.button(text_pair("保存原始数据集", "Save raw dataset"), type="primary"):
        try:
            df = save_raw_dataset_upload(project, uploaded)
            mark_step(project, "data_uploaded")
            st.success(text_pair("原始数据集已保存到 raw_dataset/raw_data.csv。", "Raw dataset saved to raw_dataset/raw_data.csv."))
            preview_dataframe(df)
        except Exception as exc:
            st.error(text_pair(f"保存失败：{exc}", f"Save failed: {exc}"))

    raw_path = raw_dataset_dir(project) / "raw_data.csv"
    profiler_data_path = clean_data_path(project) if should_use_clean_data(project, "raw_dataset") else raw_path
    df = None
    if profiler_data_path.exists():
        df = pd.read_csv(profiler_data_path)
        if profiler_data_path == clean_data_path(project):
            st.success(text_pair("当前 Raw Dataset profiling 将优先使用 data_quality/clean_data.csv。", "Raw Dataset profiling will prefer data_quality/clean_data.csv."))
        st.subheader(text_pair("数据预览", "Data preview"))
        preview_dataframe(df)
        st.write(text_pair("缺失值检查", "Missing value check"))
        st.dataframe(data_loader.missing_value_summary(df), use_container_width=True)
    else:
        st.info(text_pair("请先上传原始数据集，或在 Data Quality 页面生成 clean_data.csv。", "Upload a raw dataset first, or generate clean_data.csv in Data Quality."))
        return

    st.markdown(f"**{text_pair('必填 2：目标变量与任务', 'Required 2: Target and task')}**")
    previous = load_json(raw_dataset_dir(project) / "profiling_config.json", default={}) or {}
    columns = list(df.columns)
    default_target = previous.get("target_column") if previous.get("target_column") in columns else columns[-1]
    target_column = st.selectbox(text_pair("目标变量 target column", "Target column"), columns, index=columns.index(default_target), help=option_help("target_column", current_lang()))
    requested_task = st.selectbox(
        text_pair("任务类型", "Task type"),
        ["auto", "classification", "regression"],
        index=["auto", "classification", "regression"].index(previous.get("task_type", "auto")) if previous.get("task_type", "auto") in ["auto", "classification", "regression"] else 0,
    )
    effective_task = infer_task_type(df[target_column], requested_task)
    st.info(text_pair(f"实际用于 profiling 的任务类型：{effective_task}", f"Effective task type for profiling: {effective_task}"))

    metric_options = valid_metrics(effective_task, project_name=project)
    previous_metric = previous.get("metric_name")
    metric_name = st.selectbox(
        text_pair("评价指标", "Metric"),
        metric_options,
        index=metric_options.index(previous_metric) if previous_metric in metric_options else 0,
        help=option_help("metric_name", current_lang()),
    )
    if metric_name in {"rmse", "mae"}:
        st.caption(
            text_pair(
                "RMSE/MAE 会以原始正误差保存到 raw_metric_value；fitness 会转换为负值以统一 maximize 诊断逻辑。",
                "RMSE/MAE are saved as positive raw_metric_value; fitness is converted to a negative value for the unified maximize diagnostic logic.",
            )
        )

    st.markdown(f"**{text_pair('必填 3：候选模型', 'Required 3: Candidate models')}**")
    st.warning(
        text_pair(
            "自定义模型插件会执行本地 Python 代码，只上传自己信任的插件文件。",
            "Custom model plugins execute local Python code. Only upload plugin files you trust.",
        )
    )
    plugin_upload = st.file_uploader(
        text_pair("上传自定义模型插件 .py（选填）", "Upload custom model plugin .py (optional)"),
        type=["py"],
        key="custom_model_plugin_upload",
    )
    if plugin_upload is not None and st.button(text_pair("注册自定义模型插件", "Register custom model plugin")):
        try:
            path = save_plugin_upload(project, plugin_upload)
            st.success(text_pair(f"插件已保存并注册：{path.name}", f"Plugin saved and registered: {path.name}"))
        except Exception as exc:
            st.error(text_pair(f"插件注册失败：{exc}", f"Plugin registration failed: {exc}"))
    plugin_specs = load_plugin_specs(project)
    if plugin_specs:
        with st.expander(text_pair("已注册自定义模型插件", "Registered custom model plugins")):
            st.dataframe(pd.DataFrame(plugin_specs), use_container_width=True)

    model_options = available_model_options(effective_task, project_name=project)
    default_models = previous.get("candidate_models") or model_options[:]
    candidate_models = st.multiselect(
        text_pair("候选模型", "Candidate models"),
        model_options,
        default=[name for name in default_models if name in model_options],
        help=option_help("candidate_models", current_lang()),
    )
    availability = model_availability(effective_task, project_name=project)
    availability_df = pd.DataFrame(
        [
            {
                text_pair("模型", "model"): name,
                text_pair("状态", "status"): availability.get(name, "available"),
            }
            for name in model_options
        ]
    )
    st.dataframe(availability_df, use_container_width=True)

    st.markdown(f"**{text_pair('必填 4：探测预算', 'Required 4: Profiling budget')}**")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        trials_per_model = st.number_input("trials_per_model", min_value=1, max_value=50, value=int(previous.get("trials_per_model", 3)), step=1, help=option_help("trials_per_model", current_lang()))
    with c2:
        cv_folds = st.number_input("cv_folds", min_value=0, max_value=10, value=int(previous.get("cv_folds", 3)), step=1, help=option_help("cv_folds", current_lang()))
    with c3:
        random_seed = st.number_input("random_seed", value=int(previous.get("random_seed", 42)), step=1)
    with c4:
        test_size = st.number_input("test_size", min_value=0.05, max_value=0.5, value=float(previous.get("test_size", 0.2)), step=0.05, help=option_help("test_size", current_lang()))
    planned_trials = len([name for name in candidate_models if model_availability(effective_task, project_name=project).get(name) == "available"]) * int(trials_per_model)
    if planned_trials < 5:
        st.warning(
            text_pair(
                f"当前计划 trial 数约为 {planned_trials}，少于 5 条时 profiling 可以运行，但搜索空间诊断可能不可靠或无法启动。",
                f"Planned trials: about {planned_trials}. Profiling can run, but diagnostics may be unreliable or unavailable with fewer than 5 trials.",
            )
        )

    st.markdown(f"**{text_pair('选填', 'Optional')}**")
    reset = st.checkbox(text_pair("重新运行全部 profiling（旧 trial_results.csv 会归档，不删除）", "Rerun all profiling (old trial_results.csv is archived, not deleted)"), value=False)
    auto_diagnose = st.checkbox(text_pair("Profiling 完成后自动运行搜索空间诊断", "Automatically run diagnostics after profiling"), value=True)

    trial_path = raw_dataset_dir(project) / "trial_results.csv"
    if trial_path.exists():
        existing = pd.read_csv(trial_path)
        st.info(text_pair(f"已存在 trial_results.csv：{len(existing)} 行，可断点续跑。", f"trial_results.csv exists with {len(existing)} rows and can be resumed."))
        preview_dataframe(existing)

    if st.button(text_pair("Run Profiling / 运行探测", "Run Profiling"), type="primary"):
        if not candidate_models:
            st.error(text_pair("请至少选择一个候选模型。", "Select at least one candidate model."))
            return
        profiling_config = {
            "target_column": target_column,
            "task_type": requested_task,
            "effective_task_type": effective_task,
            "metric_name": metric_name,
            "candidate_models": candidate_models,
            "trials_per_model": int(trials_per_model),
            "cv_folds": int(cv_folds),
            "random_seed": int(random_seed),
            "test_size": float(test_size),
        }
        save_json(raw_dataset_dir(project) / "profiling_config.json", profiling_config)
        progress = st.progress(0.0)
        status_box = st.empty()
        metric_cols = st.columns(4)
        done_metric = metric_cols[0].empty()
        fail_metric = metric_cols[1].empty()
        best_metric = metric_cols[2].empty()
        state_metric = metric_cols[3].empty()

        def callback(event: dict[str, Any]) -> None:
            total = max(1, int(event["total"]))
            completed = int(event["completed"])
            progress.progress(min(1.0, completed / total))
            status_box.info(event["status"])
            done_metric.metric(text_pair("已完成 trial", "Completed trials"), completed)
            fail_metric.metric(text_pair("失败 trial", "Failed trials"), int(event["failed"]))
            best = event.get("current_best")
            best_metric.metric(text_pair("当前最佳 fitness", "Current best fitness"), "N/A" if best is None else f"{best:.6g}")
            state_metric.metric(text_pair("探测进度", "Profiling progress"), f"{completed}/{total}")

        try:
            run_raw_dataset_profiling(project, profiling_config, reset=reset, progress_callback=callback)
            mark_step(project, "profiling")
            variable_config = build_raw_dataset_variable_config(project)
            update_project_config(project, {"input_mode": "raw_dataset"})
            st.success(text_pair("Profiling 完成，trial_results.csv 已保存，并已生成诊断用 trial 数据。", "Profiling completed. trial_results.csv is saved and diagnostic trial data is ready."))
            st.dataframe(pd.read_csv(raw_dataset_dir(project) / "trial_results.csv"), use_container_width=True)
            st.dataframe(pd.DataFrame({"variable": variable_config["variables"]}), use_container_width=True)
            if auto_diagnose:
                st.info(text_pair("开始自动运行搜索空间诊断。", "Starting automatic search-space diagnostics."))
                diagnosis_progress = st.progress(0.0)
                diagnosis_status = st.empty()

                def diagnosis_callback(step: int, total: int, label_key: str) -> None:
                    diagnosis_progress.progress(step / total)
                    diagnosis_status.info(f"Step {step}/{total} {text_pair(*STEP_LABELS.get(label_key, (label_key, label_key)))}")

                result = run_diagnosis(project, diagnosis_callback)
                st.success(text_pair("诊断完成。", "Diagnosis completed."))
                st.dataframe(localize_value_table(result["value_table"]), use_container_width=True)
        except Exception as exc:
            st.error(text_pair(f"Profiling 失败：{exc}", f"Profiling failed: {exc}"))
            st.code(traceback.format_exc())


def render_table_input(project: str, paths: dict[str, Any]) -> None:
    st.subheader(text_pair("上传表格数据", "Upload table data"))
    st.markdown(f"**{text_pair('必填', 'Required')}**")
    st.caption(text_pair("上传 CSV / Excel，或加载内置样例数据。二者选其一即可。", "Upload CSV / Excel, or load the bundled sample data. Choose one."))

    uploaded = st.file_uploader(text_pair("CSV / Excel 文件", "CSV / Excel file"), type=["csv", "xlsx", "xls"], key="table_upload")
    cols = st.columns(2)
    with cols[0]:
        if uploaded is not None and st.button(text_pair("保存上传表格", "Save uploaded table"), type="primary"):
            try:
                df = data_loader.save_table_upload(uploaded, paths["input"] / "raw_data.csv")
                mark_step(project, "data_uploaded")
                update_project_config(project, {"input_mode": "table", "raw_data_file": str(paths["input"] / "raw_data.csv")})
                st.success(text_pair("上传数据已保存为 input/raw_data.csv。", "Uploaded data saved as input/raw_data.csv."))
                preview_dataframe(df)
            except Exception as exc:
                st.error(text_pair(f"上传失败：{exc}", f"Upload failed: {exc}"))
    with cols[1]:
        sample_path = SAMPLE_DATA_DIR / "hpo_sample.csv"
        if sample_path.exists() and st.button(text_pair("加载内置样例数据", "Load bundled sample data")):
            copy_sample_to_project(project, sample_path)
            mark_step(project, "data_uploaded")
            update_project_config(project, {"input_mode": "table"})
            st.success(text_pair("样例数据已复制到当前项目。", "Sample data copied into the current project."))

    raw_path = paths["input"] / "raw_data.csv"
    if raw_path.exists():
        st.subheader(text_pair("当前原始数据", "Current raw data"))
        df = pd.read_csv(raw_path)
        preview_dataframe(df)
        st.write(text_pair("缺失值检查", "Missing value check"))
        st.dataframe(data_loader.missing_value_summary(df), use_container_width=True)

    render_supplemental_images(project)


def render_custom_fitness_input(project: str, paths: dict[str, Any]) -> None:
    st.subheader(text_pair("自定义 fitness 并自动采样", "Custom fitness with auto sampling"))
    st.warning(
        text_pair(
            SECURITY_WARNING,
            "Custom fitness executes local Python code. Only run code you wrote or fully trust; v1 does not execute code online and does not automatically delete user files.",
        )
    )
    existing_sampling = load_json(paths["config"] / "sampling_config.json", default={}) or {}
    existing_objective = paths["config"] / "objective_function.py"
    objective_default = existing_objective.read_text(encoding="utf-8") if existing_objective.exists() else DEFAULT_OBJECTIVE_TEMPLATE

    st.markdown(f"**{text_pair('必填 1：搜索变量定义', 'Required 1: Search variable definitions')}**")
    variable_defaults = existing_sampling.get(
        "variable_definitions",
        [
            {"name": "learning_rate", "type": "float", "lower": 0.0001, "upper": 0.01, "scale": "log", "choices": ""},
            {"name": "batch_size", "type": "categorical", "lower": "", "upper": "", "scale": "linear", "choices": "16,32,64"},
            {"name": "depth", "type": "integer", "lower": 2, "upper": 6, "scale": "linear", "choices": ""},
            {"name": "augmentation_strength", "type": "float", "lower": 0.0, "upper": 1.0, "scale": "linear", "choices": ""},
        ],
    )
    variable_df = st.data_editor(
        pd.DataFrame(variable_defaults),
        num_rows="dynamic",
        use_container_width=True,
        key="custom_variable_defs",
        column_config={
            "type": st.column_config.SelectboxColumn("type", options=["float", "integer", "categorical"]),
            "scale": st.column_config.SelectboxColumn("scale", options=["linear", "log"]),
        },
    )

    st.markdown(f"**{text_pair('必填 2：fitness / objective 函数', 'Required 2: fitness / objective function')}**")
    uploaded_py = st.file_uploader(text_pair("上传 objective .py 文件（可替代手写代码）", "Upload objective .py file (can replace manual code)"), type=["py"], key="objective_upload")
    if uploaded_py is not None:
        objective_default = uploaded_py.getvalue().decode("utf-8")
    objective_code = st.text_area(text_pair("Python 代码", "Python code"), value=objective_default, height=320)

    st.markdown(f"**{text_pair('必填 3：采样设置', 'Required 3: Sampling settings')}**")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        n_samples = st.number_input("n_samples", min_value=1, value=int(existing_sampling.get("n_samples", 60)), step=1, help=option_help("n_samples", current_lang()))
    with c2:
        sampler_options = ["random", "latin_hypercube", "sobol", "halton"] + [record.name for record, _ in get_sampler_plugins(project)]
        current_sampler = existing_sampling.get("sampling_method", "random")
        sampling_method = st.selectbox(
            text_pair("采样方法", "Sampling method"),
            sampler_options,
            index=sampler_options.index(current_sampler) if current_sampler in sampler_options else 0,
            help=option_help("sampling_method", current_lang()),
        )
    with c3:
        seed = st.number_input(text_pair("随机种子", "Random seed"), value=int(existing_sampling.get("seed", 42)), step=1)
    with c4:
        direction = st.radio(
            text_pair("优化方向", "Objective direction"),
            ["maximize", "minimize"],
            index=0 if existing_sampling.get("objective_direction", "maximize") == "maximize" else 1,
            horizontal=True,
        )

    st.markdown(f"**{text_pair('选填', 'Optional')}**")
    generated_path = paths["input"] / "generated_samples.csv"
    if generated_path.exists():
        existing = pd.read_csv(generated_path)
        st.info(text_pair(f"已存在 generated_samples.csv：{len(existing)} 行。可继续未完成 sample_id。", f"generated_samples.csv exists with {len(existing)} rows. Unfinished sample_id values can be resumed."))
    reset = st.checkbox(text_pair("重新采样全部数据（旧文件归档为 .bak.csv，不删除）", "Resample all data (old file is archived as .bak.csv, not deleted)"), value=False)

    button_cols = st.columns(2)
    with button_cols[0]:
        if st.button(text_pair("保存自定义 fitness 配置", "Save custom fitness config")):
            try:
                variable_defs = clean_variable_definitions(variable_df.fillna("").to_dict("records"))
                save_objective_code(paths, objective_code)
                sampling_config = build_sampling_config(variable_defs, n_samples, sampling_method, seed, direction)
                save_json(paths["config"] / "sampling_config.json", sampling_config)
                save_variable_config_for_generated(project, variable_defs, direction)
                update_project_config(project, {"input_mode": "custom_fitness"})
                st.success(text_pair("自定义 fitness 配置已保存。", "Custom fitness config saved."))
            except Exception as exc:
                st.error(text_pair(f"保存失败：{exc}", f"Save failed: {exc}"))

    with button_cols[1]:
        if st.button(text_pair("运行 / 继续采样", "Run / Resume Sampling"), type="primary"):
            try:
                variable_defs = clean_variable_definitions(variable_df.fillna("").to_dict("records"))
                objective_path = save_objective_code(paths, objective_code)
                objective = load_objective_from_path(objective_path)
                sampling_config = build_sampling_config(variable_defs, n_samples, sampling_method, seed, direction)
                save_json(paths["config"] / "sampling_config.json", sampling_config)
                save_variable_config_for_generated(project, variable_defs, direction)
                update_project_config(project, {"input_mode": "custom_fitness", "generated_samples_file": str(generated_path)})
                render_sampling_progress(paths, variable_defs, objective, sampling_config, reset)
            except Exception as exc:
                st.error(text_pair(f"采样失败：{exc}", f"Sampling failed: {exc}"))
                st.code(traceback.format_exc())

    if generated_path.exists():
        st.subheader(text_pair("生成样本预览", "Generated samples preview"))
        preview_dataframe(pd.read_csv(generated_path))

    render_supplemental_images(project)


def build_sampling_config(variable_defs: list[dict[str, Any]], n_samples: int, sampling_method: str, seed: int, direction: str) -> dict[str, Any]:
    return {
        "variable_definitions": variable_defs,
        "n_samples": int(n_samples),
        "sampling_method": sampling_method,
        "seed": int(seed),
        "objective_direction": direction,
    }


def render_sampling_progress(paths: dict[str, Any], variable_defs: list[dict[str, Any]], objective: Any, sampling_config: dict[str, Any], reset: bool) -> None:
    progress = st.progress(0.0)
    status_box = st.empty()
    metric_cols = st.columns(4)
    done_metric = metric_cols[0].empty()
    fail_metric = metric_cols[1].empty()
    best_metric = metric_cols[2].empty()
    state_metric = metric_cols[3].empty()

    def callback(event: dict[str, Any]) -> None:
        total = max(1, int(event["total"]))
        completed = int(event["completed"])
        progress.progress(min(1.0, completed / total))
        status_box.info(event["status"])
        done_metric.metric(text_pair("已完成数量", "Completed"), completed)
        fail_metric.metric(text_pair("失败数量", "Failed"), int(event["failed"]))
        best = event.get("current_best")
        best_metric.metric(text_pair("当前最佳 fitness", "Current best fitness"), "N/A" if best is None else f"{best:.6g}")
        state_metric.metric(text_pair("当前采样进度", "Sampling progress"), f"{completed}/{total}")

    run_sampling(paths, variable_defs, objective, sampling_config, reset=reset, progress_callback=callback)
    mark_step(paths["root"].name, "data_uploaded")
    st.success(text_pair("采样完成。", "Sampling completed."))
    generated_path = paths["input"] / "generated_samples.csv"
    if generated_path.exists():
        preview_dataframe(pd.read_csv(generated_path))


def render_supplemental_images(project: str) -> None:
    st.divider()
    st.markdown(f"**{text_pair('选填：补充图像', 'Optional: Supplemental images')}**")
    st.caption(text_pair("第一版仅保存并在报告中列出，不参与正式诊断。", "In v1, images are saved and listed in reports, but not analyzed."))
    images = st.file_uploader(
        text_pair("上传 landscape / convergence curve / screenshot", "Upload landscape / convergence curve / screenshot"),
        type=["png", "jpg", "jpeg", "gif", "bmp", "webp"],
        accept_multiple_files=True,
        key="supplemental_images",
    )
    if images and st.button(text_pair("保存补充图像", "Save supplemental images")):
        saved = [save_uploaded_image(project, image) for image in images]
        st.success(text_pair(f"已保存 {len(saved)} 张图像。", f"Saved {len(saved)} images."))
    existing_images = list_uploaded_images(project)
    if existing_images:
        st.write(text_pair("已保存补充图像", "Saved supplemental images"))
        for image in existing_images:
            st.write(f"- {image.name}")


def page_variable_selection() -> None:
    st.title(text_pair("变量选择", "Variable Selection"))
    project = current_project_or_stop()
    paths = ensure_project_dirs(project)
    config = load_project_config(project)
    df = load_current_dataframe_for_config(project, include_failed=True)
    if df is None:
        st.info(text_pair("请先在问题输入页面完成一种输入方式。", "Complete one input mode in Problem Input first."))
        return

    preview_dataframe(df)
    previous = load_json(paths["config"] / "variable_config.json", default={}) or {}
    all_columns = list(df.columns)
    default_target = previous.get("target_column")
    if default_target not in all_columns:
        default_target = "fitness" if "fitness" in all_columns else all_columns[-1]

    excluded_defaults = set(previous.get("excluded_columns", []))
    excluded_defaults.update([c for c in ["status", "error_message", "runtime", "sample_id"] if c in all_columns])
    seed_defaults = previous.get("seed_columns", [c for c in all_columns if "seed" in c.lower()])
    group_defaults = previous.get("group_columns", [c for c in all_columns if "group" in c.lower() or "trial" in c.lower()])

    st.markdown(f"**{text_pair('必填', 'Required')}**")
    target = st.selectbox(text_pair("fitness / target 列", "fitness / target column"), all_columns, index=all_columns.index(default_target))
    direction = st.radio(
        text_pair("优化方向", "Objective direction"),
        ["maximize", "minimize"],
        index=0 if previous.get("objective_direction", "maximize") == "maximize" else 1,
        horizontal=True,
    )
    excluded = st.multiselect(text_pair("排除列", "Excluded columns"), all_columns, default=[c for c in excluded_defaults if c in all_columns])
    available_variables = [c for c in all_columns if c != target and c not in excluded]
    default_variables = previous.get("variables")
    if not default_variables:
        default_variables = [c for c in available_variables if c not in seed_defaults and c not in group_defaults]
    variables = st.multiselect(text_pair("搜索变量列", "Search variable columns"), available_variables, default=[c for c in default_variables if c in available_variables])

    st.markdown(f"**{text_pair('选填', 'Optional')}**")
    inferred_cats = data_loader.infer_categorical_columns(df, variables)
    default_cats = previous.get("categorical_columns", inferred_cats)
    categorical = st.multiselect(text_pair("分类变量列", "Categorical columns"), variables, default=[c for c in default_cats if c in variables])
    seed_columns = st.multiselect(text_pair("seed 列", "Seed columns"), all_columns, default=[c for c in seed_defaults if c in all_columns])
    group_columns = st.multiselect(text_pair("trial / group 列", "Trial / group columns"), all_columns, default=[c for c in group_defaults if c in all_columns])

    st.write(text_pair("缺失值检查", "Missing value check"))
    st.dataframe(data_loader.missing_value_summary(df), use_container_width=True)

    if st.button(text_pair("保存变量配置", "Save variable config"), type="primary"):
        variable_config = {
            "variables": variables,
            "target_column": target,
            "objective_direction": direction,
            "categorical_columns": categorical,
            "seed_columns": seed_columns,
            "group_columns": group_columns,
            "excluded_columns": excluded,
            "input_mode": config.get("input_mode", "table"),
        }
        save_json(paths["config"] / "variable_config.json", variable_config)
        st.success(text_pair("变量配置已保存。", "Variable config saved."))


def page_analysis_methods() -> None:
    st.title(text_pair("分析方法", "Analysis Methods"))
    project = current_project_or_stop()
    paths = ensure_project_dirs(project)
    previous = load_json(paths["config"] / "method_config.json", default={}) or {}
    custom_method_options = [f"Custom: {record.name}" for record, _ in get_analysis_plugins(project)]

    selected = st.multiselect(
        text_pair("选择分析方法", "Select analysis methods"),
        REQUIRED_METHODS + OPTIONAL_METHODS + custom_method_options,
        default=previous.get("selected_methods", REQUIRED_METHODS),
    )
    st.caption(text_pair("可选依赖未安装时会显示“该方法未安装，已跳过”，程序不会崩溃。", "When optional dependencies are missing, methods are shown as skipped and the app will not crash."))
    st.dataframe(optional_dependency_status(), use_container_width=True)

    run_mode = st.radio(
        text_pair("恢复 / 重跑策略", "Resume / rerun strategy"),
        list(RUN_MODE_LABELS),
        index=list(RUN_MODE_LABELS).index(previous.get("run_mode", "resume")) if previous.get("run_mode", "resume") in RUN_MODE_LABELS else 0,
        format_func=lambda key: text_pair(*RUN_MODE_LABELS[key]),
    )
    rerun_methods = []
    if run_mode == "rerun_methods":
        rerun_methods = st.multiselect(text_pair("选择需要重跑的方法", "Select methods to rerun"), selected, default=selected[:1])

    st.subheader(text_pair("Search Value 公式设置", "Search Value Formula Settings"))
    formula_config = load_formula_config(project)
    formula_mode = st.selectbox(
        text_pair("公式模式", "Formula mode"),
        ["weighted", "plugin"],
        index=0 if formula_config.get("mode", "weighted") == "weighted" else 1,
    )
    plugin_formulas = [record.name for record, _ in get_search_value_formula_plugins(project)]
    plugin_formula = ""
    if formula_mode == "plugin":
        plugin_formula = st.selectbox(
            text_pair("公式插件", "Formula plugin"),
            plugin_formulas or [""],
            index=0,
            help=text_pair("插件失败时会回退默认加权公式。", "If the plugin fails, the default weighted formula is used."),
        )
    weights = dict(formula_config.get("weights", DEFAULT_WEIGHTS))
    weight_cols = st.columns(3)
    for idx, key in enumerate(DEFAULT_WEIGHTS):
        with weight_cols[idx % 3]:
            weights[key] = st.number_input(key, value=float(weights.get(key, DEFAULT_WEIGHTS[key])), step=0.05)
    st.code("score = importance*w1 + sensitivity*w2 + interaction*w3 + stability*w4 + confidence*w5 - noise_penalty*noise")
    if st.button(text_pair("恢复默认权重", "Restore default weights")):
        weights = DEFAULT_WEIGHTS.copy()
        save_formula_config(project, {"mode": "weighted", "weights": weights, "plugin_formula": ""})
        st.success(text_pair("已恢复默认权重。", "Default weights restored."))
    if st.button(text_pair("保存公式设置", "Save formula settings")):
        save_formula_config(project, {"mode": formula_mode, "weights": weights, "plugin_formula": plugin_formula})
        st.success(text_pair("公式设置已保存。", "Formula settings saved."))
    if st.button(text_pair("仅重算 search value", "Recalculate search value only")):
        value_path = paths["outputs"] / "parameter_search_value.csv"
        if value_path.exists():
            value_table = apply_search_value_formula(project, pd.read_csv(value_path))
            value_table.to_csv(value_path, index=False)
        hyper_path = paths["outputs"] / "hyperparameter_level_search_value.csv"
        if hyper_path.exists():
            hyper = pd.read_csv(hyper_path)
            if not hyper.empty and "model_name" in hyper.columns:
                hyper = pd.concat([apply_search_value_formula(project, group) for _, group in hyper.groupby("model_name")], ignore_index=True)
                hyper.to_csv(hyper_path, index=False)
        st.success(text_pair("search value 已基于当前公式重算。", "Search value recalculated from the current formula."))

    st.subheader(text_pair("Checkpoint 状态", "Checkpoint status"))
    st.dataframe(checkpoint_summary(paths["checkpoints"]), use_container_width=True)

    if st.button(text_pair("保存方法配置", "Save method config"), type="primary"):
        method_config = {
            "selected_methods": selected,
            "run_mode": run_mode,
            "rerun_methods": rerun_methods,
            "search_value_formula": {"mode": formula_mode, "weights": weights, "plugin_formula": plugin_formula},
        }
        save_json(paths["config"] / "method_config.json", method_config)
        st.success(text_pair("分析方法配置已保存。", "Analysis method config saved."))


def page_run_diagnosis() -> None:
    st.title(text_pair("运行诊断", "Run Diagnosis"))
    project = current_project_or_stop()
    paths = ensure_project_dirs(project)
    project_config = load_project_config(project)
    variable_config = load_json(paths["config"] / "variable_config.json", default=None)
    method_config = load_json(paths["config"] / "method_config.json", default={"selected_methods": REQUIRED_METHODS})
    context = resolve_diagnosis_context(project, paths, project_config, variable_config)
    project_config = context["project_config"]
    variable_config = context["variable_config"]
    mode = context["mode"]
    for message in context["messages"]:
        st.info(message)

    if not variable_config:
        st.warning(text_pair("请先在变量选择页面保存变量配置。", "Save variable config in Variable Selection first."))
        return

    if context["missing_columns"]:
        st.error(
            text_pair(
                "当前变量配置和输入数据不匹配。系统已尝试自动切换到匹配的数据源，但仍缺少这些列：",
                "The current variable config does not match the input data. The app tried to switch to a matching data source, but these columns are still missing:",
            )
        )
        st.code(", ".join(context["missing_columns"]))
        st.info(
            text_pair(
                "请回到 Problem Input 选择正确输入模式，或在 Variable Selection 重新保存变量配置。如果这是 Raw Dataset profiling 结果，请确认 raw_dataset/trial_results.csv 存在。",
                "Go back to Problem Input and choose the correct input mode, or resave Variable Selection. If this is a Raw Dataset profiling result, make sure raw_dataset/trial_results.csv exists.",
            )
        )
        return

    st.write(text_pair("输入模式：", "Input mode:"), text_pair(*INPUT_MODE_LABELS.get(mode, INPUT_MODE_LABELS["table"])))
    st.write(text_pair("变量：", "Variables:"), ", ".join(variable_config.get("variables", [])))
    st.write(text_pair("目标列：", "Target:"), variable_config.get("target_column", "fitness"))
    st.write(text_pair("方法：", "Methods:"), ", ".join(method_config.get("selected_methods", REQUIRED_METHODS)))

    if mode == "custom_fitness":
        generated = paths["input"] / "generated_samples.csv"
        if not generated.exists():
            st.error(text_pair("当前为自定义 fitness 模式，但还没有 generated_samples.csv。请先运行采样。", "Current mode is custom fitness, but generated_samples.csv does not exist. Run sampling first."))
            return
        st.info(text_pair("将使用 generated_samples.csv 中 status=success 的样本进行诊断。", "Diagnosis will use rows with status=success in generated_samples.csv."))
    elif mode == "raw_dataset":
        diagnostic_data = raw_dataset_dir(project) / "diagnostic_trial_data.csv"
        trial_results = raw_dataset_dir(project) / "trial_results.csv"
        if not trial_results.exists():
            st.error(text_pair("当前为 Raw Dataset 模式，但还没有 trial_results.csv。请先运行 profiling。", "Current mode is Raw Dataset, but trial_results.csv does not exist. Run profiling first."))
            return
        if not diagnostic_data.exists():
            build_raw_dataset_variable_config(project)
        st.info(
            text_pair(
                "Raw Dataset 模式会使用 profiling trials 生成的 fitness 数据进行诊断，不会直接从原始数据凭空判断超参数价值。",
                "Raw Dataset mode diagnoses the fitness data produced by profiling trials; it does not infer hyperparameter value directly from raw data.",
            )
        )
    else:
        raw = paths["input"] / "raw_data.csv"
        if not raw.exists():
            st.error(text_pair("当前为表格模式，但还没有 raw_data.csv。请先上传表格或加载样例。", "Current mode is table mode, but raw_data.csv does not exist. Upload a table or load sample data first."))
            return

    if st.button(text_pair("运行诊断", "Run diagnosis"), type="primary"):
        progress = st.progress(0.0)
        status = st.empty()

        def callback(step: int, total: int, label_key: str) -> None:
            progress.progress(step / total)
            status.info(f"Step {step}/{total} {text_pair(*STEP_LABELS.get(label_key, (label_key, label_key)))}")

        try:
            result = run_diagnosis(project, callback)
            st.success(text_pair("诊断完成。", "Diagnosis completed."))
            st.write(text_pair("输出目录：", "Outputs:"), str(paths["outputs"]))
            st.dataframe(localize_value_table(result["value_table"]), use_container_width=True)
        except Exception as exc:
            st.error(text_pair(f"诊断失败：{exc}", f"Diagnosis failed: {exc}"))
            st.code(traceback.format_exc())


def page_results_dashboard() -> None:
    st.title(text_pair("结果面板", "Results Dashboard"))
    project = current_project_or_stop()
    paths = ensure_project_dirs(project)
    outputs = paths["outputs"]
    problem_path = outputs / "problem_diagnosis.json"
    value_path = outputs / "parameter_search_value.csv"
    interaction_path = outputs / "interaction_pairs.csv"
    budget_path = outputs / "budget_advice.csv"
    variable_config = load_json(paths["config"] / "variable_config.json", default={}) or {}

    if not problem_path.exists() or not value_path.exists():
        st.info(text_pair("还没有诊断结果。请先运行诊断。", "No diagnosis result yet. Run diagnosis first."))
        return

    problem = load_json(problem_path, default={})
    value_table = pd.read_csv(value_path)
    interaction_pairs = pd.read_csv(interaction_path) if interaction_path.exists() else pd.DataFrame()
    budget_table = pd.read_csv(budget_path) if budget_path.exists() else pd.DataFrame()
    df = load_current_dataframe_for_config(project, include_failed=False)

    st.subheader(text_pair("1. 问题类型诊断", "1. Problem type diagnosis"))
    st.write(", ".join(format_problem_type(item) for item in problem.get("problem_types", [])))
    st.metric(text_pair("置信度", "Confidence"), translate_confidence(problem.get("confidence", "")))
    if problem.get("warnings"):
        st.warning("\n".join(translate_warning(warning) for warning in problem["warnings"]))
    with st.expander(text_pair("证据 JSON", "Evidence JSON")):
        st.json(problem.get("evidence", {}))

    project_config = load_project_config(project)
    if project_config.get("input_mode") == "raw_dataset":
        render_raw_dataset_summary(project, value_table)

    st.subheader(text_pair("2. 参数搜索价值排名", "2. Parameter search value ranking"))
    display_value = localize_value_table(value_table)
    st.dataframe(display_value, use_container_width=True)
    if not value_table.empty:
        top = value_table.iloc[0]
        st.info(
            text_pair(
                f"当前最值得继续搜索的参数是 {top['parameter']}，建议：{translate_recommendation(top['recommendation'])}。",
                f"The parameter currently most worth searching is {top['parameter']}. Recommendation: {translate_recommendation(top['recommendation'])}.",
            )
        )
        plot_value = value_table.copy()
        plot_value["recommendation"] = plot_value["recommendation"].map(translate_recommendation)
        st.plotly_chart(plots.search_value_ranking(plot_value), use_container_width=True)
        st.plotly_chart(plots.importance_bar(value_table), use_container_width=True)

    st.subheader(text_pair("3. 主要参数交互", "3. Top interaction pairs"))
    st.dataframe(localize_interaction_table(interaction_pairs.head(20)), use_container_width=True)
    matrix_json = load_json(paths["checkpoints"] / "interaction_results.json", default={}) or {}
    if matrix_json.get("matrix"):
        matrix = pd.DataFrame(matrix_json["matrix"])
        st.plotly_chart(plots.interaction_heatmap(matrix), use_container_width=True)

    st.subheader(text_pair("4. 搜索预算建议", "4. Search budget advice"))
    st.caption(BUDGET_NOTE)
    st.dataframe(localize_budget_table(budget_table), use_container_width=True)
    if not budget_table.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plots.budget_chart(budget_table, "bar"), use_container_width=True)
        with c2:
            st.plotly_chart(plots.budget_chart(budget_table, "pie"), use_container_width=True)

    st.subheader(text_pair("5. 图表", "5. Charts"))
    if df is not None and variable_config:
        target = variable_config.get("target_column", "fitness")
        variables = variable_config.get("variables", [])
        st.plotly_chart(plots.target_distribution(df, target), use_container_width=True)
        st.plotly_chart(plots.correlation_heatmap(df, variables, target), use_container_width=True)
        if variables:
            selected_param = st.selectbox(text_pair("单个参数 vs fitness", "Single parameter vs fitness"), variables)
            st.plotly_chart(plots.parameter_vs_fitness(df, selected_param, target), use_container_width=True)
        if len(variables) >= 2:
            p1, p2 = st.columns(2)
            with p1:
                first = st.selectbox(text_pair("参数 1", "Parameter 1"), variables, index=0)
            with p2:
                second_options = [v for v in variables if v != first]
                second = st.selectbox(text_pair("参数 2", "Parameter 2"), second_options, index=0)
            st.plotly_chart(plots.two_parameter_fitness(df, first, second, target), use_container_width=True)


def page_export_report() -> None:
    st.title(text_pair("导出报告", "Export Report"))
    project = current_project_or_stop()
    paths = ensure_project_dirs(project)
    st.subheader(text_pair("报告选项", "Report Options"))
    templates = get_report_template_records(project)
    template_names = ["default"] + [record.path.name for record in templates]
    selected_template = st.selectbox(text_pair("报告模板", "Report template"), template_names, index=0)
    include_preliminary = st.checkbox(text_pair("导出初步解读", "Export preliminary interpretation"), value=True)
    include_detailed = st.checkbox(text_pair("导出详细解读", "Export detailed interpretation"), value=True)
    include_chart_interp = st.checkbox(text_pair("导出图表解读", "Export chart interpretations"), value=True)
    include_method_details = st.checkbox(text_pair("导出方法细节", "Export method details"), value=True)
    if st.button(text_pair("保存报告导出选项", "Save report export options")):
        updates = {"report_template": "" if selected_template == "default" else selected_template}
        update_project_config(project, updates)
        save_json(
            paths["config"] / "report_export_config.json",
            {
                "include_preliminary": include_preliminary,
                "include_detailed": include_detailed,
                "include_chart_interpretations": include_chart_interp,
                "include_method_details": include_method_details,
                "report_template": updates["report_template"],
            },
        )
        st.success(text_pair("报告选项已保存。重新运行诊断后会使用该模板。", "Report options saved. Rerun diagnosis to use the selected template."))
    if st.button(text_pair("使用当前结果重新生成报告", "Regenerate report from current results")):
        project_config = load_project_config(project)
        project_config["report_template"] = "" if selected_template == "default" else selected_template
        problem = load_json(paths["outputs"] / "problem_diagnosis.json", default={}) or {}
        value_table = _safe_read_csv(paths["outputs"] / "parameter_search_value.csv")
        interaction_pairs = _safe_read_csv(paths["outputs"] / "interaction_pairs.csv")
        budget_table = _safe_read_csv(paths["outputs"] / "budget_advice.csv")
        variable_config = load_json(paths["config"] / "variable_config.json", default={}) or {}
        generate_reports(
            paths,
            project_config,
            variable_config,
            problem,
            value_table,
            interaction_pairs,
            budget_table,
            list_uploaded_images(project),
            interpretations=load_interpretations(project),
            recommendations=load_json(paths["outputs"] / "recommendations.json", default=[]) or [],
        )
        st.success(text_pair("报告已重新生成。", "Report regenerated."))
    output_files = [
        paths["outputs"] / "diagnosis_report.md",
        paths["outputs"] / "diagnosis_report.html",
        paths["outputs"] / "diagnosis_report.json",
        paths["outputs"] / "parameter_search_value.csv",
        paths["outputs"] / "model_level_search_value.csv",
        paths["outputs"] / "hyperparameter_level_search_value.csv",
        paths["outputs"] / "interaction_pairs.csv",
        paths["outputs"] / "budget_advice.csv",
        paths["outputs"] / "problem_diagnosis.json",
    ]
    existing = [p for p in output_files if p.exists()]
    if not existing:
        st.info(text_pair("还没有可导出的结果。请先运行诊断。", "No exportable result yet. Run diagnosis first."))
        return
    for path in existing:
        st.write(str(path))
        mime = "text/html" if path.suffix == ".html" else "text/plain"
        if path.suffix == ".csv":
            mime = "text/csv"
        st.download_button(
            f"Download {path.name}",
            data=path.read_bytes(),
            file_name=path.name,
            mime=mime,
            key=f"download_{path.name}",
        )
    images = list_uploaded_images(project)
    st.subheader(text_pair("用户上传的补充图像", "User-uploaded supplemental images"))
    if images:
        for image in images:
            st.write(f"- {image.name}: {image}")
    else:
        st.write("None")


def render_raw_dataset_summary(project: str, value_table: pd.DataFrame) -> None:
    summary = profiling_summary(project)
    if not summary:
        return
    st.subheader(text_pair("Raw Dataset Profiling Summary", "Raw Dataset Profiling Summary"))
    st.caption(
        text_pair(
            "这些结论来自小规模 profiling trials 产生的 fitness 数据，而不是直接从原始数据凭空推断。",
            "These conclusions come from small profiling trials and their fitness values, not from raw data alone.",
        )
    )
    c1, c2, c3 = st.columns(3)
    c1.metric(text_pair("成功 trial", "Successful trials"), summary.get("n_success", 0))
    c2.metric(text_pair("失败 trial", "Failed trials"), summary.get("n_failed", 0))
    c3.metric(text_pair("最优模型", "Best model"), summary.get("best_model", "N/A"))

    best_trial = summary.get("best_trial", {})
    if best_trial:
        with st.expander(text_pair("最优 trial", "Best trial"), expanded=True):
            st.json(best_trial)

    model_stats = summary.get("model_stats")
    if isinstance(model_stats, pd.DataFrame) and not model_stats.empty:
        display_stats = model_stats.rename(
            columns={
                "model_name": text_pair("模型", "model"),
                "count": text_pair("trial 数", "trial count"),
                "mean": text_pair("平均表现", "mean performance"),
                "std": text_pair("稳定性 std", "stability std"),
                "max": text_pair("最佳表现", "best performance"),
            }
        )
        st.write(text_pair("各模型平均表现与稳定性", "Average performance and stability by model"))
        st.dataframe(display_stats, use_container_width=True)

    if value_table is None or value_table.empty:
        return
    model_row = value_table[value_table["parameter"].eq("model_name")]
    if not model_row.empty:
        row = model_row.iloc[0]
        st.info(
            text_pair(
                f"最值得继续搜索的模型维度：model_name，搜索价值分数 {row['search_value_score']:.2f}，建议 {translate_recommendation(row['recommendation'])}。",
                f"Model dimension worth continuing: model_name, search value {row['search_value_score']:.2f}, recommendation {translate_recommendation(row['recommendation'])}.",
            )
        )

    hyper_rows = value_table[value_table["parameter"].ne("model_name")].copy()
    if not hyper_rows.empty:
        st.write(text_pair("最值得继续搜索的超参数", "Hyperparameters most worth further search"))
        st.dataframe(localize_value_table(hyper_rows.head(10)), use_container_width=True)
        freeze_rows = hyper_rows[hyper_rows["recommendation"].eq("freeze or deprioritize")]
        st.write(text_pair("建议冻结或降低优先级的超参数", "Hyperparameters to freeze or deprioritize"))
        if freeze_rows.empty:
            st.write(text_pair("暂无明显需要冻结的超参数。", "No obvious hyperparameters to freeze."))
        else:
            st.dataframe(localize_value_table(freeze_rows), use_container_width=True)

        next_rows = hyper_rows[hyper_rows["recommendation"].isin(["fine search", "coarse search", "joint search with another parameter", "collect more data"])].copy()
        next_rows["next_round_hint"] = next_rows["recommendation"].map(
            {
                "fine search": text_pair("缩窄范围，增加采样密度", "Narrow the range and sample more densely"),
                "coarse search": text_pair("保留较粗范围继续探索", "Keep a coarse range for continued exploration"),
                "joint search with another parameter": text_pair("与高交互参数联合设计搜索", "Design joint search with interacting parameters"),
                "collect more data": text_pair("先增加 profiling trials", "Collect more profiling trials first"),
            }
        )
        st.write(text_pair("建议下一轮搜索空间", "Suggested next-round search space"))
        st.dataframe(
            next_rows[["parameter", "search_value_score", "interaction_score", "recommendation", "next_round_hint"]].rename(
                columns={
                    "parameter": text_pair("参数", "parameter"),
                    "search_value_score": text_pair("搜索价值分数", "search_value_score"),
                    "interaction_score": text_pair("交互分数", "interaction_score"),
                    "recommendation": text_pair("建议", "recommendation"),
                    "next_round_hint": text_pair("下一轮提示", "next_round_hint"),
                }
            ),
            use_container_width=True,
        )


def preview_dataframe(df: pd.DataFrame, rows: int = 50) -> None:
    st.write(f"Rows: {len(df)}, Columns: {len(df.columns)}")
    st.dataframe(df.head(rows), use_container_width=True)


def save_variable_config_for_generated(project: str, variable_defs: list[dict[str, Any]], direction: str) -> None:
    paths = ensure_project_dirs(project)
    variables = [spec["name"] for spec in variable_defs]
    categorical = [spec["name"] for spec in variable_defs if spec["type"] == "categorical"]
    variable_config = {
        "variables": variables,
        "target_column": "fitness",
        "objective_direction": direction,
        "categorical_columns": categorical,
        "seed_columns": [],
        "group_columns": [],
        "excluded_columns": ["status", "error_message", "runtime", "sample_id"],
        "input_mode": "custom_fitness",
    }
    save_json(paths["config"] / "variable_config.json", variable_config)


def load_current_dataframe_for_config(project: str, include_failed: bool = False) -> pd.DataFrame | None:
    paths = ensure_project_dirs(project)
    config = load_project_config(project)
    if config.get("input_mode") == "raw_dataset":
        path = raw_dataset_dir(project) / "diagnostic_trial_data.csv"
        if not path.exists():
            trial_path = raw_dataset_dir(project) / "trial_results.csv"
            if not trial_path.exists():
                return None
            build_raw_dataset_variable_config(project)
        df = pd.read_csv(path)
        if not include_failed and "status" in df.columns:
            df = df[df["status"].eq("success")].copy()
        if not include_failed and "fitness" in df.columns:
            df = df[pd.to_numeric(df["fitness"], errors="coerce").notna()].copy()
        return df
    if config.get("input_mode") == "custom_fitness":
        path = paths["input"] / "generated_samples.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path)
        if not include_failed and "status" in df.columns:
            df = df[df["status"].eq("success")].copy()
        if not include_failed and "fitness" in df.columns:
            df = df[pd.to_numeric(df["fitness"], errors="coerce").notna()].copy()
        return df
    path = paths["input"] / "raw_data.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


VALID_INPUT_MODES = {"table", "custom_fitness", "raw_dataset"}


def resolve_diagnosis_context(
    project: str,
    paths: dict[str, Any],
    project_config: dict[str, Any],
    variable_config: dict[str, Any] | None,
    persist: bool = True,
) -> dict[str, Any]:
    messages: list[str] = []
    config = dict(variable_config or {})
    project_mode = project_config.get("input_mode", "table")
    mode = project_mode if project_mode in VALID_INPUT_MODES else "table"
    configured_mode = config.get("input_mode")

    if configured_mode in VALID_INPUT_MODES and configured_mode != mode:
        candidate_config = _config_for_mode(project, paths, configured_mode, config)
        if _input_source_exists(project, paths, configured_mode) and not _missing_columns_for_mode(project, paths, configured_mode, candidate_config):
            mode = configured_mode
            config = candidate_config
            messages.append(
                text_pair(
                    f"检测到变量配置属于 {configured_mode}，已自动切换诊断输入模式，避免使用不匹配的数据表。",
                    f"Detected variable config for {configured_mode}; switched the diagnosis input mode automatically to avoid using a mismatched table.",
                )
            )

    config = _config_for_mode(project, paths, mode, config)
    missing = _missing_columns_for_mode(project, paths, mode, config)
    if missing:
        tried: set[str] = set()
        candidates = [configured_mode, "raw_dataset", "custom_fitness", "table"]
        for candidate in candidates:
            if candidate not in VALID_INPUT_MODES or candidate in tried or candidate == mode:
                continue
            tried.add(candidate)
            if not _input_source_exists(project, paths, candidate):
                continue
            candidate_config = _config_for_mode(project, paths, candidate, config)
            candidate_missing = _missing_columns_for_mode(project, paths, candidate, candidate_config)
            if not candidate_missing:
                messages.append(
                    text_pair(
                        f"当前 {mode} 数据缺少变量配置中的列，已自动改用 {candidate} 数据源。",
                        f"The current {mode} data is missing configured columns; switched to the {candidate} data source.",
                    )
                )
                mode = candidate
                config = candidate_config
                missing = []
                break

    if persist and mode != project_mode:
        update_project_config(project, {"input_mode": mode})
        project_config = {**project_config, "input_mode": mode}

    return {
        "project_config": {**project_config, "input_mode": mode},
        "variable_config": config,
        "mode": mode,
        "messages": messages,
        "missing_columns": missing,
    }


def _config_for_mode(project: str, paths: dict[str, Any], mode: str, variable_config: dict[str, Any] | None) -> dict[str, Any]:
    config = dict(variable_config or {})
    if mode != "raw_dataset":
        return config

    trial_path = raw_dataset_dir(project) / "trial_results.csv"
    diagnostic_path = raw_dataset_dir(project) / "diagnostic_trial_data.csv"
    if not trial_path.exists() and not diagnostic_path.exists():
        return config

    needs_rebuild = not config or config.get("input_mode") != "raw_dataset" or not diagnostic_path.exists()
    if not needs_rebuild:
        missing = _missing_columns_for_mode(project, paths, "raw_dataset", config, rebuild_raw_config=False)
        needs_rebuild = bool(missing)
    if needs_rebuild:
        return build_raw_dataset_variable_config(project)
    return config


def _input_source_exists(project: str, paths: dict[str, Any], mode: str) -> bool:
    if mode == "raw_dataset":
        directory = raw_dataset_dir(project)
        return (directory / "diagnostic_trial_data.csv").exists() or (directory / "trial_results.csv").exists()
    if mode == "custom_fitness":
        return (paths["input"] / "generated_samples.csv").exists()
    if mode == "table":
        return (paths["input"] / "raw_data.csv").exists() or should_use_clean_data(project, "table")
    return False


def _missing_columns_for_mode(
    project: str,
    paths: dict[str, Any],
    mode: str,
    variable_config: dict[str, Any] | None,
    rebuild_raw_config: bool = True,
) -> list[str]:
    if not variable_config:
        return []
    config = variable_config
    if mode == "raw_dataset" and rebuild_raw_config:
        config = _config_for_mode(project, paths, mode, variable_config)
    try:
        df = data_loader.load_project_input(paths, mode)
    except Exception:
        return ["<input data>"]
    return _missing_required_columns(df, config)


def _missing_required_columns(df: pd.DataFrame, variable_config: dict[str, Any]) -> list[str]:
    required = list(variable_config.get("variables", []))
    target = variable_config.get("target_column", "fitness")
    if target:
        required.append(target)
    seen: set[str] = set()
    missing: list[str] = []
    for column in required:
        if column in seen:
            continue
        seen.add(column)
        if column not in df.columns:
            missing.append(column)
    return missing


def optional_dependency_status() -> pd.DataFrame:
    import importlib.util

    mapping = {
        "SHAP importance / interaction": "shap",
        "fANOVA-style importance": "optuna",
        "Morris / Sobol sensitivity": "SALib",
        "XGBoost model": "xgboost",
        "LightGBM model": "lightgbm",
        "CatBoost model": "catboost",
    }
    rows = []
    for method, package in mapping.items():
        installed = importlib.util.find_spec(package) is not None
        rows.append(
            {
                text_pair("方法", "method"): method,
                text_pair("依赖包", "package"): package,
                text_pair("状态", "status"): text_pair("已安装", "installed") if installed else text_pair("该方法未安装，已跳过", "Not installed; skipped"),
            }
        )
    return pd.DataFrame(rows)


def checkpoint_summary(checkpoints_dir: Any) -> pd.DataFrame:
    names = [
        "preprocessing.pkl",
        "encoded_data.pkl",
        "surrogate_model.pkl",
        "rf_importance.json",
        "extratrees_importance.json",
        "permutation_importance.json",
        "mutual_info.json",
        "correlation.json",
        "shap_importance.json",
        "interaction_results.json",
        "problem_type.json",
        "budget_advice.json",
    ]
    return pd.DataFrame(
        [{text_pair("checkpoint", "checkpoint"): name, text_pair("是否存在", "exists"): (checkpoints_dir / name).exists()} for name in names]
    )


def run_diagnosis(project: str, progress_callback: Any | None = None) -> dict[str, Any]:
    paths = ensure_project_dirs(project)
    project_config = load_project_config(project)
    variable_config = load_json(paths["config"] / "variable_config.json", default={})
    context = resolve_diagnosis_context(project, paths, project_config, variable_config)
    project_config = context["project_config"]
    variable_config = context["variable_config"]
    mode = context["mode"]
    if context["missing_columns"]:
        raise ValueError(
            "Variable config does not match the active input data. Missing required columns: "
            f"{context['missing_columns']}. Re-select the input mode or save Variable Selection again."
        )
    method_config = load_json(paths["config"] / "method_config.json", default={"selected_methods": REQUIRED_METHODS})
    selected_methods = method_config.get("rerun_methods") or method_config.get("selected_methods", REQUIRED_METHODS)

    def step(number: int, label_key: str) -> None:
        if progress_callback:
            progress_callback(number, 8, label_key)

    step(1, "read_data")
    df = data_loader.load_project_input(paths, mode)
    if len(df) < 5:
        raise ValueError("At least 5 successful rows are required for diagnosis.")

    step(2, "preprocess")
    prepared = prepare_dataset(df, variable_config)
    save_checkpoint(paths["checkpoints"] / "preprocessing.pkl", prepared["metadata"])
    save_checkpoint(
        paths["checkpoints"] / "encoded_data.pkl",
        {
            "X": prepared["X"],
            "y": prepared["y"],
            "y_original": prepared["y_original"],
            "processed_data": prepared["processed_data"],
        },
    )

    step(3, "train_surrogate")
    trained = train_surrogate_model(prepared["X"], prepared["y"])
    save_checkpoint(
        paths["checkpoints"] / "surrogate_model.pkl",
        {"model": trained["model"], "metrics": trained["metrics"]},
    )

    step(4, "importance")
    importance = compute_importance_methods(
        prepared["X"],
        prepared["y"],
        prepared["metadata"],
        selected_methods,
        trained["model"],
        project_name=project,
    )
    for name, scores in importance["method_scores"].items():
        checkpoint_name = {
            "rf_importance": "rf_importance.json",
            "extratrees_importance": "extratrees_importance.json",
            "permutation_importance": "permutation_importance.json",
            "mutual_info": "mutual_info.json",
            "correlation": "correlation.json",
            "shap_importance": "shap_importance.json",
        }.get(name, f"{name}.json")
        save_json(paths["checkpoints"] / checkpoint_name, scores)
    save_json(
        paths["checkpoints"] / "importance_warnings.json",
        {"skipped": importance["skipped"], "warnings": importance["warnings"]},
    )

    step(5, "interactions")
    interactions = compute_pairwise_interactions(prepared["X"], prepared["y"], prepared["metadata"])
    interaction_pairs = interactions["pairs"]
    interaction_matrix = interactions["matrix"]
    save_json(
        paths["checkpoints"] / "interaction_results.json",
        {
            "pairs": interaction_pairs.to_dict(orient="records") if not interaction_pairs.empty else [],
            "matrix": interaction_matrix.to_dict(),
            "parameter_interaction_scores": interactions["parameter_interaction_scores"],
        },
    )
    interaction_pairs.to_csv(paths["outputs"] / "interaction_pairs.csv", index=False)

    value_table = build_parameter_search_value_table(
        importance["method_scores"],
        interactions["parameter_interaction_scores"],
        prepared["metadata"],
        len(prepared["X"]),
    )
    value_table = add_confidence_to_value_table(
        value_table,
        prepared["processed_data"],
        importance["method_scores"],
        trained["metrics"],
    )
    value_table = apply_search_value_formula(project, value_table)
    value_table.to_csv(paths["outputs"] / "parameter_search_value.csv", index=False)

    layered_outputs: dict[str, pd.DataFrame] = {}
    if project_config.get("input_mode") == "raw_dataset":
        trial_path = raw_dataset_dir(project) / "trial_results.csv"
        if trial_path.exists():
            trial_results = pd.read_csv(trial_path)
            model_level = compute_model_level_search_value(trial_results)
            hyperparameter_level = compute_hyperparameter_level_search_value(trial_results)
            if not hyperparameter_level.empty and "model_name" in hyperparameter_level.columns:
                hyperparameter_level = pd.concat(
                    [apply_search_value_formula(project, group) for _, group in hyperparameter_level.groupby("model_name")],
                    ignore_index=True,
                )
            model_level.to_csv(paths["outputs"] / "model_level_search_value.csv", index=False)
            hyperparameter_level.to_csv(paths["outputs"] / "hyperparameter_level_search_value.csv", index=False)
            layered_outputs = {
                "model_level": model_level,
                "hyperparameter_level": hyperparameter_level,
            }

    step(6, "problem_type")
    problem = detect_problem_types(
        prepared["X"],
        prepared["y"],
        prepared["y_original"],
        prepared["processed_data"],
        prepared["metadata"],
        variable_config,
        trained["model"],
        trained["metrics"],
        value_table,
        interaction_pairs,
    )
    problem = apply_custom_problem_rules(project, problem)
    save_json(paths["checkpoints"] / "problem_type.json", problem)
    save_json(paths["outputs"] / "problem_diagnosis.json", problem)

    step(7, "budget")
    budget = generate_budget_advice(value_table)
    budget.to_csv(paths["outputs"] / "budget_advice.csv", index=False)
    save_json(paths["checkpoints"] / "budget_advice.json", budget.to_dict(orient="records"))
    recommendation_context = {
        "problem_diagnosis": problem,
        "search_value_results": value_table,
        "model_level_results": layered_outputs.get("model_level", pd.DataFrame()),
        "hyperparameter_level_results": layered_outputs.get("hyperparameter_level", pd.DataFrame()),
        "interaction_results": interaction_pairs,
        "budget_advice": budget,
        "data_quality_report": load_json(paths["root"] / "data_quality" / "data_quality_report.json", default={}) or {},
    }
    recommendations = generate_recommendations(project, recommendation_context, paths["outputs"] / "recommendations.json")

    step(8, "export")
    plots.save_standard_figures(paths["figures"], df, value_table, interaction_matrix, budget, variable_config)
    interpretations = generate_interpretations(project, recommendation_context)
    mark_step(project, "diagnosis", completed_methods={name: True for name in importance["method_scores"]})
    mark_step(project, "interpretation")
    generate_reports(
        paths,
        project_config,
        variable_config,
        problem,
        value_table,
        interaction_pairs,
        budget,
        list_uploaded_images(project),
        interpretations=interpretations,
        recommendations=recommendations,
    )
    return {
        "value_table": value_table,
        "problem": problem,
        "interaction_pairs": interaction_pairs,
        "budget": budget,
        "layered_outputs": layered_outputs,
        "skipped": importance["skipped"],
        "warnings": importance["warnings"],
    }


def translate_recommendation(value: Any) -> str:
    value = "" if pd.isna(value) else str(value)
    zh = RECOMMENDATION_ZH.get(value, value)
    return text_pair(zh, value)


def translate_joint_recommendation(value: Any) -> str:
    value = "" if pd.isna(value) else str(value)
    zh = JOINT_RECOMMENDATION_ZH.get(value, value)
    return text_pair(zh, value)


def format_problem_type(value: str) -> str:
    return text_pair(value, PROBLEM_TYPE_EN.get(value, value))


def translate_confidence(value: Any) -> str:
    mapping = {
        "high": ("高", "high"),
        "medium": ("中", "medium"),
        "medium-low": ("中-低", "medium-low"),
        "low": ("低", "low"),
        "very low": ("很低", "very low"),
    }
    key = str(value)
    return text_pair(*mapping.get(key, (key, key)))


def translate_warning(warning: str) -> str:
    if "数据量少于 30 行" in warning:
        return text_pair(warning, "Fewer than 30 rows; diagnostic conclusions may be unreliable.")
    if "surrogate model R2" in warning:
        return text_pair(warning, "Surrogate model R2 is low; the space may be noisy, undersampled, or strongly non-smooth.")
    if "target 几乎没有变化" in warning:
        return text_pair(warning, "The target barely changes, so parameter search value cannot be assessed reliably.")
    return warning


def localize_value_table(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    display = df.copy()
    if "recommendation" in display.columns:
        display["recommendation"] = display["recommendation"].map(translate_recommendation)
    for confidence_col in ["confidence_label", "confidence"]:
        if confidence_col in display.columns:
            display[confidence_col] = display[confidence_col].map(translate_confidence)
    return display.rename(
        columns={
            "parameter": text_pair("参数", "parameter"),
            "search_value_score": text_pair("搜索价值分数", "search_value_score"),
            "importance_score": text_pair("重要性分数", "importance_score"),
            "sensitivity_score": text_pair("敏感性分数", "sensitivity_score"),
            "interaction_score": text_pair("交互分数", "interaction_score"),
            "stability_score": text_pair("稳定性分数", "stability_score"),
            "confidence_score": text_pair("置信度分数", "confidence_score"),
            "confidence_label": text_pair("置信度", "confidence"),
            "confidence": text_pair("置信度", "confidence"),
            "confidence_reason": text_pair("置信度依据", "confidence_reason"),
            "recommendation": text_pair("建议", "recommendation"),
        }
    )


def localize_interaction_table(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    display = df.copy()
    if "joint_search_recommendation" in display.columns:
        display["joint_search_recommendation"] = display["joint_search_recommendation"].map(translate_joint_recommendation)
    return display.rename(
        columns={
            "parameter_1": text_pair("参数 1", "parameter_1"),
            "parameter_2": text_pair("参数 2", "parameter_2"),
            "raw_interaction_score": text_pair("原始交互分数", "raw_interaction_score"),
            "pair_surrogate_r2": "pair_surrogate_r2",
            "interaction_score": text_pair("交互分数", "interaction_score"),
            "joint_search_recommendation": text_pair("联合搜索建议", "joint_search_recommendation"),
        }
    )


def localize_budget_table(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    display = df.copy()
    if "rationale" in display.columns:
        display["rationale"] = display["rationale"].map(translate_budget_rationale)
    return display.rename(
        columns={
            "parameter": text_pair("参数", "parameter"),
            "budget_percent": text_pair("预算占比 %", "budget_percent %"),
            "rationale": text_pair("理由", "rationale"),
        }
    )


def translate_budget_rationale(value: Any) -> str:
    value = "" if pd.isna(value) else str(value)
    replacements = {
        "fine search": "精细搜索",
        "coarse search": "粗粒度搜索",
        "freeze or deprioritize": "冻结或降低优先级",
        "joint search with another parameter": "与其他参数联合搜索",
        "collect more data": "收集更多数据",
        "high interaction signal, reserve budget for joint trials.": "交互信号高，建议保留预算做联合试验。",
        "high estimated search value.": "估计搜索价值高。",
        "moderate signal, keep a controlled budget.": "信号中等，保留受控预算。",
        "low current evidence of search value.": "当前搜索价值证据较弱。",
    }
    zh = value
    for en, cn in replacements.items():
        zh = zh.replace(en, cn)
    return text_pair(zh, value)


def render_raw_dataset_summary(project: str, value_table: pd.DataFrame) -> None:
    summary = profiling_summary(project)
    if not summary:
        return
    st.subheader(text_pair("Raw Dataset Profiling Summary", "Raw Dataset Profiling Summary"))
    st.caption(
        text_pair(
            "这些结论来自小规模 profiling trials 产生的 fitness 数据，而不是直接从原始数据凭空推断。Raw Dataset 模式下建议优先阅读分层结果。",
            "These conclusions come from small profiling trials and their fitness values, not from raw data alone. In Raw Dataset mode, read the layered results first.",
        )
    )
    c1, c2, c3 = st.columns(3)
    c1.metric(text_pair("成功 trial", "Successful trials"), summary.get("n_success", 0))
    c2.metric(text_pair("失败 trial", "Failed trials"), summary.get("n_failed", 0))
    c3.metric(text_pair("最优模型", "Best model"), summary.get("best_model", "N/A"))

    paths = ensure_project_dirs(project)
    trial_path = raw_dataset_dir(project) / "trial_results.csv"
    if trial_path.exists():
        trials = pd.read_csv(trial_path)
        metric_cols = [
            col
            for col in [
                "trial_id",
                "model_name",
                "metric_name",
                "raw_metric_value",
                "metric_direction",
                "normalized_fitness",
                "fitness",
                "status",
            ]
            if col in trials.columns
        ]
        with st.expander(text_pair("Trial metric 保存格式", "Trial metric storage format")):
            st.caption(
                text_pair(
                    "raw_metric_value 是原始指标；fitness 是为了统一 maximize 逻辑而得到的诊断分数。RMSE/MAE 的 raw_metric_value 保持正值，fitness 可能为负值。",
                    "raw_metric_value is the original metric; fitness is the maximize-oriented diagnostic score. For RMSE/MAE, raw_metric_value stays positive while fitness may be negative.",
                )
            )
            st.dataframe(trials[metric_cols].head(30), use_container_width=True)

    best_trial = summary.get("best_trial", {})
    if best_trial:
        with st.expander(text_pair("最优 trial", "Best trial"), expanded=False):
            st.json(best_trial)

    tab_model, tab_hyper, tab_overall = st.tabs(
        [
            text_pair("Model-level", "Model-level"),
            text_pair("Hyperparameter-level", "Hyperparameter-level"),
            text_pair("Overall diagnosis", "Overall diagnosis"),
        ]
    )

    model_level_path = paths["outputs"] / "model_level_search_value.csv"
    hyper_level_path = paths["outputs"] / "hyperparameter_level_search_value.csv"

    with tab_model:
        if model_level_path.exists():
            model_level = pd.read_csv(model_level_path)
            st.dataframe(localize_model_level_table(model_level), use_container_width=True)
            if not model_level.empty:
                top_model = model_level.iloc[0]
                st.info(
                    text_pair(
                        f"当前最值得继续验证的模型族：{top_model['model_name']}，模型搜索价值 {top_model['model_search_value_score']:.2f}，置信度 {translate_confidence(top_model.get('confidence_label', ''))}。",
                        f"Model family most worth validating next: {top_model['model_name']}, model search value {top_model['model_search_value_score']:.2f}, confidence {translate_confidence(top_model.get('confidence_label', ''))}.",
                    )
                )
        else:
            model_stats = summary.get("model_stats")
            if isinstance(model_stats, pd.DataFrame) and not model_stats.empty:
                st.info(text_pair("尚未运行分层诊断，先展示 profiling 聚合统计。", "Layered diagnosis has not run yet; showing profiling aggregates."))
                st.dataframe(model_stats, use_container_width=True)

    with tab_hyper:
        if hyper_level_path.exists():
            hyper_level = pd.read_csv(hyper_level_path)
            if hyper_level.empty:
                st.info(text_pair("没有可展示的模型内超参数结果。", "No within-model hyperparameter result is available."))
            else:
                model_names = sorted(hyper_level["model_name"].dropna().unique().tolist())
                selected_model = st.selectbox(text_pair("模型族", "Model family"), model_names, key="hyper_level_model_filter")
                selected_hyper = hyper_level[hyper_level["model_name"].eq(selected_model)].copy()
                st.dataframe(localize_hyperparameter_level_table(selected_hyper), use_container_width=True)

                freeze_rows = selected_hyper[selected_hyper["recommendation"].eq("freeze or deprioritize")]
                st.write(text_pair("建议冻结或降低优先级的超参数", "Hyperparameters to freeze or deprioritize"))
                if freeze_rows.empty:
                    st.write(text_pair("暂未发现明显需要冻结的超参数。", "No obvious hyperparameters to freeze."))
                else:
                    st.dataframe(localize_hyperparameter_level_table(freeze_rows), use_container_width=True)

                next_rows = selected_hyper[
                    selected_hyper["recommendation"].isin(["fine search", "coarse search", "joint search with another parameter", "collect more trials", "collect more data"])
                ].copy()
                if not next_rows.empty:
                    next_rows["next_round_hint"] = next_rows["recommendation"].map(
                        {
                            "fine search": text_pair("缩小范围，增加采样密度", "Narrow the range and sample more densely"),
                            "coarse search": text_pair("保留较宽范围并继续探索", "Keep a coarse range for continued exploration"),
                            "joint search with another parameter": text_pair("与高交互参数联合设计搜索", "Design joint search with interacting parameters"),
                            "collect more trials": text_pair("先增加该模型族的 profiling trials", "Collect more profiling trials for this model family first"),
                            "collect more data": text_pair("先增加 profiling trials", "Collect more profiling trials first"),
                        }
                    )
                    st.write(text_pair("建议下一轮搜索空间", "Suggested next-round search space"))
                    st.dataframe(
                        next_rows[["model_name", "parameter", "search_value_score", "confidence", "recommendation", "next_round_hint"]],
                        use_container_width=True,
                    )
        else:
            st.info(text_pair("运行诊断后会生成 hyperparameter_level_search_value.csv。", "Run diagnosis to generate hyperparameter_level_search_value.csv."))

    with tab_overall:
        st.caption(
            text_pair(
                "整体诊断基于 diagnostic_trial_data.csv，把 model_name 和可展开超参数作为综合搜索变量。Raw Dataset 模式下它适合做总览，不应替代分层结果。",
                "Overall diagnosis is based on diagnostic_trial_data.csv and treats model_name plus flattened hyperparameters as one joint search space. In Raw Dataset mode it is a summary, not a replacement for layered results.",
            )
        )
        if value_table is not None and not value_table.empty:
            st.dataframe(localize_value_table(value_table.head(15)), use_container_width=True)
        else:
            st.info(text_pair("没有整体诊断表。", "No overall diagnosis table is available."))


def page_results_dashboard() -> None:
    st.title(text_pair("结果面板", "Results Dashboard"))
    project = current_project_or_stop()
    paths = ensure_project_dirs(project)
    outputs = paths["outputs"]
    problem = load_json(outputs / "problem_diagnosis.json", default={}) or {}
    value_table = _safe_read_csv(outputs / "parameter_search_value.csv")
    interaction_pairs = _safe_read_csv(outputs / "interaction_pairs.csv")
    budget_table = _safe_read_csv(outputs / "budget_advice.csv")
    model_level = _safe_read_csv(outputs / "model_level_search_value.csv")
    hyperparameter_level = _safe_read_csv(outputs / "hyperparameter_level_search_value.csv")
    trial_results = _safe_read_csv(raw_dataset_dir(project) / "trial_results.csv")
    interpretations = load_interpretations(project)
    variable_config = load_json(paths["config"] / "variable_config.json", default={}) or {}
    df = load_current_dataframe_for_config(project, include_failed=False)

    if not problem and value_table.empty:
        st.info(text_pair("还没有诊断结果。请先运行诊断。", "No diagnosis result yet. Run diagnosis first."))
        return

    tabs = st.tabs(
        [
            "Overview",
            "Data Quality",
            "Problem Type",
            "Model-level Search Value",
            "Hyperparameter-level Search Value",
            "Interactions",
            "Budget Advice",
            "Charts",
            "Interpretations",
            "Raw Trial Results",
        ]
    )

    with tabs[0]:
        _show_interpretation_block(interpretations, "search_value")
        if not value_table.empty:
            st.dataframe(localize_value_table(value_table), use_container_width=True)
            st.plotly_chart(plots.search_value_ranking(value_table), use_container_width=True)
        recommendations = load_json(outputs / "recommendations.json", default=[]) or []
        if recommendations:
            st.subheader(text_pair("推荐", "Recommendations"))
            st.dataframe(pd.DataFrame(recommendations), use_container_width=True)

    with tabs[1]:
        dq_report = load_json(paths["root"] / "data_quality" / "data_quality_report.json", default={}) or {}
        _show_interpretation_block(interpretations, "data_quality")
        if dq_report:
            st.json(dq_report)
        else:
            st.info(text_pair("尚未运行数据质量模块。", "Data Quality has not been run yet."))

    with tabs[2]:
        _show_interpretation_block(interpretations, "problem_type")
        st.write(", ".join(format_problem_type(item) for item in problem.get("problem_types", [])))
        st.metric(text_pair("置信度", "Confidence"), translate_confidence(problem.get("confidence", "")))
        if problem.get("custom_problem_types"):
            st.subheader(text_pair("自定义问题类型", "Custom problem types"))
            st.dataframe(pd.DataFrame(problem["custom_problem_types"]), use_container_width=True)
        with st.expander(text_pair("证据 JSON", "Evidence JSON")):
            st.json(problem.get("evidence", {}))

    with tabs[3]:
        _show_interpretation_block(interpretations, "model_level")
        if model_level.empty:
            st.info(text_pair("当前项目没有 model-level 分层诊断。", "No model-level diagnosis is available."))
        else:
            st.dataframe(localize_model_level_table(model_level), use_container_width=True)

    with tabs[4]:
        _show_interpretation_block(interpretations, "hyperparameter_level")
        if hyperparameter_level.empty:
            st.info(text_pair("当前项目没有 hyperparameter-level 分层诊断。", "No hyperparameter-level diagnosis is available."))
        else:
            model_names = sorted(hyperparameter_level["model_name"].dropna().unique().tolist()) if "model_name" in hyperparameter_level else []
            selected_model = st.selectbox(text_pair("模型", "Model"), model_names) if model_names else None
            view = hyperparameter_level[hyperparameter_level["model_name"] == selected_model] if selected_model else hyperparameter_level
            st.dataframe(localize_hyperparameter_level_table(view), use_container_width=True)

    with tabs[5]:
        _show_interpretation_block(interpretations, "interactions")
        st.dataframe(localize_interaction_table(interaction_pairs.head(30)), use_container_width=True)
        matrix_json = load_json(paths["checkpoints"] / "interaction_results.json", default={}) or {}
        if matrix_json.get("matrix"):
            st.plotly_chart(plots.interaction_heatmap(pd.DataFrame(matrix_json["matrix"])), use_container_width=True)

    with tabs[6]:
        _show_interpretation_block(interpretations, "budget")
        st.caption(BUDGET_NOTE)
        st.dataframe(localize_budget_table(budget_table), use_container_width=True)
        if not budget_table.empty:
            st.plotly_chart(plots.budget_chart(budget_table, "bar"), use_container_width=True)

    with tabs[7]:
        chart_interps = interpretations.get("chart_interpretations", {})
        if df is not None and variable_config:
            target = variable_config.get("target_column", "fitness")
            variables = variable_config.get("variables", [])
            if not value_table.empty:
                st.plotly_chart(plots.importance_bar(value_table), use_container_width=True)
                _show_chart_interpretation(chart_interps, "parameter_importance_bar")
            st.plotly_chart(plots.target_distribution(df, target), use_container_width=True)
            _show_chart_interpretation(chart_interps, "target_distribution")
            st.plotly_chart(plots.correlation_heatmap(df, variables, target), use_container_width=True)
            _show_chart_interpretation(chart_interps, "correlation_heatmap")
            if variables:
                selected_param = st.selectbox(text_pair("单个参数 vs fitness", "Single parameter vs fitness"), variables)
                st.plotly_chart(plots.parameter_vs_fitness(df, selected_param, target), use_container_width=True)
                _show_chart_interpretation(chart_interps, "single_parameter_vs_fitness")
            if len(variables) >= 2:
                first = st.selectbox(text_pair("参数 1", "Parameter 1"), variables, index=0)
                second_options = [v for v in variables if v != first]
                second = st.selectbox(text_pair("参数 2", "Parameter 2"), second_options, index=0)
                st.plotly_chart(plots.two_parameter_fitness(df, first, second, target), use_container_width=True)
                _show_chart_interpretation(chart_interps, "two_parameter_vs_fitness")
        _render_custom_visualizations(project, df, value_table, model_level, hyperparameter_level, problem, interaction_pairs, budget_table, trial_results)

    with tabs[8]:
        st.subheader(text_pair("初步总结", "Preliminary summary"))
        st.info(interpretations.get("preliminary_summary") or text_pair("尚未生成解释。", "No interpretations generated yet."))
        with st.expander(text_pair("详细总结 / Method Details", "Detailed summary / Method Details")):
            st.markdown(interpretations.get("detailed_summary") or "")
        if st.button(text_pair("重新生成解释", "Regenerate interpretations")):
            from interpretation.interpretation_engine import build_interpretation_context

            regenerated = generate_interpretations(project, build_interpretation_context(project))
            mark_step(project, "interpretation")
            st.success(text_pair("解释已重新生成。", "Interpretations regenerated."))
            st.json(regenerated.get("result_interpretations", {}))

    with tabs[9]:
        if trial_results.empty:
            st.info(text_pair("没有 raw trial results。", "No raw trial results."))
        else:
            st.dataframe(trial_results, use_container_width=True)


def _show_interpretation_block(interpretations: dict[str, Any], key: str) -> None:
    item = (interpretations.get("result_interpretations") or {}).get(key, {})
    if item:
        st.subheader(text_pair("初步解读", "Preliminary Interpretation"))
        st.info(item.get("preliminary", ""))
        with st.expander(text_pair("详细解读 / Method Details", "Detailed Interpretation / Method Details")):
            st.markdown(item.get("detailed", ""))


def _show_chart_interpretation(chart_interps: dict[str, Any], key: str) -> None:
    item = chart_interps.get(key, {})
    if item:
        st.info(item.get("preliminary", ""))
        with st.expander(text_pair("详细解读 / Method Details", "Detailed Interpretation / Method Details")):
            st.markdown(item.get("detailed", ""))


def _render_custom_visualizations(
    project: str,
    raw_data: pd.DataFrame | None,
    value_table: pd.DataFrame,
    model_level: pd.DataFrame,
    hyperparameter_level: pd.DataFrame,
    problem: dict[str, Any],
    interaction_pairs: pd.DataFrame,
    budget_table: pd.DataFrame,
    trial_results: pd.DataFrame,
) -> None:
    plugins = get_visualization_plugins(project)
    if not plugins:
        return
    st.subheader(text_pair("插件图表", "Plugin Charts"))
    data_bundle = {
        "raw_data": raw_data,
        "clean_data": raw_data,
        "trial_results": trial_results,
        "parameter_search_value": value_table,
        "model_level_search_value": model_level,
        "hyperparameter_level_search_value": hyperparameter_level,
        "problem_diagnosis": problem,
        "interaction_results": interaction_pairs,
        "budget_advice": budget_table,
    }
    for record, module in plugins:
        try:
            fig = module.render(data_bundle, config={})
            st.write(record.name)
            if getattr(module, "PLOT_TYPE", "plotly") == "matplotlib":
                st.pyplot(fig)
            else:
                st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            log_plugin_error(project, "visualizations", record.name, exc)
            st.warning(text_pair(f"插件图表 {record.name} 失败：{exc}", f"Plugin chart {record.name} failed: {exc}"))


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def localize_model_level_table(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    display = df.copy()
    if "recommendation" in display.columns:
        display["recommendation"] = display["recommendation"].map(translate_recommendation)
    if "confidence_label" in display.columns:
        display["confidence_label"] = display["confidence_label"].map(translate_confidence)
    return display.rename(
        columns={
            "model_name": text_pair("模型族", "model_name"),
            "trial_count": text_pair("trial 数", "trial_count"),
            "mean_fitness": text_pair("平均 fitness", "mean_fitness"),
            "best_fitness": text_pair("最佳 fitness", "best_fitness"),
            "std_fitness": text_pair("fitness 标准差", "std_fitness"),
            "stability_score": text_pair("稳定性分数", "stability_score"),
            "improvement_potential": text_pair("改进潜力", "improvement_potential"),
            "model_search_value_score": text_pair("模型搜索价值分数", "model_search_value_score"),
            "confidence_score": text_pair("置信度分数", "confidence_score"),
            "confidence_label": text_pair("置信度", "confidence"),
            "recommendation": text_pair("建议", "recommendation"),
        }
    )


def localize_hyperparameter_level_table(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    display = localize_value_table(df)
    return display.rename(columns={"model_name": text_pair("模型族", "model_name"), "method_scores": text_pair("方法分数", "method_scores")})


if __name__ == "__main__":
    main()
