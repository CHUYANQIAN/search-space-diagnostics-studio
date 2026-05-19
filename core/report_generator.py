from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Template

from diagnostics.budget_advisor import BUDGET_NOTE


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


def generate_reports(
    project_paths: dict[str, Path],
    project_config: dict[str, Any],
    variable_config: dict[str, Any],
    problem_diagnosis: dict[str, Any],
    value_table: pd.DataFrame,
    interaction_pairs: pd.DataFrame,
    budget_table: pd.DataFrame,
    uploaded_images: list[Path],
    interpretations: dict[str, Any] | None = None,
    recommendations: list[dict[str, Any]] | None = None,
) -> dict[str, Path]:
    model_level = _read_optional_csv(project_paths["outputs"] / "model_level_search_value.csv")
    hyperparameter_level = _read_optional_csv(project_paths["outputs"] / "hyperparameter_level_search_value.csv")
    markdown = build_markdown_report(
        project_config,
        variable_config,
        problem_diagnosis,
        value_table,
        interaction_pairs,
        budget_table,
        uploaded_images,
        model_level,
        hyperparameter_level,
        interpretations or {},
        recommendations or [],
    )
    md_path = project_paths["outputs"] / "diagnosis_report.md"
    html_path = project_paths["outputs"] / "diagnosis_report.html"
    json_path = project_paths["outputs"] / "diagnosis_report.json"
    md_path.write_text(markdown, encoding="utf-8")
    html_path.write_text(render_html_report(markdown, project_paths, project_config, interpretations or {}, recommendations or []), encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "project_info": project_config,
                "variable_config": variable_config,
                "problem_diagnosis": problem_diagnosis,
                "search_value_results": value_table.to_dict(orient="records"),
                "interaction_results": interaction_pairs.to_dict(orient="records"),
                "budget_advice": budget_table.to_dict(orient="records"),
                "model_level_results": model_level.to_dict(orient="records") if model_level is not None else [],
                "hyperparameter_level_results": hyperparameter_level.to_dict(orient="records") if hyperparameter_level is not None else [],
                "chart_interpretations": (interpretations or {}).get("chart_interpretations", {}),
                "result_interpretations": (interpretations or {}).get("result_interpretations", {}),
                "preliminary_summary": (interpretations or {}).get("preliminary_summary", ""),
                "detailed_summary": (interpretations or {}).get("detailed_summary", ""),
                "recommendations": recommendations or [],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {"markdown": md_path, "html": html_path, "json": json_path}


def build_markdown_report(
    project_config: dict[str, Any],
    variable_config: dict[str, Any],
    problem_diagnosis: dict[str, Any],
    value_table: pd.DataFrame,
    interaction_pairs: pd.DataFrame,
    budget_table: pd.DataFrame,
    uploaded_images: list[Path],
    model_level: pd.DataFrame | None = None,
    hyperparameter_level: pd.DataFrame | None = None,
    interpretations: dict[str, Any] | None = None,
    recommendations: list[dict[str, Any]] | None = None,
) -> str:
    interpretations = interpretations or {}
    recommendations = recommendations or []
    problem_types = [
        f"{item} / {PROBLEM_TYPE_EN.get(item, item)}"
        for item in problem_diagnosis.get("problem_types", [])
    ]
    lines = [
        "# 搜索空间诊断报告 / Search Space Diagnostics Studio Report",
        "",
        f"- 项目 / Project: {project_config.get('display_name') or project_config.get('project_name')}",
        f"- 输入模式 / Input mode: {project_config.get('input_mode', 'table')}",
        f"- 优化方向 / Objective direction: {variable_config.get('objective_direction', 'maximize')}",
        "",
        "## 问题类型诊断 / Problem Type Diagnosis",
        "",
        f"- 问题类型 / Problem types: {', '.join(problem_types)}",
        f"- 置信度 / Confidence: {problem_diagnosis.get('confidence', '')}",
        "",
        "### 证据 / Evidence",
        "",
    ]
    for key, value in problem_diagnosis.get("evidence", {}).items():
        lines.append(f"- {key}: {value}")
    warnings = problem_diagnosis.get("warnings", [])
    if warnings:
        lines += ["", "### 警告 / Warnings", ""]
        lines += [f"- {warning}" for warning in warnings]

    preliminary = interpretations.get("preliminary_summary")
    detailed = interpretations.get("detailed_summary")
    if preliminary:
        lines += ["", "# Executive Summary / 初步结论", "", preliminary]
    if detailed:
        lines += ["", "# Detailed Interpretation / 详细解读", "", detailed]

    lines += ["", "## 参数搜索价值 / Parameter Search Value", ""]
    lines.append(_df_to_markdown(_with_recommendation_columns(value_table)))
    lines += ["", "## 主要交互 / Top Interactions", ""]
    if interaction_pairs.empty:
        lines.append("没有可用的成对交互结果。 / No pairwise interaction result is available.")
    else:
        lines.append(_df_to_markdown(_with_joint_recommendation_columns(interaction_pairs.head(15))))
    lines += ["", "## 预算建议 / Budget Advice", "", BUDGET_NOTE, ""]
    lines.append(_df_to_markdown(_with_budget_translation(budget_table)))
    if model_level is not None and not model_level.empty:
        lines += ["", "## 模型层级搜索价值 / Model-level Search Value", ""]
        lines.append(
            "Raw Dataset 模式下，该表按模型族聚合 profiling trials；它不是最佳模型保证，而是当前预算下的继续搜索价值估计。"
            " / In Raw Dataset mode, this table aggregates profiling trials by model family; it estimates next-search value, not guaranteed best models."
        )
        lines.append(_df_to_markdown(_with_recommendation_columns(model_level)))
    if hyperparameter_level is not None and not hyperparameter_level.empty:
        lines += ["", "## 模型内超参数搜索价值 / Hyperparameter-level Search Value", ""]
        lines.append(
            "该表在每个模型内部单独评估超参数，避免把不同模型的超参数强行混合解释。"
            " / This table evaluates hyperparameters within each model family to avoid mixing model-specific spaces."
        )
        lines.append(_df_to_markdown(_with_recommendation_columns(hyperparameter_level)))
    if project_config.get("input_mode") == "raw_dataset":
        lines += [
            "",
            "## Metric / Fitness 保存说明 / Metric and Fitness Storage",
            "",
            "- raw_metric_value 是原始评价指标；accuracy/f1/roc_auc/r2 越大越好，rmse/mae 保持原始正误差。 / raw_metric_value is the original metric; accuracy/f1/roc_auc/r2 are larger-is-better, while rmse/mae remain positive errors.",
            "- fitness 是为了统一 maximize 诊断逻辑而转换后的分数；rmse/mae 的 fitness 可能为负。 / fitness is converted for a unified maximize diagnostic logic; rmse/mae fitness may be negative.",
            "- metric_direction 记录原始指标方向，避免把负 fitness 误读为原始 RMSE/MAE。 / metric_direction records the original metric direction so negative fitness is not mistaken for raw RMSE/MAE.",
        ]
    if recommendations:
        lines += ["", "## Recommendations / 推荐", ""]
        for item in recommendations:
            lines.append(f"- [{item.get('priority', 'medium')}] {item.get('title', '')}: {item.get('action', '')} ({item.get('source', '')})")
    lines += ["", "## 补充图像 / Supplemental Images", ""]
    if uploaded_images:
        for image in uploaded_images:
            lines.append(f"- {image.name}: {image}")
    else:
        lines.append("- None")
    lines += [
        "",
        "## 局限性 / Limitations",
        "",
        "- 系统估计的是搜索价值，不保证找到最佳参数。 / The system estimates search value; it does not guarantee the best parameters.",
        "- 数据太少时结论不可靠。 / Conclusions are unreliable when data is too small.",
        "- 采样偏差会影响诊断结果。 / Sampling bias affects diagnostic results.",
        "- 自定义 fitness 会执行本地 Python 代码，只能运行可信代码。 / Custom fitness executes local Python code; only run trusted code.",
        "- 图像输入第一版只作为补充材料，不参与正式诊断。 / Images are supplemental in v1 and are not analyzed.",
    ]
    return "\n".join(lines) + "\n"


def markdown_to_basic_html(markdown: str) -> str:
    escaped = html.escape(markdown)
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>Search Space Diagnostics Report</title>"
        "<style>body{font-family:Arial,sans-serif;max-width:1040px;margin:32px auto;line-height:1.55;}"
        "code,pre{background:#f6f8fa;padding:2px 4px;border-radius:4px;} table{border-collapse:collapse;}"
        "td,th{border:1px solid #ddd;padding:6px 8px;}</style></head><body>"
        f"<pre style='white-space:pre-wrap'>{escaped}</pre>"
        "</body></html>"
    )


def render_html_report(
    markdown: str,
    project_paths: dict[str, Path],
    project_config: dict[str, Any],
    interpretations: dict[str, Any],
    recommendations: list[dict[str, Any]],
) -> str:
    template_name = project_config.get("report_template", "")
    if template_name:
        template_path = _find_report_template(project_paths, template_name)
        if template_path:
            try:
                template = Template(template_path.read_text(encoding="utf-8"))
                return template.render(
                    project_info=project_config,
                    markdown_report=markdown,
                    chart_interpretations=interpretations.get("chart_interpretations", {}),
                    result_interpretations=interpretations.get("result_interpretations", {}),
                    preliminary_summary=interpretations.get("preliminary_summary", ""),
                    detailed_summary=interpretations.get("detailed_summary", ""),
                    recommendations=recommendations,
                    limitations=[
                        "Search value is not a causal conclusion or best-parameter prediction.",
                        "Raw Dataset mode must run profiling trials before diagnosis.",
                        "Plugin output comes from user-supplied local code.",
                    ],
                    template_name=template_name,
                )
            except Exception:
                return markdown_to_basic_html(markdown)
    return markdown_to_basic_html(markdown)


def _find_report_template(project_paths: dict[str, Path], template_name: str) -> Path | None:
    candidates = [
        project_paths["root"] / "plugins" / "report_templates" / template_name,
        Path(__file__).resolve().parents[1] / "plugins" / "report_templates" / template_name,
        Path(__file__).resolve().parents[1] / "templates" / "report_templates" / template_name,
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_No data._"
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_csv(index=False)


def _read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _with_recommendation_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty or "recommendation" not in df.columns:
        return df
    output = df.copy()
    output["recommendation_zh"] = output["recommendation"].map(lambda item: RECOMMENDATION_ZH.get(str(item), str(item)))
    output["recommendation_en"] = output["recommendation"]
    return output


def _with_joint_recommendation_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty or "joint_search_recommendation" not in df.columns:
        return df
    output = df.copy()
    output["joint_search_recommendation_zh"] = output["joint_search_recommendation"].map(
        lambda item: JOINT_RECOMMENDATION_ZH.get(str(item), str(item))
    )
    output["joint_search_recommendation_en"] = output["joint_search_recommendation"]
    return output


def _with_budget_translation(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty or "rationale" not in df.columns:
        return df
    output = df.copy()
    output["rationale_zh"] = output["rationale"].map(_translate_rationale_to_zh)
    output["rationale_en"] = output["rationale"]
    return output


def _translate_rationale_to_zh(value: Any) -> str:
    text = "" if pd.isna(value) else str(value)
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
    for en, zh in replacements.items():
        text = text.replace(en, zh)
    return text
