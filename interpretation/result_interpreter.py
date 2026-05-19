from __future__ import annotations

from typing import Any

import pandas as pd

from interpretation.interpretation_templates import bilingual, confidence_warning, limitations, top_rows_text


def interpret_results(context: dict[str, Any], language: str = "bilingual") -> dict[str, dict[str, str]]:
    return {
        "problem_type": _problem_type(context.get("problem_diagnosis", {}), language),
        "search_value": _search_value(_frame(context.get("search_value_results")), language),
        "model_level": _model_level(_frame(context.get("model_level_results")), language),
        "hyperparameter_level": _hyperparameter_level(_frame(context.get("hyperparameter_level_results")), language),
        "interactions": _interactions(_frame(context.get("interaction_results")), language),
        "budget": _budget(_frame(context.get("budget_advice")), language),
        "data_quality": _data_quality(context.get("data_quality_report", {}), language),
        "limitations": {"preliminary": limitations(language), "detailed": limitations(language)},
    }


def _problem_type(problem: dict[str, Any], language: str) -> dict[str, str]:
    types = problem.get("problem_types", [])
    custom = problem.get("custom_problem_types", [])
    confidence = str(problem.get("confidence", "unknown"))
    prelim = bilingual(
        f"当前诊断出的主要搜索空间类型为：{', '.join(map(str, types)) or '未检测到明确类型'}。置信度：{confidence}。",
        f"Detected problem types: {', '.join(map(str, types)) or 'no clear type detected'}. Confidence: {confidence}.",
        language,
    )
    detail = bilingual(
        f"诊断依据来自目标方差、surrogate 表现、局部不稳定性、交互强度、重要性集中度和 seed/group 变化。自定义规则命中数量：{len(custom)}。",
        f"Evidence uses target variance, surrogate quality, local instability, interaction strength, importance concentration, and seed/group variance. Custom matched rules: {len(custom)}.",
        language,
    )
    return {"preliminary": prelim, "detailed": detail}


def _search_value(df: pd.DataFrame, language: str) -> dict[str, str]:
    if df.empty:
        text = bilingual("尚未生成参数搜索价值结果。", "Parameter search value results are not available yet.", language)
        return {"preliminary": text, "detailed": text}
    top = df.iloc[0]
    warn = confidence_warning(str(top.get("confidence_label", "")), language)
    prelim = bilingual(
        f"当前最值得继续搜索的参数是 {top.get('parameter')}，search value={top.get('search_value_score')}，建议：{top.get('recommendation')}。",
        f"The parameter currently most worth searching is {top.get('parameter')} with search value={top.get('search_value_score')}; recommendation: {top.get('recommendation')}.",
        language,
    )
    detail = bilingual(
        f"Top 参数：{top_rows_text(df, 'parameter', 'search_value_score')}. 结果同时显示 confidence_label，避免把低置信度高分误解为确定结论。{warn}",
        f"Top parameters: {top_rows_text(df, 'parameter', 'search_value_score')}. Confidence labels are shown to avoid over-reading high scores with weak evidence. {warn}",
        language,
    )
    return {"preliminary": prelim, "detailed": detail}


def _model_level(df: pd.DataFrame, language: str) -> dict[str, str]:
    if df.empty:
        text = bilingual("当前项目没有 model-level 分层诊断结果。", "No model-level layered diagnosis is available for this project.", language)
        return {"preliminary": text, "detailed": text}
    top = df.iloc[0]
    return {
        "preliminary": bilingual(
            f"最值得继续探索的模型族是 {top.get('model_name')}，建议：{top.get('recommendation')}。",
            f"The model family most worth exploring is {top.get('model_name')}; recommendation: {top.get('recommendation')}.",
            language,
        ),
        "detailed": bilingual(
            f"Top 模型：{top_rows_text(df, 'model_name', 'model_search_value_score')}. 分数综合 mean/best fitness、稳定性、trial_count 与置信度。",
            f"Top models: {top_rows_text(df, 'model_name', 'model_search_value_score')}. Scores combine mean/best fitness, stability, trial count, and confidence.",
            language,
        ),
    }


def _hyperparameter_level(df: pd.DataFrame, language: str) -> dict[str, str]:
    if df.empty:
        text = bilingual("当前项目没有 hyperparameter-level 分层诊断结果。", "No hyperparameter-level layered diagnosis is available for this project.", language)
        return {"preliminary": text, "detailed": text}
    top = df.sort_values("search_value_score", ascending=False).iloc[0]
    return {
        "preliminary": bilingual(
            f"{top.get('model_name')} 内部最值得关注的超参数是 {top.get('parameter')}，建议：{top.get('recommendation')}。",
            f"Within {top.get('model_name')}, the hyperparameter most worth attention is {top.get('parameter')}; recommendation: {top.get('recommendation')}.",
            language,
        ),
        "detailed": bilingual(
            "分层诊断只在每个模型内部比较超参数，避免把不同模型不存在或含义不同的参数混在一起解释。",
            "Layered diagnosis compares hyperparameters within each model only, avoiding mixed interpretations across model families.",
            language,
        ),
    }


def _interactions(df: pd.DataFrame, language: str) -> dict[str, str]:
    if df.empty:
        text = bilingual("未检测到可展示的参数交互结果。", "No parameter interaction results are available.", language)
        return {"preliminary": text, "detailed": text}
    top = df.iloc[0]
    return {
        "preliminary": bilingual(
            f"最强交互对可能是 {top.get('parameter_1')} 和 {top.get('parameter_2')}，建议查看是否需要联合搜索。",
            f"The strongest interaction pair may be {top.get('parameter_1')} and {top.get('parameter_2')}; consider joint search.",
            language,
        ),
        "detailed": bilingual(
            "交互分数来自 pairwise surrogate/response 变化估计。若样本量少或局部噪声大，应先补充 trials 再扩大联合搜索预算。",
            "Interaction scores estimate pairwise response variation. With small samples or noisy responses, add trials before committing large joint-search budget.",
            language,
        ),
    }


def _budget(df: pd.DataFrame, language: str) -> dict[str, str]:
    if df.empty:
        text = bilingual("尚未生成搜索预算建议。", "Search budget advice is not available yet.", language)
        return {"preliminary": text, "detailed": text}
    return {
        "preliminary": bilingual(
            f"下一轮预算应优先分配给：{top_rows_text(df, 'parameter', 'budget_percent')}。",
            f"Next-round budget should prioritize: {top_rows_text(df, 'parameter', 'budget_percent')}.",
            language,
        ),
        "detailed": bilingual(
            "预算建议估计哪些参数更值得继续搜索，不代表预测最佳参数。高交互参数可能需要联合搜索。",
            "Budget advice estimates where further search may be most valuable; it does not predict the best parameter. High-interaction parameters may need joint search.",
            language,
        ),
    }


def _data_quality(report: dict[str, Any], language: str) -> dict[str, str]:
    if not report:
        text = bilingual("尚未运行数据质量模块。", "Data Quality has not been run yet.", language)
        return {"preliminary": text, "detailed": text}
    missing = report.get("missingness", {})
    outliers = report.get("outliers", {})
    return {
        "preliminary": bilingual(
            "数据质量报告已生成。请重点查看高缺失列/行和离群值处理方式，因为它们会影响诊断可信度。",
            "A data quality report is available. Review high-missing columns/rows and outlier handling because they affect diagnostic confidence.",
            language,
        ),
        "detailed": bilingual(
            f"Missingness keys: {list(missing.keys())[:6]}; outlier keys: {list(outliers.keys())[:6]}. Data Quality 处理结果会优先进入后续 profiling/diagnostics。",
            f"Missingness keys: {list(missing.keys())[:6]}; outlier keys: {list(outliers.keys())[:6]}. Cleaned data is preferred by downstream profiling/diagnostics.",
            language,
        ),
    }


def _frame(value: Any) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value
    if isinstance(value, list):
        return pd.DataFrame(value)
    return pd.DataFrame()
