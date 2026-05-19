from __future__ import annotations

from typing import Any

import pandas as pd


def bilingual(zh: str, en: str, language: str = "bilingual") -> str:
    if language == "zh":
        return zh
    if language == "en":
        return en
    return f"{zh}\n\n{en}"


def confidence_warning(label: str, language: str = "bilingual") -> str:
    if str(label).lower() in {"very low", "low"}:
        return bilingual(
            "当前结论置信度偏低，不建议直接作为强决策依据。",
            "Current confidence is low; avoid treating this as a strong decision by itself.",
            language,
        )
    return ""


def top_rows_text(df: pd.DataFrame, name_col: str, score_col: str, n: int = 3) -> str:
    if df is None or df.empty or name_col not in df.columns or score_col not in df.columns:
        return "None"
    rows = df.sort_values(score_col, ascending=False).head(n)
    return ", ".join(f"{row[name_col]} ({float(row[score_col]):.2f})" for _, row in rows.iterrows())


def limitations(language: str = "bilingual") -> str:
    return bilingual(
        "这些解释基于规则模板和当前数据生成；search value 不是因果结论，也不是最佳参数预测。低样本量、采样偏差、低 surrogate R2 或插件实现问题都会降低可靠性。",
        "These interpretations are generated from rule templates and current data. Search value is not a causal claim or a prediction of the best parameter. Small samples, sampling bias, low surrogate R2, and plugin behavior can reduce reliability.",
        language,
    )


def table_records(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, list):
        return value
    return []
