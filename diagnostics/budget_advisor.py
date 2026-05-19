from __future__ import annotations

import pandas as pd


BUDGET_NOTE = (
    "这不是预测最佳参数，而是估计哪些参数更值得继续搜索。 / "
    "This is not a prediction of the best parameters; it estimates which parameters deserve more search budget."
)


def generate_budget_advice(value_table: pd.DataFrame, min_percent: float = 3.0) -> pd.DataFrame:
    if value_table.empty:
        return pd.DataFrame(columns=["parameter", "budget_percent", "rationale"])
    working = value_table.copy()
    raw = working["search_value_score"].clip(lower=0)
    if raw.sum() <= 0:
        working["budget_percent"] = 100 / len(working)
    else:
        working["budget_percent"] = raw / raw.sum() * 100
    if len(working) > 1:
        working["budget_percent"] = working["budget_percent"].clip(lower=min_percent)
        working["budget_percent"] = working["budget_percent"] / working["budget_percent"].sum() * 100
    working["budget_percent"] = working["budget_percent"].round(2)
    working["rationale"] = working.apply(
        lambda row: _rationale(row["search_value_score"], row["interaction_score"], row["recommendation"]),
        axis=1,
    )
    return working[["parameter", "budget_percent", "rationale"]].sort_values("budget_percent", ascending=False)


def _rationale(search_value: float, interaction: float, recommendation: str) -> str:
    if interaction >= 25:
        return f"{recommendation}; high interaction signal, reserve budget for joint trials."
    if search_value >= 30:
        return f"{recommendation}; high estimated search value."
    if search_value >= 12:
        return f"{recommendation}; moderate signal, keep a controlled budget."
    return f"{recommendation}; low current evidence of search value."
