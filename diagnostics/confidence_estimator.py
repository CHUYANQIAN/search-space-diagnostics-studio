from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def sample_size_score(n: int) -> tuple[float, str]:
    if n < 10:
        return 0.2, "very low"
    if n < 30:
        return 0.45, "low"
    if n < 80:
        return 0.7, "medium"
    return 0.95, "high"


def surrogate_quality_score(r2: float | None) -> float:
    if r2 is None or pd.isna(r2):
        return 0.45
    return float(np.clip((float(r2) + 0.2) / 1.2, 0.0, 1.0))


def method_agreement_score(method_scores: dict[str, dict[str, float]], parameter: str) -> float:
    values = [scores.get(parameter, 0.0) for scores in method_scores.values()]
    if len(values) <= 1:
        return 0.5
    mean = float(np.mean(values))
    std = float(np.std(values))
    if mean <= 1e-12:
        return 0.35
    return float(np.clip(1.0 - std / (mean + 1e-12), 0.0, 1.0))


def variation_score(series: pd.Series | None) -> tuple[float, str]:
    if series is None:
        return 0.5, "variation unknown"
    unique = int(series.nunique(dropna=True))
    if unique <= 1:
        return 0.0, "no variation"
    if unique == 2:
        return 0.45, "low variation"
    if unique < 5:
        return 0.65, "moderate variation"
    return 0.9, "good variation"


def missingness_score(series: pd.Series | None) -> tuple[float, str]:
    if series is None or len(series) == 0:
        return 0.8, "missingness unknown"
    rate = float(series.isna().mean())
    score = float(np.clip(1.0 - rate, 0.0, 1.0))
    if rate >= 0.4:
        reason = f"high missingness ({rate:.1%})"
    elif rate > 0:
        reason = f"some missingness ({rate:.1%})"
    else:
        reason = "no missingness"
    return score, reason


def confidence_label(score: float) -> str:
    if score < 0.25:
        return "very low"
    if score < 0.5:
        return "low"
    if score < 0.75:
        return "medium"
    return "high"


def estimate_parameter_confidence(
    parameter: str,
    data: pd.DataFrame,
    method_scores: dict[str, dict[str, float]],
    surrogate_r2: float | None,
    n_samples: int,
) -> dict[str, Any]:
    series = data[parameter] if parameter in data.columns else None
    sample_score, sample_label = sample_size_score(n_samples)
    surr_score = surrogate_quality_score(surrogate_r2)
    agreement = method_agreement_score(method_scores, parameter)
    var_score, var_reason = variation_score(series)
    miss_score, miss_reason = missingness_score(series)
    if var_score == 0:
        score = min(0.15, sample_score)
    else:
        score = (
            0.25 * sample_score
            + 0.25 * surr_score
            + 0.20 * agreement
            + 0.20 * var_score
            + 0.10 * miss_score
        )
    reasons = [
        f"sample_size={sample_label}",
        f"surrogate_quality={surr_score:.2f}",
        f"method_agreement={agreement:.2f}",
        var_reason,
        miss_reason,
    ]
    return {
        "confidence_score": round(float(score), 3),
        "confidence_label": confidence_label(float(score)),
        "confidence_reason": "; ".join(reasons),
    }


def add_confidence_to_value_table(
    value_table: pd.DataFrame,
    data: pd.DataFrame,
    method_scores: dict[str, dict[str, float]],
    surrogate_metrics: dict[str, Any],
) -> pd.DataFrame:
    if value_table is None or value_table.empty:
        return value_table
    r2 = surrogate_metrics.get("cv_r2")
    if r2 is None:
        r2 = surrogate_metrics.get("train_r2")
    rows = []
    for _, row in value_table.iterrows():
        conf = estimate_parameter_confidence(
            str(row["parameter"]),
            data,
            method_scores,
            r2,
            int(len(data)),
        )
        rows.append({**row.to_dict(), **conf})
    return pd.DataFrame(rows)
