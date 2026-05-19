from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from diagnostics.confidence_estimator import confidence_label, sample_size_score, variation_score


def compute_model_level_search_value(trial_results: pd.DataFrame) -> pd.DataFrame:
    successes = _successful_trials(trial_results)
    if successes.empty:
        return pd.DataFrame()
    rows = []
    global_best = float(successes["fitness"].max())
    global_mean = float(successes["fitness"].mean())
    global_range = float(successes["fitness"].max() - successes["fitness"].min()) or 1.0
    for model_name, group in successes.groupby("model_name"):
        count = int(len(group))
        mean = float(group["fitness"].mean())
        best = float(group["fitness"].max())
        std = float(group["fitness"].std(ddof=0))
        sample_score, sample_label = sample_size_score(count)
        stability = float(np.clip(1.0 - std / (abs(mean) + global_range + 1e-9), 0.0, 1.0))
        improvement = float(max(0.0, best - mean))
        mean_component = (mean - successes["fitness"].min()) / global_range
        best_component = (best - successes["fitness"].min()) / global_range
        model_score = 100 * (0.35 * mean_component + 0.35 * best_component + 0.15 * stability + 0.15 * sample_score)
        conf_score = float(np.clip(0.65 * sample_score + 0.35 * stability, 0.0, 1.0))
        recommendation = _model_recommendation(count, mean, best, std, global_mean, global_best)
        conf_label = confidence_label(conf_score)
        rows.append(
            {
                "model_name": model_name,
                "trial_count": count,
                "mean_fitness": round(mean, 6),
                "best_fitness": round(best, 6),
                "std_fitness": round(std, 6),
                "stability_score": round(stability * 100, 2),
                "improvement_potential": round(improvement, 6),
                "model_search_value_score": round(model_score, 2),
                "confidence_score": round(conf_score, 3),
                "confidence_label": conf_label,
                "recommendation": recommendation,
                "preliminary_interpretation": _model_preliminary(model_name, model_score, conf_label, recommendation),
                "detailed_interpretation": _model_detailed(
                    model_name, count, mean, best, std, stability, improvement, conf_label, recommendation
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("model_search_value_score", ascending=False).reset_index(drop=True)


def compute_hyperparameter_level_search_value(trial_results: pd.DataFrame) -> pd.DataFrame:
    successes = _successful_trials(trial_results)
    if successes.empty:
        return pd.DataFrame()
    rows = []
    for model_name, group in successes.groupby("model_name"):
        expanded = _expand_hyperparameters(group)
        for param in [col for col in expanded.columns if col not in {"trial_id", "model_name", "fitness"}]:
            series = expanded[param]
            var_score, var_reason = variation_score(series)
            count = int(len(expanded))
            sample_score, _ = sample_size_score(count)
            if var_score == 0:
                prelim = f"{model_name} 的 {param} 在当前 trials 中没有有效变化，暂时不能判断搜索价值。 / {param} has no usable variation for {model_name}; search value cannot be estimated yet."
                rows.append(
                    {
                        "model_name": model_name,
                        "parameter": param,
                        "method_scores": json.dumps({"variation": 0.0}, ensure_ascii=False),
                        "importance_score": 0.0,
                        "sensitivity_score": 0.0,
                        "interaction_score": 0.0,
                        "stability_score": 0.0,
                        "search_value_score": 0.0,
                        "confidence_score": 0.0,
                        "confidence_label": "very low",
                        "confidence_reason": "no variation; cannot compute importance",
                        "recommendation": "no variation",
                        "preliminary_interpretation": prelim,
                        "detailed_interpretation": f"trial_count={count}; variation_score=0.0; reason={var_reason}. Add more diverse values for this hyperparameter before making a decision.",
                    }
                )
                continue
            encoded = _encode_series(series)
            y = pd.to_numeric(expanded["fitness"], errors="coerce")
            sensitivity = _sensitivity_score(encoded, y)
            importance = sensitivity
            stability = _parameter_stability(encoded, y)
            interaction = 0.0
            search_value = 100 * (0.55 * importance + 0.25 * sensitivity + 0.10 * interaction + 0.10 * stability)
            conf_score = float(np.clip(0.45 * sample_score + 0.35 * var_score + 0.20 * min(1.0, abs(sensitivity)), 0.0, 1.0))
            recommendation = _hyperparameter_recommendation(search_value, conf_score, count)
            conf_label = confidence_label(conf_score)
            rows.append(
                {
                    "model_name": model_name,
                    "parameter": param,
                    "method_scores": json.dumps({"correlation_or_group_effect": round(float(sensitivity), 4)}, ensure_ascii=False),
                    "importance_score": round(float(importance) * 100, 2),
                    "sensitivity_score": round(float(sensitivity) * 100, 2),
                    "interaction_score": round(float(interaction) * 100, 2),
                    "stability_score": round(float(stability) * 100, 2),
                    "search_value_score": round(float(search_value), 2),
                    "confidence_score": round(conf_score, 3),
                    "confidence_label": conf_label,
                    "confidence_reason": f"trial_count={count}; {var_reason}; within-model analysis",
                    "recommendation": recommendation,
                    "preliminary_interpretation": _hyper_preliminary(model_name, param, search_value, conf_label, recommendation),
                    "detailed_interpretation": _hyper_detailed(
                        model_name, param, count, sensitivity, stability, var_reason, conf_label, recommendation
                    ),
                }
            )
    return pd.DataFrame(rows).sort_values(["model_name", "search_value_score"], ascending=[True, False]).reset_index(drop=True)


def _successful_trials(trial_results: pd.DataFrame) -> pd.DataFrame:
    df = trial_results.copy()
    df["fitness"] = pd.to_numeric(df["fitness"], errors="coerce")
    return df[df["status"].eq("success") & df["fitness"].notna()].copy()


def _expand_hyperparameters(group: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in group.iterrows():
        params = {}
        try:
            params = json.loads(str(row.get("hyperparameters", "{}")))
        except json.JSONDecodeError:
            params = {}
        flat = {}
        for key, value in params.items():
            if isinstance(value, list):
                flat[key] = "x".join(str(item) for item in value)
            elif value is None:
                flat[key] = "None"
            else:
                flat[key] = value
        rows.append({"trial_id": row.get("trial_id"), "model_name": row.get("model_name"), "fitness": row.get("fitness"), **flat})
    return pd.DataFrame(rows)


def _encode_series(series: pd.Series) -> pd.DataFrame:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() == len(series):
        return pd.DataFrame({series.name: numeric})
    return pd.get_dummies(series.astype("object").where(series.notna(), "__missing__").astype(str), prefix=str(series.name), dtype=float)


def _sensitivity_score(encoded: pd.DataFrame, y: pd.Series) -> float:
    values = []
    for col in encoded.columns:
        x = pd.to_numeric(encoded[col], errors="coerce")
        if x.nunique(dropna=True) <= 1 or y.nunique(dropna=True) <= 1:
            continue
        corr, _ = spearmanr(x, y)
        if not np.isnan(corr):
            values.append(abs(float(corr)))
    return float(max(values) if values else 0.0)


def _parameter_stability(encoded: pd.DataFrame, y: pd.Series) -> float:
    if y.nunique(dropna=True) <= 1:
        return 0.0
    grouped_effects = []
    for col in encoded.columns:
        if encoded[col].nunique(dropna=True) <= 1:
            continue
        high = y[encoded[col] > encoded[col].median()].mean()
        low = y[encoded[col] <= encoded[col].median()].mean()
        if not pd.isna(high) and not pd.isna(low):
            grouped_effects.append(abs(float(high - low)))
    if not grouped_effects:
        return 0.0
    return float(np.clip(np.mean(grouped_effects) / (abs(float(y.mean())) + float(y.std(ddof=0)) + 1e-9), 0.0, 1.0))


def _model_recommendation(count: int, mean: float, best: float, std: float, global_mean: float, global_best: float) -> str:
    if count < 5:
        return "collect more trials"
    if best >= global_best - 1e-12 and std > abs(mean) * 0.5 + 1e-9:
        return "unstable, verify with more seeds"
    if mean >= global_mean and best >= global_best - abs(global_best) * 0.05:
        return "prioritize this model family"
    if mean >= global_mean:
        return "keep as baseline"
    return "deprioritize"


def _hyperparameter_recommendation(search_value: float, confidence_score: float, count: int) -> str:
    if count < 10 or confidence_score < 0.35:
        return "collect more trials"
    if search_value >= 30:
        return "fine search"
    if search_value >= 12:
        return "coarse search"
    return "freeze or deprioritize"


def _model_preliminary(model_name: str, score: float, confidence: str, recommendation: str) -> str:
    return (
        f"{model_name} 的模型族搜索价值为 {score:.2f}，置信度为 {confidence}，建议：{recommendation}。 / "
        f"{model_name} has model-level search value {score:.2f} with {confidence} confidence; recommendation: {recommendation}."
    )


def _model_detailed(
    model_name: str,
    count: int,
    mean: float,
    best: float,
    std: float,
    stability: float,
    improvement: float,
    confidence: str,
    recommendation: str,
) -> str:
    return (
        f"{model_name}: trial_count={count}, mean_fitness={mean:.6g}, best_fitness={best:.6g}, "
        f"std_fitness={std:.6g}, stability_score={stability * 100:.2f}, "
        f"improvement_potential={improvement:.6g}, confidence={confidence}. "
        f"The recommendation is {recommendation}; high best fitness with high variance should be verified with more seeds."
    )


def _hyper_preliminary(model_name: str, param: str, score: float, confidence: str, recommendation: str) -> str:
    return (
        f"{model_name} / {param} 的搜索价值为 {score:.2f}，置信度为 {confidence}，建议：{recommendation}。 / "
        f"{model_name} / {param} search value is {score:.2f} with {confidence} confidence; recommendation: {recommendation}."
    )


def _hyper_detailed(
    model_name: str,
    param: str,
    count: int,
    sensitivity: float,
    stability: float,
    variation_reason: str,
    confidence: str,
    recommendation: str,
) -> str:
    return (
        f"Within {model_name}, {param} was evaluated using within-model trials only. "
        f"trial_count={count}, sensitivity_score={sensitivity * 100:.2f}, "
        f"stability_score={stability * 100:.2f}, variation={variation_reason}, confidence={confidence}. "
        f"Recommendation: {recommendation}."
    )
