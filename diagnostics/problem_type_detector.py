from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def detect_problem_types(
    X: pd.DataFrame,
    y: pd.Series,
    y_original: pd.Series,
    processed_data: pd.DataFrame,
    metadata: dict[str, Any],
    variable_config: dict[str, Any],
    surrogate_model: Any,
    surrogate_metrics: dict[str, Any],
    value_table: pd.DataFrame,
    interaction_pairs: pd.DataFrame,
) -> dict[str, Any]:
    evidence: dict[str, Any] = {}
    warnings: list[str] = []
    problem_types: list[str] = []

    y_std = float(np.std(y)) if len(y) else 0.0
    y_range = float(np.max(y) - np.min(y)) if len(y) else 0.0
    evidence["target_variance"] = float(np.var(y)) if len(y) else 0.0
    evidence["target_range"] = y_range
    evidence["surrogate_r2"] = surrogate_metrics.get("cv_r2")
    if evidence["surrogate_r2"] is None:
        evidence["surrogate_r2"] = surrogate_metrics.get("train_r2", 0.0)

    predictions = surrogate_model.predict(X) if len(X) else np.array([])
    residuals = np.asarray(y) - predictions
    residual_noise = float(np.std(residuals) / (y_std + 1e-9)) if len(residuals) else 0.0
    evidence["surrogate_residual_noise"] = residual_noise

    local_instability = _local_instability(X, y)
    evidence["nearest_neighbor_local_instability"] = local_instability

    if not value_table.empty:
        normalized_importance = value_table["importance_score"] / max(value_table["importance_score"].sum(), 1e-9)
        evidence["feature_importance_top1_concentration"] = float(normalized_importance.iloc[0])
        evidence["feature_importance_top3_concentration"] = float(normalized_importance.head(3).sum())
    else:
        evidence["feature_importance_top1_concentration"] = 0.0
        evidence["feature_importance_top3_concentration"] = 0.0

    max_interaction = 0.0
    if interaction_pairs is not None and not interaction_pairs.empty:
        max_interaction = float(interaction_pairs["interaction_score"].max()) / 100.0
    evidence["pairwise_interaction_score"] = max_interaction
    evidence["monotonic_correlation_strength"] = _max_monotonic_correlation(processed_data, y, metadata)
    evidence["seed_group_variance_ratio"] = _seed_group_variance(processed_data, y_original, variable_config)

    n_samples = len(X)
    if n_samples < 30:
        warnings.append("数据量少于 30 行，诊断结论可靠性较低。")
    if evidence["surrogate_r2"] is not None and evidence["surrogate_r2"] < 0.15:
        warnings.append("surrogate model R2 较低，可能存在噪声、采样不足或强非平滑结构。")
    if y_range <= 1e-12:
        warnings.append("target 几乎没有变化，无法可靠评估参数搜索价值。")

    if y_range <= 1e-9 or evidence["target_variance"] < 1e-8:
        problem_types.append("低敏感搜索空间")
    if evidence["feature_importance_top1_concentration"] >= 0.45 and y_range > 1e-9:
        problem_types.append("高敏感搜索空间")
    if local_instability >= 0.55 or residual_noise >= 0.65:
        problem_types.append("崎岖 / 不稳定搜索空间")
    if max_interaction >= 0.35:
        problem_types.append("高交互搜索空间")
    if evidence["feature_importance_top1_concentration"] >= 0.55 or evidence["feature_importance_top3_concentration"] >= 0.82:
        problem_types.append("稀疏重要搜索空间")
    if evidence["seed_group_variance_ratio"] >= 0.12 or (residual_noise >= 0.55 and evidence["surrogate_r2"] < 0.3):
        problem_types.append("噪声 / seed 敏感搜索空间")
    if evidence["surrogate_r2"] >= 0.55 and local_instability < 0.35 and residual_noise < 0.45:
        problem_types.append("平滑 / 稳定搜索空间")

    if not problem_types:
        problem_types.append("混合型搜索空间")

    if n_samples >= 80 and evidence["surrogate_r2"] >= 0.45:
        confidence = "high"
    elif n_samples >= 30:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "problem_types": problem_types,
        "confidence": confidence,
        "evidence": evidence,
        "warnings": warnings,
    }


def _local_instability(X: pd.DataFrame, y: pd.Series) -> float:
    if len(X) < 4 or y.nunique() <= 1:
        return 0.0
    try:
        scaled = StandardScaler().fit_transform(X)
        nn = NearestNeighbors(n_neighbors=2)
        nn.fit(scaled)
        distances, indices = nn.kneighbors(scaled)
        neighbor_idx = indices[:, 1]
        diffs = np.abs(np.asarray(y) - np.asarray(y)[neighbor_idx])
        return float(np.median(diffs) / (np.std(y) + 1e-9))
    except Exception:
        return 0.0


def _max_monotonic_correlation(processed_data: pd.DataFrame, y: pd.Series, metadata: dict[str, Any]) -> float:
    strengths = []
    for col in metadata.get("numeric_columns", []):
        if col not in processed_data.columns or processed_data[col].nunique(dropna=True) <= 1:
            continue
        corr, _ = spearmanr(processed_data[col], y)
        if not np.isnan(corr):
            strengths.append(abs(float(corr)))
    return float(max(strengths) if strengths else 0.0)


def _seed_group_variance(processed_data: pd.DataFrame, y_original: pd.Series, variable_config: dict[str, Any]) -> float:
    group_columns = list(variable_config.get("seed_columns", [])) + list(variable_config.get("group_columns", []))
    total_var = float(np.var(y_original))
    if total_var <= 1e-12:
        return 0.0
    ratios = []
    temp = processed_data.copy()
    temp["_target"] = y_original.values
    for col in group_columns:
        if col in temp.columns and temp[col].nunique(dropna=True) > 1:
            means = temp.groupby(col)["_target"].mean()
            ratios.append(float(np.var(means) / total_var))
    return float(max(ratios) if ratios else 0.0)

