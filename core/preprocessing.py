from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def prepare_dataset(
    df: pd.DataFrame,
    variable_config: dict[str, Any],
) -> dict[str, Any]:
    variables = list(variable_config.get("variables", []))
    target_column = variable_config.get("target_column", "fitness")
    categorical_columns = list(variable_config.get("categorical_columns", []))
    excluded_columns = set(variable_config.get("excluded_columns", []))
    objective_direction = variable_config.get("objective_direction", "maximize")

    if not variables:
        variables = [c for c in df.columns if c != target_column and c not in excluded_columns]

    missing = [c for c in variables + [target_column] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    working = df[variables + [target_column]].copy()
    working[target_column] = pd.to_numeric(working[target_column], errors="coerce")
    working = working.dropna(subset=[target_column])

    y_original = working[target_column].astype(float)
    y = -y_original if objective_direction == "minimize" else y_original.copy()

    feature_frames: list[pd.DataFrame] = []
    feature_to_parameter: dict[str, str] = {}
    numeric_columns: list[str] = []
    category_levels: dict[str, list[str]] = {}
    fill_values: dict[str, Any] = {}

    for col in variables:
        series = working[col]
        if col in categorical_columns or series.dtype == "object" or series.dtype.name == "category":
            clean = series.astype("object").where(series.notna(), "__missing__").astype(str)
            dummies = pd.get_dummies(clean, prefix=col, dtype=float)
            if dummies.empty:
                dummies = pd.DataFrame({f"{col}__missing__": np.zeros(len(working))}, index=working.index)
            feature_frames.append(dummies)
            category_levels[col] = sorted(clean.unique().tolist())
            for feature in dummies.columns:
                feature_to_parameter[feature] = col
            fill_values[col] = "__missing__"
        else:
            numeric = pd.to_numeric(series, errors="coerce")
            median = float(numeric.median()) if numeric.notna().any() else 0.0
            numeric = numeric.fillna(median)
            frame = pd.DataFrame({col: numeric.astype(float)}, index=working.index)
            feature_frames.append(frame)
            feature_to_parameter[col] = col
            numeric_columns.append(col)
            fill_values[col] = median

    X = pd.concat(feature_frames, axis=1)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    processed = pd.concat([working[variables].reset_index(drop=True), y_original.reset_index(drop=True)], axis=1)

    metadata = {
        "variables": variables,
        "target_column": target_column,
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "objective_direction": objective_direction,
        "feature_to_parameter": feature_to_parameter,
        "feature_names": list(X.columns),
        "category_levels": category_levels,
        "fill_values": fill_values,
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
    }
    return {
        "X": X.reset_index(drop=True),
        "y": y.reset_index(drop=True),
        "y_original": y_original.reset_index(drop=True),
        "processed_data": processed,
        "metadata": metadata,
    }


def aggregate_feature_scores(
    feature_scores: dict[str, float],
    feature_to_parameter: dict[str, str],
    parameters: list[str],
    reducer: str = "sum",
) -> dict[str, float]:
    grouped: dict[str, list[float]] = {param: [] for param in parameters}
    for feature, score in feature_scores.items():
        param = feature_to_parameter.get(feature, feature)
        grouped.setdefault(param, []).append(float(score))
    aggregated = {}
    for param in parameters:
        values = grouped.get(param, [])
        if not values:
            aggregated[param] = 0.0
        elif reducer == "max":
            aggregated[param] = float(np.max(np.abs(values)))
        elif reducer == "mean":
            aggregated[param] = float(np.mean(np.abs(values)))
        else:
            aggregated[param] = float(np.sum(np.abs(values)))
    return aggregated


def normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    clean = {k: float(0 if pd.isna(v) else max(0.0, v)) for k, v in scores.items()}
    total = sum(clean.values())
    if total <= 0:
        if not clean:
            return {}
        equal = 1.0 / len(clean)
        return {k: equal for k in clean}
    return {k: v / total for k, v in clean.items()}

