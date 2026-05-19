from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_score

from core.plugin_manager import log_plugin_error
from core.plugin_registry import get_analysis_plugins
from core.preprocessing import aggregate_feature_scores, normalize_scores


REQUIRED_METHODS = [
    "Random Forest importance",
    "ExtraTrees importance",
    "Permutation importance",
    "Mutual information",
    "Correlation analysis",
]

OPTIONAL_METHODS = [
    "SHAP importance",
    "SHAP interaction",
    "fANOVA-style importance",
    "Morris sensitivity",
    "Sobol sensitivity",
]


def train_surrogate_model(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> dict[str, Any]:
    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    metrics: dict[str, Any] = {"cv_r2": None, "train_r2": None, "n_samples": int(len(X))}
    if len(X) >= 12 and y.nunique() > 1:
        folds = min(5, max(2, len(X) // 8))
        cv = KFold(n_splits=folds, shuffle=True, random_state=random_state)
        try:
            scores = cross_val_score(model, X, y, cv=cv, scoring="r2", n_jobs=-1)
            metrics["cv_r2"] = float(np.nanmean(scores))
            metrics["cv_r2_std"] = float(np.nanstd(scores))
        except Exception as exc:
            metrics["cv_warning"] = repr(exc)
    model.fit(X, y)
    if y.nunique() > 1:
        metrics["train_r2"] = float(r2_score(y, model.predict(X)))
    else:
        metrics["train_r2"] = 0.0
    return {"model": model, "metrics": metrics, "predictions": model.predict(X)}


def compute_importance_methods(
    X: pd.DataFrame,
    y: pd.Series,
    metadata: dict[str, Any],
    selected_methods: list[str],
    surrogate_model: Any,
    random_state: int = 42,
    project_name: str | None = None,
) -> dict[str, Any]:
    feature_to_parameter = metadata["feature_to_parameter"]
    parameters = metadata["variables"]
    method_scores: dict[str, dict[str, float]] = {}
    skipped: list[str] = []
    warnings: list[str] = []

    selected = selected_methods or REQUIRED_METHODS

    if "Random Forest importance" in selected:
        rf_scores = dict(zip(X.columns, surrogate_model.feature_importances_))
        method_scores["rf_importance"] = normalize_scores(
            aggregate_feature_scores(rf_scores, feature_to_parameter, parameters, reducer="sum")
        )

    if "ExtraTrees importance" in selected:
        try:
            et = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, random_state=random_state, n_jobs=-1)
            et.fit(X, y)
            et_scores = dict(zip(X.columns, et.feature_importances_))
            method_scores["extratrees_importance"] = normalize_scores(
                aggregate_feature_scores(et_scores, feature_to_parameter, parameters, reducer="sum")
            )
        except Exception as exc:
            warnings.append(f"ExtraTrees importance failed: {exc!r}")

    if "Permutation importance" in selected:
        try:
            perm = permutation_importance(
                surrogate_model,
                X,
                y,
                n_repeats=10,
                random_state=random_state,
                scoring="r2",
                n_jobs=-1,
            )
            perm_scores = dict(zip(X.columns, np.maximum(0, perm.importances_mean)))
            method_scores["permutation_importance"] = normalize_scores(
                aggregate_feature_scores(perm_scores, feature_to_parameter, parameters, reducer="sum")
            )
        except Exception as exc:
            warnings.append(f"Permutation importance failed: {exc!r}")

    if "Mutual information" in selected:
        try:
            mi = mutual_info_regression(X, y, random_state=random_state)
            mi_scores = dict(zip(X.columns, np.maximum(0, mi)))
            method_scores["mutual_info"] = normalize_scores(
                aggregate_feature_scores(mi_scores, feature_to_parameter, parameters, reducer="sum")
            )
        except Exception as exc:
            warnings.append(f"Mutual information failed: {exc!r}")

    if "Correlation analysis" in selected:
        corr_scores = {}
        for feature in X.columns:
            try:
                if X[feature].nunique(dropna=True) <= 1 or y.nunique(dropna=True) <= 1:
                    corr_scores[feature] = 0.0
                else:
                    corr, _ = spearmanr(X[feature], y)
                    corr_scores[feature] = 0.0 if np.isnan(corr) else abs(float(corr))
            except Exception:
                corr_scores[feature] = 0.0
        method_scores["correlation"] = normalize_scores(
            aggregate_feature_scores(corr_scores, feature_to_parameter, parameters, reducer="max")
        )

    _compute_optional_methods(
        X,
        y,
        feature_to_parameter,
        parameters,
        selected,
        surrogate_model,
        method_scores,
        skipped,
        warnings,
        random_state,
    )
    _compute_custom_analysis_methods(
        X,
        y,
        parameters,
        selected,
        method_scores,
        warnings,
        project_name,
    )

    return {"method_scores": method_scores, "skipped": skipped, "warnings": warnings}


def build_parameter_search_value_table(
    method_scores: dict[str, dict[str, float]],
    interaction_scores: dict[str, float],
    metadata: dict[str, Any],
    n_rows: int,
) -> pd.DataFrame:
    parameters = metadata["variables"]
    rows = []
    normalized_interactions = normalize_scores({p: interaction_scores.get(p, 0.0) for p in parameters})

    for param in parameters:
        values = [scores.get(param, 0.0) for scores in method_scores.values()]
        importance = float(np.mean(values)) if values else 0.0
        sensitivity_values = [
            method_scores.get("mutual_info", {}).get(param, 0.0),
            method_scores.get("correlation", {}).get(param, 0.0),
        ]
        sensitivity = float(np.mean(sensitivity_values))
        interaction = normalized_interactions.get(param, 0.0)
        stability = _stability(values)
        raw_value = 0.55 * importance + 0.25 * sensitivity + 0.15 * interaction + 0.05 * stability
        rows.append(
            {
                "parameter": param,
                "search_value_score": raw_value,
                "importance_score": importance,
                "sensitivity_score": sensitivity,
                "interaction_score": interaction,
                "stability_score": stability,
            }
        )

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    total = float(table["search_value_score"].sum())
    if total > 0:
        table["search_value_score"] = table["search_value_score"] / total
    table = table.sort_values("search_value_score", ascending=False).reset_index(drop=True)
    for col in [
        "search_value_score",
        "importance_score",
        "sensitivity_score",
        "interaction_score",
        "stability_score",
    ]:
        table[col] = (table[col] * 100).round(2)
    table["recommendation"] = table.apply(lambda row: _recommend(row, n_rows), axis=1)
    return table


def _stability(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.5
    mean = float(np.mean(values))
    std = float(np.std(values))
    if mean <= 1e-9:
        return 0.25
    return float(np.clip(1.0 - std / (mean + 1e-9), 0.0, 1.0))


def _recommend(row: pd.Series, n_rows: int) -> str:
    if n_rows < 30:
        return "collect more data"
    if row["interaction_score"] >= 25:
        return "joint search with another parameter"
    if row["search_value_score"] >= 30 and row["importance_score"] >= 18:
        return "fine search"
    if row["search_value_score"] >= 12:
        return "coarse search"
    if row["stability_score"] < 25 and row["importance_score"] > 10:
        return "collect more data"
    return "freeze or deprioritize"


def _compute_optional_methods(
    X: pd.DataFrame,
    y: pd.Series,
    feature_to_parameter: dict[str, str],
    parameters: list[str],
    selected: list[str],
    surrogate_model: Any,
    method_scores: dict[str, dict[str, float]],
    skipped: list[str],
    warnings: list[str],
    random_state: int,
) -> None:
    optional_to_package = {
        "SHAP importance": "shap",
        "SHAP interaction": "shap",
        "fANOVA-style importance": "optuna",
        "Morris sensitivity": "SALib",
        "Sobol sensitivity": "SALib",
    }
    for method in OPTIONAL_METHODS:
        if method not in selected:
            continue
        package = optional_to_package[method]
        if importlib.util.find_spec(package) is None:
            skipped.append(f"{method}: dependency {package} is not installed; skipped.")
            continue
        try:
            if method == "SHAP importance":
                method_scores["shap_importance"] = _shap_importance_scores(
                    X, surrogate_model, feature_to_parameter, parameters, random_state
                )
            elif method == "SHAP interaction":
                method_scores["shap_interaction"] = _shap_interaction_scores(
                    X, surrogate_model, feature_to_parameter, parameters, random_state
                )
            elif method == "fANOVA-style importance":
                method_scores["fanova_style"] = _fanova_style_scores(
                    X, y, feature_to_parameter, parameters, random_state
                )
            elif method == "Morris sensitivity":
                method_scores["morris_sensitivity"] = _morris_style_scores(
                    X, surrogate_model, feature_to_parameter, parameters
                )
            elif method == "Sobol sensitivity":
                method_scores["sobol_sensitivity"] = _sobol_style_scores(
                    X, surrogate_model, feature_to_parameter, parameters, random_state
                )
        except Exception as exc:
            warnings.append(f"{method} failed: {exc!r}")


def _compute_custom_analysis_methods(
    X: pd.DataFrame,
    y: pd.Series,
    parameters: list[str],
    selected: list[str],
    method_scores: dict[str, dict[str, float]],
    warnings: list[str],
    project_name: str | None,
) -> None:
    if not project_name:
        return
    selected_names = {item.replace("Custom: ", "").strip() for item in selected}
    for record, module in get_analysis_plugins(project_name):
        if selected_names and record.name not in selected_names and f"custom_analysis_{record.name}" not in selected:
            continue
        try:
            result = module.analyze(X, y, list(X.columns), config={"parameters": parameters})
            scores = result.get("scores", {}) if isinstance(result, dict) else {}
            method_scores[f"custom_analysis_{record.name}"] = normalize_scores(
                {param: float(scores.get(param, 0.0)) for param in parameters}
            )
        except Exception as exc:
            log_plugin_error(project_name, "analysis_methods", record.name, exc)
            warnings.append(f"Custom analysis method {record.name} failed: {exc!r}")


def _sample_rows(X: pd.DataFrame, random_state: int, max_rows: int = 300) -> pd.DataFrame:
    if len(X) <= max_rows:
        return X
    return X.sample(n=max_rows, random_state=random_state)


def _shap_importance_scores(
    X: pd.DataFrame,
    surrogate_model: Any,
    feature_to_parameter: dict[str, str],
    parameters: list[str],
    random_state: int,
) -> dict[str, float]:
    import shap

    sample = _sample_rows(X, random_state)
    explainer = shap.TreeExplainer(surrogate_model)
    shap_values = explainer.shap_values(sample)
    values = _as_2d_shap_array(shap_values)
    feature_scores = dict(zip(sample.columns, np.nanmean(np.abs(values), axis=0)))
    return normalize_scores(aggregate_feature_scores(feature_scores, feature_to_parameter, parameters, reducer="sum"))


def _shap_interaction_scores(
    X: pd.DataFrame,
    surrogate_model: Any,
    feature_to_parameter: dict[str, str],
    parameters: list[str],
    random_state: int,
) -> dict[str, float]:
    import shap

    sample = _sample_rows(X, random_state, max_rows=160)
    explainer = shap.TreeExplainer(surrogate_model)
    interaction_values = explainer.shap_interaction_values(sample)
    values = _as_3d_shap_array(interaction_values)
    if values.shape[1] != len(sample.columns):
        return {param: 0.0 for param in parameters}
    abs_values = np.nanmean(np.abs(values), axis=0)
    diagonal = np.diag(np.diag(abs_values))
    feature_scores = dict(zip(sample.columns, np.maximum(0.0, (abs_values - diagonal).sum(axis=1))))
    return normalize_scores(aggregate_feature_scores(feature_scores, feature_to_parameter, parameters, reducer="sum"))


def _fanova_style_scores(
    X: pd.DataFrame,
    y: pd.Series,
    feature_to_parameter: dict[str, str],
    parameters: list[str],
    random_state: int,
) -> dict[str, float]:
    model = ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, random_state=random_state, n_jobs=-1)
    model.fit(X, y)
    feature_scores = dict(zip(X.columns, model.feature_importances_))
    return normalize_scores(aggregate_feature_scores(feature_scores, feature_to_parameter, parameters, reducer="sum"))


def _morris_style_scores(
    X: pd.DataFrame,
    surrogate_model: Any,
    feature_to_parameter: dict[str, str],
    parameters: list[str],
) -> dict[str, float]:
    if X.empty:
        return {param: 0.0 for param in parameters}
    baseline = X.median(numeric_only=True)
    if baseline.empty:
        baseline = pd.Series(np.zeros(X.shape[1]), index=X.columns)
    low = X.quantile(0.25)
    high = X.quantile(0.75)
    rows_low = pd.DataFrame([baseline] * len(X.columns), columns=X.columns)
    rows_high = rows_low.copy()
    for idx, feature in enumerate(X.columns):
        rows_low.loc[idx, feature] = low.get(feature, baseline[feature])
        rows_high.loc[idx, feature] = high.get(feature, baseline[feature])
    effects = np.abs(surrogate_model.predict(rows_high) - surrogate_model.predict(rows_low))
    feature_scores = dict(zip(X.columns, effects))
    return normalize_scores(aggregate_feature_scores(feature_scores, feature_to_parameter, parameters, reducer="sum"))


def _sobol_style_scores(
    X: pd.DataFrame,
    surrogate_model: Any,
    feature_to_parameter: dict[str, str],
    parameters: list[str],
    random_state: int,
) -> dict[str, float]:
    if X.empty:
        return {param: 0.0 for param in parameters}
    rng = np.random.default_rng(random_state)
    sample = _sample_rows(X, random_state, max_rows=300).copy()
    baseline_pred = surrogate_model.predict(sample)
    total_var = float(np.var(baseline_pred)) + 1e-12
    feature_scores = {}
    for feature in sample.columns:
        perturbed = sample.copy()
        perturbed[feature] = rng.permutation(perturbed[feature].to_numpy())
        pred = surrogate_model.predict(perturbed)
        feature_scores[feature] = float(np.mean((baseline_pred - pred) ** 2) / total_var)
    return normalize_scores(aggregate_feature_scores(feature_scores, feature_to_parameter, parameters, reducer="sum"))


def _as_2d_shap_array(values: Any) -> np.ndarray:
    if isinstance(values, list):
        arrays = [np.asarray(item) for item in values]
        return np.mean(np.stack(arrays, axis=0), axis=0)
    arr = np.asarray(values)
    if arr.ndim == 3:
        return np.mean(arr, axis=2)
    return arr


def _as_3d_shap_array(values: Any) -> np.ndarray:
    if isinstance(values, list):
        arrays = [np.asarray(item) for item in values]
        return np.mean(np.stack(arrays, axis=0), axis=0)
    arr = np.asarray(values)
    if arr.ndim == 4:
        return np.mean(arr, axis=3)
    return arr
