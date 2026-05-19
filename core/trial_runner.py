from __future__ import annotations

import time
import traceback
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_object_dtype, is_string_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.metric_manager import evaluate_metric, metric_direction, normalize_metric_value, sklearn_scoring, valid_metrics
from core.model_registry import build_model


def infer_feature_types(X: pd.DataFrame) -> dict[str, list[str]]:
    categorical = []
    numeric = []
    for col in X.columns:
        if is_numeric_dtype(X[col]) and not is_bool_dtype(X[col]):
            numeric.append(col)
        elif is_object_dtype(X[col]) or is_string_dtype(X[col]) or isinstance(X[col].dtype, pd.CategoricalDtype) or is_bool_dtype(X[col]):
            categorical.append(col)
        else:
            categorical.append(col)
    return {"numeric_columns": numeric, "categorical_columns": categorical}


def run_trial(
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str,
    metric_name: str,
    model_name: str,
    hyperparameters: dict[str, Any],
    feature_types: dict[str, list[str]],
    cv_folds: int,
    test_size: float,
    random_seed: int,
    project_name: str | None = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        pipeline = build_pipeline(model_name, task_type, hyperparameters, feature_types, random_seed, project_name=project_name)
        metric_result = evaluate_pipeline(
            pipeline,
            X,
            y,
            task_type,
            metric_name,
            cv_folds,
            test_size,
            random_seed,
            project_name=project_name,
            model_name=model_name,
            params=hyperparameters,
        )
        status = "success"
        error_message = ""
    except Exception:
        metric_result = {
            "raw_metric_value": "",
            "metric_direction": metric_direction(metric_name, project_name),
            "normalized_fitness": "",
            "fitness": "",
        }
        status = "failed"
        error_message = traceback.format_exc(limit=8)
    runtime = time.perf_counter() - start
    return {
        **metric_result,
        "runtime": round(runtime, 6),
        "status": status,
        "error_message": error_message,
    }


def build_pipeline(
    model_name: str,
    task_type: str,
    hyperparameters: dict[str, Any],
    feature_types: dict[str, list[str]],
    random_seed: int,
    project_name: str | None = None,
) -> Pipeline:
    model = build_model(model_name, task_type, hyperparameters, random_seed, project_name=project_name)
    preprocessor = build_preprocessor(feature_types)
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def build_preprocessor(feature_types: dict[str, list[str]]) -> ColumnTransformer:
    numeric_columns = feature_types.get("numeric_columns", [])
    categorical_columns = feature_types.get("categorical_columns", [])
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    transformers = []
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", encoder)]),
                categorical_columns,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def evaluate_pipeline(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str,
    metric_name: str,
    cv_folds: int,
    test_size: float,
    random_seed: int,
    project_name: str | None = None,
    model_name: str | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, float | str]:
    n_classes = int(y.nunique()) if task_type == "classification" else None
    built_in_metric = metric_name in valid_metrics(task_type)
    if built_in_metric and cv_folds and int(cv_folds) >= 2 and len(X) >= int(cv_folds) * 2:
        if task_type == "classification" and y.value_counts().min() >= int(cv_folds):
            cv = StratifiedKFold(n_splits=int(cv_folds), shuffle=True, random_state=random_seed)
        else:
            cv = KFold(n_splits=int(cv_folds), shuffle=True, random_state=random_seed)
        scoring = sklearn_scoring(metric_name, task_type, n_classes=n_classes)
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=None, error_score="raise")
        raw = float(np.mean(scores))
        if metric_direction(metric_name, project_name) == "minimize":
            raw_metric_value = abs(raw)
        else:
            raw_metric_value = raw
        normalized = normalize_metric_value(metric_name, raw_metric_value, project_name)
        return {
            "raw_metric_value": float(raw_metric_value),
            "metric_direction": metric_direction(metric_name, project_name),
            "normalized_fitness": float(normalized),
            "fitness": float(normalized),
        }

    stratify = y if task_type == "classification" and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(test_size),
        random_state=random_seed,
        stratify=stratify,
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_score = _prediction_score(pipeline, X_test)
    return evaluate_metric(
        metric_name,
        task_type,
        y_test,
        y_pred,
        y_score,
        project_name=project_name,
        metadata={"model_name": model_name, "params": params or {}, "task_type": task_type},
    )


def _prediction_score(pipeline: Pipeline, X_test: pd.DataFrame) -> Any | None:
    model = pipeline.named_steps["model"]
    transformed = pipeline.named_steps["preprocess"].transform(X_test)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(transformed)
    if hasattr(model, "decision_function"):
        return model.decision_function(transformed)
    return None
