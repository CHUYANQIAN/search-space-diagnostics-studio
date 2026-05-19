from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

from core.plugin_manager import log_plugin_error
from core.plugin_registry import get_metric_plugins


CLASSIFICATION_METRICS = ["accuracy", "f1", "roc_auc"]
REGRESSION_METRICS = ["r2", "rmse", "mae"]


@dataclass(frozen=True)
class MetricSpec:
    name: str
    task_type: str
    greater_is_better: bool = True


def infer_task_type(y: pd.Series, requested: str = "auto") -> str:
    if requested in {"classification", "regression"}:
        return requested
    clean = y.dropna()
    if clean.empty:
        return "classification"
    if clean.dtype == "object" or clean.dtype.name == "category" or clean.dtype == "bool":
        return "classification"
    unique_count = clean.nunique(dropna=True)
    if unique_count <= min(20, max(2, int(len(clean) * 0.05))):
        return "classification"
    return "regression"


def default_metric(task_type: str) -> str:
    return "accuracy" if task_type == "classification" else "r2"


def valid_metrics(task_type: str, project_name: str | None = None) -> list[str]:
    metrics = list(CLASSIFICATION_METRICS if task_type == "classification" else REGRESSION_METRICS)
    if project_name:
        metrics.extend(record.name for record, _ in get_metric_plugins(project_name, task_type))
    return list(dict.fromkeys(metrics))


def metric_spec(metric_name: str, task_type: str, project_name: str | None = None) -> MetricSpec:
    if metric_name not in valid_metrics(task_type, project_name=project_name):
        metric_name = default_metric(task_type)
    return MetricSpec(name=metric_name, task_type=task_type, greater_is_better=metric_direction(metric_name, project_name) == "maximize")


def metric_direction(metric_name: str, project_name: str | None = None) -> str:
    if project_name:
        for record, module in get_metric_plugins(project_name):
            if record.name == metric_name:
                return getattr(module, "DIRECTION", "maximize")
    return "minimize" if metric_name in {"rmse", "mae"} else "maximize"


def normalize_metric_value(metric_name: str, raw_metric_value: float, project_name: str | None = None) -> float:
    if metric_direction(metric_name, project_name) == "minimize":
        return -float(raw_metric_value)
    return float(raw_metric_value)


def evaluate_metric(
    metric_name: str,
    task_type: str,
    y_true: Any,
    y_pred: Any,
    y_score: Any | None = None,
    project_name: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, float | str]:
    custom = _custom_metric(metric_name, task_type, project_name)
    if custom is not None:
        record, module = custom
        try:
            raw = float(module.compute_metric(y_true, y_pred, y_score, metadata=metadata or {}))
        except TypeError:
            raw = float(module.compute_metric(y_true, y_pred, y_score))
        except Exception as exc:
            log_plugin_error(project_name, "metrics", record.name, exc)
            raise
        direction = metric_direction(metric_name, project_name)
        normalized = -raw if direction == "minimize" else raw
        return {
            "raw_metric_value": float(raw),
            "metric_direction": direction,
            "normalized_fitness": float(normalized),
            "fitness": float(normalized),
        }

    if task_type == "classification":
        if metric_name == "accuracy":
            raw = float(accuracy_score(y_true, y_pred))
        elif metric_name == "f1":
            raw = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        elif metric_name == "roc_auc":
            raw = _roc_auc(y_true, y_score)
        else:
            raise ValueError(f"Unsupported classification metric: {metric_name}")
    else:
        if metric_name == "r2":
            raw = float(r2_score(y_true, y_pred))
        elif metric_name == "rmse":
            raw = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        elif metric_name == "mae":
            raw = float(mean_absolute_error(y_true, y_pred))
        else:
            raise ValueError(f"Unsupported regression metric: {metric_name}")
    normalized = normalize_metric_value(metric_name, raw, project_name)
    return {
        "raw_metric_value": float(raw),
        "metric_direction": metric_direction(metric_name, project_name),
        "normalized_fitness": float(normalized),
        "fitness": float(normalized),
    }


def score_predictions(metric_name: str, task_type: str, y_true: Any, y_pred: Any, y_score: Any | None = None, project_name: str | None = None) -> float:
    return float(evaluate_metric(metric_name, task_type, y_true, y_pred, y_score, project_name=project_name)["fitness"])


def sklearn_scoring(metric_name: str, task_type: str, n_classes: int | None = None) -> str:
    if task_type == "classification":
        if metric_name == "accuracy":
            return "accuracy"
        if metric_name == "f1":
            return "f1_weighted"
        if metric_name == "roc_auc":
            return "roc_auc_ovr" if n_classes and n_classes > 2 else "roc_auc"
    if metric_name == "r2":
        return "r2"
    if metric_name == "rmse":
        return "neg_root_mean_squared_error"
    if metric_name == "mae":
        return "neg_mean_absolute_error"
    raise ValueError(f"Unsupported metric: {metric_name} for {task_type}")


def _custom_metric(metric_name: str, task_type: str, project_name: str | None):
    if not project_name:
        return None
    for record, module in get_metric_plugins(project_name, task_type):
        if record.name == metric_name:
            return record, module
    return None


def _roc_auc(y_true: Any, y_score: Any | None) -> float:
    if y_score is None:
        raise ValueError("roc_auc requires predict_proba or decision_function output.")
    y_arr = np.asarray(y_true)
    score_arr = np.asarray(y_score)
    if score_arr.ndim == 1 or score_arr.shape[1] == 1:
        return float(roc_auc_score(y_arr, score_arr))
    if score_arr.shape[1] == 2:
        return float(roc_auc_score(y_arr, score_arr[:, 1]))
    return float(roc_auc_score(y_arr, score_arr, multi_class="ovr", average="weighted"))
