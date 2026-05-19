from __future__ import annotations

import math
from typing import Any

import numpy as np

from core.custom_model_plugin import custom_search_space
from core.plugin_registry import get_model_plugins, get_search_space_plugins


def search_space_for(model_name: str, task_type: str, project_name: str | None = None) -> dict[str, Any]:
    if project_name:
        plugin_spaces = get_search_space_plugins(project_name, model_name=model_name, task_type=task_type)
        if plugin_spaces:
            return _normalize_search_space(plugin_spaces[-1].get("search_space", {}))
        plugin_space = custom_search_space(project_name, model_name)
        if plugin_space:
            return plugin_space
        for record, module in get_model_plugins(project_name, task_type):
            if record.name == model_name and getattr(module, "SEARCH_SPACE", None):
                return _normalize_search_space(getattr(module, "SEARCH_SPACE"))
    if model_name == "Random Forest":
        return {
            "n_estimators": {"type": "choice", "values": [50, 100, 200]},
            "max_depth": {"type": "choice", "values": [None, 3, 5, 10, 20]},
            "min_samples_split": {"type": "choice", "values": [2, 5, 10]},
            "max_features": {"type": "choice", "values": ["sqrt", "log2", None]},
        }
    if model_name == "ExtraTrees":
        return {
            "n_estimators": {"type": "choice", "values": [50, 100, 200]},
            "max_depth": {"type": "choice", "values": [None, 3, 5, 10, 20]},
            "min_samples_split": {"type": "choice", "values": [2, 5, 10]},
            "max_features": {"type": "choice", "values": ["sqrt", "log2", None]},
        }
    if model_name == "SVM":
        return {
            "C": {"type": "log_uniform", "low": 0.01, "high": 100},
            "kernel": {"type": "choice", "values": ["linear", "rbf"]},
            "gamma": {"type": "choice", "values": ["scale", "auto"]},
        }
    if model_name == "KNN":
        return {
            "n_neighbors": {"type": "choice", "values": [3, 5, 7, 11, 15]},
            "weights": {"type": "choice", "values": ["uniform", "distance"]},
        }
    if model_name == "Logistic Regression":
        return {
            "C": {"type": "log_uniform", "low": 0.01, "high": 100},
            "penalty": {"type": "choice", "values": ["l2"]},
            "solver": {"type": "choice", "values": ["lbfgs", "liblinear"]},
        }
    if model_name in {"MLP", "MLPClassifier / MLPRegressor"}:
        return {
            "hidden_layer_sizes": {"type": "choice", "values": [(32,), (64,), (64, 32)]},
            "alpha": {"type": "log_uniform", "low": 1e-5, "high": 1e-2},
            "learning_rate_init": {"type": "log_uniform", "low": 1e-4, "high": 1e-2},
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": {"type": "choice", "values": [50, 100, 200]},
            "max_depth": {"type": "choice", "values": [2, 3, 5, 7]},
            "learning_rate": {"type": "log_uniform", "low": 0.01, "high": 0.3},
            "subsample": {"type": "choice", "values": [0.6, 0.8, 1.0]},
            "colsample_bytree": {"type": "choice", "values": [0.6, 0.8, 1.0]},
        }
    if model_name == "LightGBM":
        return {
            "n_estimators": {"type": "choice", "values": [50, 100, 200]},
            "max_depth": {"type": "choice", "values": [-1, 3, 5, 10]},
            "learning_rate": {"type": "log_uniform", "low": 0.01, "high": 0.3},
            "num_leaves": {"type": "choice", "values": [15, 31, 63]},
            "subsample": {"type": "choice", "values": [0.7, 0.9, 1.0]},
        }
    if model_name == "CatBoost":
        return {
            "iterations": {"type": "choice", "values": [50, 100, 200]},
            "depth": {"type": "choice", "values": [2, 4, 6, 8]},
            "learning_rate": {"type": "log_uniform", "low": 0.01, "high": 0.3},
            "l2_leaf_reg": {"type": "log_uniform", "low": 1.0, "high": 10.0},
        }
    return {}


def sample_hyperparameters(model_name: str, task_type: str, rng: np.random.Generator, project_name: str | None = None) -> dict[str, Any]:
    space = search_space_for(model_name, task_type, project_name=project_name)
    return {name: _sample_one(spec, rng) for name, spec in space.items()}


def _sample_one(spec: dict[str, Any], rng: np.random.Generator) -> Any:
    spec_type = spec["type"]
    if spec_type in {"choice", "categorical"}:
        values = spec["values"]
        value = values[int(rng.integers(0, len(values)))]
        if isinstance(value, tuple):
            return list(value)
        return value
    if spec_type in {"log_uniform", "log_float"}:
        low = float(spec["low"])
        high = float(spec["high"])
        return float(math.exp(rng.uniform(math.log(low), math.log(high))))
    if spec_type in {"uniform", "float"}:
        return float(rng.uniform(float(spec["low"]), float(spec["high"])))
    if spec_type == "int":
        step = int(spec.get("step", 1))
        low = int(spec["low"])
        high = int(spec["high"])
        values = list(range(low, high + 1, max(1, step)))
        return int(values[int(rng.integers(0, len(values)))])
    if spec_type == "fixed":
        return spec.get("value")
    raise ValueError(f"Unsupported search-space spec: {spec}")


def flatten_hyperparameters(params: dict[str, Any]) -> dict[str, Any]:
    flat = {}
    for key, value in params.items():
        if isinstance(value, list):
            flat[key] = "x".join(str(item) for item in value)
        elif value is None:
            flat[key] = "None"
        else:
            flat[key] = value
    return flat


def _normalize_search_space(search_space: dict[str, Any]) -> dict[str, Any]:
    normalized = {}
    for key, spec in search_space.items():
        if isinstance(spec, list):
            normalized[key] = {"type": "choice", "values": spec}
        elif isinstance(spec, dict):
            spec = dict(spec)
            if spec.get("type") == "categorical":
                spec["type"] = "choice"
            elif spec.get("type") == "log_float":
                spec["type"] = "log_uniform"
            elif spec.get("type") == "float":
                spec["type"] = "uniform"
            normalized[key] = spec
        else:
            normalized[key] = {"type": "fixed", "value": spec}
    return normalized
