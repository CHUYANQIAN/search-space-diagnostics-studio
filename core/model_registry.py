from __future__ import annotations

import importlib.util
from typing import Any

from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR

from core.custom_model_plugin import build_custom_model, custom_model_names
from core.plugin_manager import log_plugin_error
from core.plugin_registry import get_model_plugins


ALL_MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "ExtraTrees",
    "SVM",
    "KNN",
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "MLPClassifier / MLPRegressor",
]


def available_model_options(task_type: str, project_name: str | None = None) -> list[str]:
    if task_type == "classification":
        names = list(ALL_MODEL_NAMES)
    else:
        names = ["Random Forest", "ExtraTrees", "SVM", "KNN", "XGBoost", "LightGBM", "CatBoost", "MLP"]
    if project_name:
        names.extend(custom_model_names(project_name, task_type))
        names.extend([record.name for record, _ in get_model_plugins(project_name, task_type)])
    return list(dict.fromkeys(names))


def model_availability(task_type: str, project_name: str | None = None) -> dict[str, str]:
    status = {}
    model_names = list(ALL_MODEL_NAMES)
    if task_type == "regression":
        model_names.append("MLP")
    for name in model_names:
        if task_type == "regression" and name == "Logistic Regression":
            status[name] = "not applicable to regression"
        elif name == "XGBoost" and importlib.util.find_spec("xgboost") is None:
            status[name] = "xgboost not installed; skipped"
        elif name == "LightGBM" and importlib.util.find_spec("lightgbm") is None:
            status[name] = "lightgbm not installed; skipped"
        elif name == "CatBoost" and importlib.util.find_spec("catboost") is None:
            status[name] = "catboost not installed; skipped"
        else:
            status[name] = "available"
    if project_name:
        for name in custom_model_names(project_name, task_type):
            status[name] = "available"
        for record, _ in get_model_plugins(project_name, task_type):
            status[record.name] = "available"
    return status


def build_model(model_name: str, task_type: str, hyperparameters: dict[str, Any], random_state: int, project_name: str | None = None):
    params = _normalize_params(dict(hyperparameters))
    if project_name:
        for record, module in get_model_plugins(project_name, task_type):
            if record.name == model_name:
                try:
                    model = module.build_model(params, task_type)
                    if not hasattr(model, "fit") or not hasattr(model, "predict"):
                        raise ValueError("Custom model must provide fit and predict methods.")
                    return model
                except Exception as exc:
                    log_plugin_error(project_name, "models", record.name, exc)
                    raise
    if project_name and model_name in custom_model_names(project_name, task_type):
        return build_custom_model(project_name, model_name, params, task_type)
    if model_name == "Logistic Regression":
        if task_type != "classification":
            raise ValueError("Logistic Regression is only available for classification.")
        return LogisticRegression(max_iter=1000, random_state=random_state, **params)
    if model_name == "Random Forest":
        cls = RandomForestClassifier if task_type == "classification" else RandomForestRegressor
        return cls(random_state=random_state, n_jobs=-1, **params)
    if model_name == "ExtraTrees":
        cls = ExtraTreesClassifier if task_type == "classification" else ExtraTreesRegressor
        return cls(random_state=random_state, n_jobs=-1, **params)
    if model_name == "SVM":
        if task_type == "classification":
            return SVC(probability=True, random_state=random_state, **params)
        return SVR(**params)
    if model_name == "KNN":
        cls = KNeighborsClassifier if task_type == "classification" else KNeighborsRegressor
        return cls(**params)
    if model_name in {"MLP", "MLPClassifier / MLPRegressor"}:
        if task_type == "classification":
            return MLPClassifier(max_iter=350, random_state=random_state, early_stopping=True, **params)
        return MLPRegressor(max_iter=350, random_state=random_state, early_stopping=True, **params)
    if model_name == "XGBoost":
        return _build_xgboost(task_type, params, random_state)
    if model_name == "LightGBM":
        return _build_lightgbm(task_type, params, random_state)
    if model_name == "CatBoost":
        return _build_catboost(task_type, params, random_state)
    raise ValueError(f"Unsupported model: {model_name}")


def _build_xgboost(task_type: str, params: dict[str, Any], random_state: int):
    if importlib.util.find_spec("xgboost") is None:
        raise ImportError("xgboost is not installed.")
    if task_type == "classification":
        from xgboost import XGBClassifier

        return XGBClassifier(
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=-1,
            verbosity=0,
            **params,
        )
    from xgboost import XGBRegressor

    return XGBRegressor(random_state=random_state, n_jobs=-1, verbosity=0, **params)


def _build_lightgbm(task_type: str, params: dict[str, Any], random_state: int):
    if importlib.util.find_spec("lightgbm") is None:
        raise ImportError("lightgbm is not installed.")
    if task_type == "classification":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(random_state=random_state, n_jobs=-1, verbose=-1, **params)
    from lightgbm import LGBMRegressor

    return LGBMRegressor(random_state=random_state, n_jobs=-1, verbose=-1, **params)


def _build_catboost(task_type: str, params: dict[str, Any], random_state: int):
    if importlib.util.find_spec("catboost") is None:
        raise ImportError("catboost is not installed.")
    if task_type == "classification":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(random_seed=random_state, verbose=False, allow_writing_files=False, **params)
    from catboost import CatBoostRegressor

    return CatBoostRegressor(random_seed=random_state, verbose=False, allow_writing_files=False, **params)


def _normalize_params(params: dict[str, Any]) -> dict[str, Any]:
    if "hidden_layer_sizes" in params and isinstance(params["hidden_layer_sizes"], list):
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    for key, value in list(params.items()):
        if value == "None":
            params[key] = None
    return params
