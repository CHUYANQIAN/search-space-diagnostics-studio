MODEL_NAME = "MyCustomModel"
TASK_TYPES = ["classification", "regression"]
MODEL_TAGS = ["template"]

SEARCH_SPACE = {
    "max_depth": {"type": "int", "low": 2, "high": 10, "step": 1},
}

SUPPORTED_METRICS = ["accuracy", "f1", "roc_auc", "r2", "rmse", "mae"]
PREPROCESSING_HINTS = {
    "requires_scaling": False,
    "supports_missing_values": False,
    "supports_categorical": False,
}


def build_model(params, task_type):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    cls = RandomForestClassifier if task_type == "classification" else RandomForestRegressor
    return cls(random_state=42, n_estimators=100, **params)
