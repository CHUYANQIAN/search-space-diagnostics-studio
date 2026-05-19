MODEL_NAME = "SampleRegularizedLinear"
TASK_TYPES = ["classification", "regression"]
MODEL_TAGS = ["linear", "sample"]

SEARCH_SPACE = {
    "alpha": {"type": "log_float", "low": 0.0001, "high": 10.0}
}

SUPPORTED_METRICS = ["accuracy", "f1", "roc_auc", "r2", "rmse", "mae"]
PREPROCESSING_HINTS = {"requires_scaling": True, "supports_missing_values": False, "supports_categorical": False}


def build_model(params, task_type):
    if task_type == "classification":
        from sklearn.linear_model import LogisticRegression

        alpha = float(params.get("alpha", 1.0))
        return LogisticRegression(C=1.0 / max(alpha, 1e-9), max_iter=1000)
    from sklearn.linear_model import Ridge

    return Ridge(alpha=float(params.get("alpha", 1.0)))
