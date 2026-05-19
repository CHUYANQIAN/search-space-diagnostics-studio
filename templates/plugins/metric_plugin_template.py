METRIC_NAME = "CustomUtility"
TASK_TYPES = ["classification", "regression"]
DIRECTION = "maximize"


def compute_metric(y_true, y_pred, y_proba=None, metadata=None):
    """Return a numeric score. If DIRECTION is minimize, the app normalizes fitness automatically."""
    from sklearn.metrics import accuracy_score, r2_score

    task_type = (metadata or {}).get("task_type", "")
    if task_type == "classification":
        return accuracy_score(y_true, y_pred)
    return r2_score(y_true, y_pred)
