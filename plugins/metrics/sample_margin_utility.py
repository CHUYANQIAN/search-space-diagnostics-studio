METRIC_NAME = "SampleMarginUtility"
TASK_TYPES = ["classification", "regression"]
DIRECTION = "maximize"


def compute_metric(y_true, y_pred, y_proba=None, metadata=None):
    import numpy as np
    from sklearn.metrics import accuracy_score, r2_score

    if y_proba is not None:
        proba = np.asarray(y_proba)
        if proba.ndim == 2 and proba.shape[1] > 1:
            margin = np.sort(proba, axis=1)[:, -1] - np.sort(proba, axis=1)[:, -2]
            return float(0.8 * accuracy_score(y_true, y_pred) + 0.2 * np.mean(margin))
    try:
        return float(accuracy_score(y_true, y_pred))
    except Exception:
        return float(r2_score(y_true, y_pred))
