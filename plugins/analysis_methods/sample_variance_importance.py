METHOD_NAME = "SampleVarianceImportance"
METHOD_TYPE = "importance"
REQUIRES = []


def analyze(X, y, feature_names, config=None):
    import numpy as np
    import pandas as pd

    parameters = (config or {}).get("parameters", list(feature_names))
    scores = {}
    for param in parameters:
        matching = [col for col in X.columns if col == param or str(col).startswith(f"{param}_")]
        if not matching:
            scores[param] = 0.0
            continue
        values = pd.DataFrame(X[matching]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
        scores[param] = float(np.nanmean(values.var(axis=0)))
    return {"scores": scores, "details": {"method": "variance proxy sample plugin"}}
