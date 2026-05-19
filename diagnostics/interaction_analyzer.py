from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score


def compute_pairwise_interactions(
    X: pd.DataFrame,
    y: pd.Series,
    metadata: dict[str, Any],
    random_state: int = 42,
) -> dict[str, Any]:
    parameters = metadata["variables"]
    feature_to_parameter = metadata["feature_to_parameter"]
    groups: dict[str, list[str]] = {p: [] for p in parameters}
    for feature, param in feature_to_parameter.items():
        if feature in X.columns:
            groups.setdefault(param, []).append(feature)

    if len(parameters) < 2 or len(X) < 8 or y.nunique() <= 1:
        matrix = pd.DataFrame(0.0, index=parameters, columns=parameters)
        return {"pairs": pd.DataFrame(), "matrix": matrix, "parameter_interaction_scores": {p: 0.0 for p in parameters}}

    single_r2 = {param: _fit_r2(X[features], y, random_state) for param, features in groups.items() if features}
    pair_rows = []
    matrix = pd.DataFrame(0.0, index=parameters, columns=parameters)

    for p1, p2 in combinations(parameters, 2):
        features = groups.get(p1, []) + groups.get(p2, [])
        if not features:
            raw = 0.0
            pair_r2 = 0.0
        else:
            pair_r2 = _fit_r2(X[features], y, random_state)
            additive_baseline = max(single_r2.get(p1, 0.0), single_r2.get(p2, 0.0))
            raw = max(0.0, pair_r2 - additive_baseline)
        matrix.loc[p1, p2] = raw
        matrix.loc[p2, p1] = raw
        pair_rows.append(
            {
                "parameter_1": p1,
                "parameter_2": p2,
                "raw_interaction_score": raw,
                "pair_surrogate_r2": pair_r2,
            }
        )

    pairs = pd.DataFrame(pair_rows)
    if not pairs.empty and pairs["raw_interaction_score"].max() > 0:
        max_score = float(pairs["raw_interaction_score"].max())
        pairs["interaction_score"] = (pairs["raw_interaction_score"] / max_score * 100).round(2)
        matrix = matrix / max_score * 100
    else:
        pairs["interaction_score"] = 0.0
    pairs["joint_search_recommendation"] = pairs["interaction_score"].apply(
        lambda v: "joint search recommended" if v >= 35 else "independent or coarse joint check"
    )
    pairs = pairs.sort_values("interaction_score", ascending=False).reset_index(drop=True)
    parameter_scores = {
        param: float(max(matrix.loc[param].max(), matrix[param].max())) if param in matrix.index else 0.0
        for param in parameters
    }
    return {"pairs": pairs, "matrix": matrix.round(2), "parameter_interaction_scores": parameter_scores}


def _fit_r2(X_sub: pd.DataFrame, y: pd.Series, random_state: int) -> float:
    if X_sub.empty or len(X_sub) < 8:
        return 0.0
    try:
        model = ExtraTreesRegressor(n_estimators=160, min_samples_leaf=2, random_state=random_state, n_jobs=-1)
        model.fit(X_sub, y)
        return float(max(0.0, r2_score(y, model.predict(X_sub))))
    except Exception:
        return 0.0

