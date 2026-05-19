FORMULA_NAME = "MySearchValueFormula"


def compute_search_value(metrics, config=None):
    score = (
        0.4 * metrics.get("importance_score", 0.0)
        + 0.2 * metrics.get("sensitivity_score", 0.0)
        + 0.2 * metrics.get("interaction_score", 0.0)
        + 0.1 * metrics.get("stability_score", 0.0)
        + 0.1 * metrics.get("confidence_score", 0.0)
    )
    return {"search_value_score": score, "reason": "Custom weighted plugin formula."}
