RULE_NAME = "Chaotic Search Space"


def detect_problem_type(metrics, config=None):
    local_instability = float(metrics.get("local_instability", 0.0))
    surrogate_r2 = float(metrics.get("surrogate_r2", 1.0))
    matched = local_instability > 0.8 and surrogate_r2 < 0.4
    return {
        "matched": matched,
        "confidence": 0.85 if matched else 0.0,
        "evidence": {"local_instability": local_instability, "surrogate_r2": surrogate_r2},
        "recommendation": "Increase sampling budget and avoid aggressive local search.",
    }
