METHOD_NAME = "MyCustomImportance"
METHOD_TYPE = "importance"
REQUIRES = []


def analyze(X, y, feature_names, config=None):
    """Return per-parameter scores in a normalized-friendly dict."""
    return {
        "scores": {name: 0.0 for name in (config or {}).get("parameters", feature_names)},
        "details": {"note": "Replace this template with your own analysis logic."},
    }
