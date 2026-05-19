from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.plugin_manager import log_plugin_error
from core.plugin_registry import get_search_value_formula_plugins
from core.project_manager import ensure_project_dirs


DEFAULT_WEIGHTS = {
    "importance_weight": 0.35,
    "sensitivity_weight": 0.25,
    "interaction_weight": 0.25,
    "stability_weight": 0.10,
    "confidence_weight": 0.05,
    "noise_penalty_weight": 0.0,
}


def formula_config_path(project_name: str) -> Path:
    return ensure_project_dirs(project_name)["config"] / "search_value_formula.json"


def load_formula_config(project_name: str) -> dict[str, Any]:
    path = formula_config_path(project_name)
    if not path.exists():
        return {"mode": "weighted", "weights": DEFAULT_WEIGHTS.copy(), "plugin_formula": ""}
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"mode": "weighted", "weights": DEFAULT_WEIGHTS.copy(), "plugin_formula": ""}
    weights = DEFAULT_WEIGHTS.copy()
    weights.update(config.get("weights", {}))
    config["weights"] = weights
    config.setdefault("mode", "weighted")
    config.setdefault("plugin_formula", "")
    return config


def save_formula_config(project_name: str, config: dict[str, Any]) -> Path:
    path = formula_config_path(project_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def apply_search_value_formula(
    project_name: str,
    table: pd.DataFrame,
    noise_score: float = 0.0,
) -> pd.DataFrame:
    if table.empty:
        return table
    config = load_formula_config(project_name)
    mode = config.get("mode", "weighted")
    out = table.copy()
    out["confidence_score"] = out.get("confidence_score", pd.Series([0.5] * len(out))).fillna(0.5)
    if mode == "plugin" and config.get("plugin_formula"):
        plugin_table = _apply_plugin_formula(project_name, out, config, noise_score)
        if plugin_table is not None:
            return plugin_table
    return _apply_weighted_formula(out, config.get("weights", DEFAULT_WEIGHTS), noise_score)


def _apply_weighted_formula(table: pd.DataFrame, weights: dict[str, float], noise_score: float) -> pd.DataFrame:
    out = table.copy()
    scores = []
    reasons = []
    for _, row in out.iterrows():
        metrics = _row_metrics(row, noise_score)
        score = (
            weights.get("importance_weight", 0.35) * metrics["importance_score"]
            + weights.get("sensitivity_weight", 0.25) * metrics["sensitivity_score"]
            + weights.get("interaction_weight", 0.25) * metrics["interaction_score"]
            + weights.get("stability_weight", 0.10) * metrics["stability_score"]
            + weights.get("confidence_weight", 0.05) * metrics["confidence_score"]
            - weights.get("noise_penalty_weight", 0.0) * metrics["noise_score"]
        )
        scores.append(max(0.0, float(score)))
        reasons.append(
            "Weighted formula used: importance, sensitivity, interaction, stability, confidence, and noise penalty."
        )
    out["search_value_score"] = _normalize_percent(scores)
    out["formula_reason"] = reasons
    return out.sort_values("search_value_score", ascending=False).reset_index(drop=True)


def _apply_plugin_formula(
    project_name: str,
    table: pd.DataFrame,
    config: dict[str, Any],
    noise_score: float,
) -> pd.DataFrame | None:
    target = str(config.get("plugin_formula", ""))
    for record, module in get_search_value_formula_plugins(project_name):
        if record.name != target:
            continue
        scores: list[float] = []
        reasons: list[str] = []
        try:
            for _, row in table.iterrows():
                result = module.compute_search_value(_row_metrics(row, noise_score), config=config)
                scores.append(float(result.get("search_value_score", 0.0)))
                reasons.append(str(result.get("reason", f"Plugin formula {record.name} used.")))
            out = table.copy()
            out["search_value_score"] = _normalize_percent(scores)
            out["formula_reason"] = reasons
            return out.sort_values("search_value_score", ascending=False).reset_index(drop=True)
        except Exception as exc:
            log_plugin_error(project_name, "search_value_formulas", record.name, exc)
            return None
    return None


def _row_metrics(row: pd.Series, noise_score: float) -> dict[str, float]:
    confidence = float(row.get("confidence_score", 0.5))
    if confidence <= 1.0:
        confidence *= 100.0
    return {
        "importance_score": float(row.get("importance_score", 0.0)),
        "sensitivity_score": float(row.get("sensitivity_score", 0.0)),
        "interaction_score": float(row.get("interaction_score", 0.0)),
        "stability_score": float(row.get("stability_score", 0.0)),
        "confidence_score": confidence,
        "noise_score": float(noise_score) * 100.0 if noise_score <= 1 else float(noise_score),
        "sample_size_score": confidence,
        "surrogate_quality_score": float(row.get("surrogate_quality_score", confidence)),
        "method_agreement_score": float(row.get("method_agreement_score", confidence)),
    }


def _normalize_percent(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return []
    total = float(np.nansum(arr))
    if total <= 0:
        return [round(100.0 / len(arr), 2) for _ in arr]
    return [round(float(v / total * 100.0), 2) for v in arr]
