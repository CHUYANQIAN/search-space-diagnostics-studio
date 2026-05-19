from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from core.plugin_manager import log_plugin_error
from core.plugin_registry import get_recommendation_plugins


PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def generate_recommendations(project_name: str, context: dict[str, Any], output_path: Path | None = None) -> list[dict[str, Any]]:
    recommendations = _built_in_recommendations(context)
    for record, module in get_recommendation_plugins(project_name):
        try:
            custom_items = module.recommend(context, config={}) or []
            for item in custom_items:
                row = dict(item)
                row.setdefault("source", f"custom:{record.name}")
                row.setdefault("priority", "medium")
                recommendations.append(row)
        except Exception as exc:
            log_plugin_error(project_name, "recommendation_rules", record.name, exc)
    recommendations = sorted(recommendations, key=lambda item: PRIORITY_ORDER.get(str(item.get("priority", "medium")), 1))
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(recommendations, indent=2, ensure_ascii=False), encoding="utf-8")
    return recommendations


def _built_in_recommendations(context: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    value_table = _as_frame(context.get("search_value_results"))
    if not value_table.empty:
        top = value_table.iloc[0]
        items.append(
            {
                "title": f"Focus next search on {top.get('parameter')}",
                "priority": "high" if float(top.get("search_value_score", 0.0)) >= 25 else "medium",
                "reason": "This parameter has the highest current search value estimate.",
                "action": "Allocate finer sampling around this parameter, while checking confidence before strong decisions.",
                "source": "built-in",
            }
        )
        low_conf = value_table[value_table.get("confidence_label", "").astype(str).isin(["very low", "low"])]
        if not low_conf.empty:
            items.append(
                {
                    "title": "Verify low-confidence search value results",
                    "priority": "medium",
                    "reason": "Some parameter conclusions have low confidence under current data.",
                    "action": "Collect more trials or add variation before freezing those parameters.",
                    "source": "built-in",
                }
            )
    model_level = _as_frame(context.get("model_level_results"))
    if not model_level.empty:
        top_model = model_level.iloc[0]
        items.append(
            {
                "title": f"Prioritize model family: {top_model.get('model_name')}",
                "priority": "medium",
                "reason": "This model family has the highest model-level search value in profiling trials.",
                "action": "Run the next profiling round with more trials for this model family and verify stability.",
                "source": "built-in",
            }
        )
    problem = context.get("problem_diagnosis") or {}
    if problem.get("warnings"):
        items.append(
            {
                "title": "Treat warnings as decision constraints",
                "priority": "medium",
                "reason": "Problem diagnosis emitted warnings that can affect reliability.",
                "action": "Read the warnings before using search value scores as planning guidance.",
                "source": "built-in",
            }
        )
    return items


def _as_frame(value: Any) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value
    if isinstance(value, list):
        return pd.DataFrame(value)
    return pd.DataFrame()
