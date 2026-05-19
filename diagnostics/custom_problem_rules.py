from __future__ import annotations

import json
from typing import Any

from core.plugin_manager import log_plugin_error
from core.plugin_registry import get_problem_rule_plugins


OPERATORS = {
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


def apply_custom_problem_rules(project_name: str, problem: dict[str, Any]) -> dict[str, Any]:
    result = dict(problem)
    result.setdefault("custom_problem_types", [])
    result.setdefault("warnings", [])
    metrics = dict(problem.get("evidence", {}))
    for record, module_or_rule in get_problem_rule_plugins(project_name):
        try:
            if isinstance(module_or_rule, dict):
                custom = _apply_json_rule(module_or_rule, metrics)
                if custom:
                    result["custom_problem_types"].append(custom)
            else:
                detected = module_or_rule.detect_problem_type(metrics, config={})
                if detected and detected.get("matched"):
                    result["custom_problem_types"].append(
                        {
                            "problem_type": getattr(module_or_rule, "RULE_NAME", record.name),
                            "confidence": float(detected.get("confidence", 0.0)),
                            "evidence": detected.get("evidence", {}),
                            "recommendation": detected.get("recommendation", ""),
                            "source": "custom_python",
                        }
                    )
        except Exception as exc:
            log_plugin_error(project_name, "problem_rules", record.name, exc)
            result["warnings"].append(f"Custom problem rule {record.name} failed: {exc!r}")
    return result


def _apply_json_rule(rule: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any] | None:
    conditions = rule.get("conditions", [])
    if not conditions:
        return None
    matched = []
    for condition in conditions:
        metric_name = condition.get("metric")
        operator = condition.get("operator")
        expected = condition.get("value")
        if operator not in OPERATORS:
            return None
        actual = _metric_value(metrics, metric_name)
        if actual is None:
            return None
        if not OPERATORS[operator](actual, expected):
            return None
        matched.append({"metric": metric_name, "actual": actual, "operator": operator, "value": expected})
    confidence = _confidence(rule, matched)
    return {
        "problem_type": rule.get("problem_type_name", "Custom problem type"),
        "description": rule.get("description", ""),
        "confidence": confidence,
        "evidence": {"matched_conditions": matched},
        "recommendation": rule.get("recommendation", ""),
        "source": "custom_json",
    }


def _metric_value(metrics: dict[str, Any], key: str) -> float | None:
    if key in metrics:
        return _coerce_number(metrics[key])
    for value in metrics.values():
        if isinstance(value, dict) and key in value:
            return _coerce_number(value[key])
    return None


def _coerce_number(value: Any) -> float | None:
    try:
        return float(value)
    except Exception:
        return None


def _confidence(rule: dict[str, Any], matched: list[dict[str, Any]]) -> float:
    if str(rule.get("confidence_formula", "average")).lower() == "average":
        return round(min(1.0, max(0.0, len(matched) / max(1, len(rule.get("conditions", []))))), 3)
    try:
        return float(rule.get("confidence", 0.5))
    except Exception:
        return 0.5
