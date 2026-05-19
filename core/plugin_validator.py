from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any


PYTHON_PLUGIN_REQUIREMENTS: dict[str, list[str]] = {
    "analysis_methods": ["METHOD_NAME", "analyze"],
    "models": ["MODEL_NAME", "TASK_TYPES", "SEARCH_SPACE", "build_model"],
    "metrics": ["METRIC_NAME", "TASK_TYPES", "DIRECTION", "compute_metric"],
    "samplers": ["SAMPLER_NAME", "sample"],
    "preprocessing": ["PIPELINE_NAME", "preprocess"],
    "visualizations": ["PLOT_NAME", "PLOT_TYPE", "render"],
    "problem_rules": ["RULE_NAME", "detect_problem_type"],
    "recommendation_rules": ["RECOMMENDER_NAME", "recommend"],
    "interpretations": ["INTERPRETER_NAME", "TARGET_TYPE", "interpret"],
    "search_value_formulas": ["FORMULA_NAME", "compute_search_value"],
}

PLUGIN_NAME_FIELDS = {
    "analysis_methods": "METHOD_NAME",
    "models": "MODEL_NAME",
    "metrics": "METRIC_NAME",
    "samplers": "SAMPLER_NAME",
    "preprocessing": "PIPELINE_NAME",
    "visualizations": "PLOT_NAME",
    "problem_rules": "RULE_NAME",
    "recommendation_rules": "RECOMMENDER_NAME",
    "interpretations": "INTERPRETER_NAME",
    "search_value_formulas": "FORMULA_NAME",
}


def load_python_plugin(path: Path) -> ModuleType:
    module_name = f"ssd_plugin_{path.stem}_{abs(hash(path))}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import plugin file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_plugin_file(plugin_type: str, path: Path) -> dict[str, Any]:
    if plugin_type == "search_spaces":
        return validate_search_space(path)
    if plugin_type == "problem_rules" and path.suffix.lower() == ".json":
        return validate_problem_rule_json(path)
    if plugin_type == "report_templates":
        return validate_report_template(path)
    if path.suffix.lower() != ".py":
        raise ValueError(f"{plugin_type} plugins must be Python files.")
    module = load_python_plugin(path)
    missing = [field for field in PYTHON_PLUGIN_REQUIREMENTS.get(plugin_type, []) if not hasattr(module, field)]
    if missing:
        raise ValueError(f"Plugin is missing required fields: {missing}")
    name_field = PLUGIN_NAME_FIELDS.get(plugin_type)
    name = str(getattr(module, name_field, path.stem)) if name_field else path.stem
    _validate_callable(module, plugin_type)
    return {
        "name": name,
        "module": module,
        "metadata": module_metadata(module, plugin_type),
    }


def validate_search_space(path: Path) -> dict[str, Any]:
    if path.suffix.lower() != ".json":
        raise ValueError("Search space plugins must be JSON files.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = ["model_name", "search_space"]
    missing = [field for field in required if field not in payload]
    if missing:
        raise ValueError(f"Search space JSON is missing required fields: {missing}")
    if not isinstance(payload["search_space"], dict) or not payload["search_space"]:
        raise ValueError("search_space must be a non-empty object.")
    for param, spec in payload["search_space"].items():
        if not isinstance(spec, dict):
            raise ValueError(f"Search space entry for {param} must be an object.")
        if spec.get("type") not in {"categorical", "choice", "int", "float", "log_float", "log_uniform", "fixed"}:
            raise ValueError(f"Unsupported search-space type for {param}: {spec.get('type')}")
    return {
        "name": f"{payload.get('model_name')}::{payload.get('task_type', 'any')}",
        "module": None,
        "metadata": payload,
    }


def validate_report_template(path: Path) -> dict[str, Any]:
    if path.suffix.lower() not in {".html", ".md", ".j2", ".jinja", ".jinja2"}:
        raise ValueError("Report template plugins must be HTML, Markdown, or Jinja2 template files.")
    return {
        "name": path.stem,
        "module": None,
        "metadata": {"template_name": path.stem, "suffix": path.suffix.lower()},
    }


def validate_problem_rule_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = ["problem_type_name", "conditions"]
    missing = [field for field in required if field not in payload]
    if missing:
        raise ValueError(f"Problem rule JSON is missing required fields: {missing}")
    for condition in payload.get("conditions", []):
        if condition.get("operator") not in {">", ">=", "<", "<=", "==", "!="}:
            raise ValueError(f"Unsupported operator in condition: {condition}")
    return {
        "name": payload.get("problem_type_name", path.stem),
        "module": None,
        "metadata": payload,
    }


def module_metadata(module: ModuleType, plugin_type: str) -> dict[str, Any]:
    keys = [
        "METHOD_TYPE",
        "REQUIRES",
        "TASK_TYPES",
        "MODEL_TAGS",
        "SEARCH_SPACE",
        "SUPPORTED_METRICS",
        "PREPROCESSING_HINTS",
        "DIRECTION",
        "PLOT_TYPE",
        "TARGET_TYPE",
    ]
    metadata = {"plugin_type": plugin_type}
    for key in keys:
        if hasattr(module, key):
            metadata[key.lower()] = getattr(module, key)
    return metadata


def _validate_callable(module: ModuleType, plugin_type: str) -> None:
    callable_fields = {
        "analysis_methods": "analyze",
        "models": "build_model",
        "metrics": "compute_metric",
        "samplers": "sample",
        "preprocessing": "preprocess",
        "visualizations": "render",
        "problem_rules": "detect_problem_type",
        "recommendation_rules": "recommend",
        "interpretations": "interpret",
        "search_value_formulas": "compute_search_value",
    }
    field = callable_fields.get(plugin_type)
    if field and not callable(getattr(module, field, None)):
        raise ValueError(f"{field} must be callable.")
    if plugin_type == "models":
        search_space = getattr(module, "SEARCH_SPACE", None)
        task_types = getattr(module, "TASK_TYPES", None)
        if not isinstance(search_space, dict) or not search_space:
            raise ValueError("SEARCH_SPACE must be a non-empty dict.")
        if not isinstance(task_types, (list, tuple)) or not task_types:
            raise ValueError("TASK_TYPES must be a non-empty list.")
    if plugin_type == "metrics":
        if getattr(module, "DIRECTION") not in {"maximize", "minimize"}:
            raise ValueError("DIRECTION must be maximize or minimize.")
