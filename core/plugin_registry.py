from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.plugin_manager import PluginRecord, enabled_plugins, load_plugin_module, log_plugin_error


def get_enabled_plugin_records(project_name: str | None, plugin_type: str) -> list[PluginRecord]:
    return enabled_plugins(project_name, plugin_type)


def get_analysis_plugins(project_name: str | None) -> list[tuple[PluginRecord, Any]]:
    return _load_python_records(project_name, "analysis_methods")


def get_model_plugins(project_name: str | None, task_type: str | None = None) -> list[tuple[PluginRecord, Any]]:
    plugins = _load_python_records(project_name, "models")
    if task_type is None:
        return plugins
    return [
        (record, module)
        for record, module in plugins
        if task_type in list(getattr(module, "TASK_TYPES", []))
    ]


def get_metric_plugins(project_name: str | None, task_type: str | None = None) -> list[tuple[PluginRecord, Any]]:
    plugins = _load_python_records(project_name, "metrics")
    if task_type is None:
        return plugins
    return [
        (record, module)
        for record, module in plugins
        if task_type in list(getattr(module, "TASK_TYPES", []))
    ]


def get_sampler_plugins(project_name: str | None) -> list[tuple[PluginRecord, Any]]:
    return _load_python_records(project_name, "samplers")


def get_preprocessing_plugins(project_name: str | None) -> list[tuple[PluginRecord, Any]]:
    return _load_python_records(project_name, "preprocessing")


def get_visualization_plugins(project_name: str | None) -> list[tuple[PluginRecord, Any]]:
    return _load_python_records(project_name, "visualizations")


def get_problem_rule_plugins(project_name: str | None) -> list[tuple[PluginRecord, Any]]:
    loaded = []
    for record in get_enabled_plugin_records(project_name, "problem_rules"):
        try:
            if Path(record.path).suffix.lower() == ".json":
                loaded.append((record, json.loads(Path(record.path).read_text(encoding="utf-8"))))
            else:
                loaded.append((record, load_plugin_module(record)))
        except Exception as exc:
            log_plugin_error(project_name, "problem_rules", record.name, exc)
    return loaded


def get_recommendation_plugins(project_name: str | None) -> list[tuple[PluginRecord, Any]]:
    return _load_python_records(project_name, "recommendation_rules")


def get_interpretation_plugins(project_name: str | None) -> list[tuple[PluginRecord, Any]]:
    return _load_python_records(project_name, "interpretations")


def get_search_value_formula_plugins(project_name: str | None) -> list[tuple[PluginRecord, Any]]:
    return _load_python_records(project_name, "search_value_formulas")


def get_search_space_plugins(project_name: str | None, model_name: str | None = None, task_type: str | None = None) -> list[dict[str, Any]]:
    records = get_enabled_plugin_records(project_name, "search_spaces")
    spaces = []
    for record in records:
        try:
            payload = json.loads(Path(record.path).read_text(encoding="utf-8"))
            if model_name and payload.get("model_name") != model_name:
                continue
            if task_type and payload.get("task_type") not in {None, "", "any", task_type}:
                continue
            spaces.append({"record": record, **payload})
        except Exception as exc:
            log_plugin_error(project_name, "search_spaces", record.name, exc)
    return spaces


def get_report_template_records(project_name: str | None) -> list[PluginRecord]:
    return get_enabled_plugin_records(project_name, "report_templates")


def _load_python_records(project_name: str | None, plugin_type: str) -> list[tuple[PluginRecord, Any]]:
    loaded = []
    for record in get_enabled_plugin_records(project_name, plugin_type):
        try:
            loaded.append((record, load_plugin_module(record)))
        except Exception as exc:
            log_plugin_error(project_name, plugin_type, record.name, exc)
    return loaded
