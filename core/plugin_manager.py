from __future__ import annotations

import json
import shutil
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from core.plugin_validator import validate_plugin_file
from core.project_manager import BASE_DIR, ensure_project_dirs, load_json, save_json


PLUGIN_TYPES = [
    "analysis_methods",
    "models",
    "metrics",
    "samplers",
    "search_spaces",
    "preprocessing",
    "problem_rules",
    "visualizations",
    "report_templates",
    "recommendation_rules",
    "interpretations",
    "search_value_formulas",
]

PLUGIN_TYPE_LABELS = {
    "analysis_methods": "Analysis Methods",
    "models": "Models",
    "metrics": "Metrics",
    "samplers": "Samplers",
    "search_spaces": "Search Spaces",
    "preprocessing": "Preprocessing",
    "problem_rules": "Problem Rules",
    "visualizations": "Visualizations",
    "report_templates": "Report Templates",
    "recommendation_rules": "Recommendations",
    "interpretations": "Interpretations",
    "search_value_formulas": "Search Value Formulas",
}

GLOBAL_PLUGIN_DIR = BASE_DIR / "plugins"
LOG_DIR = BASE_DIR / "logs"
PLUGIN_ERROR_LOG = LOG_DIR / "plugin_errors.log"


@dataclass
class PluginRecord:
    plugin_type: str
    name: str
    path: Path
    scope: str
    status: str
    enabled: bool
    metadata: dict[str, Any]
    error: str = ""
    overrides_global: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "plugin_type": self.plugin_type,
            "name": self.name,
            "path": str(self.path),
            "scope": self.scope,
            "status": self.status,
            "enabled": self.enabled,
            "metadata": self.metadata,
            "error": self.error,
            "overrides_global": self.overrides_global,
        }


def ensure_plugin_dirs(project_name: str | None = None) -> None:
    for plugin_type in PLUGIN_TYPES:
        (GLOBAL_PLUGIN_DIR / plugin_type).mkdir(parents=True, exist_ok=True)
    if project_name:
        root = ensure_project_dirs(project_name)["root"] / "plugins"
        for plugin_type in PLUGIN_TYPES:
            (root / plugin_type).mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def project_plugin_dir(project_name: str, plugin_type: str) -> Path:
    path = ensure_project_dirs(project_name)["root"] / "plugins" / plugin_type
    path.mkdir(parents=True, exist_ok=True)
    return path


def plugin_state_path(project_name: str) -> Path:
    return ensure_project_dirs(project_name)["config"] / "plugin_state.json"


def load_plugin_state(project_name: str) -> dict[str, Any]:
    return load_json(plugin_state_path(project_name), default={"plugins": {}}) or {"plugins": {}}


def save_plugin_state(project_name: str, state: dict[str, Any]) -> None:
    save_json(plugin_state_path(project_name), state)


def plugin_key(plugin_type: str, scope: str, name: str, path: Path | str) -> str:
    return f"{plugin_type}::{scope}::{name}::{Path(path).name}"


def upload_plugin(project_name: str, plugin_type: str, uploaded_file: Any) -> Path:
    if plugin_type not in PLUGIN_TYPES:
        raise ValueError(f"Unsupported plugin type: {plugin_type}")
    ensure_plugin_dirs(project_name)
    safe_name = Path(uploaded_file.name).name.replace(" ", "_")
    destination = project_plugin_dir(project_name, plugin_type) / safe_name
    with destination.open("wb") as f:
        f.write(uploaded_file.getbuffer())

    state = load_plugin_state(project_name)
    key = plugin_key(plugin_type, "project", destination.stem, destination)
    state.setdefault("plugins", {}).setdefault(key, {"enabled": False})
    save_plugin_state(project_name, state)
    return destination


def set_plugin_enabled(project_name: str, plugin_record: PluginRecord | dict[str, Any], enabled: bool) -> None:
    record = plugin_record if isinstance(plugin_record, dict) else plugin_record.to_dict()
    state = load_plugin_state(project_name)
    key = plugin_key(record["plugin_type"], record["scope"], record["name"], record["path"])
    state.setdefault("plugins", {})[key] = {"enabled": bool(enabled)}
    save_plugin_state(project_name, state)


def scan_plugins(project_name: str | None = None, plugin_type: str | None = None) -> list[PluginRecord]:
    ensure_plugin_dirs(project_name)
    types = [plugin_type] if plugin_type else PLUGIN_TYPES
    state = load_plugin_state(project_name) if project_name else {"plugins": {}}
    records: list[PluginRecord] = []
    global_names_by_type: dict[str, set[str]] = {item: set() for item in PLUGIN_TYPES}

    for current_type in types:
        records.extend(_scan_scope(None, current_type, "global", state, global_names_by_type))
        if project_name:
            project_records = _scan_scope(project_name, current_type, "project", state, global_names_by_type)
            for record in project_records:
                record.overrides_global = record.name in global_names_by_type.get(current_type, set())
            records.extend(project_records)
    return records


def enabled_plugins(project_name: str | None, plugin_type: str) -> list[PluginRecord]:
    records = [record for record in scan_plugins(project_name, plugin_type) if record.enabled and record.status == "available"]
    project_names = {record.name for record in records if record.scope == "project"}
    return [record for record in records if record.scope == "project" or record.name not in project_names]


def load_plugin_module(record: PluginRecord):
    from core.plugin_validator import load_python_plugin

    return load_python_plugin(record.path)


def log_plugin_error(project_name: str | None, plugin_type: str, plugin_name: str, exc: BaseException) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "project_name": project_name,
        "plugin_type": plugin_type,
        "plugin_name": plugin_name,
        "error": repr(exc),
        "traceback": traceback.format_exc(limit=8),
    }
    with PLUGIN_ERROR_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def archive_path(path: Path) -> Path:
    archive_dir = path.parent / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = archive_dir / f"{path.stem}_{timestamp}{path.suffix}"
    shutil.move(str(path), str(destination))
    return destination


def _scan_scope(
    project_name: str | None,
    plugin_type: str,
    scope: str,
    state: dict[str, Any],
    global_names_by_type: dict[str, set[str]],
) -> list[PluginRecord]:
    directory = GLOBAL_PLUGIN_DIR / plugin_type if scope == "global" else project_plugin_dir(project_name or "", plugin_type)
    if not directory.exists():
        return []
    records = []
    for path in sorted(p for p in directory.iterdir() if p.is_file() and not p.name.startswith(".")):
        try:
            validation = validate_plugin_file(plugin_type, path)
            name = validation["name"]
            status = "available"
            metadata = validation.get("metadata", {})
            error = ""
        except Exception as exc:
            name = path.stem
            status = "invalid"
            metadata = {}
            error = repr(exc)
            log_plugin_error(project_name, plugin_type, name, exc)
        key = plugin_key(plugin_type, scope, name, path)
        if scope == "global":
            default_enabled = True
            global_names_by_type.setdefault(plugin_type, set()).add(name)
        else:
            default_enabled = False
        enabled = bool(state.get("plugins", {}).get(key, {}).get("enabled", default_enabled))
        records.append(
            PluginRecord(
                plugin_type=plugin_type,
                name=name,
                path=path,
                scope=scope,
                status=status if enabled else "disabled",
                enabled=enabled,
                metadata=metadata,
                error=error,
            )
        )
    return records
