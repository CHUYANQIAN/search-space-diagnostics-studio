from __future__ import annotations

import importlib.util
import uuid
from pathlib import Path
from types import ModuleType
from typing import Any

from core.project_manager import ensure_project_dirs


REQUIRED_PLUGIN_FIELDS = ["MODEL_NAME", "TASK_TYPES", "SEARCH_SPACE", "build_model"]


def plugins_dir(project_name: str) -> Path:
    path = ensure_project_dirs(project_name)["root"] / "plugins"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_plugin_upload(project_name: str, uploaded_file: Any) -> Path:
    directory = plugins_dir(project_name)
    safe_name = Path(uploaded_file.name).name.replace(" ", "_")
    if not safe_name.endswith(".py"):
        safe_name = f"{safe_name}.py"
    destination = directory / safe_name
    with destination.open("wb") as f:
        f.write(uploaded_file.getbuffer())
    validate_plugin_file(destination)
    return destination


def list_plugin_files(project_name: str) -> list[Path]:
    directory = plugins_dir(project_name)
    return sorted(directory.glob("*.py"))


def load_plugin_specs(project_name: str) -> list[dict[str, Any]]:
    specs = []
    for path in list_plugin_files(project_name):
        try:
            module = load_plugin_module(path)
            specs.append(
                {
                    "model_name": str(module.MODEL_NAME),
                    "task_types": list(module.TASK_TYPES),
                    "search_space": module.SEARCH_SPACE,
                    "path": str(path),
                    "status": "available",
                }
            )
        except Exception as exc:
            specs.append({"model_name": path.stem, "task_types": [], "search_space": {}, "path": str(path), "status": f"invalid: {exc}"})
    return specs


def custom_model_names(project_name: str, task_type: str) -> list[str]:
    return [
        spec["model_name"]
        for spec in load_plugin_specs(project_name)
        if spec.get("status") == "available" and task_type in spec.get("task_types", [])
    ]


def custom_search_space(project_name: str, model_name: str) -> dict[str, Any] | None:
    for spec in load_plugin_specs(project_name):
        if spec.get("model_name") == model_name and spec.get("status") == "available":
            return normalize_plugin_search_space(spec.get("search_space", {}))
    return None


def build_custom_model(project_name: str, model_name: str, params: dict[str, Any], task_type: str):
    for spec in load_plugin_specs(project_name):
        if spec.get("model_name") == model_name and spec.get("status") == "available":
            module = load_plugin_module(Path(spec["path"]))
            return module.build_model(params, task_type)
    raise ValueError(f"Custom model plugin not found: {model_name}")


def validate_plugin_file(path: Path) -> None:
    module = load_plugin_module(path)
    missing = [field for field in REQUIRED_PLUGIN_FIELDS if not hasattr(module, field)]
    if missing:
        raise ValueError(f"Plugin is missing required fields: {missing}")
    if not callable(module.build_model):
        raise ValueError("Plugin build_model must be callable.")
    if not isinstance(module.TASK_TYPES, (list, tuple)) or not module.TASK_TYPES:
        raise ValueError("TASK_TYPES must be a non-empty list.")
    if not isinstance(module.SEARCH_SPACE, dict) or not module.SEARCH_SPACE:
        raise ValueError("SEARCH_SPACE must be a non-empty dict.")


def load_plugin_module(path: Path) -> ModuleType:
    module_name = f"ssd_custom_model_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import plugin file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_plugin_search_space(search_space: dict[str, Any]) -> dict[str, Any]:
    normalized = {}
    for key, spec in search_space.items():
        if isinstance(spec, list):
            normalized[key] = {"type": "choice", "values": spec}
        elif isinstance(spec, dict):
            spec_type = spec.get("type")
            if spec_type == "log_float":
                normalized[key] = {"type": "log_uniform", "low": spec["low"], "high": spec["high"]}
            elif spec_type == "float":
                normalized[key] = {"type": "uniform", "low": spec["low"], "high": spec["high"]}
            elif spec_type == "int":
                normalized[key] = {"type": "int", "low": spec["low"], "high": spec["high"]}
            elif spec_type == "choice":
                normalized[key] = {"type": "choice", "values": spec["values"]}
            else:
                raise ValueError(f"Unsupported plugin search-space type for {key}: {spec_type}")
        else:
            raise ValueError(f"Unsupported plugin search-space spec for {key}: {spec}")
    return normalized
