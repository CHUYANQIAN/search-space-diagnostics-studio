from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from core.project_manager import ensure_project_dirs, load_json, save_json


DEFAULT_STATE = {
    "data_uploaded": False,
    "data_quality_done": False,
    "profiling_done": False,
    "diagnosis_done": False,
    "interpretation_done": False,
    "last_completed_step": "",
    "completed_methods": {},
}


def state_dir(project_name: str) -> Path:
    path = ensure_project_dirs(project_name)["root"] / "state"
    path.mkdir(parents=True, exist_ok=True)
    return path


def state_path(project_name: str) -> Path:
    return state_dir(project_name) / "task_state.json"


def load_task_state(project_name: str) -> dict[str, Any]:
    state = dict(DEFAULT_STATE)
    state.update(load_json(state_path(project_name), default={}) or {})
    return state


def update_task_state(project_name: str, updates: dict[str, Any]) -> dict[str, Any]:
    state = load_task_state(project_name)
    state.update(updates)
    state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    save_json(state_path(project_name), state)
    return state


def mark_step(project_name: str, step: str, completed_methods: dict[str, bool] | None = None) -> dict[str, Any]:
    mapping = {
        "data_uploaded": {"data_uploaded": True},
        "data_quality": {"data_quality_done": True, "last_completed_step": "data_quality"},
        "profiling": {"profiling_done": True, "last_completed_step": "profiling"},
        "diagnosis": {"diagnosis_done": True, "last_completed_step": "diagnosis"},
        "interpretation": {"interpretation_done": True, "last_completed_step": "interpretation"},
    }
    updates = dict(mapping.get(step, {"last_completed_step": step}))
    if completed_methods:
        state = load_task_state(project_name)
        methods = dict(state.get("completed_methods", {}))
        methods.update(completed_methods)
        updates["completed_methods"] = methods
    return update_task_state(project_name, updates)
