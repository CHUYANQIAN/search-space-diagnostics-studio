from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
PROJECTS_DIR = DATA_DIR / "projects"
UPLOADS_DIR = DATA_DIR / "uploads"
SAMPLE_DATA_DIR = DATA_DIR / "sample_data"
OUTPUTS_DIR = BASE_DIR / "outputs"


def utc_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def sanitize_project_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", name.strip())
    cleaned = cleaned.strip("._-")
    if not cleaned:
        raise ValueError("Project name cannot be empty.")
    return cleaned[:80]


def project_root(project_name: str) -> Path:
    return PROJECTS_DIR / sanitize_project_name(project_name)


def project_paths(project_name: str) -> dict[str, Path]:
    root = project_root(project_name)
    return {
        "root": root,
        "input": root / "input",
        "uploaded_images": root / "input" / "uploaded_images",
        "config": root / "config",
        "checkpoints": root / "checkpoints",
        "outputs": root / "outputs",
        "figures": root / "outputs" / "figures",
    }


def ensure_project_dirs(project_name: str) -> dict[str, Path]:
    paths = project_paths(project_name)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def create_project(project_name: str, description: str = "") -> dict[str, Any]:
    safe_name = sanitize_project_name(project_name)
    paths = ensure_project_dirs(safe_name)
    config_path = paths["config"] / "project_config.json"
    config = {
        "project_name": safe_name,
        "display_name": project_name.strip(),
        "description": description,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "input_mode": "table",
    }
    if config_path.exists():
        existing = load_json(config_path, default={})
        existing.update({"updated_at": utc_now()})
        if description:
            existing["description"] = description
        config = existing
    save_json(config_path, config)
    return config


def list_projects() -> list[str]:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted([p.name for p in PROJECTS_DIR.iterdir() if p.is_dir()])


def load_project_config(project_name: str) -> dict[str, Any]:
    paths = ensure_project_dirs(project_name)
    return load_json(paths["config"] / "project_config.json", default={"project_name": project_name})


def update_project_config(project_name: str, updates: dict[str, Any]) -> dict[str, Any]:
    paths = ensure_project_dirs(project_name)
    config_path = paths["config"] / "project_config.json"
    config = load_json(config_path, default={"project_name": sanitize_project_name(project_name)})
    config.update(updates)
    config["updated_at"] = utc_now()
    save_json(config_path, config)
    return config


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_json(path: Path, default: Any | None = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def archive_existing(path: Path) -> Path | None:
    if not path.exists():
        return None
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archived = path.with_name(f"{path.stem}_{timestamp}.bak{path.suffix}")
    shutil.move(str(path), str(archived))
    return archived


def copy_sample_to_project(project_name: str, sample_path: Path) -> Path:
    paths = ensure_project_dirs(project_name)
    destination = paths["input"] / "raw_data.csv"
    shutil.copy2(sample_path, destination)
    update_project_config(project_name, {"input_mode": "table", "raw_data_file": str(destination)})
    return destination


def save_uploaded_image(project_name: str, uploaded_file: Any) -> Path:
    paths = ensure_project_dirs(project_name)
    safe_name = re.sub(r"[^A-Za-z0-9_.\-]+", "_", uploaded_file.name)
    destination = paths["uploaded_images"] / safe_name
    with destination.open("wb") as f:
        f.write(uploaded_file.getbuffer())
    return destination


def list_uploaded_images(project_name: str) -> list[Path]:
    paths = ensure_project_dirs(project_name)
    if not paths["uploaded_images"].exists():
        return []
    return sorted([p for p in paths["uploaded_images"].iterdir() if p.is_file()])

