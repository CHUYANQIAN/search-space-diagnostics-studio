from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib


def save_checkpoint(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".pkl":
        joblib.dump(payload, path)
        return
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def load_checkpoint(path: Path, default: Any | None = None) -> Any:
    if not path.exists():
        return default
    if path.suffix.lower() == ".pkl":
        return joblib.load(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def checkpoint_exists(path: Path) -> bool:
    return path.exists()

