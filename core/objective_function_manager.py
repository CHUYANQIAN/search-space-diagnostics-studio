from __future__ import annotations

import importlib.util
import inspect
import textwrap
import traceback
import uuid
from pathlib import Path
from types import ModuleType
from typing import Any, Callable


SECURITY_WARNING = (
    "自定义 fitness 会在本机执行 Python 代码。只运行你自己编写或完全信任的代码；"
    "第一版不会联网执行，也不会自动删除用户文件。"
)


DEFAULT_OBJECTIVE_TEMPLATE = """\
def objective(params):
    learning_rate = params["learning_rate"]
    batch_size = params["batch_size"]
    depth = params["depth"]
    augmentation_strength = params.get("augmentation_strength", 0.5)

    lr_term = -abs(__import__("math").log10(learning_rate) + 3.0) * 0.35
    depth_term = -0.04 * abs(depth - 4)
    aug_term = -0.12 * abs(augmentation_strength - 0.45)
    interaction = 0.18 if learning_rate < 0.003 and augmentation_strength > 0.35 else -0.04
    batch_term = {16: -0.02, 32: 0.02, 64: 0.0}.get(batch_size, -0.01)
    return 0.72 + lr_term + depth_term + aug_term + interaction + batch_term
"""


def validate_objective_code(code: str) -> None:
    if "def objective" not in code:
        raise ValueError("Python code must define: def objective(params):")
    namespace: dict[str, Any] = {}
    exec(compile(code, "<objective_validation>", "exec"), namespace)
    objective = namespace.get("objective")
    if not callable(objective):
        raise ValueError("No callable objective(params) function was found.")
    signature = inspect.signature(objective)
    if len(signature.parameters) != 1:
        raise ValueError("objective must accept exactly one argument: params.")


def save_objective_code(project_paths: dict[str, Path], code: str) -> Path:
    validate_objective_code(code)
    objective_path = project_paths["config"] / "objective_function.py"
    objective_path.write_text(textwrap.dedent(code).strip() + "\n", encoding="utf-8")
    return objective_path


def load_objective_from_path(path: Path) -> Callable[[dict[str, Any]], Any]:
    module = _load_module_from_path(path)
    objective = getattr(module, "objective", None)
    if not callable(objective):
        raise ValueError(f"{path} does not contain a callable objective(params).")
    signature = inspect.signature(objective)
    if len(signature.parameters) != 1:
        raise ValueError("objective must accept exactly one argument: params.")
    return objective


def _load_module_from_path(path: Path) -> ModuleType:
    module_name = f"ssd_objective_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import objective file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call_objective(objective: Callable[[dict[str, Any]], Any], params: dict[str, Any]) -> tuple[float | None, str]:
    try:
        value = objective(dict(params))
        if value is None:
            raise ValueError("objective returned None")
        return float(value), ""
    except Exception:
        return None, traceback.format_exc(limit=8)

