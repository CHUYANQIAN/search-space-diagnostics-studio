from __future__ import annotations

import csv
import math
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import qmc

from core.plugin_manager import log_plugin_error
from core.plugin_registry import get_sampler_plugins
from core.project_manager import archive_existing


def parse_choices(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return [coerce_choice(v) for v in raw if str(v).strip() != ""]
    return [coerce_choice(item.strip()) for item in str(raw).split(",") if item.strip()]


def coerce_choice(value: Any) -> Any:
    if isinstance(value, (int, float)):
        return value
    text = str(value)
    try:
        if "." not in text:
            return int(text)
        return float(text)
    except ValueError:
        return text


def clean_variable_definitions(variable_defs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = []
    for item in variable_defs:
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        var_type = str(item.get("type", "float")).strip().lower()
        if var_type not in {"float", "integer", "categorical"}:
            raise ValueError(f"Unsupported variable type for {name}: {var_type}")
        entry = {
            "name": name,
            "type": var_type,
            "scale": str(item.get("scale", "linear")).strip().lower() or "linear",
        }
        if var_type == "categorical":
            choices = parse_choices(item.get("choices", ""))
            if not choices:
                raise ValueError(f"Categorical variable {name} must define choices.")
            entry["choices"] = choices
        else:
            lower = float(item.get("lower", 0))
            upper = float(item.get("upper", 1))
            if upper < lower:
                lower, upper = upper, lower
            if entry["scale"] == "log" and lower <= 0:
                raise ValueError(f"Log scale variable {name} needs lower > 0.")
            entry["lower"] = lower
            entry["upper"] = upper
        cleaned.append(entry)
    if not cleaned:
        raise ValueError("At least one search variable is required.")
    return cleaned


def generate_parameter_samples(
    variable_defs: list[dict[str, Any]],
    n_samples: int,
    method: str = "random",
    seed: int | None = None,
    project_name: str | None = None,
    history: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    variable_defs = clean_variable_definitions(variable_defs)
    rng = np.random.default_rng(seed)
    n_samples = int(max(1, n_samples))
    method_key = method.lower()

    plugin_samples = _plugin_samples(project_name, method, variable_defs, n_samples, seed, history)
    if plugin_samples is not None:
        return plugin_samples

    if method_key == "latin_hypercube":
        sampler = qmc.LatinHypercube(d=len(variable_defs), seed=seed)
        unit = sampler.random(n_samples)
    elif method_key == "sobol":
        sampler = qmc.Sobol(d=len(variable_defs), scramble=True, seed=seed)
        unit = sampler.random(n_samples)
    elif method_key == "halton":
        sampler = qmc.Halton(d=len(variable_defs), scramble=True, seed=seed)
        unit = sampler.random(n_samples)
    else:
        unit = rng.random((n_samples, len(variable_defs)))

    samples = []
    for i in range(n_samples):
        params: dict[str, Any] = {"sample_id": i}
        for j, spec in enumerate(variable_defs):
            value = _map_unit_value(unit[i, j], spec)
            params[spec["name"]] = value
        samples.append(params)
    return samples


def _map_unit_value(u: float, spec: dict[str, Any]) -> Any:
    u = min(max(float(u), 0.0), np.nextafter(1.0, 0.0))
    var_type = spec["type"]
    if var_type == "categorical":
        choices = spec["choices"]
        idx = min(int(math.floor(u * len(choices))), len(choices) - 1)
        return choices[idx]
    lower = float(spec["lower"])
    upper = float(spec["upper"])
    if spec.get("scale") == "log":
        value = math.exp(math.log(lower) + u * (math.log(upper) - math.log(lower)))
    else:
        value = lower + u * (upper - lower)
    if var_type == "integer":
        return int(round(value))
    return float(value)


def _plugin_samples(
    project_name: str | None,
    method: str,
    variable_defs: list[dict[str, Any]],
    n_samples: int,
    seed: int | None,
    history: pd.DataFrame | None,
) -> list[dict[str, Any]] | None:
    if not project_name:
        return None
    for record, module in get_sampler_plugins(project_name):
        if record.name.lower() != str(method).lower():
            continue
        try:
            samples = module.sample(
                _variable_defs_to_schema(variable_defs),
                n_samples,
                random_seed=seed,
                history=history,
                config={},
            )
            normalized: list[dict[str, Any]] = []
            for idx, item in enumerate(samples or []):
                row = dict(item)
                row.setdefault("sample_id", idx)
                normalized.append(row)
            if normalized:
                return normalized
        except Exception as exc:
            log_plugin_error(project_name, "samplers", record.name, exc)
            return None
    return None


def _variable_defs_to_schema(variable_defs: list[dict[str, Any]]) -> dict[str, Any]:
    schema: dict[str, Any] = {}
    for spec in variable_defs:
        name = spec["name"]
        if spec["type"] == "categorical":
            schema[name] = {"type": "categorical", "values": spec.get("choices", [])}
        elif spec["type"] == "integer":
            schema[name] = {
                "type": "int",
                "low": spec.get("lower"),
                "high": spec.get("upper"),
                "step": 1,
            }
        else:
            schema[name] = {
                "type": "log_float" if spec.get("scale") == "log" else "float",
                "low": spec.get("lower"),
                "high": spec.get("upper"),
            }
    return schema


def run_sampling(
    project_paths: dict[str, Path],
    variable_defs: list[dict[str, Any]],
    objective: Callable[[dict[str, Any]], Any],
    sampling_config: dict[str, Any],
    reset: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    output_path = project_paths["input"] / "generated_samples.csv"
    n_samples = int(sampling_config.get("n_samples", 50))
    method = sampling_config.get("sampling_method", "random")
    seed = int(sampling_config.get("seed", 42))
    direction = sampling_config.get("objective_direction", "maximize")

    if reset and output_path.exists():
        archive_existing(output_path)

    existing = _read_existing_samples(output_path)
    project_name = project_paths["root"].name
    samples = generate_parameter_samples(
        variable_defs,
        n_samples=n_samples,
        method=method,
        seed=seed,
        project_name=project_name,
        history=existing,
    )
    completed_ids = set(existing["sample_id"].astype(int).tolist()) if not existing.empty else set()

    variable_names = [spec["name"] for spec in clean_variable_definitions(variable_defs)]
    fieldnames = variable_names + ["fitness", "status", "error_message", "runtime", "sample_id"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_path.exists() or output_path.stat().st_size == 0

    completed = len(completed_ids)
    failed = int((existing.get("status", pd.Series(dtype=str)) == "failed").sum()) if not existing.empty else 0
    current_best = _current_best(existing, direction)
    _emit_progress(progress_callback, completed, n_samples, failed, current_best, "resume")

    with output_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for sample in samples:
            sample_id = int(sample["sample_id"])
            if sample_id in completed_ids:
                continue
            params = {name: sample[name] for name in variable_names}
            start = time.perf_counter()
            try:
                value = objective(dict(params))
                if value is None:
                    raise ValueError("objective returned None")
                fitness = float(value)
                status = "success"
                error_message = ""
                current_best = _better(current_best, fitness, direction)
            except Exception as exc:
                fitness = ""
                status = "failed"
                error_message = traceback.format_exc(limit=8) or repr(exc)
                failed += 1
            runtime = time.perf_counter() - start
            row = {
                **params,
                "fitness": fitness,
                "status": status,
                "error_message": error_message,
                "runtime": round(runtime, 6),
                "sample_id": sample_id,
            }
            writer.writerow(row)
            f.flush()
            completed += 1
            _emit_progress(progress_callback, completed, n_samples, failed, current_best, f"Sampling {completed}/{n_samples}")
    _emit_progress(progress_callback, completed, n_samples, failed, current_best, "Sampling completed")
    return output_path


def _read_existing_samples(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _current_best(existing: pd.DataFrame, direction: str) -> float | None:
    if existing.empty or "fitness" not in existing.columns:
        return None
    values = pd.to_numeric(existing["fitness"], errors="coerce").dropna()
    if values.empty:
        return None
    return float(values.min() if direction == "minimize" else values.max())


def _better(current: float | None, candidate: float, direction: str) -> float:
    if current is None:
        return float(candidate)
    if direction == "minimize":
        return float(min(current, candidate))
    return float(max(current, candidate))


def _emit_progress(
    callback: Callable[[dict[str, Any]], None] | None,
    completed: int,
    total: int,
    failed: int,
    current_best: float | None,
    status: str,
) -> None:
    if callback:
        callback(
            {
                "completed": int(completed),
                "total": int(total),
                "failed": int(failed),
                "current_best": current_best,
                "status": status,
            }
        )
