from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from core.data_loader import load_table
from core.data_quality import clean_data_path, should_use_clean_data
from core.metric_manager import default_metric, infer_task_type, metric_direction, metric_spec
from core.model_registry import model_availability
from core.project_manager import archive_existing, ensure_project_dirs, save_json, update_project_config
from core.search_space_registry import flatten_hyperparameters, sample_hyperparameters, search_space_for
from core.trial_runner import infer_feature_types, run_trial


TRIAL_RESULT_COLUMNS = [
    "trial_id",
    "model_name",
    "hyperparameters",
    "preprocessing_config",
    "raw_metric_value",
    "metric_name",
    "metric_direction",
    "normalized_fitness",
    "fitness",
    "runtime",
    "status",
    "error_message",
]


def raw_dataset_dir(project_name: str) -> Path:
    return ensure_project_dirs(project_name)["root"] / "raw_dataset"


def save_raw_dataset_upload(project_name: str, uploaded_file: Any) -> pd.DataFrame:
    directory = raw_dataset_dir(project_name)
    directory.mkdir(parents=True, exist_ok=True)
    df = load_table(uploaded_file)
    df.to_csv(directory / "raw_data.csv", index=False)
    update_project_config(project_name, {"input_mode": "raw_dataset", "raw_data_file": str(directory / "raw_data.csv")})
    return df


def load_raw_dataset(project_name: str) -> pd.DataFrame:
    path = raw_dataset_dir(project_name) / "raw_data.csv"
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")
    return pd.read_csv(path)


def build_profiling_plan(
    candidate_models: list[str],
    task_type: str,
    trials_per_model: int,
    random_seed: int,
    project_name: str | None = None,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(int(random_seed))
    availability = model_availability(task_type, project_name=project_name)
    plan = []
    trial_id = 0
    for model_name in candidate_models:
        if availability.get(model_name) != "available":
            continue
        if not search_space_for(model_name, task_type, project_name=project_name):
            continue
        for _ in range(int(trials_per_model)):
            plan.append(
                {
                    "trial_id": trial_id,
                    "model_name": model_name,
                    "hyperparameters": sample_hyperparameters(model_name, task_type, rng, project_name=project_name),
                }
            )
            trial_id += 1
    return plan


def run_raw_dataset_profiling(
    project_name: str,
    profiling_config: dict[str, Any],
    reset: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    directory = raw_dataset_dir(project_name)
    directory.mkdir(parents=True, exist_ok=True)
    raw_path = clean_data_path(project_name) if should_use_clean_data(project_name, "raw_dataset") else directory / "raw_data.csv"
    if not raw_path.exists():
        raise FileNotFoundError("Please upload a raw dataset before profiling.")

    trial_path = directory / "trial_results.csv"
    if reset and trial_path.exists():
        archive_existing(trial_path)
    if trial_path.exists():
        _ensure_trial_result_schema(trial_path)

    df = pd.read_csv(raw_path)
    target_column = profiling_config["target_column"]
    if target_column not in df.columns:
        raise ValueError(f"Target column does not exist: {target_column}")

    task_type = infer_task_type(df[target_column], profiling_config.get("task_type", "auto"))
    metric_name = profiling_config.get("metric_name") or default_metric(task_type)
    spec = metric_spec(metric_name, task_type, project_name=project_name)
    candidate_models = profiling_config.get("candidate_models") or []
    trials_per_model = int(profiling_config.get("trials_per_model", 3))
    cv_folds = int(profiling_config.get("cv_folds", 3))
    random_seed = int(profiling_config.get("random_seed", 42))
    test_size = float(profiling_config.get("test_size", 0.2))

    target_mask = df[target_column].notna()
    df = df[target_mask].copy()
    if len(df) < 10:
        raise ValueError("Raw dataset needs at least 10 rows with a non-missing target for profiling.")
    X = df.drop(columns=[target_column])
    y = df[target_column]
    feature_types = infer_feature_types(X)
    plan = build_profiling_plan(candidate_models, task_type, trials_per_model, random_seed, project_name=project_name)
    existing = _load_existing_trials(trial_path)
    completed_ids = set(existing["trial_id"].astype(int).tolist()) if not existing.empty else set()
    write_header = not trial_path.exists() or trial_path.stat().st_size == 0

    skipped = [
        {"model_name": name, "reason": reason}
        for name, reason in model_availability(task_type, project_name=project_name).items()
        if name in candidate_models and reason != "available"
    ]
    profiling_log = {
        "task_type": task_type,
        "metric_name": spec.name,
        "greater_is_better": spec.greater_is_better,
        "feature_types": feature_types,
        "candidate_models": candidate_models,
        "skipped_models": skipped,
        "n_planned_trials": len(plan),
        "data_source": str(raw_path),
    }
    save_json(directory / "profiling_config.json", {**profiling_config, **profiling_log})
    save_json(directory / "profiling_log.json", profiling_log)

    _emit(progress_callback, 0, len(plan), 0, "Profiling resume", None)
    trial_path.parent.mkdir(parents=True, exist_ok=True)
    with trial_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRIAL_RESULT_COLUMNS)
        if write_header:
            writer.writeheader()
        for item in plan:
            trial_id = int(item["trial_id"])
            if trial_id in completed_ids:
                continue
            result = run_trial(
                X=X,
                y=y,
                task_type=task_type,
                metric_name=spec.name,
                model_name=item["model_name"],
                hyperparameters=item["hyperparameters"],
                feature_types=feature_types,
                cv_folds=cv_folds,
                test_size=test_size,
                random_seed=random_seed + trial_id,
                project_name=project_name,
            )
            row = {
                "trial_id": trial_id,
                "model_name": item["model_name"],
                "hyperparameters": json.dumps(item["hyperparameters"], ensure_ascii=False),
                "preprocessing_config": json.dumps(feature_types, ensure_ascii=False),
                "metric_name": spec.name,
                **result,
            }
            writer.writerow(row)
            f.flush()
            completed_ids.add(trial_id)
            best = _best_fitness(trial_path)
            failed = _failed_count(trial_path)
            _emit(progress_callback, len(completed_ids), len(plan), failed, f"Profiling {len(completed_ids)}/{len(plan)}", best)

    converted_path = convert_trial_results_for_diagnostics(project_name)
    update_project_config(
        project_name,
        {
            "input_mode": "raw_dataset",
            "trial_results_file": str(trial_path),
            "diagnostic_data_file": str(converted_path),
        },
    )
    _emit(progress_callback, len(plan), len(plan), _failed_count(trial_path), "Profiling completed", _best_fitness(trial_path))
    return {"trial_results_path": trial_path, "diagnostic_data_path": converted_path, "profiling_log": profiling_log}


def convert_trial_results_for_diagnostics(project_name: str) -> Path:
    directory = raw_dataset_dir(project_name)
    trial_path = directory / "trial_results.csv"
    if not trial_path.exists():
        raise FileNotFoundError("trial_results.csv does not exist.")
    trials = pd.read_csv(trial_path)
    rows = []
    for _, row in trials.iterrows():
        params = _safe_json_loads(row.get("hyperparameters", "{}"))
        flat = flatten_hyperparameters(params)
        output = {
            "trial_id": row.get("trial_id"),
            "model_name": row.get("model_name"),
            **flat,
            "metric_name": row.get("metric_name"),
            "raw_metric_value": pd.to_numeric(row.get("raw_metric_value"), errors="coerce"),
            "metric_direction": row.get("metric_direction", ""),
            "normalized_fitness": pd.to_numeric(row.get("normalized_fitness"), errors="coerce"),
            "fitness": pd.to_numeric(row.get("fitness"), errors="coerce"),
            "runtime": row.get("runtime"),
            "status": row.get("status"),
            "error_message": row.get("error_message", ""),
        }
        rows.append(output)
    converted = pd.DataFrame(rows)
    converted_path = directory / "diagnostic_trial_data.csv"
    converted.to_csv(converted_path, index=False)
    return converted_path


def build_raw_dataset_variable_config(project_name: str) -> dict[str, Any]:
    directory = raw_dataset_dir(project_name)
    converted_path = directory / "diagnostic_trial_data.csv"
    if not converted_path.exists():
        convert_trial_results_for_diagnostics(project_name)
    df = pd.read_csv(converted_path)
    excluded = ["trial_id", "metric_name", "raw_metric_value", "metric_direction", "normalized_fitness", "runtime", "status", "error_message"]
    variables = [col for col in df.columns if col not in excluded and col != "fitness"]
    categorical = [col for col in variables if df[col].dtype == "object" or df[col].dtype.name == "category"]
    variable_config = {
        "variables": variables,
        "target_column": "fitness",
        "objective_direction": "maximize",
        "categorical_columns": categorical,
        "seed_columns": [],
        "group_columns": [],
        "excluded_columns": excluded,
        "input_mode": "raw_dataset",
    }
    paths = ensure_project_dirs(project_name)
    save_json(paths["config"] / "variable_config.json", variable_config)
    return variable_config


def profiling_summary(project_name: str) -> dict[str, Any]:
    directory = raw_dataset_dir(project_name)
    trial_path = directory / "trial_results.csv"
    if not trial_path.exists():
        return {}
    trials = pd.read_csv(trial_path)
    successes = trials[trials["status"].eq("success")].copy()
    successes["fitness"] = pd.to_numeric(successes["fitness"], errors="coerce")
    if "raw_metric_value" in successes.columns:
        successes["raw_metric_value"] = pd.to_numeric(successes["raw_metric_value"], errors="coerce")
    successes = successes.dropna(subset=["fitness"])
    if successes.empty:
        return {"n_trials": int(len(trials)), "n_success": 0, "n_failed": int((trials["status"] == "failed").sum())}
    best_row = successes.sort_values("fitness", ascending=False).iloc[0]
    model_stats = (
        successes.groupby("model_name")["fitness"]
        .agg(["count", "mean", "std", "max"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    return {
        "n_trials": int(len(trials)),
        "n_success": int(len(successes)),
        "n_failed": int((trials["status"] == "failed").sum()),
        "best_model": best_row["model_name"],
        "best_trial": best_row.to_dict(),
        "model_stats": model_stats,
    }


def _load_existing_trials(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _ensure_trial_result_schema(path: Path) -> None:
    try:
        trials = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return
    changed = False
    for column in TRIAL_RESULT_COLUMNS:
        if column not in trials.columns:
            changed = True
            if column == "raw_metric_value":
                trials[column] = trials.apply(_infer_raw_metric_from_legacy_row, axis=1)
            elif column == "metric_direction":
                trials[column] = trials.get("metric_name", pd.Series([""] * len(trials))).map(
                    lambda name: metric_direction(str(name)) if str(name) else ""
                )
            elif column == "normalized_fitness":
                trials[column] = pd.to_numeric(trials.get("fitness"), errors="coerce")
            else:
                trials[column] = ""
    ordered = trials[TRIAL_RESULT_COLUMNS]
    if changed or list(trials.columns) != TRIAL_RESULT_COLUMNS:
        ordered.to_csv(path, index=False)


def _infer_raw_metric_from_legacy_row(row: pd.Series) -> float | None:
    metric_name = str(row.get("metric_name", ""))
    fitness = pd.to_numeric(row.get("fitness"), errors="coerce")
    if pd.isna(fitness):
        return None
    if metric_name in {"rmse", "mae"}:
        return float(abs(fitness))
    return float(fitness)


def _safe_json_loads(value: Any) -> dict[str, Any]:
    if pd.isna(value):
        return {}
    try:
        return json.loads(str(value))
    except json.JSONDecodeError:
        return {}


def _best_fitness(path: Path) -> float | None:
    trials = _load_existing_trials(path)
    if trials.empty or "fitness" not in trials.columns:
        return None
    values = pd.to_numeric(trials["fitness"], errors="coerce").dropna()
    if values.empty:
        return None
    return float(values.max())


def _failed_count(path: Path) -> int:
    trials = _load_existing_trials(path)
    if trials.empty or "status" not in trials.columns:
        return 0
    return int(trials["status"].eq("failed").sum())


def _emit(
    callback: Callable[[dict[str, Any]], None] | None,
    completed: int,
    total: int,
    failed: int,
    status: str,
    best: float | None,
) -> None:
    if callback:
        callback(
            {
                "completed": int(completed),
                "total": int(total),
                "failed": int(failed),
                "current_best": best,
                "status": status,
            }
        )
