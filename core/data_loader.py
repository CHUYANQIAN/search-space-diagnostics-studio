from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from core.data_quality import clean_data_path, should_use_clean_data


SUPPORTED_TABLE_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def load_table(file_or_path: Any) -> pd.DataFrame:
    name = getattr(file_or_path, "name", str(file_or_path))
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_or_path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_or_path)
    raise ValueError(f"Unsupported table format: {suffix}. Use CSV or Excel.")


def save_table_upload(uploaded_file: Any, destination: Path) -> pd.DataFrame:
    destination.parent.mkdir(parents=True, exist_ok=True)
    df = load_table(uploaded_file)
    df.to_csv(destination, index=False)
    return df


def load_project_input(project_paths: dict[str, Path], mode: str) -> pd.DataFrame:
    if mode == "raw_dataset":
        path = project_paths["root"] / "raw_dataset" / "diagnostic_trial_data.csv"
        if not path.exists():
            path = project_paths["root"] / "raw_dataset" / "trial_results.csv"
        df = pd.read_csv(path)
        if "status" in df.columns:
            df = df[df["status"].eq("success")].copy()
        if "fitness" in df.columns:
            df = df[pd.to_numeric(df["fitness"], errors="coerce").notna()].copy()
        return df
    if mode == "custom_fitness":
        project_name = project_paths["root"].name
        if should_use_clean_data(project_name, "custom_fitness"):
            path = clean_data_path(project_name)
        else:
            path = project_paths["input"] / "generated_samples.csv"
        df = pd.read_csv(path)
        if "status" in df.columns:
            df = df[df["status"].eq("success")].copy()
        if "fitness" in df.columns:
            df = df[pd.to_numeric(df["fitness"], errors="coerce").notna()].copy()
        return df
    project_name = project_paths["root"].name
    if should_use_clean_data(project_name, "table"):
        return pd.read_csv(clean_data_path(project_name))
    return pd.read_csv(project_paths["input"] / "raw_data.csv")


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": [int(df[col].isna().sum()) for col in df.columns],
            "missing_percent": [float(df[col].isna().mean() * 100) for col in df.columns],
            "dtype": [str(df[col].dtype) for col in df.columns],
        }
    )
    return summary.sort_values(["missing_count", "column"], ascending=[False, True])


def infer_categorical_columns(df: pd.DataFrame, candidate_columns: list[str]) -> list[str]:
    categorical = []
    for col in candidate_columns:
        if col not in df.columns:
            continue
        if df[col].dtype == "object" or df[col].dtype.name == "category":
            categorical.append(col)
        elif df[col].nunique(dropna=True) <= min(12, max(3, int(len(df) * 0.05))):
            categorical.append(col)
    return categorical
