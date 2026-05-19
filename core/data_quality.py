from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import KNNImputer

from core.project_manager import ensure_project_dirs, save_json


def data_quality_dir(project_name: str) -> Path:
    return ensure_project_dirs(project_name)["root"] / "data_quality"


def clean_data_path(project_name: str) -> Path:
    return data_quality_dir(project_name) / "clean_data.csv"


def load_data_quality_config(project_name: str) -> dict[str, Any]:
    path = data_quality_dir(project_name) / "data_quality_config.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def should_use_clean_data(project_name: str, input_mode: str) -> bool:
    config = load_data_quality_config(project_name)
    return bool(config.get("use_clean_data", False)) and config.get("apply_to_mode") == input_mode and clean_data_path(project_name).exists()


def analyze_missingness(
    df: pd.DataFrame,
    high_missing_column_threshold: float = 0.4,
    high_missing_row_threshold: float = 0.4,
) -> dict[str, Any]:
    column_missing = pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": df.isna().sum().astype(int).values,
            "missing_rate": df.isna().mean().astype(float).values,
            "dtype": [str(df[col].dtype) for col in df.columns],
        }
    )
    row_missing_rate = df.isna().mean(axis=1)
    high_missing_columns = column_missing[column_missing["missing_rate"] > high_missing_column_threshold]["column"].tolist()
    high_missing_rows = row_missing_rate[row_missing_rate > high_missing_row_threshold].index.astype(int).tolist()
    return {
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "column_missing": column_missing,
        "row_missing_summary": row_missing_rate.describe().to_dict(),
        "row_missing_rates": row_missing_rate,
        "high_missing_columns": high_missing_columns,
        "high_missing_rows": high_missing_rows,
        "high_missing_column_threshold": float(high_missing_column_threshold),
        "high_missing_row_threshold": float(high_missing_row_threshold),
    }


def detect_outliers(
    df: pd.DataFrame,
    method: str = "iqr",
    z_threshold: float = 3.0,
) -> dict[str, Any]:
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    masks: dict[str, pd.Series] = {}
    rows = []
    bounds: dict[str, dict[str, float]] = {}
    for col in numeric_columns:
        series = pd.to_numeric(df[col], errors="coerce")
        if series.dropna().nunique() <= 1:
            mask = pd.Series(False, index=df.index)
            lower = upper = float(series.dropna().iloc[0]) if series.dropna().size else 0.0
        elif method == "isolation_forest":
            lower = float(series.quantile(0.01))
            upper = float(series.quantile(0.99))
            mask = pd.Series(False, index=df.index)
        elif method == "zscore":
            mean = float(series.mean())
            std = float(series.std())
            if std <= 1e-12 or np.isnan(std):
                mask = pd.Series(False, index=df.index)
                lower = upper = mean
            else:
                z = (series - mean) / std
                mask = z.abs() > float(z_threshold)
                lower = mean - float(z_threshold) * std
                upper = mean + float(z_threshold) * std
        else:
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            mask = (series < lower) | (series > upper)
        mask = mask.fillna(False)
        masks[col] = mask
        bounds[col] = {"lower": float(lower), "upper": float(upper)}
        rows.append(
            {
                "column": col,
                "outlier_count": int(mask.sum()),
                "outlier_rate": float(mask.mean()),
                "lower_bound": float(lower),
                "upper_bound": float(upper),
            }
        )
    if method == "isolation_forest" and numeric_columns and len(df) >= 10:
        numeric = df[numeric_columns].apply(pd.to_numeric, errors="coerce")
        numeric = numeric.fillna(numeric.median(numeric_only=True)).fillna(0)
        try:
            detector = IsolationForest(contamination="auto", random_state=42)
            preds = detector.fit_predict(numeric)
            any_outlier = pd.Series(preds == -1, index=df.index)
            for col in numeric_columns:
                masks[col] = any_outlier
            for row in rows:
                row["outlier_count"] = int(any_outlier.sum())
                row["outlier_rate"] = float(any_outlier.mean())
        except Exception:
            any_outlier = pd.concat(masks.values(), axis=1).any(axis=1)
    elif masks:
        any_outlier = pd.concat(masks.values(), axis=1).any(axis=1)
    else:
        any_outlier = pd.Series(False, index=df.index)
    return {
        "method": method,
        "z_threshold": float(z_threshold),
        "numeric_columns": numeric_columns,
        "summary": pd.DataFrame(rows),
        "bounds": bounds,
        "outlier_masks": masks,
        "any_outlier_mask": any_outlier,
        "outlier_row_count": int(any_outlier.sum()),
        "outlier_row_rate": float(any_outlier.mean()) if len(any_outlier) else 0.0,
    }


def apply_data_quality(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    working = df.copy()
    missing_before = analyze_missingness(
        working,
        config.get("high_missing_column_threshold", 0.4),
        config.get("high_missing_row_threshold", 0.4),
    )

    dropped_columns: list[str] = []
    dropped_missing_rows: list[int] = []
    if config.get("drop_high_missing_columns", False):
        dropped_columns = list(missing_before["high_missing_columns"])
        working = working.drop(columns=dropped_columns, errors="ignore")
    if config.get("drop_high_missing_rows", False):
        dropped_missing_rows = [idx for idx in missing_before["high_missing_rows"] if idx in working.index]
        working = working.drop(index=dropped_missing_rows, errors="ignore")

    working = _impute_missing_values(
        working,
        numeric_strategy=config.get("numeric_imputation", "none"),
        categorical_strategy=config.get("categorical_imputation", "none"),
        add_missing_indicator=bool(config.get("add_missing_indicator", False)),
    )

    outlier_report = detect_outliers(
        working,
        method=config.get("outlier_method", "iqr"),
        z_threshold=float(config.get("z_threshold", 3.0)),
    )
    outlier_action = config.get("outlier_action", "mark only")
    affected_outlier_rows = outlier_report["any_outlier_mask"]
    if outlier_action == "remove rows":
        working = working.loc[~affected_outlier_rows].copy()
    elif outlier_action in {"clip", "winsorize"}:
        working = _clip_outliers(working, outlier_report["bounds"])

    if outlier_action == "mark only":
        working["__outlier_flag__"] = affected_outlier_rows.reindex(working.index, fill_value=False).astype(int)

    missing_after = analyze_missingness(
        working,
        config.get("high_missing_column_threshold", 0.4),
        config.get("high_missing_row_threshold", 0.4),
    )
    report = {
        "n_rows_before": int(len(df)),
        "n_columns_before": int(len(df.columns)),
        "n_rows_after": int(len(working)),
        "n_columns_after": int(len(working.columns)),
        "dropped_columns": dropped_columns,
        "dropped_missing_row_count": len(dropped_missing_rows),
        "outlier_method": outlier_report["method"],
        "outlier_action": outlier_action,
        "outlier_row_count": outlier_report["outlier_row_count"],
        "outlier_summary": outlier_report["summary"].to_dict(orient="records"),
        "missing_before": {
            "column_missing": missing_before["column_missing"].to_dict(orient="records"),
            "row_missing_summary": missing_before["row_missing_summary"],
            "high_missing_columns": missing_before["high_missing_columns"],
            "high_missing_row_count": len(missing_before["high_missing_rows"]),
        },
        "missing_after": {
            "column_missing": missing_after["column_missing"].to_dict(orient="records"),
            "row_missing_summary": missing_after["row_missing_summary"],
            "high_missing_columns": missing_after["high_missing_columns"],
            "high_missing_row_count": len(missing_after["high_missing_rows"]),
        },
    }
    return {"clean_data": working.reset_index(drop=True), "report": report, "outlier_report": outlier_report, "missing_before": missing_before, "missing_after": missing_after}


def save_data_quality_outputs(project_name: str, clean_df: pd.DataFrame, config: dict[str, Any], report: dict[str, Any]) -> dict[str, Path]:
    directory = data_quality_dir(project_name)
    directory.mkdir(parents=True, exist_ok=True)
    clean_path = directory / "clean_data.csv"
    clean_df.to_csv(clean_path, index=False)
    save_json(directory / "data_quality_config.json", config)
    save_json(directory / "data_quality_report.json", report)
    return {"clean_data": clean_path, "config": directory / "data_quality_config.json", "report": directory / "data_quality_report.json"}


def _impute_missing_values(
    df: pd.DataFrame,
    numeric_strategy: str,
    categorical_strategy: str,
    add_missing_indicator: bool,
) -> pd.DataFrame:
    working = df.copy()
    numeric_columns = working.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [col for col in working.columns if col not in numeric_columns]

    if add_missing_indicator:
        for col in working.columns:
            if working[col].isna().any():
                working[f"{col}__missing_indicator"] = working[col].isna().astype(int)

    if numeric_strategy == "mean":
        for col in numeric_columns:
            working[col] = working[col].fillna(working[col].mean())
    elif numeric_strategy == "median":
        for col in numeric_columns:
            working[col] = working[col].fillna(working[col].median())
    elif numeric_strategy == "KNN imputation" and numeric_columns:
        imputer = KNNImputer(n_neighbors=5)
        working[numeric_columns] = imputer.fit_transform(working[numeric_columns])

    if categorical_strategy == "most_frequent":
        for col in categorical_columns:
            mode = working[col].mode(dropna=True)
            fill = mode.iloc[0] if not mode.empty else "__missing__"
            working[col] = working[col].fillna(fill)
    elif categorical_strategy == "unknown category":
        for col in categorical_columns:
            working[col] = working[col].fillna("__unknown__")
    return working


def _clip_outliers(df: pd.DataFrame, bounds: dict[str, dict[str, float]]) -> pd.DataFrame:
    working = df.copy()
    for col, bound in bounds.items():
        if col in working.columns:
            working[col] = pd.to_numeric(working[col], errors="coerce").clip(lower=bound["lower"], upper=bound["upper"])
    return working
