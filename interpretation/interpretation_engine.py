from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from core.plugin_manager import log_plugin_error
from core.plugin_registry import get_interpretation_plugins
from core.project_manager import ensure_project_dirs, load_json, save_json
from interpretation.chart_interpreter import interpret_charts
from interpretation.interpretation_templates import limitations
from interpretation.result_interpreter import interpret_results


DEFAULT_INTERPRETATION_CONFIG = {
    "interpretation_language": "bilingual",
    "interpretation_depth": "both",
    "tone": "simple",
    "include_limitations": True,
    "include_action_suggestions": True,
}


def interpretation_config_path(project_name: str) -> Path:
    return ensure_project_dirs(project_name)["config"] / "interpretation_config.json"


def load_interpretation_config(project_name: str) -> dict[str, Any]:
    config = load_json(interpretation_config_path(project_name), default={}) or {}
    merged = DEFAULT_INTERPRETATION_CONFIG.copy()
    merged.update(config)
    return merged


def save_interpretation_config(project_name: str, config: dict[str, Any]) -> Path:
    path = interpretation_config_path(project_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(path, config)
    return path


def generate_interpretations(project_name: str, context: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_interpretation_config(project_name)
    language = config.get("interpretation_language", "bilingual")
    chart = interpret_charts(context, language)
    result = interpret_results(context, language)
    chart = _apply_plugins(project_name, "chart", chart, context, language)
    result = _apply_plugins(project_name, "result", result, context, language)
    overall = _apply_plugins(project_name, "overall", {}, context, language)
    preliminary = _summary(result, chart, "preliminary", config, language)
    detailed = _summary(result, chart, "detailed", config, language)
    paths = ensure_project_dirs(project_name)
    out_dir = paths["outputs"] / "interpretations"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "chart_interpretations.json").write_text(json.dumps(chart, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "result_interpretations.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "preliminary_summary.md").write_text(preliminary, encoding="utf-8")
    (out_dir / "detailed_summary.md").write_text(detailed, encoding="utf-8")
    if overall:
        (out_dir / "custom_overall_interpretations.json").write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "chart_interpretations": chart,
        "result_interpretations": result,
        "preliminary_summary": preliminary,
        "detailed_summary": detailed,
        "custom_overall": overall,
    }


def load_interpretations(project_name: str) -> dict[str, Any]:
    paths = ensure_project_dirs(project_name)
    out_dir = paths["outputs"] / "interpretations"
    chart = load_json(out_dir / "chart_interpretations.json", default={}) or {}
    result = load_json(out_dir / "result_interpretations.json", default={}) or {}
    preliminary_path = out_dir / "preliminary_summary.md"
    detailed_path = out_dir / "detailed_summary.md"
    return {
        "chart_interpretations": chart,
        "result_interpretations": result,
        "preliminary_summary": preliminary_path.read_text(encoding="utf-8") if preliminary_path.exists() else "",
        "detailed_summary": detailed_path.read_text(encoding="utf-8") if detailed_path.exists() else "",
    }


def build_interpretation_context(project_name: str) -> dict[str, Any]:
    paths = ensure_project_dirs(project_name)
    outputs = paths["outputs"]
    raw_dir = paths["root"] / "raw_dataset"
    data_quality_report = load_json(paths["root"] / "data_quality" / "data_quality_report.json", default={}) or {}
    context = {
        "problem_diagnosis": load_json(outputs / "problem_diagnosis.json", default={}) or {},
        "data_quality_report": data_quality_report,
        "search_value_results": _read_csv(outputs / "parameter_search_value.csv"),
        "model_level_results": _read_csv(outputs / "model_level_search_value.csv"),
        "hyperparameter_level_results": _read_csv(outputs / "hyperparameter_level_search_value.csv"),
        "interaction_results": _read_csv(outputs / "interaction_pairs.csv"),
        "budget_advice": _read_csv(outputs / "budget_advice.csv"),
        "trial_results": _read_csv(raw_dir / "trial_results.csv"),
    }
    return context


def _apply_plugins(
    project_name: str,
    target_type: str,
    interpretations: dict[str, dict[str, str]],
    context: dict[str, Any],
    language: str,
) -> dict[str, dict[str, str]]:
    out = dict(interpretations)
    for record, module in get_interpretation_plugins(project_name):
        if getattr(module, "TARGET_TYPE", "") != target_type:
            continue
        targets = list(out) or ["overall"]
        for target_name in targets:
            try:
                custom = module.interpret(target_name, context.get(target_name, {}), context=context, mode="both", language=language)
                if isinstance(custom, dict):
                    out[target_name] = {
                        "preliminary": str(custom.get("preliminary", out.get(target_name, {}).get("preliminary", ""))),
                        "detailed": str(custom.get("detailed", out.get(target_name, {}).get("detailed", ""))),
                    }
            except Exception as exc:
                log_plugin_error(project_name, "interpretations", record.name, exc)
    return out


def _summary(
    result: dict[str, dict[str, str]],
    chart: dict[str, dict[str, str]],
    mode: str,
    config: dict[str, Any],
    language: str,
) -> str:
    lines = [f"# {'Executive Summary / 初步结论' if mode == 'preliminary' else 'Detailed Interpretation / 详细解读'}"]
    for name, item in result.items():
        if name == "limitations":
            continue
        text = item.get(mode, "")
        if text:
            lines.extend([f"\n## {name}", text])
    lines.append("\n## Chart-by-chart Interpretation / 图表解读")
    for name, item in chart.items():
        text = item.get(mode, "")
        if text:
            lines.extend([f"\n### {name}", text])
    if config.get("include_limitations", True):
        lines.extend(["\n## Limitations / 局限性", limitations(language)])
    return "\n".join(lines)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()
