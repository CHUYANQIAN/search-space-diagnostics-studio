from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def importance_bar(value_table: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        value_table.sort_values("importance_score"),
        x="importance_score",
        y="parameter",
        orientation="h",
        title="参数重要性 / Parameter Importance",
        labels={"importance_score": "重要性分数 / Importance score", "parameter": "参数 / Parameter"},
    )
    return _style(fig)


def search_value_ranking(value_table: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        value_table.sort_values("search_value_score"),
        x="search_value_score",
        y="parameter",
        color="recommendation",
        orientation="h",
        title="搜索价值排名 / Search Value Ranking",
        labels={"search_value_score": "搜索价值分数 / Search value score", "parameter": "参数 / Parameter"},
    )
    return _style(fig)


def correlation_heatmap(df: pd.DataFrame, columns: list[str], target_column: str) -> go.Figure:
    available = [c for c in columns + [target_column] if c in df.columns]
    numeric = df[available].apply(pd.to_numeric, errors="coerce")
    corr = numeric.corr(method="spearman").fillna(0)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        title="相关性热力图 / Correlation Heatmap",
        color_continuous_scale="RdBu_r",
    )
    return _style(fig)


def interaction_heatmap(matrix: pd.DataFrame) -> go.Figure:
    fig = px.imshow(
        matrix.fillna(0),
        text_auto=".1f",
        aspect="auto",
        title="交互热力图 / Interaction Heatmap",
        color_continuous_scale="Viridis",
    )
    return _style(fig)


def target_distribution(df: pd.DataFrame, target_column: str) -> go.Figure:
    fig = px.histogram(
        df,
        x=target_column,
        nbins=40,
        marginal="box",
        title="目标分布 / Target Distribution",
    )
    return _style(fig)


def parameter_vs_fitness(df: pd.DataFrame, parameter: str, target_column: str) -> go.Figure:
    if parameter not in df.columns:
        return go.Figure()
    if pd.api.types.is_numeric_dtype(df[parameter]):
        fig = px.scatter(
            df,
            x=parameter,
            y=target_column,
            title=f"单参数与目标 / Single Parameter vs Target: {parameter} vs {target_column}",
        )
    else:
        fig = px.box(
            df,
            x=parameter,
            y=target_column,
            points="all",
            title=f"单参数与目标 / Single Parameter vs Target: {parameter} vs {target_column}",
        )
    return _style(fig)


def two_parameter_fitness(df: pd.DataFrame, p1: str, p2: str, target_column: str) -> go.Figure:
    if p1 not in df.columns or p2 not in df.columns:
        return go.Figure()
    numeric_1 = pd.api.types.is_numeric_dtype(df[p1])
    numeric_2 = pd.api.types.is_numeric_dtype(df[p2])
    if numeric_1 and numeric_2:
        fig = px.scatter(
            df,
            x=p1,
            y=p2,
            color=target_column,
            title=f"双参数与目标 / Two Parameters vs Target: {p1} + {p2} vs {target_column}",
            color_continuous_scale="Viridis",
        )
    else:
        grouped = df.groupby([p1, p2], dropna=False)[target_column].mean().reset_index()
        fig = px.density_heatmap(
            grouped,
            x=p1,
            y=p2,
            z=target_column,
            histfunc="avg",
            title=f"双参数平均目标 / Two-Parameter Average Target: {p1} + {p2}",
            color_continuous_scale="Viridis",
        )
    return _style(fig)


def budget_chart(budget_table: pd.DataFrame, chart_type: str = "bar") -> go.Figure:
    if chart_type == "pie":
        fig = px.pie(
            budget_table,
            names="parameter",
            values="budget_percent",
            title="预算分配 / Budget Allocation",
        )
    else:
        fig = px.bar(
            budget_table.sort_values("budget_percent"),
            x="budget_percent",
            y="parameter",
            orientation="h",
            title="预算分配 / Budget Allocation",
            labels={"budget_percent": "预算占比 / Budget %"},
        )
    return _style(fig)


def save_standard_figures(
    figures_dir: Path,
    df: pd.DataFrame,
    value_table: pd.DataFrame,
    interaction_matrix: pd.DataFrame,
    budget_table: pd.DataFrame,
    variable_config: dict[str, Any],
) -> dict[str, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    variables = variable_config.get("variables", [])
    target = variable_config.get("target_column", "fitness")
    figs = {
        "importance_bar": importance_bar(value_table),
        "search_value_ranking": search_value_ranking(value_table),
        "correlation_heatmap": correlation_heatmap(df, variables, target),
        "interaction_heatmap": interaction_heatmap(interaction_matrix),
        "target_distribution": target_distribution(df, target),
        "budget_allocation": budget_chart(budget_table, "bar"),
    }
    saved = {}
    for name, fig in figs.items():
        path = figures_dir / f"{name}.html"
        fig.write_html(str(path), include_plotlyjs="cdn")
        saved[name] = path
    return saved


def _style(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=40, r=24, t=58, b=40),
        legend_title_text="",
        font=dict(size=13),
    )
    return fig
