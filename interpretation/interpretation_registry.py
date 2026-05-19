from __future__ import annotations

from interpretation.chart_interpreter import CORE_CHARTS


def registered_chart_interpreters() -> list[str]:
    return list(CORE_CHARTS)
