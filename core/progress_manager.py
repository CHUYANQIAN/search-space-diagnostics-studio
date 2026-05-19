from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ProgressEvent:
    label: str
    current: int
    total: int
    detail: str = ""
    metrics: dict[str, object] = field(default_factory=dict)

    @property
    def fraction(self) -> float:
        if self.total <= 0:
            return 0.0
        return min(1.0, max(0.0, self.current / self.total))

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "current": self.current,
            "total": self.total,
            "detail": self.detail,
            "metrics": self.metrics,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }

