"""Consistent five-level alert classification for district or grid zones."""
from __future__ import annotations

from dataclasses import dataclass

ALERT_LEVELS = ("GREEN", "YELLOW", "ORANGE", "RED", "DARK_RED")
ALERT_RANK = {level: rank for rank, level in enumerate(ALERT_LEVELS)}


@dataclass(frozen=True)
class AlertDecision:
    level: str
    score: float
    message: str


class ZoneAlertSystem:
    """Turn hazard probability, rainfall anomaly and historical risk into alerts.

    The score is a transparent screening score, not a replacement for official
    warnings. Thresholds can be calibrated from hindcast validation later.
    """
    def __init__(self, thresholds: tuple[float, float, float, float] = (0.20, 0.40, 0.65, 0.82)):
        if tuple(sorted(thresholds)) != thresholds or len(thresholds) != 4:
            raise ValueError("thresholds must be four increasing values")
        self.thresholds = thresholds

    def classify(self, max_probability: float, rainfall_zscore: float = 0.0,
                 historical_risk: float = 0.0, threshold_exceeded: bool = False) -> AlertDecision:
        probability = min(max(float(max_probability), 0.0), 1.0)
        anomaly = min(max(float(rainfall_zscore) / 4.0, 0.0), 1.0)
        history = min(max(float(historical_risk), 0.0), 1.0)
        score = 0.65 * probability + 0.20 * anomaly + 0.15 * history
        if threshold_exceeded:
            score = max(score, 0.40)
        level = next((name for name, cutoff in zip(ALERT_LEVELS, self.thresholds) if score < cutoff), "DARK_RED")
        return AlertDecision(level, round(score, 3), f"{level}: screening score {score:.2f}")

    def enrich(self, frame):
        """Return a copy of a zone dataframe with normalized alert fields."""
        result = frame.copy()
        decisions = [self.classify(row.get("max_prob", 0), row.get("rainfall_zscore", 0),
                                   row.get("historical_risk", 0), bool(row.get("ea_exceeded", False)))
                     for _, row in result.iterrows()]
        result["alert_level_name"] = [d.level for d in decisions]
        result["alert_score"] = [d.score for d in decisions]
        result["message"] = [d.message for d in decisions]
        return result
