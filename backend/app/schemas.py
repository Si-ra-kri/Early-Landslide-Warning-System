"""Pydantic v2 API response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    database: str
    db_dialect: str
    zones_count: int
    last_good_run_at: datetime | None = None
    last_run_status: str | None = None
    stale: bool
    season_status: dict[str, Any]


class ZoneDetail(BaseModel):
    zone_id: str
    area_km2: float
    n_cells: int
    centroid_lon: float
    centroid_lat: float
    dem_elev_m: float
    dem_slope_deg: float
    dem_tri: float
    rain_mean: float
    rain_cv: float
    geology_class: str
    baseline_susc_score: float
    baseline_susc_class: str
    ml_susc_score: float | None = None
    ml_susc_class: str | None = None
    ml_model_version: str | None = None
    r24_p50: float
    r24_p75: float
    r24_p90: float
    r24_p95: float
    r24_p99: float
    r72_p50: float
    r72_p75: float
    r72_p90: float
    r72_p95: float
    r24_cdf: list[float]
    r72_cdf: list[float]
    cdf_pts: list[float]
    latest_status: dict[str, Any] | None = None
    recent_history: list[dict[str, Any]] = Field(default_factory=list)


class RunSummary(BaseModel):
    id: int
    started_at: datetime
    finished_at: datetime | None = None
    status: str
    source: str
    is_simulated: bool
    observation_date: str | None = None
    zones_expected: int
    zones_updated: int
    fallback_used: bool
    error_message: str | None = None
    duration_ms: int | None = None


class LatestStatusResponse(BaseModel):
    has_live_data: bool
    source: str | None = None
    is_simulated: bool = False
    observation_date: str | None = None
    last_good_run_at: datetime | None = None
    last_attempt_at: datetime | None = None
    last_attempt_status: str | None = None
    fallback_used: bool = False
    stale: bool = True
    season_status: dict[str, Any]
    priority_counts: dict[str, int]
    severity_counts: dict[str, int]
    affected_zones: int
    source_note: str
    bias_summary: dict[str, Any] | None = None
    zones: dict[str, dict[str, Any]]


class AlertTestRequest(BaseModel):
    title: str | None = Field(default="Test Alert - Arunachal Landslide Prototype", max_length=120)
    message: str | None = Field(default=None, max_length=600)


class AlertEventResponse(BaseModel):
    id: int
    created_at: datetime
    kind: str
    channel: str
    status: str
    title: str
    message: str
    affected_zones: int
    is_test: bool
    response_code: int | None = None
    error_message: str | None = None
