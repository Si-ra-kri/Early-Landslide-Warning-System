"""SQLAlchemy 2.0 ORM models matching backend/sql/001_init.sql."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Zone(Base):
    __tablename__ = "zones"

    zone_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    area_km2: Mapped[float] = mapped_column(Float, nullable=False)
    n_cells: Mapped[int] = mapped_column(Integer, nullable=False)
    centroid_lon: Mapped[float] = mapped_column(Float, nullable=False)
    centroid_lat: Mapped[float] = mapped_column(Float, nullable=False)
    dem_elev_m: Mapped[float] = mapped_column(Float, nullable=False)
    dem_slope_deg: Mapped[float] = mapped_column(Float, nullable=False)
    dem_tri: Mapped[float] = mapped_column(Float, nullable=False)
    rain_mean: Mapped[float] = mapped_column(Float, nullable=False)
    rain_cv: Mapped[float] = mapped_column(Float, nullable=False)
    geology_class: Mapped[str] = mapped_column(String(32), nullable=False)

    # Original heuristic index from scenario_engine.py (720/737 LOW)
    baseline_susc_score: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_susc_class: Mapped[str] = mapped_column(String(16), nullable=False)

    # Stage 5 spatial-CV susceptibility model score (optional)
    ml_susc_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    ml_susc_class: Mapped[str | None] = mapped_column(String(16), nullable=True)
    ml_model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Historical IMERG 2018-2022 Jun-Sep monsoon rainfall quantiles (mm)
    r24_p50: Mapped[float] = mapped_column(Float, nullable=False)
    r24_p75: Mapped[float] = mapped_column(Float, nullable=False)
    r24_p90: Mapped[float] = mapped_column(Float, nullable=False)
    r24_p95: Mapped[float] = mapped_column(Float, nullable=False)
    r24_p99: Mapped[float] = mapped_column(Float, nullable=False)
    r72_p50: Mapped[float] = mapped_column(Float, nullable=False)
    r72_p75: Mapped[float] = mapped_column(Float, nullable=False)
    r72_p90: Mapped[float] = mapped_column(Float, nullable=False)
    r72_p95: Mapped[float] = mapped_column(Float, nullable=False)
    r24_cdf: Mapped[list] = mapped_column(JSON, nullable=False)
    r72_cdf: Mapped[list] = mapped_column(JSON, nullable=False)
    cdf_pts: Mapped[list] = mapped_column(JSON, nullable=False)

    # Simplified GeoJSON geometry (fast mobile payload); PostGIS also stores exact `geom`.
    geometry_simple_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class IngestionRun(Base):
    __tablename__ = "ingestion_runs"
    __table_args__ = (Index("idx_ingestion_runs_started", "started_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False)  # running|success|partial|failed
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    observation_date: Mapped[str | None] = mapped_column(String(16), nullable=True)
    zones_expected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    zones_updated: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    fallback_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    metadata_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class ZoneLatestStatus(Base):
    __tablename__ = "zone_latest_status"

    zone_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("zones.zone_id", ondelete="CASCADE"), primary_key=True
    )
    run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("ingestion_runs.id", ondelete="CASCADE"), nullable=False
    )
    observation_date: Mapped[str] = mapped_column(String(16), nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    r24_mm: Mapped[float] = mapped_column(Float, nullable=False)
    r72_mm: Mapped[float] = mapped_column(Float, nullable=False)
    r24_forecast_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    pctl_r24: Mapped[float] = mapped_column(Float, nullable=False)
    pctl_r72: Mapped[float] = mapped_column(Float, nullable=False)
    pctl_effective: Mapped[float] = mapped_column(Float, nullable=False)
    rainfall_severity: Mapped[str] = mapped_column(String(16), nullable=False)
    susc_source: Mapped[str] = mapped_column(String(32), nullable=False)
    susc_class: Mapped[str] = mapped_column(String(16), nullable=False)
    priority: Mapped[str] = mapped_column(String(16), nullable=False)
    season_status: Mapped[str] = mapped_column(String(24), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class RainfallHistory(Base):
    __tablename__ = "rainfall_history"
    __table_args__ = (
        UniqueConstraint("zone_id", "observation_date", "source", name="uq_rain_zone_date_source"),
        Index("idx_rainfall_history_zone_date", "zone_id", "observation_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("ingestion_runs.id", ondelete="CASCADE"), nullable=False
    )
    zone_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("zones.zone_id", ondelete="CASCADE"), nullable=False
    )
    observation_date: Mapped[str] = mapped_column(String(16), nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    r24_mm: Mapped[float] = mapped_column(Float, nullable=False)
    r72_mm: Mapped[float] = mapped_column(Float, nullable=False)
    r24_forecast_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    priority: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AlertEvent(Base):
    __tablename__ = "alert_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    channel: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)  # sent|logged|failed
    title: Mapped[str] = mapped_column(String(160), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    affected_zones: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_test: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    response_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
