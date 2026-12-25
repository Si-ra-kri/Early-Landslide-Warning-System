"""Environment-driven application configuration (no hardcoded secrets)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GEOJSON = REPO_ROOT / "frontend" / "public" / "data" / "scenario_zones.geojson"
DEFAULT_META = REPO_ROOT / "frontend" / "public" / "data" / "scenario_meta.json"
DEFAULT_ML_SCORES = REPO_ROOT / "ml" / "artifacts" / "susceptibility_scores.json"
DEFAULT_BIAS_REPORT = REPO_ROOT / "ml" / "artifacts" / "imerg_openmeteo_bias.json"
DEFAULT_DATED_AUDIT = REPO_ROOT / "ml" / "artifacts" / "dated_events_audit.json"
DEFAULT_ML_METRICS = REPO_ROOT / "ml" / "artifacts" / "susceptibility_metrics.json"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Arunachal Pradesh Landslide Early Warning Prototype"
    environment: str = "development"
    log_level: str = "INFO"

    # Default SQLite file for zero-Docker local dev; set postgresql://... for PostGIS/Neon.
    database_url: str = f"sqlite:///{(REPO_ROOT / 'backend' / 'local_dev.db').as_posix()}"

    # Comma-separated allowed origins (Vercel URL, localhost dev servers).
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://localhost:8080"

    # Seed & artifact paths
    seed_geojson_path: str = str(DEFAULT_GEOJSON)
    seed_meta_path: str = str(DEFAULT_META)
    ml_scores_path: str = str(DEFAULT_ML_SCORES)
    ml_metrics_path: str = str(DEFAULT_ML_METRICS)
    bias_report_path: str = str(DEFAULT_BIAS_REPORT)
    dated_audit_path: str = str(DEFAULT_DATED_AUDIT)

    # Simplification tolerance (degrees, ~220 m) for fast mobile GeoJSON rendering
    simplify_tolerance_deg: float = 0.002

    # Open-Meteo ingestion settings (free, no key, non-commercial CC BY 4.0)
    open_meteo_url: str = "https://api.open-meteo.com/v1/forecast"
    open_meteo_batch_size: int = 50
    open_meteo_timeout_s: float = 20.0
    open_meteo_max_retries: int = 3
    open_meteo_backoff_s: float = 1.5
    stale_after_hours: int = 36

    # Optional security token for POST /api/ingest/run and POST /api/alerts/test
    admin_ingest_key: str | None = None

    # Optional webhook / ntfy.sh URL for single test alert
    alert_webhook_url: str | None = None

    @field_validator("database_url", mode="before")
    @classmethod
    def normalize_db_url(cls, value: str) -> str:
        if isinstance(value, str) and value.startswith("postgres://"):
            return value.replace("postgres://", "postgresql+psycopg2://", 1)
        if isinstance(value, str) and value.startswith("postgresql://"):
            return value.replace("postgresql://", "postgresql+psycopg2://", 1)
        return value

    def cors_origin_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["*"]

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")


@lru_cache
def get_settings() -> Settings:
    return Settings()
