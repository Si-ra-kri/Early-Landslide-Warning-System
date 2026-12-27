"""FastAPI application entry point."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app import __version__
from app.config import get_settings
from app.db import init_db
from app.routes import alerts, health, status, zones

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("app.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    logger.info("API started version=%s env=%s", __version__, settings.environment)
    yield
    logger.info("API shutting down")


app = FastAPI(
    title=settings.app_name,
    description=(
        "Research prototype serving 737 Arunachal Pradesh zones, historical NASA IMERG "
        "monsoon rainfall baselines (2018–2022), daily Open-Meteo rainfall scoring, and "
        "spatial-CV susceptibility outputs. NOT an official warning service."
    ),
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    req_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:8]
    t0 = time.monotonic()
    response = await call_next(request)
    ms = int((time.monotonic() - t0) * 1000)
    response.headers["X-Request-ID"] = req_id
    logger.info(
        "req=%s method=%s path=%s status=%d duration_ms=%d",
        req_id,
        request.method,
        request.url.path,
        response.status_code,
        ms,
    )
    return response


@app.get("/", tags=["health"])
def root() -> dict[str, str]:
    return {
        "service": settings.app_name,
        "version": __version__,
        "docs": "/docs",
        "health": "/api/health",
        "disclaimer": "Research prototype - not an official warning service.",
    }


app.include_router(health.router)
app.include_router(zones.router)
app.include_router(status.router)
app.include_router(alerts.router)
