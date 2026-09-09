"""Optional local scheduler for daily data refreshes."""
from __future__ import annotations

import logging
import subprocess
import sys
from datetime import datetime, timezone

from apscheduler.schedulers.background import BackgroundScheduler

from config import CACHE_IMERG, ROOT_DIR

log = logging.getLogger(__name__)


def run_daily_pipeline() -> None:
    """Run the zone pipeline as a child process and log a non-zero exit code."""
    result = subprocess.run([sys.executable, "run_pipeline_zones.py"], cwd=ROOT_DIR, check=False)
    if result.returncode:
        log.error("Daily pipeline failed with exit code %s", result.returncode)


def check_data_freshness(max_age_hours: int = 48) -> bool:
    files = list(CACHE_IMERG.glob("*.npy"))
    if not files:
        log.warning("No cached IMERG files found")
        return False
    newest = max(path.stat().st_mtime for path in files)
    age_hours = (datetime.now(timezone.utc).timestamp() - newest) / 3600
    if age_hours > max_age_hours:
        log.warning("IMERG cache is %.1f hours old", age_hours)
        return False
    return True


def setup_scheduler() -> BackgroundScheduler:
    scheduler = BackgroundScheduler(timezone="UTC")
    scheduler.add_job(run_daily_pipeline, "cron", hour=8, minute=0, id="daily_pipeline", replace_existing=True)
    scheduler.add_job(check_data_freshness, "interval", hours=6, id="freshness_check", replace_existing=True)
    scheduler.start()
    return scheduler
