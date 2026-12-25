"""CLI entry point for daily scheduled ingestion (used by GitHub Actions / cron).

Usage:
    python -m app.ingest
    python -m app.ingest --simulate HEAVY
    python -m app.ingest --notify
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from app.db import SessionLocal, init_db
from app.ingestion import run_ingestion


def main() -> int:
    parser = argparse.ArgumentParser(description="Run daily rainfall ingestion and scoring")
    parser.add_argument(
        "--simulate",
        choices=["NORMAL", "HEAVY", "VERY_HEAVY", "EXTREME"],
        default=None,
        help="Run a clearly labeled SIMULATED ingestion preset instead of calling Open-Meteo",
    )
    parser.add_argument(
        "--notify",
        action="store_true",
        help="Send webhook alert if WARNING/HIGH zones exist (non-simulated runs only)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    init_db()
    with SessionLocal() as session:
        run = run_ingestion(
            session,
            simulate_preset=args.simulate,
            notify_on_high=args.notify,
        )
        print(
            json.dumps(
                {
                    "run_id": run.id,
                    "status": run.status,
                    "source": run.source,
                    "is_simulated": run.is_simulated,
                    "observation_date": run.observation_date,
                    "zones_updated": run.zones_updated,
                    "zones_expected": run.zones_expected,
                    "fallback_used": run.fallback_used,
                    "error_message": run.error_message,
                    "duration_ms": run.duration_ms,
                },
                indent=2,
            )
        )
        return 0 if run.status in ("success", "partial") else 1


if __name__ == "__main__":
    sys.exit(main())
