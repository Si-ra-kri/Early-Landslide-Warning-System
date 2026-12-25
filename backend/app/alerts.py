"""Single-channel alert dispatcher (generic webhook / ntfy.sh) with DB audit log.

Free, zero vendor lock-in:
- Works out of the box with https://ntfy.sh/<your-topic> (free push notifications
  to phone!), Slack incoming webhooks, or Discord webhooks.
- If ALERT_WEBHOOK_URL is not configured, records the alert with status='logged'
  so the end-to-end alert flow can still be verified safely in demos and CI.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import httpx
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import AlertEvent

logger = logging.getLogger(__name__)


def _send_webhook(url: str, title: str, message: str, payload: dict) -> tuple[str, int | None, str | None]:
    headers: dict[str, str] = {"User-Agent": "arunachal-landslide-prototype/0.2"}
    try:
        with httpx.Client(timeout=10.0) as client:
            if "ntfy.sh" in url:
                resp = client.post(
                    url,
                    content=message.encode("utf-8"),
                    headers={**headers, "Title": title, "Tags": "warning,mountain"},
                )
            else:
                resp = client.post(
                    url,
                    json={"text": f"**{title}**\n{message}", "title": title, "message": message, **payload},
                    headers=headers,
                )
        if 200 <= resp.status_code < 300:
            return "sent", resp.status_code, None
        return "failed", resp.status_code, f"Webhook returned HTTP {resp.status_code}"
    except Exception as exc:
        logger.warning("Alert webhook delivery failed: %s", exc)
        return "failed", None, str(exc)


def dispatch_alert(
    session: Session,
    *,
    kind: str,
    title: str,
    message: str,
    affected_zones: int = 0,
    is_test: bool = False,
    extra: dict | None = None,
) -> AlertEvent:
    """Persist and optionally dispatch an alert event."""
    settings = get_settings()
    webhook_url = (settings.alert_webhook_url or "").strip()

    if webhook_url:
        channel = "ntfy" if "ntfy.sh" in webhook_url else "webhook"
        status, code, err = _send_webhook(
            webhook_url,
            title=title,
            message=message,
            payload={
                "kind": kind,
                "is_test": is_test,
                "affected_zones": affected_zones,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **(extra or {}),
            },
        )
    else:
        channel = "db_log_only"
        status, code, err = "logged", None, None

    event = AlertEvent(
        kind=kind,
        channel=channel,
        status=status,
        title=title[:160],
        message=message,
        affected_zones=affected_zones,
        is_test=is_test,
        response_code=code,
        error_message=err,
    )
    session.add(event)
    session.commit()
    session.refresh(event)
    logger.info(
        "Alert event recorded id=%s kind=%s channel=%s status=%s test=%s affected=%d",
        event.id,
        kind,
        channel,
        status,
        is_test,
        affected_zones,
    )
    return event
