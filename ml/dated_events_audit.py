"""Reproducible audit of dated landslide records inside GSI free-text fields.

Checks the rough claim ("39 dates in NE, 7 in Arunachal") rigorously:
- Filters out geological dip/strike notations (e.g. '0/10/270', '0/45/270').
- Normalizes obvious ordinal typos (e.g. '16st July, 2016' -> '16 July 2016').
- Validates real calendar dates in range 1970-2026.
- Deduplicates by (SLIDE_NO, iso_date) and reports exact verified counts.

Output:
    ml/artifacts/dated_events_audit.json
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
PARQUET_PATH = REPO_ROOT / "data_files" / "gsi_landslide_inventory.parquet"
OUT_PATH = REPO_ROOT / "ml" / "artifacts" / "dated_events_audit.json"

NE_STATES = {
    "Arunachal Pradesh",
    "Assam",
    "Meghalaya",
    "Manipur",
    "Mizoram",
    "Nagaland",
    "Tripura",
    "Sikkim",
}

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

DMY_NUM = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})\b")
DMY_TXT = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})[.,]?\s+(\d{4})\b",
    re.I,
)
MDY_TXT = re.compile(
    r"\b([A-Za-z]{3,9})\s+(\d{1,2})(?:st|nd|rd|th)?[.,]?\s+(\d{4})\b",
    re.I,
)


def _valid_date(y: int, m: int, d: int) -> str | None:
    if 0 <= y <= 26:
        y += 2000
    elif 70 <= y <= 99:
        y += 1900
    if not (1970 <= y <= 2026):
        return None
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def extract_dates(text: str) -> list[str]:
    hits: set[str] = set()
    for d_s, m_s, y_s in DMY_NUM.findall(text):
        iso = _valid_date(int(y_s), int(m_s), int(d_s))
        if iso:
            hits.add(iso)
    for d_s, mon, y_s in DMY_TXT.findall(text):
        m = MONTH_MAP.get(mon.lower())
        if m:
            iso = _valid_date(int(y_s), m, int(d_s))
            if iso:
                hits.add(iso)
    for mon, d_s, y_s in MDY_TXT.findall(text):
        m = MONTH_MAP.get(mon.lower())
        if m:
            iso = _valid_date(int(y_s), m, int(d_s))
            if iso:
                hits.add(iso)
    return sorted(hits)


def audit_subset(df: pd.DataFrame, text_cols: list[str]) -> dict:
    records: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()
    distinct_dates: set[str] = set()
    matched_slides: set[str] = set()

    for _, row in df.iterrows():
        slide_id = str(row.get("SLIDE_NO") or row.get("OBJECTID") or "")
        state = str(row.get("STATE") or "")
        district = str(row.get("DISTRICT") or "")
        for col in text_cols:
            val = row.get(col)
            if pd.isna(val):
                continue
            s = str(val)
            for iso in extract_dates(s):
                distinct_dates.add(iso)
                matched_slides.add(slide_id)
                key = (slide_id, iso)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    records.append(
                        {
                            "slide_no": slide_id,
                            "state": state,
                            "district": district,
                            "iso_date": iso,
                            "source_column": col,
                            "snippet": s[:140].replace("\n", " "),
                        }
                    )

    records.sort(key=lambda r: (r["iso_date"], r["slide_no"]))
    return {
        "total_rows": int(len(df)),
        "distinct_valid_dates": len(distinct_dates),
        "unique_slides_with_date": len(matched_slides),
        "unique_slide_date_pairs": len(records),
        "dates": sorted(distinct_dates),
        "sample_records": records[:20],
    }


def main() -> None:
    df = pd.read_parquet(PARQUET_PATH)
    exclude = {"geometry", "IMAGE_LANDSLIDE", "REPORT_LANDSLIDE", "PHOTOS", "REPORT", "CITATION"}
    text_cols = [c for c in df.columns if df[c].dtype == "object" and c not in exclude]

    ar_df = df[df["STATE"].astype(str).str.contains("Arunachal", case=False, na=False)]
    ne_df = df[df["STATE"].astype(str).isin(NE_STATES)]

    ar_audit = audit_subset(ar_df, text_cols)
    ne_audit = audit_subset(ne_df, text_cols)

    # Note: distinguish publication/report dates vs actual landslide occurrence dates!
    ar_n_dates = ar_audit["distinct_valid_dates"]
    can_fit_zone_thresholds = ar_n_dates >= 30

    payload = {
        "input_file": "data_files/gsi_landslide_inventory.parquet",
        "national_rows": int(len(df)),
        "searched_text_columns": text_cols,
        "excluded_columns": sorted(exclude),
        "arunachal_pradesh": ar_audit,
        "northeast_india": {
            k: v for k, v in ne_audit.items() if k != "sample_records"
        },
        "threshold_feasibility": {
            "can_fit_arunachal_zone_thresholds": can_fit_zone_thresholds,
            "minimum_recommended_distinct_dates": 30,
            "verdict": (
                "Insufficient verified event dates for empirical zone-specific rainfall "
                "thresholds. Regex-extracted dates from free text (e.g. REMARKS/ABSTRACT) "
                "may mix report/inspection dates with event dates and cover only a handful "
                "of slides across 737 zones. Do NOT claim validated empirical trigger thresholds."
                if not can_fit_zone_thresholds
                else "Candidate dates exist; manual verification required before threshold fitting."
            ),
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(
        {
            "arunachal_distinct_dates": ar_audit["distinct_valid_dates"],
            "arunachal_slides_with_date": ar_audit["unique_slides_with_date"],
            "ne_distinct_dates": ne_audit["distinct_valid_dates"],
            "ne_slides_with_date": ne_audit["unique_slides_with_date"],
            "verdict": payload["threshold_feasibility"]["verdict"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
