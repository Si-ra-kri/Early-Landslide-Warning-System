"""Unit tests for pure percentile scoring, priority matrix, and season status."""

from app.scoring import (
    get_season_status,
    percentile_position,
    priority_for,
    score_zone_rainfall,
    severity_for_percentile,
    value_at_percentile,
)

PTS = [1, 5, 10, 25, 50, 75, 90, 95, 99]
VALS = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 100.0]


def test_percentile_position_clamps_and_interpolates():
    assert percentile_position(-5.0, PTS, VALS) == 1.0
    assert percentile_position(200.0, PTS, VALS) == 99.0
    assert percentile_position(10.0, PTS, VALS) == 50.0
    mid = percentile_position(30.0, PTS, VALS)
    assert 82.0 < mid < 83.0


def test_value_at_percentile_matches_breakpoints():
    assert value_at_percentile(PTS, VALS, 50) == 10.0
    assert value_at_percentile(PTS, VALS, 95) == 60.0
    assert value_at_percentile(PTS, VALS, 0) == 0.0
    assert value_at_percentile(PTS, VALS, 100) == 100.0


def test_severity_and_priority_matrix():
    assert severity_for_percentile(50) == "NORMAL"
    assert severity_for_percentile(75) == "WATCH"
    assert severity_for_percentile(90) == "WARNING"
    assert severity_for_percentile(95) == "HIGH"
    assert priority_for("NORMAL", "HIGH") == "WATCH"
    assert priority_for("WARNING", "HIGH") == "HIGH"
    assert priority_for("HIGH", "LOW") == "HIGH"


def test_score_zone_uses_max_of_r24_and_r72():
    res = score_zone_rainfall(
        r24_mm=5.0,
        r72_mm=65.0,
        cdf_pts=PTS,
        r24_cdf=VALS,
        r72_cdf=VALS,
        susc_class="LOW",
    )
    assert res["pctl_r24"] == 25.0
    assert res["pctl_r72"] > 95.0
    assert res["rainfall_severity"] == "HIGH"
    assert res["priority"] == "HIGH"


def test_season_status_distinguishes_monsoon_and_off_season():
    monsoon = get_season_status("2026-07-15")
    assert monsoon["in_monsoon"] is True
    assert monsoon["status"] == "monsoon"

    winter = get_season_status("2026-12-25")
    assert winter["in_monsoon"] is False
    assert winter["status"] == "off_season"
    assert "June–September" in winter["notice"]
