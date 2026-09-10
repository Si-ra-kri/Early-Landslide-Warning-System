# Arunachal Pradesh landslide research prototype

## Demonstrated workflow

1. A real Arunachal Pradesh boundary was divided into **82,519** valid 1 km
   cells in EPSG:32646.
2. Terrain, historical IMERG rainfall, ESA WorldCover LULC, SoilGrids and GLiM
   geology features were aggregated on that fixed grid.
3. Phase 1C consolidated the retained Phase 1B baseline of 1,885 contiguous
   zones into **737** contiguous final zones through adjacent similarity-based
   Ward merges (**1,148** similarity merges; **0** fallback merges).
4. Validation confirms 100% assignment and zero disconnected final zones.
5. The supplied Arunachal inventory was audited and spatially assigned to the
   final zones without altering zone boundaries.
6. Phase 2C adds a **scenario-based warning demonstration**: each of the
   737 final zones gets a historical rainfall regime computed from its own
   IMERG-Daily series (2018-2022, 610 days; R24 percentiles and R72 3-day
   rolling sums). Scenario rainfall amounts are compared against each zone's
   own distribution, producing severity bands and, combined with a terrain
   susceptibility index, a demonstration priority.

## Phase 2 reporting status

| Item | Status |
| --- | --- |
| A: Empirical threshold analysis | **NOT POSSIBLE WITH SUPPLIED DATED EVENT DATA** |
| B: Historical rainfall regime | **COMPLETED** (737 zone regimes, R24 + R72) |
| C: Scenario-based trigger demonstration | **COMPLETED** (presets, manual input, timeline) |
| D: Operational prediction | **NOT IMPLEMENTED** |

## Phase 2 finding

The supplied inventory has **1048** Arunachal records,
but no exact dates, timestamps, or bounded event windows. All records are
classified temporal-usability D. Empirical rainfall windows, controls and
zone-specific trigger thresholds are therefore **not estimated**. This is an
intentional scientific-safety outcome, not a pipeline failure. The scenario
engine never claims a validated threshold: every severity level is a zone's
historical rainfall percentile, and every panel is labelled a
"SCENARIO-BASED DEMONSTRATION".

## What this is / is not

This is a reproducible research prototype for environmental zoning, historical
rainfall regimes and scenario-based warning demonstrations. It is not an
operational landslide prediction or warning system; the scenario engine does
not output landslide probabilities or forecast any event. Date-resolved
Bhu-Sanket events are the required next input to perform the event/control
rainfall-trigger analysis.

## How to run

The frontend is the offline NER-LAMP React app (`frontend/`); there is no
Streamlit dashboard.

```powershell
# 1) (re)build the scenario data bundle (optional, data already present)
python build_scenario_data.py

# 2) launch the React frontend
cd frontend
npm install
npm run dev        # http://localhost:5173
```
