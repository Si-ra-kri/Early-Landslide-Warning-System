# Interview Prep — 3-Minute Demo & Plain-English Q&A

## 3-Minute Demo Script

**[0:00–0:30] Context & honesty upfront**
- *"I built an end-to-end early landslide warning **research prototype** for Arunachal Pradesh covering 737 contiguous environmental zones."*
- Point immediately to the top banner: *"First thing a user sees: this is a research prototype, not an official warning service — and because it's outside June–September, the app flags that our historical monsoon baselines may not apply."*

**[0:30–1:15] Live stack & spatial lookup**
- Show **Live Daily** mode: *"Every morning via GitHub Actions, a Python job fetches daily precipitation from Open-Meteo across a deduplicated 0.1° grid (~8 HTTP calls, ~5 seconds), scores all 737 zones against their own 2018–2022 NASA IMERG CDFs, and stores the result in Neon PostgreSQL with PostGIS."*
- Click **Tawang** or **Itanagar** → show the slide-up drawer with elevation, slope, geology, R24/R72, tomorrow's forecast, and the mini CDF bar chart. Mention: *"The GeoJSON is simplified from 1.2 MB down to 309 KB gzipped for fast mobile load, while PostGIS retains the exact polygons for `ST_Contains` lookups."*

**[1:15–2:00] Fixing a real modeling flaw (the hook!)**
- Switch **Map Layer → Susceptibility** and toggle **Legacy Index → Spatial-CV RF**.
- *"The original heuristic index rated 720 out of 737 zones LOW — its ROC-AUC was **0.44**, worse than a coin flip. I replaced it with a Random Forest on 26 static terrain/LULC/soil/geology features (excluding rainfall), evaluated with **5-fold spatial corridor cross-validation** so neighboring zones never leak. Out-of-fold ROC-AUC jumped to **0.726** (PR-AUC 0.387, Brier 0.138), and the bands are balanced (442 LOW / 184 MOD / 111 HIGH)."*

**[2:00–2:30] Scientific honesty & reliability**
- Click **Model & Data Honesty**:
  1. *"I measured the source gap between historical NASA IMERG and Open-Meteo over 1,098 real monsoon zone-days — Open-Meteo runs **1.46× higher**, so I expose a bias-adjustment toggle instead of pretending they're identical."*
  2. *"I audited the 30,842-row national GSI file — Arunachal only has **8 valid dates** in free text, so I deliberately did **not** invent empirical rainfall-trigger thresholds."*
- Click **Operations & Test Alert**: show the `ingestion_runs` ledger (including `fallback_used` retention on failure) and trigger **Send Test Alert**.

**[2:30–3:00] Engineering trade-offs & wrap**
- *"Everything runs on free tiers: Vercel static CDN + Render Free FastAPI + Neon PostGIS + GitHub Actions cron. Render sleeps after 15 minutes, so the UI shows a wake-up retry banner and an explicit offline snapshot button. On the science side, the next step with real NDMA/Bhu-Sanket dated events would be empirically fitted I–D trigger thresholds."*

---

## Core Design Decisions (Quick Summary)
| Decision | Why | What I Rejected |
|---|---|---|
| Seed from existing 737 zones | Avoids 6+ GB raster rebuild; 0 missing props | Re-running Phase 1C clustering in Docker/CI |
| Neon Postgres + PostGIS | Free tier never expires + native `ST_Contains` | Render free Postgres (expires in 30 days) |
| GitHub Actions daily cron | Runs reliably even when Render Free sleeps | In-process APScheduler inside Render container |
| Open-Meteo daily API | Free, no key, reliable JSON, ~8 batched calls | Live NASA IMERG OPeNDAP (3.5-month lag, flaky auth) |
| Last-good fallback ledger | Never overwrite valid scores with zeros on outage | Silent zero-fallback (bug in original prototype) |
| Spatial corridor `GroupKFold` | Stops neighbor autocorrelation leakage | Random K-fold (inflates AUC on spatial data) |

---

## Likely Interview Questions & Plain Answers

1. **Why not just use random K-fold cross-validation?**
   Neighboring zones in Arunachal share almost identical elevation, soil, and rainfall. Random K-fold puts near-duplicates in both train and test, making the model look far better than it really is. Holding out entire longitudinal corridors tests generalization to unseen geography.

2. **Why did you exclude rainfall from the susceptibility model?**
   Susceptibility is the *static* question ("which slopes are prone to fail?"). Rainfall is the *dynamic* trigger ("is today's weather unusual?"). Mixing them hides terrain risk in dry months and double-counts rainfall when combined in the priority matrix.

3. **Why was the original susceptibility index ROC-AUC 0.44?**
   It computed `clip((x - median) / (p90 - p10), 0, 1)` and cut off LOW at `0.60`. Half the zones clamped to 0, and even the 90th percentile landed near `0.50` — so 720 of 737 zones were labeled LOW!

4. **Why didn't you fit rainfall-trigger thresholds from the landslide data?**
   I wrote a reproducible audit (`ml/dated_events_audit.py`) across GSI's free-text fields. Filtering out geological dip/strike notations like `0/10/270`, Arunachal only has **8 distinct valid calendar dates** across 15 slides — and only 2 of those fall inside our 2018–2022 IMERG archive. Fitting 737 zone thresholds from 8 dates would be overfitting/fabrication.

5. **How did you handle mixing NASA IMERG history with Open-Meteo live rainfall?**
   I fetched Open-Meteo's ERA5 reanalysis archive for the exact same 1,098 June–September 2022 zone-days as our cached IMERG files (`ml/bias_check.py`). Open-Meteo averaged **16.19 mm/day vs IMERG's 11.09 mm/day (1.46× ratio, r=0.36)**. I disclose that gap prominently in the API and UI and provide a one-click bias-factor toggle (`÷ 1.46`).

6. **What happens if Open-Meteo goes down at 07:00 IST?**
   The ingestion job retries 3 times with exponential backoff. If coverage is below 95% or requests keep failing, it rolls back the status update, **retains the last good run** in `zone_latest_status`, writes `status='failed', fallback_used=true` to `ingestion_runs`, and the UI shows a red fallback notice with the previous observation date.

7. **How do you make the map fast on a phone?**
   I simplify polygons with topology-preserving Shapely simplification (`0.002°`, ~220 m) and round coordinates to 4 decimals, cutting GeoJSON from `1.21 MB → 309 KB` gzipped (**74% smaller**). The API also adds `ETag` / `304 Not Modified` caching and `GZipMiddleware`. Exact full geometries stay in PostGIS for `ST_Contains`.

8. **What happens when the Render free server is asleep?**
   Render Free spins down after 15 min idle and wakes in ~30–60s. The frontend waits ~2.2s, then shows a clear wake-up status message with exponential retries — and offers an explicit button to load the bundled offline snapshot labeled **SIMULATED**.

9. **Can your Random Forest score be called "landslide probability"?**
   No — even though out-of-fold calibration bins align reasonably (Brier `0.138`), the underlying Atlas inventory has strong **road-corridor reporting bias**: landslides near highways are logged far more often than remote alpine valleys. So I frame it strictly as a *relative susceptibility rank*.

10. **What would you build next with more time and official data?**
    (1) Obtain verified dated landslide logs (e.g., Bhu-Sanket / NDMA) to fit regional Intensity–Duration trigger thresholds; (2) add district-level quantile-mapped bias correction between Open-Meteo and IMERG; (3) incorporate road-distance features or target-group background sampling to reduce reporting bias.
