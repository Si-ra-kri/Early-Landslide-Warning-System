"""
Streamlit dashboard — NE India Landslide Prediction System
Hierarchical Zone → Semi-Zone Workflow

Pages:
  1. ⚠️  Zone Alerts       — PRIMARY: zone-level WARNING / WATCH table + map
  2. 🗺️  Hazard Map        — Full 80×80 grid choropleth (Folium)
  3. 📊  Validation         — ROC curves, POD/FAR/AUC metrics
  4. 🔍  Feature Analysis   — RF vs TabNet importances + distributions
  5. 📡  Data Quality       — IMERG coverage, zone threshold table
  6. ℹ️   System Info        — Architecture, design decisions

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
import glob
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NE India Landslide Watch",
    page_icon="⚠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).parent
OUTPUT_DIR    = ROOT / "outputs"
METRICS_PATH  = OUTPUT_DIR / "validation_metrics.json"
RF_FI_PATH    = OUTPUT_DIR / "rf_feature_importances.csv"
TN_FI_PATH    = OUTPUT_DIR / "tabnet_feature_importances.csv"
FM_PATH       = OUTPUT_DIR / "feature_matrix.csv"
MAP_HTML      = OUTPUT_DIR / "hazard_map.html"
GEOJSON_PATH  = OUTPUT_DIR / "hazard_map.geojson"
ZONE_SUMMARY  = OUTPUT_DIR / "zone_summary.csv"
CACHE_IMERG   = ROOT / "cache" / "imerg_daily"
PLOTS_DIR     = OUTPUT_DIR / "plots"

HAZARD_COLOURS = {1:"#22c55e",2:"#84cc16",3:"#f59e0b",4:"#ef4444",5:"#7c3aed"}
HAZARD_LABELS  = {1:"Very Low",2:"Low",3:"Moderate",4:"High",5:"Very High"}
ALERT_COLOURS  = {"WARNING":"#ef4444","WATCH":"#f59e0b","NONE":"#22c55e"}
ALERT_ICONS    = {"WARNING":"⚠️","WATCH":"👁️","NONE":"✅"}

# ── Loaders ───────────────────────────────────────────────────────────────────
@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists(): return []
    return json.loads(METRICS_PATH.read_text())

@st.cache_data
def load_rf_fi():
    return pd.read_csv(RF_FI_PATH) if RF_FI_PATH.exists() else None

@st.cache_data
def load_tabnet_fi():
    return pd.read_csv(TN_FI_PATH) if TN_FI_PATH.exists() else None

@st.cache_data
def load_geojson():
    if not GEOJSON_PATH.exists(): return None
    return json.loads(GEOJSON_PATH.read_text())

@st.cache_data
def load_zone_summary():
    return pd.read_csv(ZONE_SUMMARY) if ZONE_SUMMARY.exists() else None

def load_latest_alerts() -> tuple[pd.DataFrame | None, str]:
    """Load the most recent zone_alerts_YYYYMMDD.csv from outputs/."""
    files = sorted(OUTPUT_DIR.glob("zone_alerts_*.csv"), reverse=True)
    if not files:
        return None, "—"
    df = pd.read_csv(files[0])
    date_str = files[0].stem.replace("zone_alerts_", "")
    return df, date_str

def cached_imerg_dates():
    if not CACHE_IMERG.exists(): return []
    return sorted([p.stem for p in CACHE_IMERG.glob("*.npy")])


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("⚠️ NE India Landslide Watch")
st.sidebar.caption("SIH 2026 — Hierarchical Zone Alert System")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate",
    ["⚠️ Zone Alerts", "🗺️ Hazard Map", "📊 Validation",
     "🔍 Feature Analysis", "📡 Data Quality", "ℹ️ System Info"],
)
st.sidebar.divider()

# Status
alerts_df, alerts_date = load_latest_alerts()
n_warn = (alerts_df["alert_level"] == "WARNING").sum() if alerts_df is not None else 0
n_watch = (alerts_df["alert_level"] == "WATCH").sum() if alerts_df is not None else 0
n_imerg = len(cached_imerg_dates())

st.sidebar.markdown("**Live Status**")
if alerts_df is not None:
    st.sidebar.markdown(f"⚠️ **{n_warn} WARNING zones**")
    st.sidebar.markdown(f"👁️ {n_watch} WATCH zones")
    st.sidebar.markdown(f"📅 Last run: `{alerts_date}`")
else:
    st.sidebar.markdown("⚠️ No alerts yet — run pipeline first")
st.sidebar.markdown(f"📡 IMERG cache: {n_imerg} days")
st.sidebar.info("```\npython run_pipeline.py\n```")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Zone Alerts (PRIMARY)
# ═════════════════════════════════════════════════════════════════════════════
if page == "⚠️ Zone Alerts":
    st.title("⚠️ Zone Alert Dashboard")

    if alerts_df is None:
        st.warning("No zone alerts found. Run `python run_pipeline.py` to generate them.")
        st.stop()

    # Format date
    d = alerts_date
    display_date = f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 else d
    st.subheader(f"Screening date: **{display_date}**")

    # ── Top KPI row ──────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("⚠️ WARNING zones", n_warn,
              delta="High risk" if n_warn > 0 else None,
              delta_color="inverse")
    k2.metric("👁️ WATCH zones",   n_watch)
    k3.metric("✅ Clear zones",    len(alerts_df) - n_warn - n_watch)
    k4.metric("Total zones",       len(alerts_df))

    st.divider()

    # ── Alert map (Folium, zone-level) ────────────────────────────────────────
    col_map, col_table = st.columns([3, 2])

    with col_map:
        st.markdown("**Zone Alert Map**")
        zone_summary = load_zone_summary()

        m = folium.Map(location=[24.0, 92.0], zoom_start=7,
                       tiles="OpenStreetMap")

        if zone_summary is not None and alerts_df is not None:
            merged = zone_summary.merge(alerts_df[["zone_id","alert_level","max_prob",
                                                    "mean_prob","api7_mean","rain1_mean"]],
                                        on="zone_id", how="left")
            merged["alert_level"] = merged["alert_level"].fillna("NONE")

            for _, row in merged.iterrows():
                # Parse lat/lon range to get zone centre
                try:
                    lat_str = str(row["lat_range"]).replace("°N","").split("–")
                    lon_str = str(row["lon_range"]).replace("°E","").split("–")
                    lat_c = (float(lat_str[0]) + float(lat_str[1])) / 2
                    lon_c = (float(lon_str[0]) + float(lon_str[1])) / 2
                    lat_h = (float(lat_str[1]) - float(lat_str[0])) / 2
                    lon_h = (float(lon_str[1]) - float(lon_str[0])) / 2
                except Exception:
                    continue

                lvl   = row["alert_level"]
                color = ALERT_COLOURS.get(lvl, "#6b7280")
                prob  = row.get("max_prob", 0) or 0
                tip   = (
                    f"<b>{row['zone_id']}</b><br>"
                    f"State: {row['state']}<br>"
                    f"Alert: <b>{lvl}</b><br>"
                    f"Max P: {prob:.3f}<br>"
                    f"API-7: {row.get('api7_mean',0):.1f} mm<br>"
                    f"Rain:  {row.get('rain1_mean',0):.1f} mm"
                )
                folium.Rectangle(
                    bounds=[[lat_c-lat_h, lon_c-lon_h],
                            [lat_c+lat_h, lon_c+lon_h]],
                    color=color, weight=1.5,
                    fill=True, fill_color=color, fill_opacity=0.5,
                    tooltip=tip,
                ).add_to(m)

        # Legend
        legend = """
        <div style="position:fixed;bottom:30px;left:30px;z-index:1000;
                    background:white;padding:10px;border-radius:8px;
                    border:1px solid #ccc;font-size:12px">
        <b>Zone Alert Level</b><br>
        <span style="background:#ef4444;padding:1px 8px;border-radius:3px;color:white">⚠️ WARNING</span><br>
        <span style="background:#f59e0b;padding:1px 8px;border-radius:3px;color:white">👁️ WATCH</span><br>
        <span style="background:#22c55e;padding:1px 8px;border-radius:3px;color:white">✅ NONE</span>
        </div>"""
        m.get_root().html.add_child(folium.Element(legend))
        st_folium(m, width=600, height=480)

    with col_table:
        st.markdown("**Alert Table**")
        show_df = alerts_df[["zone_id","state","alert_level","max_prob",
                              "api7_mean","rain1_mean","flagged_cells"]].copy()
        show_df = show_df.sort_values(["alert_level","max_prob"],
                                      ascending=[True, False])
        show_df["alert_level"] = show_df["alert_level"].map(
            lambda x: f"{ALERT_ICONS.get(x,'')} {x}"
        )
        show_df.columns = ["Zone","State","Alert","Max P","API-7 mm","Rain mm","Cells"]
        show_df["Max P"] = show_df["Max P"].round(3)
        show_df["API-7 mm"] = show_df["API-7 mm"].round(1)
        show_df["Rain mm"]  = show_df["Rain mm"].round(1)

        # Colour rows
        def colour_row(row):
            if "WARNING" in str(row["Alert"]):
                return ["background-color:#fef2f2"]*len(row)
            elif "WATCH" in str(row["Alert"]):
                return ["background-color:#fffbeb"]*len(row)
            return [""]*len(row)

        st.dataframe(
            show_df.style.apply(colour_row, axis=1),
            use_container_width=True, height=460
        )

    # ── Warning zone details ──────────────────────────────────────────────────
    warn_zones = alerts_df[alerts_df["alert_level"] == "WARNING"]
    if len(warn_zones) > 0:
        st.divider()
        st.subheader("⚠️ Warning Zone Details")
        for _, wz in warn_zones.iterrows():
            with st.expander(f"⚠️ {wz['zone_id']}  ({wz['state']})  — Max P = {wz['max_prob']:.3f}"):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Max P(landslide)", f"{wz['max_prob']:.3f}")
                c2.metric("Mean P",           f"{wz['mean_prob']:.3f}")
                c3.metric("API-7 zone mean",  f"{wz['api7_mean']:.1f} mm")
                c4.metric("Rain zone mean",   f"{wz['rain1_mean']:.1f} mm")
                st.markdown(f"**Flagged cells:** {int(wz['flagged_cells'])}  |  "
                            f"**Semi-zones analysed:** {int(wz.get('n_semi_zones',0))}")

    # ── Download ─────────────────────────────────────────────────────────────
    st.divider()
    csv = alerts_df.to_csv(index=False)
    st.download_button("⬇️ Download Alert CSV", csv,
                       f"zone_alerts_{alerts_date}.csv", "text/csv")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Hazard Map
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Hazard Map":
    st.title("🗺️ Full-Grid Hazard Map (80×80)")
    st.caption("Cell-level P(landslide) from RF / TabNet across the entire study region")

    if not GEOJSON_PATH.exists():
        st.warning("Hazard map not yet generated. Run `python run_pipeline.py` first.")
        st.stop()

    geojson  = load_geojson()
    features = geojson["features"]
    d        = features[0]["properties"].get("date","")
    st.subheader(f"Date: **{d[:4]}-{d[4:6]}-{d[6:]}**" if len(d)==8 else f"Date: {d}")

    col1, col2 = st.columns([2, 1])
    with col1:
        m = folium.Map(location=[24.0, 92.0], zoom_start=7, tiles="OpenStreetMap")
        for feat in features:
            p   = feat["properties"]
            lvl = p["hazard_level"]
            tip = (f"<b>{p['hazard_label']}</b><br>"
                   f"P: {p['hazard_prob']:.3f}<br>"
                   f"({p['lat']:.2f}°N, {p['lon']:.2f}°E)")
            if "daily_rain_mm" in p:
                tip += f"<br>Rain: {p['daily_rain_mm']:.1f} mm"
            folium.GeoJson(
                feat,
                style_function=lambda f, c=HAZARD_COLOURS[lvl]: {
                    "fillColor":c,"color":"none","fillOpacity":0.55
                },
                tooltip=tip,
            ).add_to(m)
        st_folium(m, width=680, height=500)

    with col2:
        st.markdown("**Hazard Levels**")
        for lvl, label in HAZARD_LABELS.items():
            c = HAZARD_COLOURS[lvl]
            st.markdown(
                f'<span style="background:{c};padding:2px 10px;border-radius:4px;'
                f'color:white;font-weight:600">L{lvl}: {label}</span>',
                unsafe_allow_html=True
            )
            st.write("")
        st.divider()
        probs  = [f["properties"]["hazard_prob"] for f in features]
        levels = [f["properties"]["hazard_level"] for f in features]
        counts = pd.Series(levels).value_counts().sort_index()
        level_df = pd.DataFrame({
            "Level": [HAZARD_LABELS[i] for i in counts.index],
            "Cells": counts.values,
        })
        fig = px.bar(level_df, x="Level", y="Cells",
                     color="Level",
                     color_discrete_map={v:HAZARD_COLOURS[k] for k,v in HAZARD_LABELS.items()},
                     height=260)
        fig.update_layout(showlegend=False, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig, use_container_width=True)
        st.metric("Max P(landslide)", f"{max(probs):.3f}")
        st.metric("Cells ≥ Moderate", sum(1 for l in levels if l >= 3))

    st.divider()
    if MAP_HTML.exists():
        with open(MAP_HTML,"rb") as f:
            st.download_button("⬇️ Download Interactive Map (HTML)", f,
                               "hazard_map.html","text/html")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Validation
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📊 Validation":
    st.title("📊 Model Validation")
    metrics = load_metrics()
    if not metrics:
        st.warning("No validation metrics found. Run the pipeline first.")
        st.stop()

    cols = st.columns(len(metrics))
    for col, m in zip(cols, metrics):
        with col:
            st.markdown(f"**{m['model']}**")
            st.metric("AUC",    f"{m['AUC']:.4f}")
            st.metric("PR-AUC", f"{m['PR_AUC']:.4f}")
            st.metric("POD",    f"{m['POD']:.4f}",
                      help="Probability of Detection = TP/(TP+FN)")
            st.metric("FAR",    f"{m['FAR']:.4f}",
                      help="False Alarm Ratio = FP/(TP+FP)")
            st.metric("CSI",    f"{m['CSI']:.4f}")
            st.metric("F1",     f"{m['F1']:.4f}")

    st.divider()
    for img_name, title in [("roc_curves.png","ROC Curves"),
                             ("confusion_random_forest.png","RF Confusion Matrix"),
                             ("confusion_tabnet.png","TabNet Confusion Matrix")]:
        img = PLOTS_DIR / img_name
        if img.exists():
            st.subheader(title)
            st.image(str(img), use_container_width=True)

    st.divider()
    st.subheader("Full Metrics Table")
    st.dataframe(pd.DataFrame(metrics)[
        ["model","AUC","PR_AUC","POD","FAR","CSI","F1","TP","FP","TN","FN"]
    ], use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Feature Analysis
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Feature Analysis":
    st.title("🔍 Feature Importance Analysis")
    rf_fi = load_rf_fi()
    tn_fi = load_tabnet_fi()

    if rf_fi is None and tn_fi is None:
        st.warning("No feature importances found. Run the pipeline first.")
        st.stop()

    tab_rf, tab_tn, tab_cmp = st.tabs(["Random Forest", "TabNet", "Comparison"])

    def fi_bar(df, title, color):
        top = df.head(15).sort_values("importance")
        fig = px.bar(top, x="importance", y="feature", orientation="h",
                     title=title, color_discrete_sequence=[color], height=430)
        fig.update_layout(yaxis_title="", margin=dict(l=0,r=0,t=40,b=0))
        return fig

    with tab_rf:
        if rf_fi is not None:
            st.plotly_chart(fi_bar(rf_fi, "Random Forest Features", "#3b82f6"),
                            use_container_width=True)
            st.dataframe(rf_fi, use_container_width=True)
        else:
            st.info("Not available.")

    with tab_tn:
        if tn_fi is not None:
            st.plotly_chart(fi_bar(tn_fi, "TabNet Features", "#f59e0b"),
                            use_container_width=True)
            st.dataframe(tn_fi, use_container_width=True)
        else:
            st.info("Not available.")

    with tab_cmp:
        if rf_fi is not None and tn_fi is not None:
            merged = (rf_fi.rename(columns={"importance":"RF"})
                      .merge(tn_fi.rename(columns={"importance":"TabNet"}),
                             on="feature", how="outer").fillna(0))
            merged = merged.sort_values("RF", ascending=False).head(15)
            fig = go.Figure([
                go.Bar(name="RF",     x=merged["feature"], y=merged["RF"],
                       marker_color="#3b82f6"),
                go.Bar(name="TabNet", x=merged["feature"], y=merged["TabNet"],
                       marker_color="#f59e0b"),
            ])
            fig.update_layout(barmode="group", height=430,
                              title="RF vs TabNet Feature Comparison",
                              xaxis_tickangle=-35)
            st.plotly_chart(fig, use_container_width=True)

    # Distribution
    if FM_PATH.exists():
        st.divider()
        st.subheader("Feature Distributions by Class")
        fm = pd.read_csv(FM_PATH)
        excl = {"label","source","date","year","month","grid_lat","grid_lon"}
        feat_cols = [c for c in fm.columns if c not in excl]
        sel = st.selectbox("Select feature", feat_cols)
        fig2 = px.histogram(
            fm, x=sel, color=fm["label"].map({0:"No Event",1:"Landslide"}),
            barmode="overlay", opacity=0.7, nbins=50,
            color_discrete_map={"No Event":"#6b7280","Landslide":"#ef4444"},
            title=f"Distribution of `{sel}`"
        )
        st.plotly_chart(fig2, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Data Quality
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📡 Data Quality":
    st.title("📡 Data Quality & Zone Thresholds")

    c1, c2, c3 = st.columns(3)
    cached = cached_imerg_dates()
    c1.metric("IMERG Days Cached", len(cached))
    c2.metric("Expected (2018–2023 JJAS)", 6*122)
    c3.metric("Cache Completeness", f"{min(len(cached)/(6*122)*100,100):.1f}%")

    if cached:
        st.subheader("IMERG Coverage")
        dts = pd.to_datetime(cached, format="%Y%m%d")
        cdf = pd.DataFrame({"year": dts.year, "month": dts.month, "n": 1})
        pivot = cdf.groupby(["year","month"])["n"].count().unstack(fill_value=0)
        fig = px.imshow(pivot, color_continuous_scale="Blues",
                        title="Days Cached per Month", aspect="auto")
        st.plotly_chart(fig, use_container_width=True)

    # Zone threshold table
    zs = load_zone_summary()
    if zs is not None:
        st.divider()
        st.subheader(f"Zone Threshold Table ({len(zs)} zones)")
        st.dataframe(zs, use_container_width=True)

    st.divider()
    st.subheader("Data Source Status")
    st.dataframe(pd.DataFrame([
        {"Source":"NASA IMERG Daily (OPeNDAP)", "Status":"✅ Verified",
         "Access":"EARTHDATA_TOKEN","Note":"732 requests for 6 seasons"},
        {"Source":"OpenTopography NASADEM",     "Status":"✅ Verified",
         "Access":"OPENTOPOGRAPHY_API_KEY","Note":"1 request, cached as GeoTIFF"},
        {"Source":"NASA Global Landslide Catalog","Status":"✅ Public",
         "Access":"None","Note":"Auto-downloaded, ~10k events"},
        {"Source":"NSEDR Events",               "Status":"⚠️ Optional",
         "Access":"data_files/nsedr_events.csv","Note":"Add CSV for better labels"},
        {"Source":"Atlas Bharat AWS",           "Status":"⚠️ Pending",
         "Access":"data_files/atlas_bharat_stations.csv","Note":"Bias correction"},
        {"Source":"NER Radar / Cherrapunjee",   "Status":"❌ Phase 2","Access":"—","Note":""},
        {"Source":"IMD AWS/ARG",                "Status":"❌ Phase 2","Access":"—","Note":""},
    ]), use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 6 — System Info
# ═════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ System Info":
    st.title("ℹ️ System Architecture")

    st.subheader("Primary Workflow — Hierarchical Zone → Semi-Zone")
    st.code("""
WHOLE STATE (NE India, 8 states)
  └── ZoneManager.define_zones()
        → ~48 zones (5–6 per state)

ZONE RAINFALL THRESHOLDS (historical IMERG + GLC/NSEDR events)
  └── Per-zone T_api7, T_rain1 fitted from training years

CURRENT RAIN (IMERG Daily + Atlas Bharat bias correction)
  └── API-7, R1, SSP computed per zone

ZONE SCREENING
  ├── Normal → NO ESCALATION
  └── Anomalous (z > 2) OR EA threshold exceeded → FLAGGED
        │
        └── SEMI-ZONE ANALYSIS (4×4 grid blocks, ~16 cells)
              ├── Static susceptibility (slope 40% + TWI 25% + curv 15% + prev LS 20%)
              └── ML Trigger (TabNet primary / RF baseline)
                    ├── WATCH   (combined score 0.40–0.65)
                    └── WARNING (combined score > 0.65)
""", language=None)

    st.subheader("Zone Design")
    st.markdown("""
| Parameter | Value |
|---|---|
| Zone definition | 5–6 geographic sub-zones per NE state |
| Total zones | ~48 across 8 states |
| Semi-zone size | 4×4 grid cells (0.4°×0.4° ≈ 44×44 km) |
| Threshold fitting | Per-zone EA threshold from training events (percentile 10) |
| Fallback threshold | P75 climatological rainfall (if < 3 events in zone) |
| Alert levels | WARNING (≥0.65), WATCH (0.40–0.65), NONE (<0.40) |
| Susceptibility weights | Slope 40%, TWI 25%, Curvature 15%, Prev LS 20% |
""")

    st.subheader("Phase 2 Roadmap")
    st.markdown("""
- [ ] Replace approximate state bboxes with Survey of India district shapefiles
- [ ] Atlas Bharat real-time feeds → live bias correction
- [ ] NER Radar (Cherrapunjee) → sub-hourly intensity features
- [ ] ConvLSTM / Temporal Fusion Transformer as Stage 2 model
- [ ] Uncertainty quantification (quantile regression)
- [ ] REST API (/api/zone-alerts, /api/hazard-nowcast)
- [ ] 6h / 24h / 72h multi-horizon outlook
- [ ] SMS / push alert integration per flagged district
""")

    import sys, torch
    st.subheader("Environment")
    st.code(
        f"Python {sys.version.split()[0]}\n"
        f"PyTorch {torch.__version__}\n"
        f"CUDA: {torch.cuda.is_available()}\n"
        f"Output dir: {OUTPUT_DIR.resolve()}"
    )
