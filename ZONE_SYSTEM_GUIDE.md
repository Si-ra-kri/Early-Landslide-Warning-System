# Zone system

The original pipeline uses 0.1-degree grid cells, then screens each state zone and escalates only flagged areas to semi-zone model inference. Run it with:

```powershell
python run_pipeline_zones.py
```

The resulting `outputs/zone_alerts_YYYYMMDD.csv` retains the original `NONE`, `WATCH`, and `WARNING` field and adds `alert_level_name`, `alert_score`, and `message` for the operational five-level taxonomy: GREEN, YELLOW, ORANGE, RED, and DARK_RED.

For a precise district overlay, put a WGS84 GeoJSON file at `data_files/nein_districts.geojson`. It should have geometry and preferably `district`/`state` columns (common `NAME_1`/`NAME_2` fields are normalized automatically). Without it, district analysis explicitly falls back to approximate state bounding boxes suitable only for demonstrations.
