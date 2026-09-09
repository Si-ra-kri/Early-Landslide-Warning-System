# Local demo

The repository already contains an IMERG cache and resampled DEM cache, so a
live API credential is not needed for a cached presentation.

```powershell
.\demo.ps1
```

Or run the commands separately:

```powershell
python run_pipeline_zones.py --skip-download --no-tabnet
streamlit run app_demo.py
```

The dashboard reads the newest `outputs/zone_alerts_*.csv`; its main alert
table is the appropriate stakeholder view. The map and HTML report are also
written to `outputs/zone_hazard_map.html` and `outputs/zone_summary_report.html`.
