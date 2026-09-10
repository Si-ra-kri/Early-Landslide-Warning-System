# Local demo

The repository already contains the cached IMERG rainfall grid, the final
737-zone partition and the Phase 2C scenario data bundle, so no NASA API
credentials or network access are needed for the demonstration.

Run the React frontend:

```powershell
.\demo.ps1
```

Or run the commands separately:

```powershell
# 1) (re)build the scenario data bundle for the frontend (optional, data already present)
python build_scenario_data.py

# 2) launch the NER-LAMP React frontend
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 and use the "Map & zones" / scenario controls.
The interactive NER-LAMP experience reads everything from
`frontend/public/data/scenario_zones.geojson` and `scenario_meta.json`
(zones, regimes, susceptibility, thresholds-free severity bands, timeline,
credibility text) and runs entirely offline.