# Local alert API

Run the API after generating alerts:

```powershell
python run_pipeline_zones.py --skip-download
uvicorn api_server:app --host 127.0.0.1 --port 8000
```

- `GET /health` reports whether an alert CSV is available.
- `GET /api/zone-alerts` returns the latest alerts.
- `GET /api/zone-alerts?state=Assam` filters by state.
- `GET /metrics` exposes Prometheus-compatible request metrics.

The service only reads generated output; it never triggers model training or data downloads from an HTTP request.
