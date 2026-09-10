# Local-server deployment

Install dependencies, create `.env` with the two required NASA keys, and make
sure `data_files/nein_districts.geojson` has been supplied for district-grade
operation. Run the pipeline once, then build and serve the React frontend:

```powershell
python run_pipeline_zones.py
uvicorn api_server:app --host 0.0.0.0 --port 8000
cd frontend
npm install
npm run build        # production bundle in frontend/dist
npm run preview -- --host 0.0.0.0   # static server on http://localhost:4173
```

For a production host, serve `frontend/dist` with any static server (e.g.
`npx serve frontend/dist -l 5173`) behind the institution's reverse proxy.

Use `scheduler.setup_scheduler()` only in a long-running local process. Keep
the API behind the institution's reverse proxy and authentication controls; it
is a read-only output service, not an emergency-notification authority.