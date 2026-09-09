# Local-server deployment

Install dependencies, create `.env` with the two required NASA keys, and make
sure `data_files/nein_districts.geojson` has been supplied for district-grade
operation. Run the pipeline once, then start services:

```powershell
python run_pipeline_zones.py
uvicorn api_server:app --host 0.0.0.0 --port 8000
streamlit run app_demo.py --server.address 0.0.0.0
```

Use `scheduler.setup_scheduler()` only in a long-running local process. Keep
the API behind the institution's reverse proxy and authentication controls; it
is a read-only output service, not an emergency-notification authority.
