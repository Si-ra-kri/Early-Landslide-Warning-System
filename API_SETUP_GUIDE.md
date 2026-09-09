# Data-source setup

1. Run `python setup_apis.py` to create `.env` from the template.
2. Add `EARTHDATA_TOKEN` for NASA IMERG and `OPENTOPOGRAPHY_API_KEY` for NASADEM.
3. Run `python verify_apis.py` to confirm that credentials and caches are visible to the project.

Bharat Atlas and MOSDAC are optional. Keep their flags disabled until authorized station/FTP data is available; the pipeline continues with IMERG-only rainfall.
