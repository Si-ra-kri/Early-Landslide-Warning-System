"""Fetch Zenodo record metadata (retrying) and print direct file download links.

Zenodo's API can 504 under load; S3-backed direct links avoid the gateway.
"""
import json
import sys
import time
import urllib.request

RECORD = "https://zenodo.org/api/records/3939050"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def get_record(tries=25, backoff=15):
    for i in range(tries):
        req = urllib.request.Request(RECORD, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            print(f"HTTPError {e.code} (attempt {i + 1})", flush=True)
            if e.code in (200, 400, 403, 404):
                raise
        except Exception as e:
            print(f"{type(e).__name__}: {e} (attempt {i + 1})", flush=True)
        time.sleep(backoff)
    raise RuntimeError("record fetch failed after retries")


if __name__ == "__main__":
    rec = get_record()
    out = {"record": rec.get("doi"), "links": {}}
    for f in rec.get("files", []):
        if f["key"].endswith("Discrete-Classification-map_EPSG-4326.tif"):
            out["links"] = f["links"]
            out["size"] = f["size"]
            out["checksum"] = f.get("checksum")
            break
    print(json.dumps(out, indent=2))