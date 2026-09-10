"""Resumable download of the CGLS-LC100 2019 discrete classification tif.

Zenodo is gateway-flaky (504/403 under load); this keeps retrying with a
browser UA, alternating endpoint variants and Range-resume until the file is
complete or it gives up after MAX_ATTEMPTS.  Safe to Ctrl-C and relaunch —
existing bytes are resumed, never re-downloaded.
"""
import os
import time
import urllib.request

FILE = "PROBAV_LC100_global_v3.0.1_2019-nrt_Discrete-Classification-map_EPSG-4326.tif"
DEST = os.path.join("cache", "lulc", "cgls_2019_classification.tif")
TARGET_BYTES = 1794 * 1024 * 1024          # ~1.7 GB (rounds up from tile files)
MAX_ATTEMPTS = 180                          # ~2–3 h of retrying at worst case
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
ENDPOINTS = [
    f"https://zenodo.org/records/3939050/files/{FILE}?download=1",
    f"https://zenodo.org/record/3939050/files/{FILE}?download=1",
    f"https://zenodo.org/api/records/3939050/files/{FILE}?download=1",
]


def attempt(url: str, size: int) -> bool:
    req = urllib.request.Request(url, headers={
        "User-Agent": UA,
        "Range": f"bytes={size}-",
        "Accept-Encoding": "identity",
    })
    with urllib.request.urlopen(req, timeout=120) as resp, open(
            DEST, "ab" if size else "wb") as fh:
        done = size
        while True:
            chunk = resp.read(2 * 1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            print(f"{done / 1e6:7.1f} MB", flush=True)
            if done >= TARGET_BYTES:
                return True
    return os.path.getsize(DEST) >= TARGET_BYTES


def main() -> int:
    os.makedirs(os.path.dirname(DEST) or ".", exist_ok=True)
    size = os.path.getsize(DEST) if os.path.exists(DEST) else 0
    wait = 30
    for i in range(MAX_ATTEMPTS):
        if size >= TARGET_BYTES:
            print(f"DONE {size} bytes", flush=True)
            return 0
        url = ENDPOINTS[i % len(ENDPOINTS)]
        try:
            if attempt(url, size):
                print(f"DONE {size} bytes", flush=True)
                return 0
        except urllib.error.HTTPError as e:
            if e.code == 416:                      # range past EOF → complete
                print(f"DONE at {size} (416)", flush=True)
                return 0
            print(f"attempt {i + 1}: {url.split('/')[2]} HTTP {e.code} "
                  f"({size / 1e6:.0f} MB) wait {wait}s", flush=True)
        except Exception as e:
            print(f"attempt {i + 1}: {type(e).__name__} "
                  f"({size / 1e6:.0f} MB) wait {wait}s", flush=True)
        time.sleep(wait)
        wait = min(wait * 1.2, 90)
        size = os.path.getsize(DEST) if os.path.exists(DEST) else 0
    print("GAVE UP after", MAX_ATTEMPTS, "attempts", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())