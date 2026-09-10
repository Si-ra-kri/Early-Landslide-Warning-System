"""Fetch CGLS-LC100 v3.1.2 epoch 2019 (global COG) from the Copernicus Data
Space and clip the Arunachal window — WITHOUT downloading the whole 45 GB file.

Flow:
  1. OAuth token from the Copernicus identity provider (CDSE_USER/CDSE_PASS).
  2. Find product PROBAV_LC100_global_v3.1.2_2019_cog in the OData catalogue.
  3. Locate the COG payload file (Nodes/Paths/Downloads walk).
  4. Open it remotely with GDAL+rasterio (range requests only) and clip the
     state bbox the same way prepare_geology does — byte-range reads only.

Requires:  CDSE_USER / CDSE_PASS in the repo .env
           (register at https://dataspace.copernicus.eu/registration)
"""
import json
import sys
import urllib.parse
import urllib.request

from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_env(path: Path):
    env = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def get_token(user: str, pw: str) -> str:
    data = urllib.parse.urlencode({
        "grant_type": "password",
        "username": user,
        "password": pw,
        "client_id": "cdse-public",
    }).encode()
    req = urllib.request.Request(
        "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token",
        data=data, headers={"Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["access_token"]


def odata_get(url: str, token: str):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=90) as r:
        d = json.load(r)
    return d.get("value", d.get("result", []))


def find_product_id(token: str) -> str:
    q = urllib.parse.quote("Name eq 'PROBAV_LC100_global_v3.1.2_2019_cog'")
    d = odata_get(
        f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products?$filter={q}"
        + "&$select=Id,Name,ContentLength", token)
    for p in d:
        print("  product:", p["Name"], round(p["ContentLength"] / 1e9, 1), "GB "
              f"({p['Id']})")
        return p["Id"]
    raise RuntimeError("product not found")


def find_tif_path(token: str, product_id: str) -> tuple[str, str, str]:
    base = (f"https://download.dataspace.copernicus.eu/odata/v1/"
            f"Products({product_id})")
    root = odata_get(f"{base}/Nodes", token)
    hits = []

    def walk(node, depth=0):
        name = node.get("Name") or ""
        mime = (node.get("@odata.mediaContentType") or "")
        if "tiff" in mime.lower() or name.lower().endswith((".tif", ".tiff")):
            hits.append((node["Id"], name))
            return
        for child in odata_get(f"{base}/Nodes({node['Id']})/Nodes", token):
            walk(child, depth + 1)

    for node in root:
        walk(node)
    for nid, name in hits:
        print("  tif:", nid, "|", name, flush=True)
    if not hits:
        raise RuntimeError("no .tif child found")
    target = [h for h in hits if "Discrete-Classification-map" in h[1]] or hits
    return target[0][0], target[0][1]


def stream_url(product_id, node_id):
    return (f"https://download.dataspace.copernicus.eu/odata/v1/"
            f"Products({product_id})/Nodes('{node_id}')/$value")


def main():
    env = _load_env(ROOT / ".env")
    user = env.get("CDSE_USER", "")
    pw = env.get("CDSE_PASS", "")
    if not user or not pw:
        print("ERROR: set CDSE_USER / CDSE_PASS in .env first")
        return 1

    print("== token ==", flush=True)
    token = get_token(user, pw)
    print("  ok (token len", len(token), ")", flush=True)
    print("== catalogue ==", flush=True)
    pid = find_product_id(token)
    print("== payload nodes ==", flush=True)
    nid, fname = find_tif_path(token, pid)
    url = stream_url(pid, nid)
    print("  remote tif:", url, flush=True)

    import os
    os.environ["CDSE_STREAM_URL"] = url
    os.environ["CDSE_STREAM_TOKEN"] = token
    print("URL+TOKEN env set for GDAL/rasterio step.", flush=True)
    print("NEXT: python data/prep_phase1b.py lulc_cdse", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())