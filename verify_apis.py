"""Offline-safe credential and cache readiness check."""
from config import CACHE_DEM, CACHE_IMERG, EARTHDATA_TOKEN, OPENTOPOGRAPHY_API_KEY

print("EARTHDATA_TOKEN:", "configured" if EARTHDATA_TOKEN else "missing")
print("OPENTOPOGRAPHY_API_KEY:", "configured" if OPENTOPOGRAPHY_API_KEY else "missing")
print("IMERG cached days:", len(list(CACHE_IMERG.glob("*.npy"))))
print("DEM cached:", (CACHE_DEM / "nasadem_ne_india_0p1deg.tif").exists())
