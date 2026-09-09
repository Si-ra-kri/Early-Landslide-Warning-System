"""Fast Streamlit launcher for the production-style dashboard.

The dashboard is deliberately kept in ``app.py`` so the normal and demo
experiences cannot drift.  Caches there ensure model/output reads are reused.
"""
from app import *  # noqa: F401,F403 - Streamlit executes the shared UI module.
