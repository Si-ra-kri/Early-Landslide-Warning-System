"""Create a local .env from the checked-in template without displaying secrets."""
from pathlib import Path

root = Path(__file__).parent
target = root / ".env"
template = root / ".env.example"
if target.exists():
    print(".env already exists; no changes made.")
else:
    target.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
    print("Created .env. Add your Earthdata and OpenTopography keys before live ingestion.")
