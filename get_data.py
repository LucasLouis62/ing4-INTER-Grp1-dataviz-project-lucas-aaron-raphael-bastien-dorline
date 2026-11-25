"""Download the Olist orders used by the app into data/.

Run once: uv run python get_data.py
"""
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://raw.githubusercontent.com/DataScientist-fr/datasets/main/olist_commandes.csv.gz"
DATA_DIR = Path(__file__).parent / "data"
TARGET = DATA_DIR / "olist_commandes.csv.gz"

DATA_DIR.mkdir(exist_ok=True)
if TARGET.exists():
    print(f"Already there: {TARGET}")
else:
    print(f"Downloading {URL} ...")
    urlretrieve(URL, TARGET)
    print(f"Saved {TARGET} ({TARGET.stat().st_size / 1e6:.1f} MB)")
