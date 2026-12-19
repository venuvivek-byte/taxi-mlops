import urllib.request
from pathlib import Path

BASE = "https://d37ci6vzurychx.cloudfront.net/trip-data"
Path("data").mkdir(exist_ok=True)

for month in ["2024-01", "2024-02"]:
    file = f"yellow_tripdata_{month}.parquet"
    out = Path("data") / file
    if not out.exists():
        print("Downloading", file)
        urllib.request.urlretrieve(f"{BASE}/{file}", out)
    print("Ready:", out)