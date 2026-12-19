import urllib.request
from pathlib import Path
import pandas as pd

BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
REQUIRED_COLUMNS = [
    "tpep_pickup_datetime", "tpep_dropoff_datetime",
    "PULocationID", "DOLocationID", "trip_distance",
]

def download_month(month, data_dir="data"):
    path = Path(data_dir) / f"yellow_tripdata_{month}.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {path.name} ...")
        urllib.request.urlretrieve(f"{BASE_URL}/{path.name}", path)
    return path

def validate(df):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if len(df) < 100_000:
        raise ValueError(f"Too few rows ({len(df)}). Data looks incomplete.")

def load_and_clean(path, min_duration, max_duration):
    df = pd.read_parquet(path)
    validate(df)

    df["duration"] = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60

    df = df[(df["duration"] >= min_duration) & (df["duration"] <= max_duration)]
    df = df.dropna(subset=["PULocationID", "DOLocationID", "trip_distance"])
    return df