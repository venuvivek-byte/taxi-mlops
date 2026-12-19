import pandas as pd

df = pd.read_parquet("data/yellow_tripdata_2024-01.parquet")
print(df.shape)
print(df.columns.tolist())

# Our target: ride duration in minutes
df["duration"] = (df.tpep_dropoff_datetime - df.tpep_pickup_datetime).dt.total_seconds() / 60
print(df["duration"].describe())