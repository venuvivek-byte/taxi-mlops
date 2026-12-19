def add_features(df):
    df = df.copy()
    df["PU_DO"] = df["PULocationID"].astype(str) + "_" + df["DOLocationID"].astype(str)
    return df

def to_dicts(df, categorical, numerical):
    return df[categorical + numerical].to_dict(orient="records")