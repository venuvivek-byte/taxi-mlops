import json

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from features import add_features, to_dicts   # SAME feature code as training

MODEL_DIR = "serving_model"

# Load once at startup, not on every request
model = mlflow.sklearn.load_model(MODEL_DIR)
with open(f"{MODEL_DIR}/model_info.json") as f:
    info = json.load(f)


class Ride(BaseModel):
    PULocationID: int = Field(..., ge=1, le=265)
    DOLocationID: int = Field(..., ge=1, le=265)
    trip_distance: float = Field(..., gt=0, le=200)


app = FastAPI(title="Taxi duration API")


@app.get("/health")
def health():
    return {"status": "ok", "model_version": info["version"]}


@app.post("/predict")
def predict(ride: Ride):
    df = pd.DataFrame([ride.model_dump()])
    df = add_features(df)
    X = to_dicts(df, info["categorical"], info["numerical"])
    prediction = float(model.predict(X)[0])
    prediction = min(max(prediction, 1.0), 60.0)
    return {
        "duration_minutes": round(prediction, 2),
        "model_version": info["version"],
    }