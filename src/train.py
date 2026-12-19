import argparse
import time

import mlflow
import mlflow.sklearn                                  # NEW
import yaml
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import Pipeline                  # NEW

from data import download_month, load_and_clean
from features import add_features, to_dicts


def build_model(model_cfg):
    if model_cfg["type"] == "linear_regression":
        return LinearRegression()
    if model_cfg["type"] == "ridge":
        return Ridge(alpha=model_cfg["alpha"])
    raise ValueError(f"Unknown model type: {model_cfg['type']}")


def run(cfg):
    d, feat, m = cfg["data"], cfg["features"], cfg["model"]

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name=m["type"]):
        params = {
            "train_month": d["train_month"],
            "val_month": d["val_month"],
            "min_duration": d["min_duration"],
            "max_duration": d["max_duration"],
            "features": ",".join(feat["categorical"] + feat["numerical"]),
            "model_type": m["type"],
        }
        if m["type"] == "ridge":
            params["alpha"] = m["alpha"]
        mlflow.log_params(params)

        # 1. Data
        train_df = load_and_clean(download_month(d["train_month"]), d["min_duration"], d["max_duration"])
        val_df   = load_and_clean(download_month(d["val_month"]),   d["min_duration"], d["max_duration"])

        # 2. Features
        train_df, val_df = add_features(train_df), add_features(val_df)
        train_dicts = to_dicts(train_df, feat["categorical"], feat["numerical"])
        val_dicts   = to_dicts(val_df,   feat["categorical"], feat["numerical"])
        y_train, y_val = train_df["duration"].values, val_df["duration"].values

        # 3. Train: encoder + model packed into ONE pipeline        # NEW
        pipeline = Pipeline([
            ("dv", DictVectorizer()),
            ("model", build_model(m)),
        ])
        start = time.time()
        pipeline.fit(train_dicts, y_train)
        train_seconds = time.time() - start

        # 4. Evaluate
        rmse = root_mean_squared_error(y_val, pipeline.predict(val_dicts))
        print(f"[{m['type']}] Validation RMSE: {rmse:.2f} minutes")
        mlflow.log_metrics({
            "rmse": rmse,
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "train_seconds": train_seconds,
        })

        # 5. Log the model in MLflow's standard format               # NEW
        model_info = mlflow.sklearn.log_model(sk_model=pipeline, name="model")
        mlflow.set_tag("model_uri", model_info.model_uri)            # NEW: remember where it is
        mlflow.log_dict(cfg, "config.yaml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model-type")
    parser.add_argument("--alpha", type=float)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.model_type:
        cfg["model"]["type"] = args.model_type
    if args.alpha is not None:
        cfg["model"]["alpha"] = args.alpha

    run(cfg)