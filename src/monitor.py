import argparse
import json
from pathlib import Path

import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import root_mean_squared_error

from data import download_month, load_and_clean
from features import add_features, to_dicts

SAMPLE_SIZE = 300_000


def psi(reference, current, bins=10):
    """Population Stability Index: how much a distribution has moved."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    ref_pct = np.histogram(reference, edges)[0] / len(reference)
    cur_pct = np.histogram(current, edges)[0] / len(current)
    ref_pct = np.clip(ref_pct, 1e-6, None)
    cur_pct = np.clip(cur_pct, 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def prepare(month, data_cfg, simulate_bug=False):
    df = load_and_clean(download_month(month), data_cfg["min_duration"], data_cfg["max_duration"])
    df = df.sample(n=min(SAMPLE_SIZE, len(df)), random_state=42)
    if simulate_bug:
        df["trip_distance"] = df["trip_distance"] * 1.6   # pretend miles became kilometres
    return add_features(df)


def predict(model, df, info):
    X = to_dicts(df, info["categorical"], info["numerical"])
    return np.clip(model.predict(X), 1.0, 60.0)            # same guardrail as the API


def main(simulate_bug):
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    d, mon = cfg["data"], cfg["monitoring"]

    # The model that is in production right now
    model = mlflow.sklearn.load_model("serving_model")
    with open("serving_model/model_info.json") as f:
        info = json.load(f)
    baseline_rmse = float(info["rmse"])
    known_routes = set(model.named_steps["dv"].vocabulary_)

    # Reference = what the model was trained on
    ref = prepare(d["train_month"], d)
    ref_pred = predict(model, ref, info)

    rows = []
    for i, month in enumerate(mon["months"]):
        bug = simulate_bug and i == len(mon["months"]) - 1
        cur = prepare(month, d, simulate_bug=bug)
        pred = predict(model, cur, info)

        row = {
            "month": month + (" (bug)" if bug else ""),
            "rmse": round(root_mean_squared_error(cur["duration"], pred), 2),
            "psi_distance": round(psi(ref["trip_distance"].values, cur["trip_distance"].values), 3),
            "psi_prediction": round(psi(ref_pred, pred), 3),
            "unseen_routes_%": round(100 * (~("PU_DO=" + cur["PU_DO"]).isin(known_routes)).mean(), 2),
        }

        alerts = []
        if row["rmse"] > baseline_rmse * mon["rmse_tolerance"]:
            alerts.append("ACCURACY DROP")
        if row["psi_distance"] > mon["psi_alert"]:
            alerts.append("DATA DRIFT")
        if row["psi_prediction"] > mon["psi_alert"]:
            alerts.append("PREDICTION DRIFT")
        row["status"] = "ALERT: " + ", ".join(alerts) if alerts else "OK"

        rows.append(row)
        print(f"Checked {row['month']}: {row['status']}")

    report = pd.DataFrame(rows)
    print(f"\nModel version {info['version']} | baseline RMSE {baseline_rmse:.2f}\n")
    print(report.to_string(index=False))

    Path("monitoring").mkdir(exist_ok=True)
    report.to_csv("monitoring/report.csv", index=False)

    if report["status"].str.startswith("ALERT").any():
        print("\n🚨 Retraining recommended.")
    else:
        print("\n✅ Model is healthy.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-bug", action="store_true")
    main(parser.parse_args().simulate_bug)