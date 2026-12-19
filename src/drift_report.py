import argparse
import json

import mlflow.sklearn
import yaml
from evidently import Report
from evidently.presets import DataDriftPreset

from monitor import predict, prepare

COLUMNS = ["trip_distance", "PULocationID", "DOLocationID", "duration", "prediction"]

parser = argparse.ArgumentParser()
parser.add_argument("--month", required=True)
parser.add_argument("--simulate-bug", action="store_true")
args = parser.parse_args()

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)
model = mlflow.sklearn.load_model("serving_model")
with open("serving_model/model_info.json") as f:
    info = json.load(f)

ref = prepare(cfg["data"]["train_month"], cfg["data"]).sample(50_000, random_state=1)
cur = prepare(args.month, cfg["data"], simulate_bug=args.simulate_bug).sample(50_000, random_state=1)
ref["prediction"] = predict(model, ref, info)
cur["prediction"] = predict(model, cur, info)

report = Report([DataDriftPreset()])
result = report.run(reference_data=ref[COLUMNS], current_data=cur[COLUMNS])

out = f"monitoring/drift_{args.month}{'_bug' if args.simulate_bug else ''}.html"
result.save_html(out)
print(f"Saved {out}. Open it in your browser.")