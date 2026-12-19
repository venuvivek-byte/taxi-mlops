import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
client = MlflowClient()
MODEL_NAME = cfg["mlflow"]["model_name"]
MAX_RMSE = cfg["registry"]["max_rmse"]

# 1. Find the best run (lowest RMSE) that has a proper MLflow model
exp = client.get_experiment_by_name(cfg["mlflow"]["experiment_name"])
runs = client.search_runs([exp.experiment_id], order_by=["metrics.rmse ASC"])
runs = [r for r in runs if "model_uri" in r.data.tags]
if not runs:
    raise SystemExit("No runs with a logged model. Run train.py first.")

best = runs[0]
best_rmse = best.data.metrics["rmse"]
print(f"Best run: {best.info.run_name} | RMSE {best_rmse:.2f}")

# 2. Quality gate
if best_rmse > MAX_RMSE:
    raise SystemExit(f"REJECTED: RMSE {best_rmse:.2f} is worse than the limit {MAX_RMSE}")

# 3. Compare with the current champion (if there is one)
try:
    champ = client.get_model_version_by_alias(MODEL_NAME, "champion")
    champ_rmse = float(champ.tags["rmse"])
    print(f"Current champion: version {champ.version} | RMSE {champ_rmse:.2f}")
    if champ.tags.get("run_id") == best.info.run_id:
        raise SystemExit("This model is already the champion. Nothing to do.")
    if best_rmse >= champ_rmse:
        raise SystemExit("Not better than the current champion. Keeping the champion.")
except MlflowException:
    print("No champion yet. This will be the first one.")

# 4. Register a new version and promote it
mv = mlflow.register_model(best.data.tags["model_uri"], MODEL_NAME)
client.set_model_version_tag(MODEL_NAME, mv.version, "rmse", f"{best_rmse:.4f}")
client.set_model_version_tag(MODEL_NAME, mv.version, "run_id", best.info.run_id)
client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
print(f"PROMOTED: {MODEL_NAME} version {mv.version} is now 'champion'")