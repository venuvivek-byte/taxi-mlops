import json
import shutil
from importlib.metadata import version
from pathlib import Path

import mlflow
import mlflow.sklearn
import yaml
from mlflow import MlflowClient

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)
mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
name = cfg["mlflow"]["model_name"]

# 1. Get the champion from the registry
mv = MlflowClient().get_model_version_by_alias(name, "champion")
model = mlflow.sklearn.load_model(f"models:/{name}@champion")

# 2. Save it to a clean folder
out = Path("serving_model")
if out.exists():
    shutil.rmtree(out)
mlflow.sklearn.save_model(model, str(out))

# 3. Save info the API needs: which version, which features
info = {
    "model_name": name,
    "version": mv.version,
    "rmse": mv.tags.get("rmse"),
    "categorical": cfg["features"]["categorical"],
    "numerical": cfg["features"]["numerical"],
}
(out / "model_info.json").write_text(json.dumps(info, indent=2))

# 4. Write the exact package versions the API needs
pkgs = ["mlflow", "scikit-learn", "pandas", "fastapi", "uvicorn"]
Path("requirements-serve.txt").write_text(
    "\n".join(f"{p}=={version(p)}" for p in pkgs) + "\n"
)

print(f"Exported {name} version {mv.version} to {out}/")