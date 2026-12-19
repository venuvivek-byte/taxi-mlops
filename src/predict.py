import mlflow
import mlflow.sklearn
import yaml

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)
mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])

model_uri = f"models:/{cfg['mlflow']['model_name']}@champion"
model = mlflow.sklearn.load_model(model_uri)

ride = {"PU_DO": "161_236", "trip_distance": 2.5}
print(f"Using: {model_uri}")
print(f"Predicted duration: {model.predict([ride])[0]:.1f} minutes")