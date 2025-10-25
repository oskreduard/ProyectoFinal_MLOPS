from pathlib import Path
import os, pandas as pd, mlflow, mlflow.sklearn

EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "ProyectoFinal_MLOPS_Obesidad")
DATA_PATH = os.getenv("DATA_PATH", str((Path(__file__).resolve().parent / "data" / "ObesityDataSet_raw_and_data_sinthetic.csv").resolve()))
TARGET = os.getenv("TARGET", "NObeyesdad")

repo_root = Path(__file__).resolve().parent
store_dir = repo_root / "mlruns_store"
mlflow.set_tracking_uri(store_dir.resolve().as_uri())

exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
assert exp is not None, f"No existe experimento '{EXPERIMENT_NAME}'. Corre train.py primero."

runs = mlflow.search_runs(experiment_ids=[exp.experiment_id], order_by=["start_time DESC"])
runs = runs[runs["status"] == "FINISHED"]
assert not runs.empty, "No hay runs FINISHED."

run_id = runs.iloc[0]["run_id"]
print(f"[validate] Usando run_id: {run_id}")

model_uri = f"runs:/{run_id}/model"
model = mlflow.sklearn.load_model(model_uri)
print(f"[validate] Modelo cargado desde {model_uri}")

df = pd.read_csv(DATA_PATH)
X = df.drop(columns=[TARGET])
sample = X.sample(5, random_state=7)
pred = model.predict(sample)

out = sample.copy()
out["pred"] = pred
print("\n[validate] Predicciones de ejemplo:")
print(out.head().to_string(index=False))