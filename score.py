import argparse, json
from pathlib import Path
import os, pandas as pd, mlflow, mlflow.sklearn

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="_distutils_hack")
warnings.filterwarnings("ignore", category=UserWarning, module="setuptools")


EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME","ProyectoFinal_MLOPS_Obesidad")
TARGET = os.getenv("TARGET","NObeyesdad")

repo_root = Path(__file__).resolve().parent
store_dir = repo_root / "mlruns_store"
mlflow.set_tracking_uri(store_dir.resolve().as_uri())

def load_latest_model():
    exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    assert exp is not None, f"No existe experimento '{EXPERIMENT_NAME}'."
    runs = mlflow.search_runs(experiment_ids=[exp.experiment_id], order_by=["start_time DESC"])
    runs = runs[runs["status"]=="FINISHED"]
    assert not runs.empty, "No hay runs FINISHED."
    run_id = runs.iloc[0]["run_id"]
    uri = f"runs:/{run_id}/model"
    model = mlflow.sklearn.load_model(uri)
    return model, run_id

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, help="Ruta CSV con registros SIN columna objetivo")
    ap.add_argument("--json", type=str, help="Cadena JSON con lista de registros")
    ap.add_argument("--output", type=str, help="Ruta CSV de salida de predicciones", default="preds.csv")
    args = ap.parse_args()

    model, run_id = load_latest_model()
    if args.input:
        df = pd.read_csv(args.input)
    elif args.json:
        df = pd.DataFrame(json.loads(args.json))
    else:
        raise SystemExit("Debes pasar --input <csv> o --json '<lista json>'")

    preds = model.predict(df)
    out = df.copy(); out["pred"] = preds
    out.to_csv(args.output, index=False)
    print(f"[score] Run usado: {run_id}")
    print(f"[score] Guardado en: {args.output}")
    print(out.head().to_string(index=False))

if __name__ == "__main__":
    main()
