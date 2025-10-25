from pathlib import Path
import os, sys, traceback, numpy as np, pandas as pd
import mlflow, mlflow.sklearn
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from mlflow.models import infer_signature

repo_root = Path(__file__).resolve().parent
# === MISMO backend/artifacts que dejaste en el ajuste final ===
store_dir = repo_root / "mlruns_store"; store_dir.mkdir(parents=True, exist_ok=True)
artifacts_dir = repo_root / "mlartifacts"; artifacts_dir.mkdir(parents=True, exist_ok=True)
mlflow.set_tracking_uri(store_dir.resolve().as_uri())
artifact_location = artifacts_dir.resolve().as_uri()

EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME","ProyectoFinal_MLOPS_Obesidad")
DATA_PATH = os.getenv("DATA_PATH", str((repo_root / "data" / "ObesityDataSet_raw_and_data_sinthetic.csv").resolve()))
TARGET = os.getenv("TARGET","NObeyesdad")

# get-or-create
exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
if exp is None:
    experiment_id = mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=artifact_location)
else:
    experiment_id = exp.experiment_id

# datos
df = pd.read_csv(DATA_PATH).drop_duplicates().dropna(subset=[TARGET]).reset_index(drop=True)
for c in df.select_dtypes(include=["object"]).columns:
    if c != TARGET: df[c] = df[c].astype("category")
X = df.drop(columns=[TARGET]); y = df[TARGET].astype("category")
num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(include=["category","object"]).columns.tolist()
prep = ColumnTransformer([("num", StandardScaler(), num_cols),
                          ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)],
                          remainder="drop", verbose_feature_names_out=False)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# espacio de parámetros (pequeño y seguro)
grid = ParameterGrid({
    "clf__estimator__C": [0.5, 1.0, 2.0],
    "clf__estimator__penalty": ["l2"],
    "clf__estimator__solver": ["lbfgs", "saga"],  # saga soporta l1/l2; nos quedamos en l2 para estabilidad
    "clf__estimator__max_iter": [1000],
})

best = {"f1_macro": -1, "params": None, "run_id": None}

with mlflow.start_run(experiment_id=experiment_id, run_name="tuning_logreg_ovr") as parent:
    for params in grid:
        run_name = "logreg_ovr_" + "_".join([f"{k.split('__')[-1]}={v}" for k,v in params.items()])
        with mlflow.start_run(experiment_id=experiment_id, run_name=run_name, nested=True):
            model = Pipeline([
                ("prep", prep),
                ("clf", OneVsRestClassifier(LogisticRegression(**{
                    "C": params["clf__estimator__C"],
                    "penalty": params["clf__estimator__penalty"],
                    "solver": params["clf__estimator__solver"],
                    "max_iter": params["clf__estimator__max_iter"],
                })))
            ])
            model.fit(Xtr, ytr)
            ypred = model.predict(Xte)
            acc = accuracy_score(yte, ypred)
            bal = balanced_accuracy_score(yte, ypred)
            f1m = f1_score(yte, ypred, average="macro")
            mlflow.log_params({k.split("__",1)[-1]: v for k,v in params.items()})
            mlflow.log_metrics({"accuracy": acc, "balanced_accuracy": bal, "f1_macro": f1m})

            # guardar modelo + firma
            sig = infer_signature(Xte.head(5), ypred[:5])
            mlflow.sklearn.log_model(model, "model", signature=sig, input_example=Xte.head(1))

            if f1m > best["f1_macro"]:
                best.update({"f1_macro": f1m, "params": params, "run_id": mlflow.active_run().info.run_id})

print(f"[TUNING] Mejor f1_macro={best['f1_macro']:.4f}")
print(f"[TUNING] Run ID: {best['run_id']}")
print(f"[TUNING] Params: {best['params']}")
