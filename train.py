from pathlib import Path
import os
import sys
import traceback
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="_distutils_hack")
warnings.filterwarnings("ignore", category=UserWarning, module="setuptools")


import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix
)

print(f"--- Debug: Initial CWD: {Path.cwd()} ---")

# =========================
# 0) Rutas & tracking local
# =========================
repo_root = Path(__file__).resolve().parent

# Backend store (experiments, runs, metas)
store_dir = repo_root / "mlruns_store"
store_dir.mkdir(parents=True, exist_ok=True)
tracking_uri = store_dir.resolve().as_uri()

# Artifact store (archivos subidos por cada run)
artifacts_dir = repo_root / "mlartifacts"
artifacts_dir.mkdir(parents=True, exist_ok=True)
artifact_location = artifacts_dir.resolve().as_uri()

print(f"--- Debug: tracking_uri (store): {tracking_uri} ---")
print(f"--- Debug: artifact_location  : {artifact_location} ---")

mlflow.set_tracking_uri(tracking_uri)

# =========================
# 1) Parámetros
# =========================
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "ProyectoFinal_MLOPS_Obesidad")
DATA_PATH = os.getenv(
    "DATA_PATH",
    str((repo_root / "data" / "ObesityDataSet_raw_and_data_sinthetic.csv").resolve())
)
TARGET = os.getenv("TARGET", "NObeyesdad")

# =========================
# 2) Experimento (GET-OR-CREATE)
# =========================
exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
if exp is None:
    experiment_id = mlflow.create_experiment(
        name=EXPERIMENT_NAME,
        artifact_location=artifact_location,
    )
    print(f"--- Debug: Creado experimento '{EXPERIMENT_NAME}' (ID: {experiment_id}) ---")
else:
    experiment_id = exp.experiment_id
    print(f"--- Debug: Usando experimento existente '{EXPERIMENT_NAME}' (ID: {experiment_id}) ---")
    print(f"--- Debug: artifact_location existente: {exp.artifact_location} ---")

# =========================
# 3) Datos
# =========================
print(f"--- Debug: Leyendo CSV: {DATA_PATH} ---")
data_file = Path(DATA_PATH)
if not data_file.is_file():
    print(f"--- ERROR: No existe el archivo '{DATA_PATH}' ---")
    sys.exit(1)

df = pd.read_csv(data_file)
print(f"--- Debug: df.shape={df.shape} ---")
if TARGET not in df.columns:
    print(f"--- ERROR: La columna objetivo '{TARGET}' no está en el dataset.")
    print(f"Columnas: {list(df.columns)}")
    sys.exit(1)

df = df.drop_duplicates().dropna(subset=[TARGET]).reset_index(drop=True)
# tipificar categóricas (excepto TARGET)
for col in df.select_dtypes(include=["object"]).columns:
    if col != TARGET:
        df[col] = df[col].astype("category")

X = df.drop(columns=[TARGET])
y = df[TARGET].astype("category")

num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()

preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ],
    remainder="drop",
    verbose_feature_names_out=False,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"--- Debug: X_train={X_train.shape} | X_test={X_test.shape} ---")

# =========================
# 4) Modelo (One-vs-Rest LogisticRegression)
# =========================
model = Pipeline(steps=[
    ("prep", preprocess),
    ("clf", OneVsRestClassifier(LogisticRegression(max_iter=1000)))
])

# =========================
# 5) Run de MLflow
# =========================
run_name = f"logreg_ovr_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
print(f"--- Debug: Iniciando run '{run_name}' en experimento {experiment_id} ---")

run = None
try:
    with mlflow.start_run(experiment_id=experiment_id, run_name=run_name) as run:
        print(f"--- Debug: Run ID: {run.info.run_id} ---")
        print(f"--- Debug: Run Artifact URI: {run.info.artifact_uri} ---")

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        f1m = f1_score(y_test, y_pred, average="macro")

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("balanced_accuracy", bal_acc)
        mlflow.log_metric("f1_macro", f1m)

        # artefactos: reporte + matriz de confusión
        report_txt = classification_report(y_test, y_pred)
        (repo_root / "classification_report.txt").write_text(report_txt, encoding="utf-8")
        mlflow.log_artifact(str((repo_root / "classification_report.txt").resolve()))

        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            cm = confusion_matrix(y_test, y_pred, labels=y.cat.categories)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=y.cat.categories, yticklabels=y.cat.categories)
            plt.xlabel("Predicción"); plt.ylabel("Real")
            plt.title("Matriz de confusión - Logistic Regression (OvR)")
            plt.tight_layout()
            fig_path = repo_root / "confusion_matrix.png"
            plt.savefig(fig_path, dpi=120)
            plt.close()
            mlflow.log_artifact(str(fig_path.resolve()))
        except Exception as viz_e:
            print(f"--- WARNING: No se pudo guardar la matriz de confusión: {viz_e} ---")

        # registrar el modelo
        sample_input = X_test.head(5)
        sample_pred = model.predict(sample_input)
        signature = infer_signature(sample_input, sample_pred)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=sample_input.iloc[:1]
        )

        print(f" Modelo registrado ✅ | accuracy={acc:.4f} | f1_macro={f1m:.4f} | balanced_acc={bal_acc:.4f}")

except Exception as e:
    print("\n--- ERROR durante la ejecución de MLflow ---")
    traceback.print_exc()
    print("--- Fin de la Traza ---")
    print(f"Tracking URI: {mlflow.get_tracking_uri()}")
    print(f"Experiment ID: {experiment_id}")
    if run:
        print(f"Run Artifact URI: {run.info.artifact_uri}")
    else:
        print("Run no se creó.")
    sys.exit(1)