"""W1D4 project task: load the Wine dataset and log it to MLflow."""
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.datasets import load_wine

PATH = Path("data/sample_dataset.csv")

PATH.parent.mkdir(exist_ok=True)
load_wine(as_frame=True).frame.to_csv(PATH, index=False)
df = pd.read_csv(PATH)

print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print(df.dtypes)
print(df.head())

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("w1d4-sample-data")
with mlflow.start_run(run_name="load-wine"):
    mlflow.log_params({"rows": df.shape[0], "columns": df.shape[1]})
    mlflow.log_artifact(str(PATH))
    mlflow.log_text(df.head().to_csv(index=False), "preview.csv")
