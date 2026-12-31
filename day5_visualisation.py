"""W1D5: visualise the Wine dataset and log a baseline model to MLflow."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots without needing a display
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data/wine.csv")
PLOT = Path("docs/week1_output.png")
RESULTS = Path("results/week1_results.csv")
PARAMS = {"C": 1.0, "test_size": 0.2, "random_state": 42}


def load_data() -> pd.DataFrame:
    """Read the CSV, creating it from scikit-learn on the first run."""
    if not DATA.exists():
        load_wine(as_frame=True).frame.to_csv(DATA, index=False)
    return pd.read_csv(DATA)


def plot(df: pd.DataFrame) -> None:
    """Save class balance, distribution, correlation and trend plots."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(2, 2, figsize=(14, 11))
    sns.countplot(data=df, x="target", ax=ax[0, 0])
    ax[0, 0].set_title("Samples per class")
    sns.histplot(data=df, x="alcohol", hue="target", kde=True,
                 palette="deep", ax=ax[0, 1])
    ax[0, 1].set_title("Alcohol distribution by class")
    sns.heatmap(df.drop(columns="target").corr(), cmap="coolwarm",
                center=0, ax=ax[1, 0])
    ax[1, 0].set_title("Feature correlation")
    sns.scatterplot(data=df, x="flavanoids", y="color_intensity",
                    hue="target", palette="deep", ax=ax[1, 1])
    ax[1, 1].set_title("Flavanoids vs colour intensity")
    fig.tight_layout()
    fig.savefig(PLOT, dpi=150)
    plt.close(fig)


def train_and_log(df: pd.DataFrame) -> None:
    """Train logistic regression and record params, metrics and the plot."""
    X, y = df.drop(columns="target"), df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=PARAMS["test_size"],
        random_state=PARAMS["random_state"], stratify=y)
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=PARAMS["C"], max_iter=1000))
    pred = model.fit(X_train, y_train).predict(X_test)
    metrics = {"accuracy": accuracy_score(y_test, pred),
               "f1_macro": f1_score(y_test, pred, average="macro")}

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("week1-wine")
    with mlflow.start_run(run_name="logreg-baseline"):
        mlflow.log_params(PARAMS)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(PLOT))
    pd.DataFrame([{**PARAMS, **metrics}]).to_csv(RESULTS, index=False)
    print(metrics)


def main() -> None:
    for path in (DATA, PLOT, RESULTS):
        path.parent.mkdir(exist_ok=True)
    df = load_data()
    assert not df.isna().any().any(), "Dataset has missing values"
    plot(df)
    train_and_log(df)


if __name__ == "__main__":
    main()
