"""Reusable preprocessing pipeline shared by training and serving."""
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_TARGET = "survived"
# Identifiers and free text that would not generalise to new rows
DROP_COLS = ["PassengerId", "Name", "Ticket", "Cabin", "alive"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add Titanic features when the source columns exist."""
    df = df.copy()
    if {"sibsp", "parch"}.issubset(df.columns):
        df["FamilySize"] = df["sibsp"] + df["parch"] + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    if "Name" in df.columns:
        title = df["Name"].str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
        common = ["Mr", "Mrs", "Miss", "Master"]
        df["Title"] = title.where(title.isin(common), "Other")
    return df.drop(columns=DROP_COLS, errors="ignore")


def build_transformer(X: pd.DataFrame) -> ColumnTransformer:
    """Impute and scale numeric columns; impute and one-hot encode the rest."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, num_cols), ("cat", categorical, cat_cols)],
        verbose_feature_names_out=False,
    )


def preprocess(df, fit: bool = False, scaler_path: str = "models/scaler.pkl",
               target: str = None):
    """Load (if given a CSV path), clean, engineer, encode and scale the data.
    fit=True learns and saves the transforms; fit=False reuses the saved ones.
    Returns (X, y); y is None when the target column is absent.
    """
    df = pd.read_csv(df) if isinstance(df, (str, os.PathLike)) else df.copy()

    if fit:
        target = target or (DEFAULT_TARGET if DEFAULT_TARGET in df.columns
                            else df.columns[-1])
        df = df.dropna(subset=[target])  # a missing label cannot be imputed
    else:
        # Only unpickle files that this project created
        with open(scaler_path, "rb") as f:
            saved = pickle.load(f)
        target = saved["target"]

    y = df[target] if target in df.columns else None
    X = engineer_features(df.drop(columns=[target], errors="ignore"))

    # Give all non-numeric values one consistent type for the encoder
    for col in X.select_dtypes(exclude="number").columns:
        X[col] = X[col].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)

    if fit:
        transformer = build_transformer(X).fit(X)
        os.makedirs(os.path.dirname(scaler_path) or ".", exist_ok=True)
        with open(scaler_path, "wb") as f:
            pickle.dump({"transformer": transformer, "target": target}, f)
    else:
        transformer = saved["transformer"]

    X_ready = pd.DataFrame(
        transformer.transform(X),
        columns=transformer.get_feature_names_out(),
        index=X.index,
    )
    return X_ready, y


if __name__ == "__main__":
    X, y = preprocess("data/cleaned_dataset.csv", fit=True)
    print(f"X shape: {X.shape}, y shape: {y.shape if y is not None else 'N/A'}")
    print("Pipeline ran successfully")
