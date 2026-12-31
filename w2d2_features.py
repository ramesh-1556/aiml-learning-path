"""W2D2: missing data, encoding, scaling and feature selection."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (LabelEncoder, MinMaxScaler, OneHotEncoder,
                                   OrdinalEncoder, RobustScaler, StandardScaler)

# Change these four settings for a different (classification) dataset
TARGET = "survived"
ORDINAL = {"class": ["Third", "Second", "First"]}             # low -> high
DROP = ["alive", "pclass", "embark_town", "who", "adult_male"]  # leaks / duplicates
URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

data, out = Path("data"), Path("outputs")
data.mkdir(exist_ok=True)
out.mkdir(exist_ok=True)
raw = data / "sample_dataset.csv"
if not raw.exists():
    pd.read_csv(URL).to_csv(raw, index=False)
df = pd.read_csv(raw)

# 1. Missing data
missing = df.isnull().sum()
print("Missing before:\n", missing[missing > 0], sep="")
df = df.dropna(subset=[TARGET])  # never impute the target
high = [c for c in df.columns if df[c].isnull().mean() > 0.40]
print("Dropped (>40% missing):", high)
df = df.drop(columns=high)
for col in df.columns[df.isnull().any()]:
    if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
        fill = df[col].median()
    else:
        fill = df[col].mode().iloc[0] if df[col].notna().any() else "Unknown"
    df[col] = df[col].fillna(fill)  # assignment, not inplace
    print(f"Filled {col} with {fill}")
assert df.isnull().sum().sum() == 0
df.to_csv(data / "cleaned_dataset.csv", index=False)

# Split BEFORE fitting any encoder, scaler or selector (prevents leakage).
# The imputation above uses all rows, as the project task asks.
X = df.drop(columns=[TARGET] + [c for c in DROP if c in df.columns])
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_test = X_train.copy(), X_test.copy()

# 2. Encoding
le = LabelEncoder()  # meant for the target only
y_train_enc, y_test_enc = le.fit_transform(y_train), le.transform(y_test)

ord_cols = [c for c in ORDINAL if c in X.columns]
if ord_cols:
    oe = OrdinalEncoder(categories=[ORDINAL[c] for c in ord_cols],
                        handle_unknown="use_encoded_value", unknown_value=-1)
    X_train[ord_cols] = oe.fit_transform(X_train[ord_cols])
    X_test[ord_cols] = oe.transform(X_test[ord_cols])

nom_cols = [c for c in X_train.select_dtypes(exclude="number").columns
            if c not in ord_cols and not pd.api.types.is_bool_dtype(X_train[c])]
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="if_binary")
ohe.set_output(transform="pandas")
X_train = pd.concat([X_train.drop(columns=nom_cols), ohe.fit_transform(X_train[nom_cols])], axis=1)
X_test = pd.concat([X_test.drop(columns=nom_cols), ohe.transform(X_test[nom_cols])], axis=1)
X_train, X_test = X_train.astype(float), X_test.astype(float)

# 3. Scaling: compare three scalers on continuous columns
num_cols = [c for c in X_train.columns if X_train[c].nunique() > 10]
scalers = {"Original": None, "Standard": StandardScaler(),
           "MinMax": MinMaxScaler(), "Robust": RobustScaler()}
fig, axes = plt.subplots(len(num_cols), 4, figsize=(16, 3.2 * len(num_cols)), squeeze=False)
for j, (name, scaler) in enumerate(scalers.items()):
    values = X_train[num_cols].to_numpy() if scaler is None else scaler.fit_transform(X_train[num_cols])
    for i, col in enumerate(num_cols):
        axes[i, j].hist(values[:, i], bins=30)
        axes[i, j].set_title(f"{col} - {name}")
fig.tight_layout()
fig.savefig(out / "scaling_comparison.png", dpi=120)

# 4. Top 5 features
selector = SelectKBest(f_classif, k=min(5, X_train.shape[1])).fit(X_train, y_train_enc)
scores = pd.DataFrame({"feature": X_train.columns, "F_score": selector.scores_,
                       "p_value": selector.pvalues_}).sort_values("F_score", ascending=False)
scores.to_csv(out / "feature_scores.csv", index=False)
print("\nTop 5 features:\n", scores.head(5).to_string(index=False), sep="")
