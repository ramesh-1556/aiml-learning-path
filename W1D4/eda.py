"""W1D4: Exploratory Data Analysis on the Titanic dataset."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DATA = Path("data/titanic.csv")
OUT = Path("outputs")
NON_MEASURES = ["PassengerId"]  # identifier, not a measurement


def inspect(df: pd.DataFrame) -> None:
    print(df.describe().round(2).to_string(), "\n")
    df.info()
    print("\nMissing values:\n", df.isnull().sum(), sep="")
    print("\nDuplicate rows:", df.duplicated().sum())


def plot_distributions(num: pd.DataFrame) -> None:
    num.hist(figsize=(12, 8), bins=30)
    plt.tight_layout()
    plt.savefig(OUT / "distributions.png", dpi=120)
    plt.close("all")


def plot_correlation(num: pd.DataFrame) -> None:
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(OUT / "correlation.png", dpi=120)
    plt.close(fig)


def plot_top_categories(df: pd.DataFrame) -> None:
    cols = ["Sex", "Embarked", "Cabin", "Ticket"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, col in zip(axes.flat, cols):
        df[col].value_counts().head(10).plot.bar(ax=ax, title=f"Top values: {col}")
    fig.tight_layout()
    fig.savefig(OUT / "top_categories.png", dpi=120)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    inspect(df)
    num = df.select_dtypes("number").drop(columns=NON_MEASURES)
    plot_distributions(num)
    plot_correlation(num)
    plot_top_categories(df)
    print("\nSurvival by Sex:\n", df.groupby("Sex")["Survived"].mean().round(3))
    print("\nSurvival by Pclass:\n", df.groupby("Pclass")["Survived"].mean().round(3))
    print("\nFare median/mean/max:", df.Fare.median(), round(df.Fare.mean(), 2), df.Fare.max())
    print("Zero fares:", (df.Fare == 0).sum(), "| Skew:", num.skew().round(2).to_dict())


if __name__ == "__main__":
    main()
