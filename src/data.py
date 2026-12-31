"""Download and prepare the UCI credit default dataset."""

from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)


def load_data():
    dataset = fetch_ucirepo(id=350)

    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    if y.shape[1] != 1:
        raise ValueError("Expected exactly one target column.")

    target = y.columns[0]

    df = pd.concat([X, y], axis=1)
    df = df.rename(columns={target: "default_next_month"})

    df.columns = [
        str(c).strip().upper()
        if c != "default_next_month"
        else c
        for c in df.columns
    ]

    df.to_csv(DATA_DIR / "credit_default.csv", index=False)

    return df


if __name__ == "__main__":
    data = load_data()
    print(f"Successfully saved {len(data):,} rows and {len(data.columns):,} columns.")
    print(data.head())