"""Clean the raw credit default dataset by removing exact duplicate rows."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

RAW_PATH = DATA_DIR / "credit_default.csv"
CLEAN_PATH = DATA_DIR / "credit_default_clean.csv"

TARGET = "default_next_month"


def clean_data():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_PATH}"
        )

    df = pd.read_csv(RAW_PATH)

    if TARGET not in df.columns:
        raise ValueError(
            f"Expected target column '{TARGET}' was not found."
        )

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    rows_before = len(df)
    duplicates_removed = int(df.duplicated().sum())

    cleaned_df = df.drop_duplicates().reset_index(drop=True)

    cleaned_df.to_csv(CLEAN_PATH, index=False)

    print("DATA CLEANING COMPLETED")
    print("-----------------------")
    print(f"Original rows: {rows_before}")
    print(f"Duplicate rows removed: {duplicates_removed}")
    print(f"Cleaned rows: {len(cleaned_df)}")
    print(f"Columns retained: {len(cleaned_df.columns)}")
    print(f"Missing values: {cleaned_df.isna().sum().sum()}")
    print(f"Saved file: {CLEAN_PATH}")

    return cleaned_df


if __name__ == "__main__":
    clean_data()