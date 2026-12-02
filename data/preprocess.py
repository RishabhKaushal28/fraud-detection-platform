"""
Module 1: Data Preprocessing
Loads the raw credit card fraud dataset, splits it into train/calibration/test
sets, and handles severe class imbalance using SMOTE (applied to training
data only, to avoid data leakage).
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

RAW_DATA_PATH = "data/raw/creditcard.csv"
PROCESSED_DIR = "data/processed"
RANDOM_STATE = 42


def load_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw dataset from CSV."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Download it from Kaggle "
            f"(ULB Credit Card Fraud Detection dataset) and place the "
            f"creditcard.csv file at this path."
        )
    df = pd.read_csv(path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def check_quality(df: pd.DataFrame) -> None:
    """Print basic data quality checks."""
    n_missing = df.isnull().sum().sum()
    n_duplicates = df.duplicated().sum()
    fraud_count = df["Class"].sum()
    fraud_pct = 100 * fraud_count / len(df)
    print(f"Missing values: {n_missing}")
    print(f"Duplicate rows: {n_duplicates}")
    print(f"Fraud cases: {fraud_count} ({fraud_pct:.3f}% of dataset)")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows (common issue in this dataset)."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(df)} duplicate rows")
    return df


def three_way_split(df: pd.DataFrame):
    """
    Split data into three sets:
    - train: used to train the model (70%)
    - calibration: used later for probability calibration and
      conformal prediction (15%)
    - test: held out, used only for final evaluation (15%)

    Stratified on the 'Class' column so fraud ratio stays consistent
    across all three splits.
    """
    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_calib, X_test, y_calib, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )

    print(f"Train set:       {X_train.shape[0]} rows ({y_train.sum()} fraud)")
    print(f"Calibration set: {X_calib.shape[0]} rows ({y_calib.sum()} fraud)")
    print(f"Test set:        {X_test.shape[0]} rows ({y_test.sum()} fraud)")

    return X_train, y_train, X_calib, y_calib, X_test, y_test


def balance_training_data(X_train: pd.DataFrame, y_train: pd.Series):
    """
    Apply SMOTE (Synthetic Minority Over-sampling Technique) to the
    TRAINING set only. SMOTE creates synthetic fraud examples by
    interpolating between existing fraud cases, so the model sees a
    more balanced view of fraud vs. non-fraud during training.

    Calibration and test sets are NEVER balanced — they must stay
    realistic (i.e., still imbalanced) so evaluation reflects real-world
    conditions.
    """
    smote = SMOTE(random_state=RANDOM_STATE)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE: {X_resampled.shape[0]} rows "
          f"({y_resampled.sum()} fraud, {len(y_resampled) - y_resampled.sum()} non-fraud)")
    return X_resampled, y_resampled


def save_processed_data(X_train, y_train, X_calib, y_calib, X_test, y_test):
    """Save all processed splits as CSV files for later use."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    X_train.assign(Class=y_train).to_csv(f"{PROCESSED_DIR}/train.csv", index=False)
    X_calib.assign(Class=y_calib).to_csv(f"{PROCESSED_DIR}/calibration.csv", index=False)
    X_test.assign(Class=y_test).to_csv(f"{PROCESSED_DIR}/test.csv", index=False)

    print(f"Saved processed splits to '{PROCESSED_DIR}/'")


def main():
    df = load_data()
    check_quality(df)
    df = clean_data(df)

    X_train, y_train, X_calib, y_calib, X_test, y_test = three_way_split(df)
    X_train_balanced, y_train_balanced = balance_training_data(X_train, y_train)

    save_processed_data(
        X_train_balanced, y_train_balanced, X_calib, y_calib, X_test, y_test
    )
    print("Preprocessing complete.")


if __name__ == "__main__":
    main()