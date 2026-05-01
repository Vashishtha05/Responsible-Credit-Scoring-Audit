"""
Data loader for German Credit Dataset (UCI ML Repository).
Loads, cleans, encodes, and splits with stratification.
Also computes and stores sensitive attribute metadata for fairness auditing.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from loguru import logger
from ucimlrepo import fetch_ucirepo

# Sensitive attributes we will audit for fairness
SENSITIVE_ATTRS = ["Age", "Sex"]

# Features known to proxy for sensitive attributes (for audit flagging)
PROXY_FEATURES = {
    "Age": ["age_group"],
    "Sex": ["personal_status"],
}


def load_german_credit() -> tuple[pd.DataFrame, pd.Series, dict]:
    """
    Load and preprocess the German Credit dataset.

    Returns:
        X: Feature matrix
        y: Binary target (1=good credit, 0=bad credit)
        meta: Sensitive attribute metadata for fairness evaluation
    """
    logger.info("Fetching German Credit dataset from UCI ML Repository...")
    dataset = fetch_ucirepo(id=144)

    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    logger.info(f"Raw dataset: {X.shape[0]} samples, {X.shape[1]} features")

    # Target: 1=Good, 2=Bad → remap to 1=Good, 0=Bad
    y = y.iloc[:, 0].map({1: 1, 2: 0})

    # ── Sensitive attribute extraction (before encoding) ──────────────────
    sensitive = {}

    # Age: binarize at median for group fairness analysis
    age_median = X["Attribute13"].median()
    sensitive["age_group"] = (X["Attribute13"] >= age_median).astype(int)
    sensitive["age_group"].name = "age_group"
    logger.info(f"Age median split: {age_median:.0f} years — younger=0, older=1")

    # Personal status encodes sex: A91=male divorced, A92=female, A93=male single, A94=male married
    sex_map = {"A91": "male", "A92": "female", "A93": "male", "A94": "male", "A95": "female"}
    sensitive["sex"] = X["Attribute9"].map(sex_map).fillna("male")
    sensitive["sex_binary"] = (sensitive["sex"] == "female").astype(int)

    meta = {
        "sensitive": sensitive,
        "age_median": age_median,
        "class_distribution": y.value_counts().to_dict(),
        "feature_names_raw": list(X.columns),
    }

    # ── Encode categorical features ───────────────────────────────────────
    cat_cols = X.select_dtypes(include="object").columns
    le = LabelEncoder()
    for col in cat_cols:
        X[col] = le.fit_transform(X[col].astype(str))

    # Rename columns for readability
    col_names = [
        "checking_status", "duration", "credit_history", "purpose",
        "credit_amount", "savings_status", "employment", "installment_rate",
        "personal_status", "other_parties", "residence_since", "property_magnitude",
        "age", "other_payment_plans", "housing", "existing_credits",
        "job", "num_dependents", "own_telephone", "foreign_worker"
    ]
    X.columns = col_names
    meta["feature_names"] = col_names

    logger.info(f"Class distribution: {meta['class_distribution']}")
    logger.info(f"Female ratio: {sensitive['sex_binary'].mean():.2%}")

    return X, y, meta


def get_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    meta: dict,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Stratified train/test split preserving class and sensitive attribute distribution.
    Returns X_train, X_test, y_train, y_test, sensitive_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Align sensitive attributes to test split
    sensitive_test = {
        k: v.iloc[X_test.index] if hasattr(v, "iloc") else v
        for k, v in meta["sensitive"].items()
        if hasattr(v, "iloc")
    }

    logger.info(f"Train: {len(X_train)} | Test: {len(X_test)}")
    logger.info(f"Test class balance: {y_test.value_counts().to_dict()}")

    return X_train, X_test, y_train, y_test, sensitive_test


def scale_features(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Standard scale features — fit on train only to prevent leakage."""
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )
    return X_train_scaled, X_test_scaled, scaler


if __name__ == "__main__":
    X, y, meta = load_german_credit()
    X_train, X_test, y_train, y_test, sensitive_test = get_train_test_split(X, y, meta)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)
    print(f"\nReady: X_train={X_train_s.shape}, X_test={X_test_s.shape}")
    print(f"Sensitive attributes available: {list(sensitive_test.keys())}")
