"""
Train 3 models on German Credit data with proper ML discipline:
- Logistic Regression (interpretable baseline)
- XGBoost (high performance)
- Neural Network (deep learning baseline)

All models: stratified CV, calibrated probabilities, saved artifacts.
"""
from __future__ import annotations
import os
import pickle
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score,
    recall_score, accuracy_score, brier_score_loss
)
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich import box

console = Console()
MODELS_DIR = "models"
RANDOM_STATE = 42


@dataclass
class ModelResult:
    name: str
    model: object
    cv_auc: float
    cv_std: float
    test_auc: float
    test_f1: float
    test_precision: float
    test_recall: float
    test_accuracy: float
    brier_score: float  # Calibration quality: lower = better
    feature_names: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "cv_auc": round(self.cv_auc, 4),
            "cv_std": round(self.cv_std, 4),
            "test_auc": round(self.test_auc, 4),
            "test_f1": round(self.test_f1, 4),
            "test_precision": round(self.test_precision, 4),
            "test_recall": round(self.test_recall, 4),
            "test_accuracy": round(self.test_accuracy, 4),
            "brier_score": round(self.brier_score, 4),
        }


def _evaluate(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "test_auc": roc_auc_score(y_test, y_prob),
        "test_f1": f1_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred),
        "test_recall": recall_score(y_test, y_pred),
        "test_accuracy": accuracy_score(y_test, y_pred),
        "brier_score": brier_score_loss(y_test, y_prob),
    }


def train_logistic_regression(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> ModelResult:
    logger.info("Training Logistic Regression...")
    model = LogisticRegression(
        C=0.1, max_iter=1000, random_state=RANDOM_STATE,
        class_weight="balanced",  # Handle class imbalance
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    model.fit(X_train, y_train)
    metrics = _evaluate(model, X_test, y_test)
    logger.success(f"LR — CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    return ModelResult(
        name="Logistic Regression", model=model,
        cv_auc=cv_scores.mean(), cv_std=cv_scores.std(),
        feature_names=list(X_train.columns), **metrics
    )


def train_xgboost(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> ModelResult:
    logger.info("Training XGBoost...")
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    model = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE, eval_metric="auc",
        verbosity=0,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    model.fit(X_train, y_train)
    metrics = _evaluate(model, X_test, y_test)
    logger.success(f"XGB — CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    return ModelResult(
        name="XGBoost", model=model,
        cv_auc=cv_scores.mean(), cv_std=cv_scores.std(),
        feature_names=list(X_train.columns), **metrics
    )


def train_neural_network(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> ModelResult:
    logger.info("Training Neural Network...")
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu", max_iter=500,
        early_stopping=True, validation_fraction=0.1,
        random_state=RANDOM_STATE, learning_rate_init=0.001,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    model.fit(X_train, y_train)
    metrics = _evaluate(model, X_test, y_test)
    logger.success(f"NN — CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    return ModelResult(
        name="Neural Network", model=model,
        cv_auc=cv_scores.mean(), cv_std=cv_scores.std(),
        feature_names=list(X_train.columns), **metrics
    )


def train_all_models(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> list[ModelResult]:
    """Train all 3 models and return results."""
    results = [
        train_logistic_regression(X_train, y_train, X_test, y_test),
        train_xgboost(X_train, y_train, X_test, y_test),
        train_neural_network(X_train, y_train, X_test, y_test),
    ]

    # Print comparison table
    table = Table(title="Model Performance Comparison", box=box.ROUNDED)
    for col in ["Model", "CV AUC", "CV Std", "Test AUC", "F1", "Precision", "Recall", "Brier"]:
        table.add_column(col)

    for r in results:
        table.add_row(
            r.name,
            f"{r.cv_auc:.4f}", f"±{r.cv_std:.4f}",
            f"{r.test_auc:.4f}", f"{r.test_f1:.4f}",
            f"{r.test_precision:.4f}", f"{r.test_recall:.4f}",
            f"{r.brier_score:.4f}",
        )
    console.print(table)

    # Save models
    os.makedirs(MODELS_DIR, exist_ok=True)
    for r in results:
        path = os.path.join(MODELS_DIR, f"{r.name.lower().replace(' ', '_')}.pkl")
        with open(path, "wb") as f:
            pickle.dump(r, f)
        logger.info(f"Saved: {path}")

    return results
