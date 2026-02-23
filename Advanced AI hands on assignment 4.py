"""
Fraud Detection using PyOD AutoEncoder (unsupervised anomaly detection)

Dataset (Kaggle): Credit Card Fraud Detection (creditcard.csv)
- Features: V1..V28 (PCA), plus 'Time' and 'Amount'
- Label: 'Class' where 1 = fraud, 0 = normal

Approach:
1) Load dataset
2) Preprocess: scale Amount (and optionally Time)
3) Train AutoEncoder on NORMAL transactions only (recommended for anomaly detection)
4) Compute reconstruction errors and evaluate against labels on a held-out test set
5) Save metrics + a plot for reporting

Run:
  python src/train_autoencoder_pyod.py --data_path data/creditcard.csv
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyod.models.auto_encoder import AutoEncoder
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


@dataclass
class Metrics:
    roc_auc: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    tn: int
    fp: int
    fn: int
    tp: int
    threshold: float
    contamination_used: float
    n_train_normal: int
    n_test: int
    fraud_rate_test: float


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_data(data_path: str) -> pd.DataFrame:
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Could not find dataset at {data_path}. "
            "Download creditcard.csv from Kaggle and place it there."
        )
    df = pd.read_csv(data_path)
    required_cols = {"Class", "Amount"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df


def preprocess(df: pd.DataFrame, scale_time: bool = False) -> Tuple[np.ndarray, np.ndarray, RobustScaler]:
    """
    Returns:
      X: features as numpy array
      y: labels (0 normal, 1 fraud)
      scaler: fitted scaler for Amount (+ optionally Time)
    """
    df = df.copy()
    y = df["Class"].astype(int).to_numpy()

    # Robust scaling is often used for transaction data to reduce effect of outliers.
    scaler = RobustScaler()

    # Scale Amount; optionally scale Time as well (Time can help in some settings)
    if scale_time and "Time" in df.columns:
        df[["Time", "Amount"]] = scaler.fit_transform(df[["Time", "Amount"]])
    else:
        df[["Amount"]] = scaler.fit_transform(df[["Amount"]])

    # Drop label column for training features
    X = df.drop(columns=["Class"]).to_numpy(dtype=np.float32)
    return X, y, scaler


def train_autoencoder(
    X_train_normal: np.ndarray,
    contamination: float,
    hidden_neurons=(64, 32, 32, 64),
    epochs: int = 30,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    verbose: int = 1,
    random_state: int = 42,
) -> AutoEncoder:
    """
    Trains PyOD AutoEncoder.
    contamination: expected fraction of outliers in the data for thresholding.
                   For credit card fraud, fraud rate is very small (~0.17%),
                   but we may set a slightly larger contamination for robustness.
    """
    model = AutoEncoder(
        hidden_neurons=list(hidden_neurons),
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        contamination=contamination,
        verbose=verbose,
        random_state=random_state,
    )
    model.fit(X_train_normal)
    return model


def pick_threshold_from_train_scores(
    train_scores: np.ndarray,
    contamination: float,
) -> float:
    """
    A simple threshold: mark top (contamination) fraction as anomalies.
    """
    # Example: contamination=0.01 => threshold at 99th percentile
    perc = 100.0 * (1.0 - contamination)
    return float(np.percentile(train_scores, perc))


def evaluate(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    contamination: float,
    n_train_normal: int,
) -> Metrics:
    """
    y_true: 0 normal, 1 fraud
    scores: anomaly scores (higher = more anomalous)
    threshold: above this => predict fraud (1)
    """
    y_pred = (scores >= threshold).astype(int)

    roc_auc = float(roc_auc_score(y_true, scores))
    pr_auc = float(average_precision_score(y_true, scores))

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return Metrics(
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        threshold=float(threshold),
        contamination_used=float(contamination),
        n_train_normal=int(n_train_normal),
        n_test=int(len(y_true)),
        fraud_rate_test=float(np.mean(y_true)),
    )


def plot_hist(scores: np.ndarray, y_true: np.ndarray, out_path: str) -> None:
    """
    Creates a histogram of reconstruction error scores for normal vs fraud.
    """
    normal_scores = scores[y_true == 0]
    fraud_scores = scores[y_true == 1]

    plt.figure()
    plt.hist(normal_scores, bins=60, alpha=0.7, label="Normal (Class=0)")
    plt.hist(fraud_scores, bins=60, alpha=0.7, label="Fraud (Class=1)")
    plt.title("Anomaly Score Distribution (Reconstruction Error)")
    plt.xlabel("Anomaly Score")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyOD AutoEncoder for fraud detection.")
    parser.add_argument("--data_path", type=str, default="data/creditcard.csv", help="Path to creditcard.csv")
    parser.add_argument("--outputs_dir", type=str, default="outputs", help="Where to save outputs")
    parser.add_argument("--test_size", type=float, default=0.30, help="Test split fraction")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed")
    parser.add_argument("--scale_time", action="store_true", help="Also scale Time column")
    parser.add_argument("--contamination", type=float, default=0.01, help="Contamination for thresholding (e.g., 0.01)")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size")
    args = parser.parse_args()

    ensure_dir(args.outputs_dir)

    # 1) Load
    df = load_data(args.data_path)

    # 2) Preprocess
    X, y, scaler = preprocess(df, scale_time=args.scale_time)

    # 3) Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        stratify=y,  # keep fraud ratio consistent in split
        random_state=args.random_state,
    )

    # 4) Train on NORMAL only (recommended)
    X_train_normal = X_train[y_train == 0]
    n_train_normal = X_train_normal.shape[0]

    print("========== Dataset Summary ==========")
    print(f"Total rows: {len(df):,}")
    print(f"Fraud rate overall: {np.mean(y):.6f}")
    print(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}")
    print(f"Train normal-only rows used: {n_train_normal:,}")
    print("====================================")

    model = train_autoencoder(
        X_train_normal=X_train_normal,
        contamination=args.contamination,
        epochs=args.epochs,
        batch_size=args.batch_size,
        random_state=args.random_state,
        verbose=1,
    )

    # 5) Scores
    # decision_function returns anomaly score (higher => more likely outlier)
    train_scores = model.decision_function(X_train_normal)
    test_scores = model.decision_function(X_test)

    # 6) Threshold from training normal distribution
    threshold = pick_threshold_from_train_scores(train_scores, args.contamination)

    # 7) Evaluate
    metrics = evaluate(
        y_true=y_test,
        scores=test_scores,
        threshold=threshold,
        contamination=args.contamination,
        n_train_normal=n_train_normal,
    )

    # 8) Save artifacts
    metrics_path = os.path.join(args.outputs_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(asdict(metrics), f, indent=2)

    threshold_path = os.path.join(args.outputs_dir, "threshold.txt")
    with open(threshold_path, "w", encoding="utf-8") as f:
        f.write(f"{metrics.threshold}\n")

    plot_path = os.path.join(args.outputs_dir, "reconstruction_error_hist.png")
    plot_hist(test_scores, y_test, plot_path)

    model_path = os.path.join(args.outputs_dir, "pyod_autoencoder.joblib")
    scaler_path = os.path.join(args.outputs_dir, "robust_scaler.joblib")
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    # 9) Print output (this is what you screenshot)
    print("\n========== Results (Test Set) ==========")
    print(f"ROC AUC:  {metrics.roc_auc:.4f}")
    print(f"PR AUC:   {metrics.pr_auc:.4f}")
    print(f"Precision:{metrics.precision:.4f}")
    print(f"Recall:   {metrics.recall:.4f}")
    print(f"F1:       {metrics.f1:.4f}")
    print("\nConfusion Matrix (threshold-based):")
    print(f"TN={metrics.tn}  FP={metrics.fp}")
    print(f"FN={metrics.fn}  TP={metrics.tp}")
    print(f"\nThreshold used: {metrics.threshold:.6f}")
    print(f"Contamination:  {metrics.contamination_used:.4f}")
    print(f"Saved: {metrics_path}")
    print(f"Saved: {plot_path}")
    print("======================================\n")


if __name__ == "__main__":
    main()