"""
model.py
Trains a classifier to predict next-day stock direction (up/down), and
backtests it HONESTLY against two baselines:

1. Coin flip (random 50/50 guess)
2. "Always predict up" (since stocks drift upward over the long run more
   often than not, this naive baseline is surprisingly hard to beat --
   that's the honest lesson of this project)

Uses a chronological train/test split (never shuffle time series data).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

from feature_engineering import FEATURE_COLUMNS, TARGET_COLUMN


def chronological_split(df: pd.DataFrame, test_fraction: float = 0.2):
    """Split by time, not randomly: last `test_fraction` of the days become the test set."""
    split_idx = int(len(df) * (1 - test_fraction))
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    return train, test


class DirectionPredictor:
    def __init__(self, model_type: str = "random_forest"):
        self.model_type = model_type
        self.scaler = StandardScaler()

        if model_type == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=300, max_depth=5, min_samples_leaf=20, random_state=42
            )
        elif model_type == "logistic_regression":
            self.model = LogisticRegression(max_iter=1000)
        else:
            raise ValueError("model_type must be 'random_forest' or 'logistic_regression'")

    def fit(self, train_df: pd.DataFrame) -> None:
        X = train_df[FEATURE_COLUMNS].values
        y = train_df[TARGET_COLUMN].values
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = df[FEATURE_COLUMNS].values
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= 0.5).astype(int)

    def feature_importance(self) -> pd.DataFrame:
        if self.model_type == "random_forest":
            importances = self.model.feature_importances_
        else:
            importances = np.abs(self.model.coef_[0])
        return pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "importance": importances,
        }).sort_values("importance", ascending=False).reset_index(drop=True)


def coin_flip_baseline(test_df: pd.DataFrame, n_trials: int = 1000, seed: int = 42) -> dict:
    """Average accuracy of a random 50/50 guess, repeated many times for a stable estimate."""
    rng = np.random.default_rng(seed)
    y_true = test_df[TARGET_COLUMN].values
    accuracies = []
    for _ in range(n_trials):
        guesses = rng.integers(0, 2, size=len(y_true))
        accuracies.append(accuracy_score(y_true, guesses))
    return {"accuracy": float(np.mean(accuracies)), "std": float(np.std(accuracies))}


def always_up_baseline(test_df: pd.DataFrame) -> dict:
    """Accuracy of naively always predicting 'up' -- a surprisingly tough baseline
    because stock indices/prices drift upward more often than not over long windows."""
    y_true = test_df[TARGET_COLUMN].values
    guesses = np.ones_like(y_true)
    return {"accuracy": accuracy_score(y_true, guesses)}


def evaluate_model(predictor: DirectionPredictor, test_df: pd.DataFrame) -> dict:
    y_true = test_df[TARGET_COLUMN].values
    y_prob = predictor.predict_proba(test_df)
    y_pred = (y_prob >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan"),
        "classification_report": classification_report(y_true, y_pred, zero_division=0),
    }


def run_honest_backtest(predictor: DirectionPredictor, test_df: pd.DataFrame) -> pd.DataFrame:
    """Compare the trained model against both baselines side-by-side."""
    model_metrics = evaluate_model(predictor, test_df)
    coin_metrics = coin_flip_baseline(test_df)
    always_up_metrics = always_up_baseline(test_df)

    comparison = pd.DataFrame([
        {"strategy": "Trained model", "accuracy": model_metrics["accuracy"]},
        {"strategy": "Coin flip (avg of 1000 trials)", "accuracy": coin_metrics["accuracy"]},
        {"strategy": "Always predict 'up'", "accuracy": always_up_metrics["accuracy"]},
    ])
    return comparison.sort_values("accuracy", ascending=False).reset_index(drop=True)
