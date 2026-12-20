"""
Network Failure Prediction Module
==================================
Trains an ensemble model (Random Forest + Gradient Boosting) on synthetic
historical telemetry data, then evaluates it against held-out samples.
The synthetic dataset is generated once per process start and cached so that
every prediction request uses the same trained model.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_RNG = np.random.default_rng(42)
_N_SAMPLES = 2_000  # synthetic history size

# ---------------------------------------------------------------------------
# Synthetic dataset generation
# ---------------------------------------------------------------------------

def _generate_synthetic_data(n: int = _N_SAMPLES) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y) with realistic feature distributions.

    Features per node observation:
      0  utilization       (demand / capacity)
      1  betweenness_centrality
      2  recovery_priority
      3  historical_failure_rate  (novel: not in the live request)
      4  avg_response_time_norm   (simulated latency signal 0-1)
      5  error_rate_norm          (simulated error rate 0-1)

    Label: 1 = node failed within next observation window, 0 = healthy
    """
    utilization = _RNG.beta(2, 5, n) * 1.2  # slightly over 1 possible
    utilization = np.clip(utilization, 0, 1.5)

    centrality = _RNG.exponential(0.08, n)
    centrality = np.clip(centrality, 0, 1)

    priority = _RNG.uniform(0, 1, n)
    failure_rate = _RNG.beta(1.5, 8, n)
    response_time = np.clip(_RNG.beta(2, 4, n) + 0.1 * utilization, 0, 1)
    error_rate = np.clip(_RNG.beta(1, 10, n) + 0.15 * utilization, 0, 1)

    X = np.column_stack(
        [utilization, centrality, priority, failure_rate, response_time, error_rate]
    )

    # Ground-truth failure probability — a known but non-linear function
    logit = (
        3.5 * utilization
        + 2.0 * centrality
        - 0.8 * priority
        + 4.0 * failure_rate
        + 1.5 * response_time
        + 2.5 * error_rate
        - 3.0
    )
    prob = 1 / (1 + np.exp(-logit))
    y = (_RNG.uniform(size=n) < prob).astype(int)
    return X, y


# ---------------------------------------------------------------------------
# Model training (called once at import time)
# ---------------------------------------------------------------------------

class _FailurePredictionModel:
    FEATURE_NAMES = [
        "utilization",
        "betweenness_centrality",
        "recovery_priority",
        "historical_failure_rate",
        "avg_response_time_norm",
        "error_rate_norm",
    ]

    def __init__(self) -> None:
        X, y = _generate_synthetic_data()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        self.rf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1)),
            ]
        )
        self.gb = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)),
            ]
        )
        self.rf.fit(X_train, y_train)
        self.gb.fit(X_train, y_train)

        # Blend predictions (simple average of probabilities)
        rf_proba = self.rf.predict_proba(X_test)[:, 1]
        gb_proba = self.gb.predict_proba(X_test)[:, 1]
        ensemble_proba = (rf_proba + gb_proba) / 2
        ensemble_pred = (ensemble_proba >= 0.5).astype(int)

        self.evaluation: dict = {
            "training_samples": len(X_train),
            "test_samples": len(X_test),
            "accuracy": round(float(accuracy_score(y_test, ensemble_pred)), 4),
            "precision": round(float(precision_score(y_test, ensemble_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, ensemble_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, ensemble_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, ensemble_proba)), 4),
            "class_report": classification_report(y_test, ensemble_pred, output_dict=True),
            "feature_importances": {
                name: round(float(imp), 4)
                for name, imp in zip(
                    self.FEATURE_NAMES,
                    self.rf.named_steps["clf"].feature_importances_,
                )
            },
        }

    def predict(self, X: np.ndarray) -> list[dict]:
        """Return per-node failure probability and binary prediction."""
        rf_proba = self.rf.predict_proba(X)[:, 1]
        gb_proba = self.gb.predict_proba(X)[:, 1]
        ensemble_proba = (rf_proba + gb_proba) / 2
        return [
            {
                "failure_probability": round(float(p), 4),
                "predicted_failure": bool(p >= 0.5),
            }
            for p in ensemble_proba
        ]


# Single global instance — trained once at startup
_model = _FailurePredictionModel()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_model_evaluation() -> dict:
    """Return training/evaluation metrics for the global model."""
    return _model.evaluation


def predict_failures(
    nodes: list[dict],
    centrality: dict[str, float],
) -> list[dict]:
    """
    Predict failure probability for each node.

    Each node dict must have: id, capacity, demand, recovery_priority.
    ``centrality`` is a dict mapping node id → betweenness centrality.

    Missing historical features are imputed with dataset medians:
      historical_failure_rate = 0.12
      avg_response_time_norm  = 0.35
      error_rate_norm         = 0.08
    """
    rows = []
    for node in nodes:
        cap = node.get("capacity", 1)
        dem = node.get("demand", 0)
        utilization = dem / cap if cap > 0 else 1.0
        rows.append(
            [
                min(utilization, 1.5),
                centrality.get(node["id"], 0.0),
                node.get("recovery_priority", 0.5),
                node.get("historical_failure_rate", 0.12),
                node.get("avg_response_time_norm", 0.35),
                node.get("error_rate_norm", 0.08),
            ]
        )
    X = np.array(rows, dtype=float)
    predictions = _model.predict(X)
    return [
        {"node_id": node["id"], **pred}
        for node, pred in zip(nodes, predictions)
    ]
