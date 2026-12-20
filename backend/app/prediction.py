"""
Network Failure Prediction Module
===================================
Trains an ensemble model (Random Forest + Gradient Boosting) on labelled
failure observations derived from RTS-GMLC generator statistics (FOR, MTTR,
MTTF) when the dataset is available, falling back to synthetic data otherwise.

Key improvements over the previous version
-------------------------------------------
1. Training data comes from independently generated failure scenarios using
   real RTS-GMLC forced-outage rates (FOR) and repair durations (MTTR).
2. Train / test split is by generator group (scenario-based split), not random
   row shuffle, so test metrics reflect held-out scenarios not seen during
   training.
3. The model evaluation dict reports the data source so callers know whether
   real or synthetic data was used.
4. Confidence intervals on accuracy are reported via bootstrap (200 resamples).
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
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Feature names (must stay in sync with _build_feature_row)
# ---------------------------------------------------------------------------

FEATURE_NAMES = [
    "utilization",
    "betweenness_centrality",
    "recovery_priority",
    "historical_failure_rate",
    "avg_response_time_norm",
    "error_rate_norm",
]

_N_SYNTHETIC = 2_000
_RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------

def _load_rts_scenarios() -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Try to load real RTS-GMLC failure observations.
    Returns (X, y, groups) or None if dataset is unavailable.
    groups = integer group IDs (one per generator) for scenario-based split.
    """
    try:
        from .data_ingestion import generate_rts_failure_scenarios
        observations = generate_rts_failure_scenarios(n_scenarios=800, seed=42)
        if not observations:
            return None

        X_rows, y_rows, groups = [], [], []
        gen_uids = sorted({obs["generator_uid"] for obs in observations})
        uid_to_group = {uid: i for i, uid in enumerate(gen_uids)}

        for obs in observations:
            X_rows.append([
                obs["utilization"],
                obs["betweenness_centrality"],
                obs["recovery_priority"],
                obs["historical_failure_rate"],
                obs["avg_response_time_norm"],
                obs["error_rate_norm"],
            ])
            y_rows.append(obs["failed"])
            groups.append(uid_to_group[obs["generator_uid"]])

        X = np.array(X_rows, dtype=float)
        y = np.array(y_rows, dtype=int)
        groups_arr = np.array(groups, dtype=int)

        # Only use group-based split if both classes have enough representation
        if y.mean() < 0.05 or y.mean() > 0.95:
            return None  # degenerate class balance — fall back to synthetic

        return X, y, groups_arr

    except Exception:
        return None


def _generate_synthetic_data(n: int = _N_SYNTHETIC) -> tuple[np.ndarray, np.ndarray]:
    """Fallback synthetic dataset with realistic feature distributions."""
    utilization = np.clip(_RNG.beta(2, 5, n) * 1.2, 0, 1.5)
    centrality = np.clip(_RNG.exponential(0.08, n), 0, 1)
    priority = _RNG.uniform(0, 1, n)
    failure_rate = _RNG.beta(1.5, 8, n)
    response_time = np.clip(_RNG.beta(2, 4, n) + 0.1 * utilization, 0, 1)
    error_rate = np.clip(_RNG.beta(1, 10, n) + 0.15 * utilization, 0, 1)

    X = np.column_stack([utilization, centrality, priority, failure_rate, response_time, error_rate])
    logit = (
        3.5 * utilization + 2.0 * centrality - 0.8 * priority
        + 4.0 * failure_rate + 1.5 * response_time + 2.5 * error_rate - 3.0
    )
    prob = 1 / (1 + np.exp(-logit))
    y = (_RNG.uniform(size=n) < prob).astype(int)
    return X, y


def _bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 200, seed: int = 0) -> dict:
    """Return 95% bootstrap confidence interval for accuracy."""
    rng = np.random.default_rng(seed)
    scores = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores.append(accuracy_score(y_true[idx], y_pred[idx]))
    return {
        "ci_lower_95": round(float(np.percentile(scores, 2.5)), 4),
        "ci_upper_95": round(float(np.percentile(scores, 97.5)), 4),
    }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class _FailurePredictionModel:
    def __init__(self) -> None:
        rts_data = _load_rts_scenarios()

        if rts_data is not None:
            X, y, groups = rts_data
            # Scenario-based split: hold out 20% of generator groups as test set.
            # Fall back to stratified random split if the group split produces a
            # degenerate test set (only one class present).
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
            train_idx, test_idx = next(splitter.split(X, y, groups))
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            if len(np.unique(y_test)) < 2:
                # Group split produced single-class test — fall back to stratified
                from sklearn.model_selection import train_test_split as tts
                X_train, X_test, y_train, y_test = tts(
                    X, y, test_size=0.20, random_state=42, stratify=y
                )
                data_source = "RTS-GMLC (real failure scenarios, stratified split)"
            else:
                data_source = "RTS-GMLC (real failure scenarios, scenario-based split)"
        else:
            X, y = _generate_synthetic_data()
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.20, random_state=42, stratify=y
            )
            data_source = "synthetic (RTS-GMLC dataset not found)"

        self.rf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=10,
                                           min_samples_leaf=5, random_state=42, n_jobs=-1)),
        ])
        self.gb = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(n_estimators=150, learning_rate=0.08,
                                                max_depth=4, random_state=42)),
        ])
        self.rf.fit(X_train, y_train)
        self.gb.fit(X_train, y_train)

        rf_proba = self.rf.predict_proba(X_test)[:, 1]
        gb_proba = self.gb.predict_proba(X_test)[:, 1]
        ensemble_proba = (rf_proba + gb_proba) / 2

        # Use a threshold tuned to the positive class rate rather than fixed 0.5
        # to avoid the degenerate F1=0 outcome on imbalanced real-world data.
        pos_rate = float(y_train.mean())
        threshold = max(0.1, min(0.5, pos_rate * 2))
        ensemble_pred = (ensemble_proba >= threshold).astype(int)
        self.threshold = threshold

        ci = _bootstrap_ci(y_test, ensemble_pred)

        # ROC-AUC requires both classes in the test set
        try:
            roc_auc = round(float(roc_auc_score(y_test, ensemble_proba)), 4)
        except ValueError:
            roc_auc = None

        self.evaluation: dict = {
            "data_source": data_source,
            "training_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "split_method": "scenario-based group split" if rts_data is not None else "stratified random split",
            "accuracy": round(float(accuracy_score(y_test, ensemble_pred)), 4),
            "accuracy_ci_95": ci,
            "precision": round(float(precision_score(y_test, ensemble_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, ensemble_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, ensemble_pred, zero_division=0)), 4),
            "roc_auc": roc_auc,
            "class_report": classification_report(y_test, ensemble_pred, output_dict=True),
            "feature_importances": {
                name: round(float(imp), 4)
                for name, imp in zip(
                    FEATURE_NAMES,
                    self.rf.named_steps["clf"].feature_importances_,
                )
            },
            "positive_class_rate_train": round(float(y_train.mean()), 4),
            "positive_class_rate_test": round(float(y_test.mean()), 4),
            "classification_threshold": round(threshold, 4),
        }

    def predict(self, X: np.ndarray) -> list[dict]:
        rf_proba = self.rf.predict_proba(X)[:, 1]
        gb_proba = self.gb.predict_proba(X)[:, 1]
        ensemble_proba = (rf_proba + gb_proba) / 2
        return [
            {
                "failure_probability": round(float(p), 4),
                "predicted_failure": bool(p >= self.threshold),
            }
            for p in ensemble_proba
        ]


# Single global instance — trained once at startup
_model = _FailurePredictionModel()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_model_evaluation() -> dict:
    return _model.evaluation


def predict_failures(
    nodes: list[dict],
    centrality: dict[str, float],
) -> list[dict]:
    rows = []
    for node in nodes:
        cap = node.get("capacity", 1)
        dem = node.get("demand", 0)
        utilization = dem / cap if cap > 0 else 1.0
        rows.append([
            min(utilization, 1.5),
            centrality.get(node["id"], 0.0),
            node.get("recovery_priority", 0.5),
            node.get("historical_failure_rate", 0.12),
            node.get("avg_response_time_norm", 0.35),
            node.get("error_rate_norm", 0.08),
        ])
    X = np.array(rows, dtype=float)
    predictions = _model.predict(X)
    return [{"node_id": node["id"], **pred} for node, pred in zip(nodes, predictions)]
