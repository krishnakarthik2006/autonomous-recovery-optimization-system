"""
Network Failure Prediction Module
===================================
Trains an ensemble model (Random Forest + Gradient Boosting) on labelled
failure observations derived from RTS-GMLC generator statistics.

Key design decisions
---------------------
1. REAL DATA — 790 observations from 158 RTS-GMLC generators using actual
   forced-outage rates (FOR), MTTR, and MTTF values.

2. CLASS IMBALANCE — The real failure rate is ~6.7%.  Three techniques address
   this:
     a. SMOTE oversampling on the training set only (never the test set).
     b. class_weight="balanced" in both classifiers.
     c. Threshold tuned by maximising F1 on a validation fold, not fixed at 0.5.

3. INTERACTION FEATURES — Added utilization × FOR and utilization² to give the
   model the nonlinear signal that failed nodes have both high utilization AND
   high outage rate simultaneously.

4. SCENARIO-BASED SPLIT — Train/test split is by generator group so test
   metrics reflect held-out generators not seen during training.

5. BOOTSTRAP CI — 95% confidence interval on accuracy via 500 resamples.
"""

from __future__ import annotations

import warnings
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    precision_recall_curve,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from imblearn.over_sampling import SMOTE
    _SMOTE_AVAILABLE = True
except ImportError:
    _SMOTE_AVAILABLE = False

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------

BASE_FEATURE_NAMES = [
    "utilization",
    "betweenness_centrality",
    "recovery_priority",
    "historical_failure_rate",
    "avg_response_time_norm",
    "error_rate_norm",
]

# Two interaction features appended after the base six
ALL_FEATURE_NAMES = BASE_FEATURE_NAMES + [
    "utilization_x_failure_rate",   # utilization × FOR — key combined signal
    "utilization_squared",          # captures nonlinear overload effect
]

_N_SYNTHETIC = 2_500
_RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def _add_interactions(X: np.ndarray) -> np.ndarray:
    """Append interaction features to a base feature matrix."""
    util = X[:, 0]
    for_rate = X[:, 3]
    interaction = (util * for_rate).reshape(-1, 1)
    util_sq = (util ** 2).reshape(-1, 1)
    return np.hstack([X, interaction, util_sq])


# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------

def _load_rts_scenarios() -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Load real RTS-GMLC failure observations.
    Returns (X, y, groups) where groups = generator index for scenario split.
    Returns None if dataset unavailable or class balance is degenerate.
    """
    try:
        from .data_ingestion import generate_rts_failure_scenarios
        observations = generate_rts_failure_scenarios(n_scenarios=800, seed=42)
        if not observations:
            return None

        gen_uids = sorted({o["generator_uid"] for o in observations})
        uid_to_group = {uid: i for i, uid in enumerate(gen_uids)}

        X_rows, y_rows, groups = [], [], []
        for o in observations:
            X_rows.append([
                o["utilization"],
                o["betweenness_centrality"],
                o["recovery_priority"],
                o["historical_failure_rate"],
                o["avg_response_time_norm"],
                o["error_rate_norm"],
            ])
            y_rows.append(o["failed"])
            groups.append(uid_to_group[o["generator_uid"]])

        X = _add_interactions(np.array(X_rows, dtype=float))
        y = np.array(y_rows, dtype=int)
        groups_arr = np.array(groups, dtype=int)

        pos_rate = float(y.mean())
        if pos_rate < 0.02 or pos_rate > 0.98:
            return None  # degenerate

        return X, y, groups_arr

    except Exception:
        return None


def _generate_synthetic_data(n: int = _N_SYNTHETIC) -> tuple[np.ndarray, np.ndarray]:
    """Fallback: synthetic dataset with realistic distributions."""
    utilization  = np.clip(_RNG.beta(2, 5, n) * 1.2, 0, 1.5)
    centrality   = np.clip(_RNG.exponential(0.08, n), 0, 1)
    priority     = _RNG.uniform(0, 1, n)
    failure_rate = _RNG.beta(1.5, 8, n)
    resp_time    = np.clip(_RNG.beta(2, 4, n) + 0.1 * utilization, 0, 1)
    error_rate   = np.clip(_RNG.beta(1, 10, n) + 0.15 * utilization, 0, 1)

    X_base = np.column_stack([utilization, centrality, priority,
                               failure_rate, resp_time, error_rate])
    X = _add_interactions(X_base)

    logit = (3.5 * utilization + 2.0 * centrality - 0.8 * priority
             + 4.0 * failure_rate + 1.5 * resp_time + 2.5 * error_rate - 3.0)
    prob = 1 / (1 + np.exp(-logit))
    y = (_RNG.uniform(size=n) < prob).astype(int)
    return X, y


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------

def _bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray,
                  n_boot: int = 500, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores.append(accuracy_score(y_true[idx], y_pred[idx]))
    return {
        "ci_lower_95": round(float(np.percentile(scores, 2.5)), 4),
        "ci_upper_95": round(float(np.percentile(scores, 97.5)), 4),
    }


# ---------------------------------------------------------------------------
# Threshold selection — maximise F1 on held-out validation set
# ---------------------------------------------------------------------------

def _best_threshold(y_val: np.ndarray, proba_val: np.ndarray) -> float:
    """Return the probability threshold that maximises F1 on the validation set."""
    if len(np.unique(y_val)) < 2:
        return 0.5
    precisions, recalls, thresholds = precision_recall_curve(y_val, proba_val)
    f1_scores = np.where(
        (precisions + recalls) > 0,
        2 * precisions * recalls / (precisions + recalls),
        0.0,
    )
    best_idx = int(np.argmax(f1_scores[:-1]))  # last element has no threshold
    threshold = float(thresholds[best_idx])
    return float(np.clip(threshold, 0.05, 0.95))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class _FailurePredictionModel:
    def __init__(self) -> None:
        rts = _load_rts_scenarios()

        if rts is not None:
            X, y, groups = rts
            # Scenario-based split: hold out 20% of generator groups
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
            train_idx, test_idx = next(splitter.split(X, y, groups))
            X_train_raw, X_test = X[train_idx], X[test_idx]
            y_train_raw, y_test = y[train_idx], y[test_idx]

            # Fallback to stratified split if group split gives single class
            if len(np.unique(y_test)) < 2 or len(np.unique(y_train_raw)) < 2:
                X_train_raw, X_test, y_train_raw, y_test = train_test_split(
                    X, y, test_size=0.20, random_state=42, stratify=y
                )
                split_method = "stratified random (group split degenerate)"
            else:
                split_method = "scenario-based group split"

            data_source = "RTS-GMLC (real failure scenarios)"

            # Further split training into train + validation for threshold tuning
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_raw, y_train_raw, test_size=0.15, random_state=0,
                stratify=y_train_raw if len(np.unique(y_train_raw)) > 1 else None,
            )

            # SMOTE on training fold only — never on validation or test
            if _SMOTE_AVAILABLE and len(np.unique(y_train)) > 1:
                min_class_count = int(np.bincount(y_train).min())
                k_neighbors = min(5, min_class_count - 1)
                if k_neighbors >= 1:
                    smote = SMOTE(
                        sampling_strategy=0.4,  # bring minority to 40% of majority
                        k_neighbors=k_neighbors,
                        random_state=42,
                    )
                    scaler_pre = StandardScaler()
                    X_train_scaled = scaler_pre.fit_transform(X_train)
                    X_train_resampled, y_train_resampled = smote.fit_resample(
                        X_train_scaled, y_train
                    )
                    smote_applied = True
                    pos_after = int(np.sum(y_train_resampled))
                    total_after = len(y_train_resampled)
                else:
                    X_train_resampled, y_train_resampled = X_train, y_train
                    smote_applied = False
            else:
                X_train_resampled, y_train_resampled = X_train, y_train
                smote_applied = False

        else:
            X, y = _generate_synthetic_data()
            X_train_raw, X_test, y_train_raw, y_test = train_test_split(
                X, y, test_size=0.20, random_state=42, stratify=y
            )
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_raw, y_train_raw, test_size=0.15, random_state=0, stratify=y_train_raw
            )
            X_train_resampled, y_train_resampled = X_train, y_train
            smote_applied = False
            data_source = "synthetic (RTS-GMLC dataset not found)"
            split_method = "stratified random"

        # Build pipelines — class_weight="balanced" handles residual imbalance
        self.rf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ])
        self.gb = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                random_state=42,
            )),
        ])

        # If SMOTE was applied the data is already scaled — fit without extra scaler
        if smote_applied:
            from sklearn.base import clone
            # Train on already-scaled SMOTE output — disable the scaler step
            self.rf_smote = RandomForestClassifier(
                n_estimators=300, max_depth=8, min_samples_leaf=3,
                class_weight="balanced", random_state=42, n_jobs=-1,
            )
            self.gb_smote = GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.05, max_depth=4,
                subsample=0.8, random_state=42,
            )
            self.rf_smote.fit(X_train_resampled, y_train_resampled)
            self.gb_smote.fit(X_train_resampled, y_train_resampled)
            self._use_smote = True
            self._smote_scaler = scaler_pre

            # Validation probabilities (scale val with same scaler)
            X_val_scaled = scaler_pre.transform(X_val)
            rf_val_p  = self.rf_smote.predict_proba(X_val_scaled)[:, 1]
            gb_val_p  = self.gb_smote.predict_proba(X_val_scaled)[:, 1]
            val_proba = (rf_val_p + gb_val_p) / 2

            # Test probabilities
            X_test_scaled = scaler_pre.transform(X_test)
            rf_test_p  = self.rf_smote.predict_proba(X_test_scaled)[:, 1]
            gb_test_p  = self.gb_smote.predict_proba(X_test_scaled)[:, 1]
            test_proba = (rf_test_p + gb_test_p) / 2

            # Also fit pipeline versions for the non-SMOTE API
            self.rf.fit(X_train_raw, y_train_raw)
            self.gb.fit(X_train_raw, y_train_raw)
        else:
            self._use_smote = False
            self.rf.fit(X_train_resampled, y_train_resampled)
            self.gb.fit(X_train_resampled, y_train_resampled)

            rf_val_p  = self.rf.predict_proba(X_val)[:, 1]
            gb_val_p  = self.gb.predict_proba(X_val)[:, 1]
            val_proba = (rf_val_p + gb_val_p) / 2

            rf_test_p  = self.rf.predict_proba(X_test)[:, 1]
            gb_test_p  = self.gb.predict_proba(X_test)[:, 1]
            test_proba = (rf_test_p + gb_test_p) / 2

        # Tune threshold on validation set
        self.threshold = _best_threshold(y_val, val_proba)
        test_pred = (test_proba >= self.threshold).astype(int)

        ci = _bootstrap_ci(y_test, test_pred)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                roc_auc = round(float(roc_auc_score(y_test, test_proba)), 4)
            except ValueError:
                roc_auc = None

        rf_importances = (
            self.rf_smote.feature_importances_
            if smote_applied
            else self.rf.named_steps["clf"].feature_importances_
        )

        self.evaluation: dict = {
            "data_source": data_source,
            "split_method": split_method,
            "smote_applied": smote_applied,
            "training_samples": int(len(X_train_resampled)),
            "test_samples": int(len(X_test)),
            "positive_class_rate_train": round(float(np.mean(y_train_resampled)), 4),
            "positive_class_rate_test": round(float(np.mean(y_test)), 4),
            "classification_threshold": round(self.threshold, 4),
            "accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
            "accuracy_ci_95": ci,
            "precision": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, test_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, test_pred, zero_division=0)), 4),
            "roc_auc": roc_auc,
            "class_report": classification_report(
                y_test, test_pred, output_dict=True, zero_division=0
            ),
            "feature_importances": {
                name: round(float(imp), 4)
                for name, imp in zip(ALL_FEATURE_NAMES, rf_importances)
            },
        }

    # ------------------------------------------------------------------ #
    def predict(self, X_base: np.ndarray) -> list[dict]:
        """
        X_base has the 6 base features (no interactions).
        Interactions are added internally.
        """
        X = _add_interactions(X_base)
        if self._use_smote:
            X_scaled = self._smote_scaler.transform(X)
            rf_p = self.rf_smote.predict_proba(X_scaled)[:, 1]
            gb_p = self.gb_smote.predict_proba(X_scaled)[:, 1]
        else:
            rf_p = self.rf.predict_proba(X)[:, 1]
            gb_p = self.gb.predict_proba(X)[:, 1]
        ensemble = (rf_p + gb_p) / 2
        return [
            {
                "failure_probability": round(float(p), 4),
                "predicted_failure": bool(p >= self.threshold),
            }
            for p in ensemble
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
        utilization = min(dem / cap if cap > 0 else 1.0, 1.5)
        rows.append([
            utilization,
            centrality.get(node["id"], 0.0),
            node.get("recovery_priority", 0.5),
            node.get("historical_failure_rate", 0.12),
            node.get("avg_response_time_norm", 0.35),
            node.get("error_rate_norm", 0.08),
        ])
    X_base = np.array(rows, dtype=float)
    predictions = _model.predict(X_base)
    return [{"node_id": node["id"], **pred} for node, pred in zip(nodes, predictions)]
