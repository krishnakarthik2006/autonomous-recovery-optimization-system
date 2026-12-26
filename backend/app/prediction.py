"""
Network Failure Prediction — Scenario-Trained Risk Scoring
============================================================
IMPORTANT FRAMING
-----------------
This module does NOT predict real historical failures.
Training labels are Bernoulli draws derived from RTS-GMLC generator statistics
(FOR, MTTR, utilization). The model learns a risk score, not a calibrated
failure probability from observed outage events.

Accurate description: "scenario-trained risk scoring using RTS-GMLC parameters"

Design
------
1. SIX CONSISTENT FEATURES used in both training and prediction:
     utilization, betweenness_centrality, recovery_priority,
     historical_failure_rate, avg_response_time_norm, error_rate_norm

2. GENERATOR → BUS MISMATCH RESOLVED:
   Training data is at generator level (one observation per generator per
   scenario window).  Prediction is at bus / node level.  The same six features
   are computed at both levels — no extra interaction features are added so
   the feature space is identical during training and prediction.

3. BASELINE COMPARISON:
   The ensemble is compared against a DummyClassifier, LogisticRegression,
   standalone RandomForest, and standalone GradientBoosting.

4. CALIBRATION:
   Probabilities are calibrated with CalibratedClassifierCV (isotonic regression)
   after SMOTE resampling so they can be used as risk scores.

5. STRATIFIED SPLIT:
   Train/test split is stratified by failure label to preserve class ratios.
   A second group-based split (by generator UID) is attempted; it falls back
   to stratified split if it produces a degenerate test set.

6. METRICS: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, 95% bootstrap CI.
"""

from __future__ import annotations

import warnings
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    precision_recall_curve,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    _SMOTE_AVAILABLE = True
except ImportError:
    _SMOTE_AVAILABLE = False

# ---------------------------------------------------------------------------
# Feature names — MUST match the order in predict_failures()
# No interaction features: training and prediction use the same 6 columns.
# ---------------------------------------------------------------------------

FEATURE_NAMES = [
    "utilization",
    "betweenness_centrality",
    "recovery_priority",
    "historical_failure_rate",
    "avg_response_time_norm",
    "error_rate_norm",
]

_N_SYNTHETIC = 2_500
_RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_training_data() -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Load scenario-generated observations from RTS-GMLC generator statistics.
    Returns (X, y, groups) where groups enables generator-based splitting.
    Returns (X, y, None) with synthetic data if dataset is unavailable.
    """
    try:
        from .data_ingestion import generate_rts_failure_scenarios
        observations = generate_rts_failure_scenarios(n_scenarios=800, seed=42)
        if not observations:
            raise ValueError("No observations generated")

        gen_uids = sorted({o["generator_uid"] for o in observations})
        uid_to_group = {uid: i for i, uid in enumerate(gen_uids)}

        X_rows, y_rows, groups = [], [], []
        for o in observations:
            # Exactly 6 features — same order as FEATURE_NAMES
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

        X = np.array(X_rows, dtype=float)
        y = np.array(y_rows, dtype=int)
        g = np.array(groups, dtype=int)

        pos_rate = float(y.mean())
        if pos_rate < 0.02 or pos_rate > 0.98:
            raise ValueError(f"Degenerate class balance: {pos_rate:.3f}")

        return X, y, g

    except Exception:
        return _synthetic_data()


def _synthetic_data() -> tuple[np.ndarray, np.ndarray, None]:
    """Fallback synthetic dataset with realistic distributions."""
    n = _N_SYNTHETIC
    utilization  = np.clip(_RNG.beta(2, 5, n) * 1.2, 0, 1.5)
    centrality   = np.clip(_RNG.exponential(0.08, n), 0, 1)
    priority     = _RNG.uniform(0, 1, n)
    failure_rate = _RNG.beta(1.5, 8, n)
    resp_time    = np.clip(_RNG.beta(2, 4, n) + 0.1 * utilization, 0, 1)
    error_rate   = np.clip(_RNG.beta(1, 10, n) + 0.15 * utilization, 0, 1)

    X = np.column_stack([utilization, centrality, priority,
                          failure_rate, resp_time, error_rate])
    logit = (3.5 * utilization + 2.0 * centrality - 0.8 * priority
             + 4.0 * failure_rate + 1.5 * resp_time + 2.5 * error_rate - 3.0)
    prob = 1 / (1 + np.exp(-logit))
    y = (_RNG.uniform(size=n) < prob).astype(int)
    return X, y, None


# ---------------------------------------------------------------------------
# Threshold selection — maximise F1 on validation set
# ---------------------------------------------------------------------------

def _best_threshold(y_val: np.ndarray, proba_val: np.ndarray) -> float:
    if len(np.unique(y_val)) < 2:
        return 0.5
    precisions, recalls, thresholds = precision_recall_curve(y_val, proba_val)
    f1 = np.where(
        (precisions + recalls) > 0,
        2 * precisions * recalls / (precisions + recalls),
        0.0,
    )
    best_idx = int(np.argmax(f1[:-1]))
    return float(np.clip(thresholds[best_idx], 0.05, 0.95))


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------

def _bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray,
                  n_boot: int = 500, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = [
        accuracy_score(y_true[idx := rng.integers(0, n, n)], y_pred[idx])
        for _ in range(n_boot)
    ]
    return {
        "ci_lower_95": round(float(np.percentile(scores, 2.5)), 4),
        "ci_upper_95": round(float(np.percentile(scores, 97.5)), 4),
    }


# ---------------------------------------------------------------------------
# Baseline comparison
# ---------------------------------------------------------------------------

def _evaluate_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Train and evaluate four baselines. Returns a comparison dict."""
    baselines = {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent", random_state=42),
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                           random_state=42, n_jobs=-1)),
        ]),
        "gradient_boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                                random_state=42)),
        ]),
    }

    results = {}
    for name, model in baselines.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            try:
                proba = model.predict_proba(X_test)[:, 1]
                roc = round(float(roc_auc_score(y_test, proba)), 4)
                pr = round(float(average_precision_score(y_test, proba)), 4)
            except Exception:
                roc, pr = None, None

        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "roc_auc": roc,
            "pr_auc": pr,
        }
    return results


# ---------------------------------------------------------------------------
# Main model class
# ---------------------------------------------------------------------------

class _RiskScoringModel:
    """
    Scenario-trained risk scoring ensemble.
    Calibrated with isotonic regression so output scores are meaningful as
    relative risk proxies (not calibrated failure probabilities).
    """

    def __init__(self) -> None:
        X, y, groups = _load_training_data()

        # Determine data source
        from_rts = groups is not None
        data_source = (
            "RTS-GMLC scenario-simulated (labels are Bernoulli draws from FOR, not observed outages)"
            if from_rts
            else "synthetic fallback (RTS-GMLC dataset not found)"
        )

        # Split
        if from_rts:
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
            train_idx, test_idx = next(splitter.split(X, y, groups))
            X_tr_raw, X_test = X[train_idx], X[test_idx]
            y_tr_raw, y_test = y[train_idx], y[test_idx]

            if len(np.unique(y_test)) < 2 or len(np.unique(y_tr_raw)) < 2:
                X_tr_raw, X_test, y_tr_raw, y_test = train_test_split(
                    X, y, test_size=0.20, random_state=42, stratify=y
                )
                split_method = "stratified (group split degenerate)"
            else:
                split_method = "generator-group split"
        else:
            X_tr_raw, X_test, y_tr_raw, y_test = train_test_split(
                X, y, test_size=0.20, random_state=42, stratify=y
            )
            split_method = "stratified random"

        # Validation fold for threshold tuning (from training data only)
        X_train, X_val, y_train, y_val = train_test_split(
            X_tr_raw, y_tr_raw, test_size=0.15, random_state=0,
            stratify=y_tr_raw if len(np.unique(y_tr_raw)) > 1 else None,
        )

        # SMOTE — applied to training fold only, never validation or test
        smote_applied = False
        if _SMOTE_AVAILABLE and len(np.unique(y_train)) > 1:
            min_count = int(np.bincount(y_train).min())
            k = min(5, min_count - 1)
            if k >= 1:
                scaler = StandardScaler()
                X_train_sc = scaler.fit_transform(X_train)
                smote = SMOTE(sampling_strategy=0.4, k_neighbors=k, random_state=42)
                X_sm, y_sm = smote.fit_resample(X_train_sc, y_train)
                smote_applied = True
                self._smote_scaler = scaler
            else:
                X_sm, y_sm = X_train, y_train
        else:
            X_sm, y_sm = X_train, y_train

        # Ensemble classifiers
        base_rf = RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )
        base_gb = GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=4,
            subsample=0.8, random_state=42,
        )

        if smote_applied:
            base_rf.fit(X_sm, y_sm)
            base_gb.fit(X_sm, y_sm)
            X_val_sc = scaler.transform(X_val)
            X_test_sc = scaler.transform(X_test)
            # Calibrate on un-resampled scaled validation data
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cal_rf = CalibratedClassifierCV(base_rf, cv="prefit", method="isotonic")
                cal_gb = CalibratedClassifierCV(base_gb, cv="prefit", method="isotonic")
                cal_rf.fit(X_val_sc, y_val)
                cal_gb.fit(X_val_sc, y_val)
            self._rf = cal_rf
            self._gb = cal_gb
            self._use_smote = True

            val_proba = (cal_rf.predict_proba(X_val_sc)[:, 1] +
                         cal_gb.predict_proba(X_val_sc)[:, 1]) / 2
            test_proba = (cal_rf.predict_proba(X_test_sc)[:, 1] +
                          cal_gb.predict_proba(X_test_sc)[:, 1]) / 2
        else:
            # Pipeline with scaler + calibration
            self._rf = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", CalibratedClassifierCV(base_rf, cv=3, method="isotonic")),
            ])
            self._gb = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", CalibratedClassifierCV(base_gb, cv=3, method="isotonic")),
            ])
            self._use_smote = False
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._rf.fit(X_sm, y_sm)
                self._gb.fit(X_sm, y_sm)
            val_proba = (self._rf.predict_proba(X_val)[:, 1] +
                         self._gb.predict_proba(X_val)[:, 1]) / 2
            test_proba = (self._rf.predict_proba(X_test)[:, 1] +
                          self._gb.predict_proba(X_test)[:, 1]) / 2

        # Threshold
        self.threshold = _best_threshold(y_val, val_proba)
        test_pred = (test_proba >= self.threshold).astype(int)
        ci = _bootstrap_ci(y_test, test_pred)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                roc_auc = round(float(roc_auc_score(y_test, test_proba)), 4)
                pr_auc = round(float(average_precision_score(y_test, test_proba)), 4)
            except ValueError:
                roc_auc, pr_auc = None, None

        # Baseline comparison (on un-resampled training data and same test set)
        baselines = _evaluate_baselines(X_tr_raw, y_tr_raw, X_test, y_test)

        # Feature importances (from base_rf, pre-calibration)
        importances = dict(zip(FEATURE_NAMES, base_rf.feature_importances_))

        self.evaluation: dict = {
            "module_description": (
                "Scenario-trained risk scoring. Labels are Bernoulli draws from "
                "RTS-GMLC FOR values, not observed outage events. Output is a "
                "relative risk score, not a calibrated real-world failure probability."
            ),
            "data_source": data_source,
            "split_method": split_method,
            "smote_applied": smote_applied,
            "calibrated": True,
            "training_samples": int(len(X_sm)),
            "test_samples": int(len(X_test)),
            "positive_class_rate_train": round(float(np.mean(y_sm)), 4),
            "positive_class_rate_test": round(float(np.mean(y_test)), 4),
            "classification_threshold": round(self.threshold, 4),
            "accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
            "accuracy_ci_95": ci,
            "precision": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, test_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, test_pred, zero_division=0)), 4),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "class_report": classification_report(
                y_test, test_pred, output_dict=True, zero_division=0
            ),
            "feature_importances": {k: round(v, 4) for k, v in importances.items()},
            "baseline_comparison": baselines,
        }

    def predict(self, X: np.ndarray) -> list[dict]:
        """X must have exactly 6 columns matching FEATURE_NAMES."""
        if self._use_smote:
            Xs = self._smote_scaler.transform(X)
            rf_p = self._rf.predict_proba(Xs)[:, 1]
            gb_p = self._gb.predict_proba(Xs)[:, 1]
        else:
            rf_p = self._rf.predict_proba(X)[:, 1]
            gb_p = self._gb.predict_proba(X)[:, 1]
        ensemble = (rf_p + gb_p) / 2
        return [
            {
                "failure_probability": round(float(p), 4),
                "predicted_failure": bool(p >= self.threshold),
            }
            for p in ensemble
        ]


# Single global instance — trained once at startup
_model = _RiskScoringModel()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_model_evaluation() -> dict:
    return _model.evaluation


def predict_failures(
    nodes: list[dict],
    centrality: dict[str, float],
) -> list[dict]:
    """
    Predict risk score for each node.

    Uses exactly 6 features (same as training):
      utilization, betweenness_centrality, recovery_priority,
      historical_failure_rate, avg_response_time_norm, error_rate_norm
    """
    rows = []
    for node in nodes:
        cap = node.get("capacity", 1)
        dem = node.get("demand", 0)
        utilization = min(dem / cap if cap > 0 else 1.0, 1.5)
        rows.append([
            utilization,
            centrality.get(node["id"], 0.0),          # from live graph
            node.get("recovery_priority", 0.5),
            node.get("historical_failure_rate", 0.12),
            node.get("avg_response_time_norm", 0.35),
            node.get("error_rate_norm", 0.08),
        ])
    X = np.array(rows, dtype=float)
    predictions = _model.predict(X)
    return [{"node_id": node["id"], **pred} for node, pred in zip(nodes, predictions)]
