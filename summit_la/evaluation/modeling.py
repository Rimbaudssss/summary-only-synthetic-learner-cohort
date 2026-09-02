from __future__ import annotations

from dataclasses import dataclass
import warnings
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from summit_la.config import DatasetSpec


def make_model(model_name: str, random_state: int = 0):
    model_name = model_name.lower()
    if model_name == "logistic":
        return LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs")
    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
    if model_name in {"hgb", "histgb"}:
        return HistGradientBoostingClassifier(random_state=random_state)
    if model_name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=random_state,
        )
    if model_name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except Exception as exc:
            raise RuntimeError("lightgbm is not installed. Install lightgbm or use --model hgb.") from exc
        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=31,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=8,
            verbosity=-1,
        )
    if model_name in {"xgboost", "xgb"}:
        try:
            from xgboost import XGBClassifier
        except Exception as exc:
            raise RuntimeError("xgboost is not installed. Install xgboost or use --model hgb.") from exc
        return XGBClassifier(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=5,
            min_child_weight=1.0,
            subsample=1.0,
            colsample_bytree=1.0,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=random_state,
            n_jobs=8,
        )
    raise ValueError(f"Unknown model: {model_name}")


def make_pipeline(spec: DatasetSpec, model_name: str = "logistic", random_state: int = 0) -> Pipeline:
    cat_cols = [c for c in spec.categorical_cols if c]
    num_cols = [c for c in spec.numeric_cols if c]
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=None)),
        ]
    )
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )
    pre = ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, cat_cols),
            ("num", num_pipe, num_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )
    return Pipeline(steps=[("preprocess", pre), ("model", make_model(model_name, random_state=random_state))])


def _proba(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=(
                    "X does not have valid feature names, but LGBMClassifier "
                    "was fitted with feature names"
                ),
                category=UserWarning,
            )
            return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-scores))
    pred = model.predict(X)
    return pred.astype(float)


def top_k_recall(y_true: np.ndarray, y_score: np.ndarray, k: float = 0.10) -> float:
    n = len(y_true)
    m = max(1, int(np.ceil(n * k)))
    idx = np.argsort(-y_score)[:m]
    positives = y_true.sum()
    if positives <= 0:
        return float("nan")
    return float(y_true[idx].sum() / positives)


def top_k_precision(y_true: np.ndarray, y_score: np.ndarray, k: float = 0.10) -> float:
    n = len(y_true)
    m = max(1, int(np.ceil(n * k)))
    idx = np.argsort(-y_score)[:m]
    return float(y_true[idx].mean())


def expected_calibration_error(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_score >= lo) & (y_score < hi if i < n_bins - 1 else y_score <= hi)
        if not mask.any():
            continue
        conf = y_score[mask].mean()
        acc = y_true[mask].mean()
        ece += mask.mean() * abs(acc - conf)
    return float(ece)


def evaluate_predictions(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= threshold).astype(int)
    out: Dict[str, float] = {}
    try:
        out["auroc"] = float(roc_auc_score(y_true, y_score))
    except Exception:
        out["auroc"] = float("nan")
    try:
        out["auprc"] = float(average_precision_score(y_true, y_score))
    except Exception:
        out["auprc"] = float("nan")
    out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    out["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    out["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    out["top10_recall"] = top_k_recall(y_true, y_score, 0.10)
    out["top20_recall"] = top_k_recall(y_true, y_score, 0.20)
    out["precision_at_10pct"] = top_k_precision(y_true, y_score, 0.10)
    out["precision_at_20pct"] = top_k_precision(y_true, y_score, 0.20)
    try:
        out["brier"] = float(brier_score_loss(y_true, y_score))
    except Exception:
        out["brier"] = float("nan")
    out["ece"] = expected_calibration_error(y_true, y_score)
    return out


def train_and_evaluate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    spec: DatasetSpec,
    model_name: str = "logistic",
    random_state: int = 0,
) -> tuple[Pipeline, Dict[str, float], np.ndarray]:
    features = spec.categorical_cols + spec.numeric_cols
    X_train = train_df[features].copy()
    y_train = train_df[spec.target_col].astype(int).values
    X_test = test_df[features].copy()
    y_test = test_df[spec.target_col].astype(int).values
    pipe = make_pipeline(spec, model_name=model_name, random_state=random_state)
    if model_name.lower() in {"mlp", "xgboost", "xgb"}:
        sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
        pipe.fit(X_train, y_train, model__sample_weight=sample_weight)
    else:
        pipe.fit(X_train, y_train)
    y_score = _proba(pipe, X_test)
    metrics = evaluate_predictions(y_test, y_score)
    return pipe, metrics, y_score
