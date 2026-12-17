"""Leakage-aware evaluation.

The source table contains many repeated symptom vectors.  Evaluation is
therefore performed on deduplicated vector/label pairs with
StratifiedGroupKFold, grouping by the exact symptom vector so identical
vectors cannot appear in both training and validation folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

from .data import TARGET_COLUMN, deduplicate, feature_columns, vector_groups
from .model import candidate_models


def _top_k_accuracy(y_true: np.ndarray, scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    top = np.argsort(-scores, axis=1)[:, :k]
    hits = [y_true[i] in labels[top[i]] for i in range(len(y_true))]
    return float(np.mean(hits))


def _multiclass_brier(y_true: np.ndarray, scores: np.ndarray, labels: np.ndarray) -> float:
    truth = np.zeros_like(scores, dtype=float)
    label_to_index = {label: i for i, label in enumerate(labels)}
    for row, label in enumerate(y_true):
        truth[row, label_to_index[label]] = 1.0
    return float(np.mean(np.sum((scores - truth) ** 2, axis=1)))


def evaluate_models(data: pd.DataFrame, max_splits: int = 5) -> dict:
    training = deduplicate(data)
    features = feature_columns(training)
    X = training[features].to_numpy()
    y = training[TARGET_COLUMN].to_numpy()
    groups = vector_groups(training).to_numpy()
    labels = np.array(sorted(pd.unique(y)))

    class_counts = pd.Series(y).value_counts()
    n_splits = int(min(max_splits, class_counts.min()))
    if n_splits < 2:
        raise ValueError("At least two unique vectors per condition are required")

    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=42
    )
    folds = list(splitter.split(X, y, groups))

    # Defensive leakage check: no vector group may cross a fold boundary.
    for train_idx, valid_idx in folds:
        overlap = set(groups[train_idx]) & set(groups[valid_idx])
        if overlap:
            raise AssertionError("Symptom-vector leakage across CV folds")

    results: dict[str, dict[str, float]] = {}
    for name, estimator in candidate_models().items():
        oof_scores = np.zeros((len(y), len(labels)), dtype=float)
        for train_idx, valid_idx in folds:
            model = clone(estimator)
            model.fit(X[train_idx], y[train_idx])
            fold_scores = model.predict_proba(X[valid_idx])
            for j, label in enumerate(model.classes_):
                oof_scores[valid_idx, list(labels).index(label)] = fold_scores[:, j]

        predicted = labels[np.argmax(oof_scores, axis=1)]
        clipped = np.clip(oof_scores, 1e-15, 1.0)
        clipped = clipped / clipped.sum(axis=1, keepdims=True)
        results[name] = {
            "accuracy": float(accuracy_score(y, predicted)),
            "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
            "top_3_accuracy": _top_k_accuracy(y, oof_scores, labels, 3),
            "log_loss": float(log_loss(y, clipped, labels=labels)),
            "multiclass_brier": _multiclass_brier(y, oof_scores, labels),
        }

    # Near-duplicate structure: exact-vector grouping stops identical rows
    # leaking, but the unique vectors themselves are one-bit variants of a
    # per-condition prototype.  Quantify that so perfect-looking scores are
    # not mistaken for clinical validity.
    distances = np.abs(X[:, None, :] - X[None, :, :]).sum(axis=2)
    np.fill_diagonal(distances, X.shape[1] + 1)
    nearest = np.argmin(distances, axis=1)
    near_duplicate = {
        "nearest_neighbour_hamming_distance_min": int(distances.min()),
        "nearest_neighbour_hamming_distance_max": int(
            distances[np.arange(len(y)), nearest].max()
        ),
        "nearest_neighbour_same_condition_fraction": float(
            np.mean(y[nearest] == y)
        ),
        "note": (
            "Every unique vector has a same-condition neighbour differing by "
            "one symptom; connected components at Hamming distance <= 1 are "
            "exactly the 41 conditions. Grouped CV therefore measures "
            "recognition of synthetic prototype variants, not performance "
            "on independent patients."
        ),
    }

    selected = sorted(
        results,
        key=lambda name: (
            -results[name]["macro_f1"],
            -results[name]["top_3_accuracy"],
            results[name]["log_loss"],
            name,
        ),
    )[0]

    return {
        "method": (
            "Out-of-fold predictions on deduplicated vector/label pairs using "
            f"StratifiedGroupKFold(n_splits={n_splits}), grouped by exact "
            "symptom vector."
        ),
        "rows_before_deduplication": int(len(data)),
        "rows_evaluated": int(len(training)),
        "unique_symptom_vectors": int(len(set(groups))),
        "conditions": int(len(labels)),
        "symptom_features": int(len(features)),
        "n_splits": n_splits,
        "selected_model": selected,
        "selection_rule": "Highest macro-F1, then top-3 accuracy, then lowest log loss.",
        "models": results,
        "near_duplicate_analysis": near_duplicate,
        "testing_csv_note": (
            "Testing.csv is not used as an independent test set because its "
            "symptom vectors overlap the training table."
        ),
    }
