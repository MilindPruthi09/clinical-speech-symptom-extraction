"""Model definitions and top-k prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, ComplementNB
from sklearn.tree import DecisionTreeClassifier

from .data import TARGET_COLUMN, deduplicate, feature_columns

# Default served model.  This must match "selected_model" in
# reports/evaluation.json; scripts/verify.py checks that it does.
DEFAULT_MODEL_NAME = "logistic_regression"

DISCLAIMER = (
    "Research prototype only — not a medical device and not a diagnosis. "
    "Model scores are not clinical probabilities or risk estimates. "
    "Seek qualified medical advice for symptoms or health concerns."
)


def candidate_models(random_state: int = 42) -> dict[str, object]:
    """Small, interpretable candidate set for grouped evaluation."""
    return {
        "decision_tree": DecisionTreeClassifier(
            min_samples_split=20, random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
        ),
        "bernoulli_nb": BernoulliNB(alpha=1.0),
        "complement_nb": ComplementNB(alpha=1.0),
    }


@dataclass
class SymptomModel:
    estimator: object
    symptoms: list[str]
    model_name: str

    @classmethod
    def train(
        cls, data: pd.DataFrame, model_name: str = DEFAULT_MODEL_NAME
    ) -> "SymptomModel":
        """Train once on deduplicated unique vector/label pairs."""
        models = candidate_models()
        if model_name not in models:
            raise ValueError(
                f"Unknown model {model_name!r}; choose from {sorted(models)}"
            )
        training = deduplicate(data)
        symptoms = feature_columns(training)
        estimator = models[model_name]
        estimator.fit(training[symptoms].to_numpy(), training[TARGET_COLUMN])
        return cls(estimator=estimator, symptoms=symptoms, model_name=model_name)

    def predict_top_k(
        self, recognised_symptoms: list[str], k: int = 3
    ) -> list[dict[str, float | str]]:
        if k < 1:
            raise ValueError("k must be at least 1")
        recognised_symptoms = list(dict.fromkeys(recognised_symptoms))
        if not recognised_symptoms:
            raise ValueError("At least one recognised symptom is required")
        unknown = sorted(set(recognised_symptoms) - set(self.symptoms))
        if unknown:
            raise ValueError(f"Unknown symptoms: {unknown}")

        vector = np.zeros((1, len(self.symptoms)), dtype=int)
        index = {symptom: i for i, symptom in enumerate(self.symptoms)}
        for symptom in recognised_symptoms:
            vector[0, index[symptom]] = 1

        if hasattr(self.estimator, "predict_proba"):
            scores = np.asarray(self.estimator.predict_proba(vector))[0]
        else:  # pragma: no cover - all configured candidates expose proba
            predicted = self.estimator.predict(vector)[0]
            scores = np.array(
                [1.0 if label == predicted else 0.0 for label in self.estimator.classes_]
            )

        if not np.all(np.isfinite(scores)) or scores.sum() <= 0:
            raise ValueError("Model returned invalid scores")
        scores = scores / scores.sum()
        order = np.argsort(-scores, kind="stable")[:k]
        return [
            {
                "condition": str(self.estimator.classes_[i]),
                "model_score": float(scores[i]),
            }
            for i in order
        ]
