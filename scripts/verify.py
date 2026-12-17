"""Verify dataset shape, overlap, and a smoke prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from clinical_speech.data import (  # noqa: E402
    TARGET_COLUMN,
    dataset_summary,
    feature_columns,
    load_csv,
    vector_groups,
)
from clinical_speech.extraction import SymptomExtractor  # noqa: E402
from clinical_speech.model import DEFAULT_MODEL_NAME, SymptomModel  # noqa: E402


def main() -> int:
    training = load_csv(BASE_DIR / "data" / "training.csv")
    testing = load_csv(BASE_DIR / "data" / "testing.csv")
    summary = dataset_summary(training)
    print("Training summary:", summary)
    print("Testing summary:", dataset_summary(testing))

    expected = {
        "rows": 4920,
        "symptom_features": 131,
        "conditions": 41,
        "unique_symptom_vectors": 304,
    }
    failures = [
        f"{key}: got {summary[key]}, expected {value}"
        for key, value in expected.items()
        if summary[key] != value
    ]

    train_groups = set(vector_groups(training))
    test_groups = set(vector_groups(testing))
    overlap = len(train_groups & test_groups)
    print(f"Testing vectors overlapping training: {overlap}/{len(test_groups)}")
    if overlap != len(test_groups):
        failures.append("Expected every Testing.csv vector to overlap training")

    extractor = SymptomExtractor(feature_columns(training))
    extraction = extractor.extract("I have itching and a skin rash, but no fever.")
    print("Extraction smoke test:", extraction)
    if "itching" not in extraction.recognised or "skin_rash" not in extraction.recognised:
        failures.append("Extraction smoke test did not recognise expected symptoms")
    if "high_fever" not in extraction.negated:
        failures.append("Extraction smoke test did not negate fever")

    if list(training.columns) != list(testing.columns):
        failures.append("Training/testing cleaned schemas differ")

    report_path = BASE_DIR / "reports" / "evaluation.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        print("Evaluation selected model:", report.get("selected_model"))
        if report.get("selected_model") != DEFAULT_MODEL_NAME:
            failures.append(
                "DEFAULT_MODEL_NAME does not match reports/evaluation.json "
                f"({DEFAULT_MODEL_NAME} != {report.get('selected_model')})"
            )
    else:
        failures.append("reports/evaluation.json is missing; run scripts/evaluate.py")

    model = SymptomModel.train(training)
    predictions = model.predict_top_k(extraction.recognised, k=3)
    print(f"Prediction smoke test ({model.model_name}):", predictions)
    if len(predictions) != 3:
        failures.append("Prediction smoke test did not return top 3")
    scores = [item["model_score"] for item in predictions]
    if scores != sorted(scores, reverse=True) or not all(
        0.0 <= score <= 1.0 for score in scores
    ):
        failures.append("Prediction scores are not descending values in [0, 1]")

    if failures:
        print("FAILED:")
        for failure in failures:
            print("-", failure)
        return 1
    print("All verification checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
