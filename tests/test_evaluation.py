from clinical_speech.evaluation import evaluate_models


def test_grouped_evaluation_on_synthetic_frame(synthetic_frame):
    results = evaluate_models(synthetic_frame)
    assert results["rows_before_deduplication"] == len(synthetic_frame)
    assert results["rows_evaluated"] == 6
    assert results["unique_symptom_vectors"] == 6
    assert results["selected_model"] in results["models"]
    for metrics in results["models"].values():
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["macro_f1"] <= 1.0
        assert 0.0 <= metrics["top_3_accuracy"] <= 1.0
        assert metrics["log_loss"] >= 0.0
        assert metrics["multiclass_brier"] >= 0.0
