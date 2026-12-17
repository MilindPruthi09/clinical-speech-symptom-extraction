from app import create_app
from clinical_speech.model import SymptomModel


def test_model_top_k_order_and_scores(synthetic_frame):
    model = SymptomModel.train(synthetic_frame, model_name="extra_trees")
    predictions = model.predict_top_k(["itching", "skin_rash"], k=3)
    assert len(predictions) == 3
    scores = [item["model_score"] for item in predictions]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)


def test_api_prediction_and_no_symptom_422(synthetic_data_dir):
    app = create_app({"DATA_DIR": synthetic_data_dir, "TESTING": True})
    client = app.test_client()

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    response = client.post(
        "/api/predict",
        json={"text": "I have itching and a skin rash, but no fever."},
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["recognised_symptoms"] == ["itching", "skin_rash"]
    assert payload["negated_symptoms"] == ["high_fever"]
    assert len(payload["predictions"]) == 3
    assert "not a diagnosis" in payload["disclaimer"]

    empty = client.post("/api/predict", json={"text": "I feel unwell."})
    assert empty.status_code == 422
    assert empty.get_json()["recognised_symptoms"] == []


def test_model_rejects_empty_and_unknown_symptoms(synthetic_frame):
    import pytest

    model = SymptomModel.train(synthetic_frame, model_name="logistic_regression")
    with pytest.raises(ValueError):
        model.predict_top_k([])
    with pytest.raises(ValueError):
        model.predict_top_k(["not_a_symptom"])
    predictions = model.predict_top_k(["itching", "itching", "skin_rash"], k=3)
    assert sum(item["model_score"] for item in predictions) <= 1.0 + 1e-9


def test_api_index_symptoms_and_invalid_payloads(synthetic_data_dir):
    app = create_app({"DATA_DIR": synthetic_data_dir, "TESTING": True})
    client = app.test_client()

    index = client.get("/")
    assert index.status_code == 200
    assert b"not a diagnosis" in index.data

    symptoms = client.get("/api/symptoms")
    assert symptoms.status_code == 200
    assert symptoms.get_json()["count"] == 5

    for payload in [{}, {"text": ""}, {"text": 123}, {"text": "x" * 5001}]:
        assert client.post("/api/predict", json=payload).status_code == 422
    assert client.post("/api/predict", json=["not", "a", "dict"]).status_code == 422
    assert client.get("/api/predict").status_code == 405
    assert client.get("/api/nope").status_code == 404
    assert client.post("/api/transcribe", data={}).status_code == 400
