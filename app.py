"""Flask entry point for the clinical speech symptom-extraction prototype.

Run locally:
    python app.py

Configuration is environment-based; see .env.example.  No database is used
and no name/email or other personal details are collected.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from clinical_speech.data import dataset_summary, load_csv  # noqa: E402
from clinical_speech.extraction import SymptomExtractor  # noqa: E402
from clinical_speech.model import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    DISCLAIMER,
    SymptomModel,
)
from clinical_speech.transcription import TranscriptionError, transcribe_audio  # noqa: E402


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def create_app(config: dict | None = None) -> Flask:
    app = Flask(__name__)
    try:
        max_upload = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    except ValueError:
        max_upload = 10 * 1024 * 1024
    app.config.update(MAX_CONTENT_LENGTH=max_upload)
    if config:
        app.config.update(config)

    data_dir = Path(app.config.get("DATA_DIR") or os.getenv("DATA_DIR", BASE_DIR / "data"))
    training_path = data_dir / "training.csv"
    model_name = (
        app.config.get("MODEL_NAME")
        or os.getenv("MODEL_NAME")
        or DEFAULT_MODEL_NAME
    )

    training = load_csv(training_path)
    model = SymptomModel.train(training, model_name=model_name)
    extractor = SymptomExtractor(model.symptoms)
    summary = dataset_summary(training)

    app.extensions["symptom_model"] = model
    app.extensions["symptom_extractor"] = extractor
    app.extensions["dataset_summary"] = summary

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            disclaimer=DISCLAIMER,
            model_name=model.model_name,
            summary=summary,
        )

    @app.get("/api/health")
    def health():
        return jsonify(
            status="ok",
            model=model.model_name,
            dataset=summary,
            disclaimer=DISCLAIMER,
        )

    @app.get("/api/symptoms")
    def symptoms():
        return jsonify(symptoms=model.symptoms, count=len(model.symptoms))

    @app.post("/api/predict")
    def predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            payload = {}
        raw_text = payload.get("text", "")
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        if len(text) > 5000:
            return (
                jsonify(
                    error="Please keep the symptom description under 5,000 characters.",
                    recognised_symptoms=[],
                    negated_symptoms=[],
                    disclaimer=DISCLAIMER,
                ),
                422,
            )
        if not text:
            return (
                jsonify(
                    error="Please describe at least one symptom.",
                    recognised_symptoms=[],
                    negated_symptoms=[],
                    disclaimer=DISCLAIMER,
                ),
                422,
            )

        extraction = extractor.extract(text)
        if not extraction.recognised:
            return (
                jsonify(
                    error=(
                        "No recognised symptoms were found. Please describe "
                        "specific symptoms, for example 'itching and skin rash'."
                    ),
                    recognised_symptoms=[],
                    negated_symptoms=extraction.negated,
                    disclaimer=DISCLAIMER,
                ),
                422,
            )

        predictions = model.predict_top_k(extraction.recognised, k=3)
        return jsonify(
            input_text=text,
            recognised_symptoms=extraction.recognised,
            negated_symptoms=extraction.negated,
            matched_phrases=extraction.matched_phrases,
            predictions=predictions,
            score_note=(
                "Model scores rank conditions within this prototype; they are "
                "not clinical probabilities or risk estimates."
            ),
            disclaimer=DISCLAIMER,
        )

    @app.post("/api/transcribe")
    def transcribe():
        upload = request.files.get("audio")
        if upload is None:
            return jsonify(error="No audio file was uploaded.", disclaimer=DISCLAIMER), 400
        audio_bytes = upload.read()
        if not audio_bytes:
            return jsonify(error="The uploaded audio file was empty.", disclaimer=DISCLAIMER), 400
        try:
            transcript = transcribe_audio(audio_bytes, upload.filename or "recording.webm")
        except TranscriptionError as exc:
            return jsonify(error=str(exc), disclaimer=DISCLAIMER), 422
        return jsonify(
            transcript=transcript,
            privacy_note=(
                "Audio was processed in a temporary file and sent to Google's "
                "speech service for transcription; it was not stored by this app."
            ),
            disclaimer=DISCLAIMER,
        )

    @app.errorhandler(404)
    def not_found(_error):
        if request.path.startswith("/api/"):
            return jsonify(error="Not found.", disclaimer=DISCLAIMER), 404
        return _error

    @app.errorhandler(405)
    def method_not_allowed(_error):
        if request.path.startswith("/api/"):
            return jsonify(error="Method not allowed.", disclaimer=DISCLAIMER), 405
        return _error

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="Audio upload is too large.", disclaimer=DISCLAIMER), 413

    return app


app = None


def main() -> None:
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    debug = _env_bool("FLASK_DEBUG", default=False)
    create_app().run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
elif _env_bool("CREATE_APP_ON_IMPORT", default=False):
    # Optional WSGI convenience; local runs and tests use create_app().
    app = create_app()
