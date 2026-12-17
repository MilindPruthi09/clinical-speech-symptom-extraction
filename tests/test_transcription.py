from pathlib import Path
from types import SimpleNamespace

import pytest

from clinical_speech import transcription
from clinical_speech.transcription import TranscriptionError, transcribe_audio


class FakeRecognizer:
    def record(self, source):
        return object()

    def recognize_google(self, audio):
        return "itching and skin rash"


def fake_ffmpeg(command, **kwargs):
    Path(command[-1]).write_bytes(b"fake wav")
    return SimpleNamespace(returncode=0, stdout="", stderr="")


def test_transcription_success_with_mocks(monkeypatch):
    monkeypatch.setattr(transcription, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    # Avoid requiring a real WAV by replacing SpeechRecognition's AudioFile.
    import speech_recognition as sr

    class FakeAudioFile:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return object()

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(sr, "AudioFile", FakeAudioFile)
    transcript = transcribe_audio(
        b"fake audio",
        "recording.webm",
        recognizer_factory=FakeRecognizer,
        ffmpeg_runner=fake_ffmpeg,
    )
    assert transcript == "itching and skin rash"


def test_transcription_missing_ffmpeg(monkeypatch):
    monkeypatch.setattr(transcription, "find_ffmpeg", lambda: None)
    with pytest.raises(TranscriptionError, match="ffmpeg"):
        transcribe_audio(b"fake audio", "recording.webm")


def test_transcription_ffmpeg_failure_and_timeout(monkeypatch):
    import subprocess

    monkeypatch.setattr(transcription, "find_ffmpeg", lambda: "/usr/bin/ffmpeg")

    def failing_ffmpeg(command, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="bad audio")

    with pytest.raises(TranscriptionError, match="could not be converted"):
        transcribe_audio(b"fake", "recording.webm", ffmpeg_runner=failing_ffmpeg)

    def timing_out_ffmpeg(command, **kwargs):
        raise subprocess.TimeoutExpired(command, timeout=60)

    with pytest.raises(TranscriptionError, match="could not be converted"):
        transcribe_audio(b"fake", "recording.webm", ffmpeg_runner=timing_out_ffmpeg)


def test_transcription_empty_audio():
    with pytest.raises(TranscriptionError, match="No audio"):
        transcribe_audio(b"", "recording.webm")
