"""Optional audio transcription.

Audio is handled only in temporary files and deleted after use.  Transcription
uses the SpeechRecognition library's Google recognizer, which sends audio to
Google's speech service; the UI states this before recording/upload.  Text
input remains the fully local, dependency-light path.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


class TranscriptionError(RuntimeError):
    """User-facing transcription failure."""


def find_ffmpeg() -> str | None:
    configured = os.getenv("FFMPEG_PATH", "").strip()
    if configured:
        return configured if Path(configured).is_file() else None
    return shutil.which("ffmpeg")


def transcribe_audio(
    audio_bytes: bytes,
    filename: str = "recording.webm",
    *,
    recognizer_factory=None,
    ffmpeg_runner=subprocess.run,
) -> str:
    """Transcribe uploaded/recorded audio bytes to text.

    ``recognizer_factory`` and ``ffmpeg_runner`` are injectable for tests.
    """
    if not audio_bytes:
        raise TranscriptionError("No audio was received.")

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise TranscriptionError(
            "Audio transcription is unavailable because ffmpeg was not found. "
            "Install ffmpeg or set FFMPEG_PATH, or type your symptoms instead."
        )

    suffix = Path(filename or "recording.webm").suffix.lower() or ".webm"
    if suffix not in {".webm", ".wav", ".mp3", ".m4a", ".ogg", ".flac"}:
        suffix = ".webm"

    with tempfile.TemporaryDirectory(prefix="clinical-speech-") as tmp:
        source = Path(tmp) / f"input{suffix}"
        wav_path = Path(tmp) / "audio.wav"
        source.write_bytes(audio_bytes)

        command = [
            ffmpeg,
            "-y",
            "-i",
            str(source),
            "-ac",
            "1",
            "-ar",
            "16000",
            str(wav_path),
        ]
        try:
            completed = ffmpeg_runner(
                command, capture_output=True, text=True, timeout=60, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TranscriptionError(
                "The audio could not be converted. Please try again or type "
                "your symptoms instead."
            ) from exc
        if completed.returncode != 0 or not wav_path.exists():
            raise TranscriptionError(
                "The audio could not be converted. Please try again or type "
                "your symptoms instead."
            )

        try:
            import speech_recognition as sr
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise TranscriptionError(
                "Audio transcription dependency is not installed. Type your "
                "symptoms instead."
            ) from exc

        recognizer = recognizer_factory() if recognizer_factory else sr.Recognizer()
        try:
            with sr.AudioFile(str(wav_path)) as audio_source:
                audio = recognizer.record(audio_source)
            transcript = recognizer.recognize_google(audio)
        except sr.UnknownValueError as exc:
            raise TranscriptionError(
                "Speech could not be understood. Please speak clearly or type "
                "your symptoms instead."
            ) from exc
        except sr.RequestError as exc:
            raise TranscriptionError(
                "The speech transcription service could not be reached. "
                "Please type your symptoms instead."
            ) from exc
        except TranscriptionError:
            raise
        except Exception as exc:
            raise TranscriptionError(
                "Audio transcription failed. Please type your symptoms instead."
            ) from exc

    transcript = str(transcript).strip()
    if not transcript:
        raise TranscriptionError(
            "No speech was detected. Please try again or type your symptoms."
        )
    return transcript
