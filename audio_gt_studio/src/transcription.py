"""Step 5a: OpenAI Whisper Speech-to-Text integration.

Never returns fake transcription results. If Whisper or ffmpeg is missing,
raises MissingDependencyError with clear installation instructions.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.audio_utils import load_audio_array
from src.config import TARGET_SAMPLE_RATE, ensure_ffmpeg_on_path
from src.models import PreprocessInfo


class MissingDependencyError(RuntimeError):
    """Raised when a required ML package or runtime tool is missing."""


def check_whisper_available() -> tuple[bool, str]:
    """Check if openai-whisper and ffmpeg are available."""
    if importlib.util.find_spec("whisper") is None:
        return (
            False,
            "OpenAI Whisper is not installed. Install it with `pip install openai-whisper`.",
        )
    ffmpeg_path = ensure_ffmpeg_on_path()
    if ffmpeg_path is None:
        return (
            False,
            "FFmpeg executable was not found. Install FFmpeg or `pip install imageio-ffmpeg`.",
        )
    return True, f"OpenAI Whisper ready (ffmpeg: {ffmpeg_path})."


def transcribe_with_whisper(
    preprocess_info: PreprocessInfo,
    model_name: str = "base",
    language: str | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Transcribe preprocessed audio chunks with OpenAI Whisper.

    Returns raw Whisper segments mapped back to original recording timestamps:
    [{"start": float, "end": float, "text": str, "words": [...], "chunk_index": int}, ...]
    """
    ok, msg = check_whisper_available()
    if not ok:
        raise MissingDependencyError(msg)

    import torch
    import whisper

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if progress_callback:
        progress_callback(0.1, f"Loading Whisper '{model_name}' on {device}...")

    model = whisper.load_model(model_name, device=device)

    chunks = preprocess_info.chunks or [
        {
            "chunk_index": 0,
            "path": preprocess_info.processed_wav_path,
            "original_start_sec": preprocess_info.timeline_offset_sec,
        }
    ]

    all_segments: list[dict[str, Any]] = []
    total_chunks = len(chunks)

    for idx, chunk in enumerate(chunks):
        chunk_path = Path(chunk["path"])
        if not chunk_path.exists():
            raise FileNotFoundError(f"Preprocessed chunk not found: {chunk_path}")

        offset_sec = float(chunk.get("original_start_sec", 0.0))
        if progress_callback:
            pct = 0.2 + 0.75 * (idx / max(1, total_chunks))
            progress_callback(pct, f"Transcribing chunk {idx + 1}/{total_chunks} with Whisper...")

        transcribe_kwargs: dict[str, Any] = {
            "fp16": (device == "cuda"),
            "word_timestamps": True,
            "verbose": False,
        }
        if language and language.lower() != "auto":
            transcribe_kwargs["language"] = language

        # Load pre-processed 16 kHz mono WAV into float32 NumPy array so Whisper never
        # depends on spawning an external `ffmpeg` subprocess per chunk on Windows.
        chunk_audio, _ = load_audio_array(chunk_path, target_sr=TARGET_SAMPLE_RATE, mono=True)
        chunk_audio = np.ascontiguousarray(chunk_audio, dtype=np.float32).reshape(-1)
        result = model.transcribe(chunk_audio, **transcribe_kwargs)
        for seg in result.get("segments", []):
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            words_out = []
            for w in seg.get("words", []) or []:
                words_out.append({
                    "word": str(w.get("word", "")).strip(),
                    "start": round(float(w.get("start", 0.0)) + offset_sec, 3),
                    "end": round(float(w.get("end", 0.0)) + offset_sec, 3),
                    "probability": round(float(w.get("probability", 0.0)), 4),
                })

            all_segments.append({
                "start": round(float(seg.get("start", 0.0)) + offset_sec, 3),
                "end": round(float(seg.get("end", 0.0)) + offset_sec, 3),
                "text": text,
                "words": words_out,
                "chunk_index": int(chunk.get("chunk_index", idx)),
                "language": result.get("language", language or "unknown"),
            })

    if progress_callback:
        progress_callback(1.0, f"Whisper transcription complete ({len(all_segments)} segments).")

    return all_segments
