"""Unit tests for Whisper/NeMo alignment and missing-model error reporting."""

import importlib.util
import inspect

import pytest

from src.config import SPEAKER_1, SPEAKER_2, SPEAKER_UNASSIGNED
from src.diarization import (
    _normalize_nemo_speaker_map,
    align_whisper_and_nemo,
    check_nemo_available,
    diarize_with_nemo,
)
from src.models import PreprocessInfo
from src.transcription import MissingDependencyError, check_whisper_available, transcribe_with_whisper


def test_align_whisper_and_nemo_assigns_speakers_and_flags_overlaps():
    whisper_segs = [
        {"start": 0.5, "end": 3.0, "text": "Hello, thank you for calling."},
        {"start": 2.8, "end": 4.5, "text": "Hi, I need help with my account."},
    ]
    nemo_turns = [
        {"start": 0.4, "end": 3.2, "speaker": SPEAKER_1, "raw_speaker": "speaker_0"},
        {"start": 2.7, "end": 4.6, "speaker": SPEAKER_2, "raw_speaker": "speaker_1"},
    ]
    combined = align_whisper_and_nemo(whisper_segs, nemo_turns)
    assert len(combined) == 2
    assert combined[0].speaker == SPEAKER_1
    assert combined[1].speaker == SPEAKER_2
    assert combined[0].is_overlap is True
    assert combined[1].is_overlap is True


def test_missing_whisper_raises_clear_error(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    ok, msg = check_whisper_available()
    assert ok is False
    assert "openai-whisper" in msg

    prep = PreprocessInfo(
        source_audio_path="a.wav",
        processed_wav_path="b.wav",
        sample_rate=16000,
        channels_original=1,
        stereo_mode="mono",
    )
    with pytest.raises(MissingDependencyError):
        transcribe_with_whisper(prep)


def test_missing_nemo_raises_clear_error(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    ok, msg = check_nemo_available()
    assert ok is False
    assert "nemo_toolkit" in msg

    prep = PreprocessInfo(
        source_audio_path="a.wav",
        processed_wav_path="b.wav",
        sample_rate=16000,
        channels_original=1,
        stereo_mode="mono",
    )
    with pytest.raises(MissingDependencyError):
        diarize_with_nemo(prep)


def test_normalize_nemo_speaker_map_picks_top_two_speakers():
    raw_turns = [
        {"start": 0.0, "end": 4.0, "raw_speaker": "speaker_0"},
        {"start": 4.1, "end": 4.3, "raw_speaker": "speaker_2"},  # tiny blip
        {"start": 4.5, "end": 9.0, "raw_speaker": "speaker_1"},
    ]
    normalized = _normalize_nemo_speaker_map(raw_turns, expected_speakers=2)
    by_raw = {t["raw_speaker"]: t["speaker"] for t in normalized}
    assert by_raw["speaker_0"] == SPEAKER_1
    assert by_raw["speaker_1"] == SPEAKER_2
    assert by_raw["speaker_2"] == SPEAKER_UNASSIGNED


def test_diarize_with_nemo_uses_sortformer_only():
    sig = inspect.signature(diarize_with_nemo)
    assert "backend" not in sig.parameters
    assert sig.parameters["model_name"].default == "nvidia/diar_streaming_sortformer_4spk-v2.1"


def test_pipeline_worker_reports_non_empty_error_for_blank_exception(tmp_path, monkeypatch):
    """Empty-str exceptions like MemoryError() must still produce a clear message."""
    import json
    from src import pipeline_worker

    payload_file = tmp_path / "payload.json"
    output_file = tmp_path / "output.json"
    payload_file.write_text(json.dumps({"preprocess_info": {}}), encoding="utf-8")

    def _boom(*_args, **_kwargs):
        raise MemoryError()

    monkeypatch.setattr(pipeline_worker, "_run_stage_task", _boom)
    exit_code = pipeline_worker.main(["whisper", str(payload_file), str(output_file)])
    assert exit_code == 1
    data = json.loads(output_file.read_text(encoding="utf-8"))
    assert data["error_type"] == "MemoryError"
    assert data["error_message"] == "MemoryError()"


def test_run_stage_in_subprocess_surfaces_worker_errors():
    """Subprocess failures must surface non-empty error diagnostics."""
    from src.pipeline_worker import run_stage_in_subprocess

    prep = PreprocessInfo(
        source_audio_path="a.wav",
        processed_wav_path="b.wav",
        sample_rate=16000,
        channels_original=1,
        stereo_mode="mono",
    )
    with pytest.raises(RuntimeError, match="Unsupported pipeline worker task"):
        run_stage_in_subprocess("invalid_task", {"preprocess_info": prep.to_dict()})
