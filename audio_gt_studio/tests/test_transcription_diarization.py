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
    # A 0.2 s blip from the 4-speaker Sortformer is one of the two real speakers, not
    # a third person. It is absorbed into the nearest primary speaker so the
    # hypothesis keeps exactly two streams; a third 'Unassigned' stream would have
    # every one of its words scored as an insertion by cpWER.
    assert by_raw["speaker_2"] in (SPEAKER_1, SPEAKER_2)
    assert SPEAKER_UNASSIGNED not in by_raw.values()


def test_diarize_with_nemo_uses_sortformer_only():
    sig = inspect.signature(diarize_with_nemo)
    assert "backend" not in sig.parameters
    assert sig.parameters["model_name"].default == "nvidia/diar_streaming_sortformer_4spk-v2.1"


def _words(spec):
    """Build Whisper-style word timestamps: [(word, start, end), ...]."""
    return [{"word": w, "start": s, "end": e, "probability": 0.9} for w, s, e in spec]


def test_align_splits_a_whisper_segment_that_spans_a_speaker_change():
    """One Whisper segment covering two turns must become two segments, not one.

    This is the main cpWER driver: Whisper cuts on silence, so a segment routinely
    spans a turn change. Labelling the whole segment with its majority speaker files
    the other speaker's words under the wrong stream, and cpWER charges that twice.
    """
    whisper_segs = [{
        "start": 0.0, "end": 4.0,
        "text": "so anyway that is what happened yeah exactly right",
        "words": _words([
            ("so", 0.0, 0.3), ("anyway", 0.3, 0.8), ("that", 0.8, 1.1),
            ("is", 1.1, 1.3), ("what", 1.3, 1.6), ("happened", 1.6, 2.0),
            ("yeah", 2.2, 2.6), ("exactly", 2.6, 3.2), ("right", 3.2, 3.8),
        ]),
    }]
    nemo_turns = [
        {"start": 0.0, "end": 2.1, "speaker": SPEAKER_1},
        {"start": 2.2, "end": 4.0, "speaker": SPEAKER_2},
    ]

    combined = align_whisper_and_nemo(whisper_segs, nemo_turns)

    assert len(combined) == 2
    assert combined[0].speaker == SPEAKER_1
    assert combined[0].text == "so anyway that is what happened"
    assert combined[1].speaker == SPEAKER_2
    assert combined[1].text == "yeah exactly right"
    # every word carries its own speaker, so Step 6 can show and correct them
    assert {w["speaker"] for w in combined[0].words} == {SPEAKER_1}
    assert {w["speaker"] for w in combined[1].words} == {SPEAKER_2}


def test_align_without_word_timestamps_falls_back_to_majority_speaker():
    """A segment with no word timestamps cannot be split, so nothing changes."""
    whisper_segs = [{"start": 0.0, "end": 4.0, "text": "hello there friend"}]
    nemo_turns = [
        {"start": 0.0, "end": 3.0, "speaker": SPEAKER_1},
        {"start": 3.0, "end": 4.0, "speaker": SPEAKER_2},
    ]
    combined = align_whisper_and_nemo(whisper_segs, nemo_turns)
    assert len(combined) == 1
    assert combined[0].speaker == SPEAKER_1


def test_align_hysteresis_suppresses_one_word_speaker_flicker():
    """A single word nudged over a jittered boundary must not split the segment."""
    whisper_segs = [{
        "start": 0.0, "end": 3.0,
        "text": "I think we should ship it today",
        "words": _words([
            ("I", 0.0, 0.3), ("think", 0.3, 0.7), ("we", 0.7, 1.0),
            # 'should' pokes 0.05 s past a boundary that is only approximate
            ("should", 1.0, 1.35), ("ship", 1.4, 1.8), ("it", 1.8, 2.1),
            ("today", 2.1, 2.6),
        ]),
    }]
    nemo_turns = [
        {"start": 0.0, "end": 1.3, "speaker": SPEAKER_1},
        {"start": 1.3, "end": 1.38, "speaker": SPEAKER_2},   # 80 ms blip
        {"start": 1.38, "end": 3.0, "speaker": SPEAKER_1},
    ]
    combined = align_whisper_and_nemo(whisper_segs, nemo_turns)
    assert len(combined) == 1
    assert combined[0].speaker == SPEAKER_1
