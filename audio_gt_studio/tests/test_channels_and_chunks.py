"""Per-channel transcription, chunk overlap and speaker fallback."""

import numpy as np
import soundfile as sf

from src import transcription
from src.config import SPEAKER_1, SPEAKER_2
from src.diarization import align_whisper_and_nemo
from src.models import PreprocessInfo


def _seg(start, end, words, **extra):
    return {"start": start, "end": end, "text": " ".join(w for w, _, _ in words),
            "words": [{"word": w, "start": s, "end": e, "probability": 0.9} for w, s, e in words], **extra}


def _info(tmp_path, left, right, **extra):
    paths = []
    for name, data in (("l", left), ("r", right), ("mono", (left + right) / 2)):
        path = tmp_path / f"{name}.wav"
        sf.write(str(path), data, 16000)
        paths.append(str(path))
    return PreprocessInfo(source_audio_path="x.wav", processed_wav_path=paths[2], sample_rate=16000,
                          channels_original=2, stereo_mode="stereo_mixdown_with_separate_channels",
                          channel_paths=paths[:2], **extra)


def test_channels_used_only_when_speakers_are_separate(tmp_path):
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 0.1, (2, 32000))
    assert len(transcription.speaker_channel_paths(_info(tmp_path, a, b))) == 2
    # same recording on both sides, one just quieter: still needs diarization
    assert transcription.speaker_channel_paths(_info(tmp_path, a, a * 0.3)) == []
    # one dead channel
    assert transcription.speaker_channel_paths(_info(tmp_path, a, a * 0.0)) == []


def test_channel_speaker_wins_over_diarization():
    combined = align_whisper_and_nemo(
        [_seg(0.0, 2.0, [("yeah", 0.0, 1.0), ("right", 1.0, 2.0)], speaker=SPEAKER_2)],
        [{"start": 0.0, "end": 5.0, "speaker": SPEAKER_1}],
    )
    assert [(s.speaker, s.text) for s in combined] == [(SPEAKER_2, "yeah right")]


def test_word_outside_every_turn_keeps_segment_speaker():
    combined = align_whisper_and_nemo(
        [_seg(0.0, 6.0, [("hello", 0.0, 1.0), ("there", 5.0, 6.0)])],
        [{"start": 0.0, "end": 1.5, "speaker": SPEAKER_1}],
    )
    assert {s.speaker for s in combined} == {SPEAKER_1}


def test_chunk_overlap_is_not_transcribed_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(transcription, "check_whisper_available", lambda: (True, ""))
    real = transcription.importlib.util.find_spec
    monkeypatch.setattr(transcription.importlib.util, "find_spec",
                        lambda n, *a: None if n == "faster_whisper" else real(n, *a))
    # chunk 1 covers 0-4 s, chunk 2 covers 2-6 s; "b" at 3 s is heard by both
    outputs = iter([[_seg(0.5, 3.4, [("a", 0.5, 1.0), ("b", 3.0, 3.4)])],
                    [_seg(1.0, 3.0, [("b", 1.0, 1.4), ("c", 2.5, 3.0)])]])
    monkeypatch.setattr(transcription, "_openai_whisper_runner", lambda *_: lambda audio: next(outputs))
    tone = np.full(16000 * 6, 0.1)
    info = _info(tmp_path, tone, tone, is_chunked=True, timeline_offset_sec=10.0, chunks=[
        {"original_start_sec": 10.0, "original_end_sec": 14.0},
        {"original_start_sec": 12.0, "original_end_sec": 16.0}])
    words = [w for s in transcription.transcribe_with_whisper(info) for w in s["words"]]
    assert [w["word"] for w in words] == ["a", "b", "c"]
    assert words[-1]["start"] == 14.5


def test_split_numbers_are_joined_back():
    words = transcription._join_word_pieces(
        [(" 70", 0.0, 0.4, 0.9), (",000", 0.4, 0.8, 0.8), (" ATMs", 0.9, 1.2, 0.9)])
    assert [(w["word"], w["end"]) for w in words] == [("70,000", 0.8), ("ATMs", 1.2)]
