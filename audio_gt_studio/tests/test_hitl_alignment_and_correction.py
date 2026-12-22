"""Tests covering all 12 Human-in-the-Loop Ground Truth annotation & forced alignment scenarios."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from src import forced_alignment
from src.config import (
    REVIEW_NEEDS_REVIEW,
    REVIEW_PENDING,
    REVIEW_UNINTELLIGIBLE,
    REVIEW_VERIFIED,
    SPEAKER_1,
    SPEAKER_2,
)
from src.correction import (
    add_segment,
    apply_word_bounds_to_segment,
    mark_unintelligible,
    merge_segments,
    split_segment,
    split_segment_by_word_speakers,
)
from src.diarization import suggest_speakers_for_interval
from src.evaluation import compute_cpwer
from src.forced_alignment import align_segment_words, diff_inserted_words
from src.models import TranscriptSegment
from src.storage import (
    create_new_project,
    ensure_project_dirs,
    load_corrected_segments,
    load_segments_json,
    load_word_alignments,
    save_corrected_segments,
    save_ground_truth,
    save_model_outputs,
)


def _write_speech_like_wav(path: Path, dur: float = 5.0, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    # Modulated harmonic signal so emission frames span the full window cleanly
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t)
    sig = (0.25 * env * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sf.write(str(path), sig, sr, subtype="PCM_16")
    return sig


# 1. Correct transcript with no changes
def test_1_correct_transcript_with_no_changes():
    text = "Hello, I want to book a ticket tomorrow."
    flags = diff_inserted_words(text, text)
    assert flags == [False] * len(text.split())

    seg = TranscriptSegment("s1", 0.5, 2.5, SPEAKER_1, text, REVIEW_VERIFIED, baseline_text=text)
    res = compute_cpwer([seg], [TranscriptSegment("h1", 0.5, 2.5, SPEAKER_1, text)])
    assert res["cpwer"] == 0.0


# 2, 3, 4. Missing word at beginning, middle, and end + forced alignment estimation
def test_2_3_4_missing_words_beginning_middle_end_and_realign(tmp_path: Path):
    wav = tmp_path / "sample.wav"
    _write_speech_like_wav(wav, dur=6.0)

    baseline = "Hello, I want to book a ticket tomorrow."

    # Beginning
    beg_text = "Excuse me Hello, I want to book a ticket tomorrow."
    beg_flags = diff_inserted_words(baseline, beg_text)
    assert beg_flags[0] is True and beg_flags[1] is True
    assert beg_flags[-1] is False

    # Middle
    mid_text = "Hello, I want to book a ticket to Bangalore tomorrow."
    mid_flags = diff_inserted_words(baseline, mid_text)
    words_mid = mid_text.split()
    assert mid_flags[words_mid.index("to", 5)] is True
    assert mid_flags[words_mid.index("Bangalore")] is True
    assert mid_flags[0] is False and mid_flags[-1] is False

    # End
    end_text = "Hello, I want to book a ticket tomorrow morning please."
    end_flags = diff_inserted_words(baseline, end_text)
    assert end_flags[-2] is True and end_flags[-1] is True
    assert end_flags[0] is False

    # Run real MMS_FA forced alignment on middle-insertion sentence
    res = align_segment_words(
        audio_path=wav,
        text=mid_text,
        window_start=1.0,
        window_end=4.5,
        baseline_text=baseline,
        speaker=SPEAKER_1,
        pad_sec=0.3,
        audio_duration_sec=6.0,
    )
    assert res.success is True
    assert len(res.words) == len(words_mid)
    assert res.suggested_start is not None and res.suggested_end is not None
    assert 0.7 <= res.suggested_start <= res.suggested_end <= 4.8
    assert res.words[words_mid.index("Bangalore")].is_inserted is True
    assert res.words[0].is_inserted is False


# 5. Entire missing sentence
def test_5_entire_missing_sentence(tmp_path: Path):
    wav = tmp_path / "missing_sent.wav"
    _write_speech_like_wav(wav, dur=5.0)

    segs = [TranscriptSegment("s1", 0.2, 1.8, SPEAKER_1, "Hello there.", REVIEW_VERIFIED)]
    updated = add_segment(segs, 2.0, 4.2, SPEAKER_2, "Yes I can hear you clearly")
    assert len(updated) == 2
    added = updated[1]
    assert added.is_modified is True
    assert added.timestamp_source == "manual"
    assert added.speaker == SPEAKER_2

    res = align_segment_words(
        audio_path=wav,
        text=added.text,
        window_start=added.start,
        window_end=added.end,
        baseline_text=added.baseline_text,
        speaker=added.speaker,
        audio_duration_sec=5.0,
    )
    assert res.success is True
    assert all(w.is_inserted for w in res.words)


# 6. Incorrect speaker assignment (human confirmation preserved, suggestions separate)
def test_6_incorrect_speaker_assignment():
    segs = [
        TranscriptSegment("s1", 0.5, 1.5, SPEAKER_1, "Hello, how are you?", suggested_speaker=SPEAKER_1),
        TranscriptSegment("s2", 1.6, 2.4, SPEAKER_1, "I am fine.", suggested_speaker=SPEAKER_1),
        TranscriptSegment("s3", 2.5, 3.5, SPEAKER_1, "Where are you going?", suggested_speaker=SPEAKER_1),
    ]
    # Reviewer changes second segment to Speaker 2
    segs[1].speaker = SPEAKER_2
    segs[1].is_modified = True
    segs[1].review_status = REVIEW_VERIFIED

    assert segs[1].speaker == SPEAKER_2
    assert segs[1].suggested_speaker == SPEAKER_1

    sugg = suggest_speakers_for_interval(
        1.5,
        2.5,
        [{"start": 1.6, "end": 2.4, "speaker": SPEAKER_2}],
    )
    assert sugg[0]["speaker"] == SPEAKER_2


# 7. Two speakers combined into one segment (Split Segment + Word-speaker split + Merge)
def test_7_split_mixed_speaker_segment_and_merge():
    mixed = TranscriptSegment(
        segment_id="m1",
        start=1.0,
        end=4.0,
        speaker=SPEAKER_1,
        text="Hello, how are you? I am doing good.",
        review_status=REVIEW_PENDING,
        baseline_text="Hello, how are you? I am doing good.",
        words=[
            {"word": "Hello,", "start": 1.0, "end": 1.3, "speaker": SPEAKER_1},
            {"word": "how", "start": 1.35, "end": 1.5, "speaker": SPEAKER_1},
            {"word": "are", "start": 1.55, "end": 1.7, "speaker": SPEAKER_1},
            {"word": "you?", "start": 1.75, "end": 2.0, "speaker": SPEAKER_1},
            {"word": "I", "start": 2.3, "end": 2.4, "speaker": SPEAKER_2},
            {"word": "am", "start": 2.45, "end": 2.6, "speaker": SPEAKER_2},
            {"word": "doing", "start": 2.65, "end": 3.0, "speaker": SPEAKER_2},
            {"word": "good.", "start": 3.05, "end": 3.8, "speaker": SPEAKER_2},
        ],
    )
    split_res = split_segment(
        [mixed],
        "m1",
        part1_text="Hello, how are you?",
        part1_speaker=SPEAKER_1,
        part2_text="I am doing good.",
        part2_speaker=SPEAKER_2,
        allow_overlap=False,
    )
    assert len(split_res) == 2
    assert split_res[0].speaker == SPEAKER_1 and split_res[0].text == "Hello, how are you?"
    assert split_res[1].speaker == SPEAKER_2 and split_res[1].text == "I am doing good."
    assert split_res[0].end == split_res[1].start
    assert split_res[0].review_status == REVIEW_NEEDS_REVIEW
    assert split_res[1].review_status == REVIEW_NEEDS_REVIEW

    # Also test word-level speaker split
    word_split = split_segment_by_word_speakers([mixed], "m1")
    assert len(word_split) == 2
    assert word_split[0].speaker == SPEAKER_1 and word_split[0].end == 2.0
    assert word_split[1].speaker == SPEAKER_2 and word_split[1].start == 2.3

    # Test merging consecutive same-speaker segments
    same_spk = [
        TranscriptSegment("a", 0.0, 1.0, SPEAKER_1, "Hello"),
        TranscriptSegment("b", 1.1, 2.0, SPEAKER_1, "world"),
    ]
    merged = merge_segments(same_spk, "a", "b")
    assert len(merged) == 1
    assert merged[0].text == "Hello world"
    assert merged[0].start == 0.0 and merged[0].end == 2.0


# 8. Overlapping speech (simultaneous split + overlap warning in forced alignment)
def test_8_overlapping_speech_preserved_and_warned(tmp_path: Path):
    wav = tmp_path / "overlap.wav"
    _write_speech_like_wav(wav, dur=5.0)

    mixed = TranscriptSegment("m1", 1.0, 3.5, SPEAKER_1, "I wanted to ask you something. Yes, tell me.")
    res_split = split_segment(
        [mixed],
        "m1",
        part1_text="I wanted to ask you something.",
        part1_speaker=SPEAKER_1,
        part2_text="Yes, tell me.",
        part2_speaker=SPEAKER_2,
        part1_start=1.0,
        part1_end=3.2,
        part2_start=2.1,
        part2_end=3.5,
        allow_overlap=True,
    )
    assert len(res_split) == 2
    assert res_split[0].is_overlap is True and res_split[1].is_overlap is True
    assert res_split[1].start < res_split[0].end  # simultaneous overlap kept

    align_ov = align_segment_words(
        audio_path=wav,
        text="Yes, tell me.",
        window_start=2.1,
        window_end=3.5,
        is_overlap=True,
        audio_duration_sec=5.0,
    )
    assert align_ov.is_overlap_warning is True
    assert "overlapping" in align_ov.message.lower()


# 9. Unintelligible speech
def test_9_unintelligible_speech_handled_gracefully(tmp_path: Path):
    wav = tmp_path / "unintel.wav"
    _write_speech_like_wav(wav, dur=4.0)

    seg = TranscriptSegment("u1", 0.5, 2.0, SPEAKER_1, "")
    mark_unintelligible(seg)
    assert seg.text == "[unintelligible]"
    assert seg.review_status == REVIEW_UNINTELLIGIBLE

    res_only_unintel = align_segment_words(wav, seg.text, 0.5, 2.0, audio_duration_sec=4.0)
    assert res_only_unintel.success is False
    assert res_only_unintel.status == "unsupported_speech"

    # Mixed real words + [unintelligible] aligns real words and marks marker unaligned
    res_mixed = align_segment_words(wav, "hello [unintelligible] tomorrow", 0.5, 3.0, audio_duration_sec=4.0)
    assert res_mixed.success is True
    assert res_mixed.words[1].timestamp_source == "unaligned"
    assert res_mixed.words[1].low_confidence is True


# 10. Forced alignment failure
def test_10_forced_alignment_failure_handled_gracefully(tmp_path: Path, monkeypatch):
    wav = tmp_path / "fail.wav"
    _write_speech_like_wav(wav, dur=2.0)

    # Empty text
    r_empty = align_segment_words(wav, "   ", 0.0, 1.0, audio_duration_sec=2.0)
    assert r_empty.success is False and r_empty.status == "unsupported_speech"

    # Window too short for text characters
    r_short = align_segment_words(
        wav,
        "supercalifragilisticexpialidocious extraordinarily long sentence",
        0.5,
        0.52,
        pad_sec=0.0,
        audio_duration_sec=2.0,
    )
    assert r_short.success is False and r_short.status == "failed"

    # Model unavailable / exception
    monkeypatch.setattr(forced_alignment, "check_forced_aligner_available", lambda: (False, "No aligner"))
    r_no_model = align_segment_words(wav, "hello world", 0.2, 1.5, audio_duration_sec=2.0)
    assert r_no_model.success is False and "No aligner" in r_no_model.message


# 11. Manual timestamp correction
def test_11_manual_timestamp_correction():
    seg = TranscriptSegment(
        "s1",
        1.0,
        3.0,
        SPEAKER_1,
        "hello world",
        words=[
            {"word": "hello", "start": 1.2, "end": 1.6, "timestamp_source": "manual"},
            {"word": "world", "start": 1.7, "end": 2.4, "timestamp_source": "manual"},
        ],
    )
    apply_word_bounds_to_segment(seg)
    assert seg.start == 1.2 and seg.end == 2.4
    assert seg.is_modified is True


# 12. Saving and reopening corrected transcripts & word alignments (preserving raw model & original audio)
def test_12_save_and_reopen_corrected_transcripts(tmp_path: Path):
    raw_bytes = b"RIFFfakewavbytes"
    state, orig_path = create_new_project("call_test.wav", raw_bytes, base_dir=tmp_path)
    dirs = ensure_project_dirs(state.project_id, base_dir=tmp_path)

    raw_model_segs = [
        TranscriptSegment("m1", 0.5, 2.0, SPEAKER_1, "Hello I want a ticket.", baseline_text="Hello I want a ticket.")
    ]
    save_model_outputs(state.project_id, [{"start": 0.5, "end": 2.0, "text": "Hello I want a ticket."}], [], raw_model_segs, base_dir=tmp_path)

    corrected = [
        TranscriptSegment(
            segment_id="m1",
            start=0.52,
            end=2.15,
            speaker=SPEAKER_1,
            text="Hello I want a ticket to Bangalore.",
            review_status=REVIEW_VERIFIED,
            baseline_text="Hello I want a ticket.",
            suggested_speaker=SPEAKER_1,
            timestamp_source="forced_aligned",
            is_modified=True,
            words=[
                {"word": "Hello", "start": 0.52, "end": 0.78, "confidence": 0.9, "is_inserted": False},
                {"word": "Bangalore.", "start": 1.65, "end": 2.15, "confidence": 0.85, "is_inserted": True},
            ],
        )
    ]
    save_corrected_segments(state.project_id, corrected, base_dir=tmp_path)
    save_ground_truth(state.project_id, corrected, base_dir=tmp_path)

    reopened_corr = load_corrected_segments(state.project_id, base_dir=tmp_path)
    assert len(reopened_corr) == 1
    assert reopened_corr[0].text == "Hello I want a ticket to Bangalore."
    assert reopened_corr[0].timestamp_source == "forced_aligned"
    assert reopened_corr[0].is_modified is True
    assert len(reopened_corr[0].words) == 2

    reopened_word_aligns = load_word_alignments(state.project_id, base_dir=tmp_path)
    assert len(reopened_word_aligns) == 1
    assert reopened_word_aligns[0]["words"][1]["word"] == "Bangalore."

    # Raw model baseline & original audio remain completely untouched
    raw_reloaded = load_segments_json(dirs["model_output"] / "combined_segments.json")
    assert raw_reloaded[0].text == "Hello I want a ticket."
    assert orig_path.read_bytes() == raw_bytes


def test_13_cpwer_workflow_without_forced_alignment(tmp_path: Path):
    """Verify complete cpWER GT preparation using only text/speaker/split edits (no forced alignment)."""
    state, _ = create_new_project("cpwer_demo.wav", b"RIFFdemo", base_dir=tmp_path)
    raw_model = [
        TranscriptSegment("m1", 0.5, 2.5, SPEAKER_1, "Hello I want ticket. Fine thanks."),
        TranscriptSegment("m2", 2.8, 4.0, SPEAKER_1, "Booking Booking confirmed."),
    ]
    save_model_outputs(state.project_id, [], [], raw_model, base_dir=tmp_path)

    # Reviewer splits mixed segment, adds missing word 'a', removes duplicated 'Booking',
    # adds missing overlapping reply, and fixes speaker attribution — without forced alignment.
    corrected = split_segment(
        raw_model,
        "m1",
        part1_text="Hello I want a ticket.",
        part1_speaker=SPEAKER_1,
        part2_text="Fine thanks.",
        part2_speaker=SPEAKER_2,
        allow_overlap=False,
    )
    # Fix duplicated word on m2 and change speaker
    for seg in corrected:
        if "Booking" in seg.text:
            seg.text = "Booking confirmed."
            seg.speaker = SPEAKER_1
        seg.review_status = REVIEW_VERIFIED
    corrected = add_segment(corrected, 3.2, 3.8, SPEAKER_2, "Okay.", review_status=REVIEW_VERIFIED)

    save_corrected_segments(state.project_id, corrected, base_dir=tmp_path)
    save_ground_truth(state.project_id, corrected, base_dir=tmp_path)

    reloaded_gt = load_corrected_segments(state.project_id, base_dir=tmp_path)
    raw_baseline = load_segments_json(ensure_project_dirs(state.project_id, base_dir=tmp_path)["model_output"] / "combined_segments.json")

    eval_res = compute_cpwer(reloaded_gt, raw_baseline)
    assert eval_res["total_ref_words"] == 10
    assert eval_res["deletions"] >= 2  # missing 'a' and missing 'Okay.'
    assert eval_res["insertions"] >= 1  # duplicated 'Booking' in raw baseline
    assert eval_res["cpwer"] > 0.0
