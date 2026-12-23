"""Unit tests for cpWER, DER, and JER evaluation."""

from src.config import SPEAKER_1, SPEAKER_2
from src.evaluation import compute_all_metrics, compute_cpwer, compute_der_and_jer, normalize_text
from src.models import TranscriptSegment


def test_normalize_text_preserves_contractions_and_unintelligible():
    tokens = normalize_text("Hello, world! Don't stop [unintelligible]?")
    assert tokens == ["hello", "world", "don't", "stop", "unintelligible_marker"]


def test_cpwer_handles_swapped_speaker_labels():
    ref = [
        TranscriptSegment("r1", 0.0, 2.0, SPEAKER_1, "Hello, how are you today?"),
        TranscriptSegment("r2", 2.1, 4.0, SPEAKER_2, "I am doing great, thanks!"),
    ]
    # Hypothesis has swapped speaker labels (SPEAKER_00 <-> Speaker 2, SPEAKER_01 <-> Speaker 1)
    hyp = [
        TranscriptSegment("h1", 0.0, 2.0, "SPEAKER_01", "hello how are you today"),
        TranscriptSegment("h2", 2.1, 4.0, "SPEAKER_00", "i am doing great thanks"),
    ]
    res = compute_cpwer(ref, hyp)
    assert res["cpwer"] == 0.0
    assert res["total_errors"] == 0
    assert res["best_speaker_mapping"] == {"SPEAKER_01": SPEAKER_1, "SPEAKER_00": SPEAKER_2}
    assert "speaker_assignment_mismatches" not in res


def test_cpwer_detects_word_and_speaker_errors():
    ref = [
        TranscriptSegment("r1", 0.0, 2.0, SPEAKER_1, "we scheduled the deployment today"),
        TranscriptSegment("r2", 2.5, 4.0, SPEAKER_2, "yes verify the checklist"),
        TranscriptSegment("r3", 4.5, 6.0, SPEAKER_1, "okay starting now"),
        TranscriptSegment("r4", 6.5, 8.0, SPEAKER_1, "please confirm once done"),
    ]
    hyp = [
        TranscriptSegment("h1", 0.0, 2.0, SPEAKER_1, "we schedule deployment today"),
        TranscriptSegment("h2", 2.5, 4.0, SPEAKER_2, "yes verify the checklist"),
        # Wrong speaker assignment on segment 3
        TranscriptSegment("h3", 4.5, 6.0, SPEAKER_2, "okay starting now"),
        TranscriptSegment("h4", 6.5, 8.0, SPEAKER_1, "please confirm once done"),
    ]
    res = compute_cpwer(ref, hyp)
    assert res["total_errors"] > 0
    assert res["cpwer"] > 0.0
    assert res["best_speaker_mapping"] == {SPEAKER_1: SPEAKER_1, SPEAKER_2: SPEAKER_2}
    assert "speaker_assignment_mismatches" not in res


def test_compute_der_and_jer_exact_and_swapped():
    ref = [
        TranscriptSegment("r1", 0.0, 2.0, SPEAKER_1, "Hello there"),
        TranscriptSegment("r2", 2.5, 5.0, SPEAKER_2, "I am fine"),
    ]
    hyp_swapped = [
        {"start": 0.0, "end": 2.0, "speaker": "Speaker 2"},
        {"start": 2.5, "end": 5.0, "speaker": "Speaker 1"},
    ]
    dj = compute_der_and_jer(ref, hyp_swapped, collar=0.0, skip_overlap=False)
    assert dj["der"] == 0.0
    assert dj["jer"] == 0.0
    assert dj["total_speech_sec"] == 4.5
    assert dj["confusion_sec"] == 0.0
    assert dj["missed_speech_sec"] == 0.0
    assert dj["false_alarm_sec"] == 0.0
    assert dj["confusion_percent"] == 0.0
    assert dj["missed_speech_percent"] == 0.0
    assert dj["false_alarm_percent"] == 0.0


def test_compute_all_metrics_returns_cpwer_der_and_jer():
    ref = [
        TranscriptSegment("r1", 0.0, 2.0, SPEAKER_1, "hello world"),
        TranscriptSegment("r2", 2.0, 4.0, SPEAKER_2, "good morning"),
    ]
    hyp_combined = [
        TranscriptSegment("h1", 0.0, 2.0, SPEAKER_1, "hello word"),
        TranscriptSegment("h2", 2.0, 4.0, SPEAKER_1, "good morning"),  # wrong speaker
    ]
    nemo_turns = [
        {"start": 0.0, "end": 2.0, "speaker": SPEAKER_1},
        {"start": 2.0, "end": 4.0, "speaker": SPEAKER_1},
    ]
    res = compute_all_metrics(ref, hyp_combined, diarization_turns=nemo_turns, collar=0.0)
    assert res["cpwer_available"] is True
    assert res["cpwer"] > 0.0
    assert res["der"] > 0.0
    assert res["jer"] > 0.0
    assert res["diarization_hyp_source"] == "nemo_turns.json"
    assert res["der_jer"]["confusion_sec"] == 2.0
    assert res["confusion_percent"] == 50.0
    assert res["missed_speech_percent"] == 0.0
    assert res["false_alarm_percent"] == 0.0
    assert res["der_percent"] == 50.0

    # RTTM-only (no text) gracefully computes DER & JER and skips cpWER
    rttm_ref = [
        TranscriptSegment("x1", 0.0, 2.0, SPEAKER_1, "", notes="rttm"),
        TranscriptSegment("x2", 2.0, 4.0, SPEAKER_2, "", notes="rttm"),
    ]
    res_rttm = compute_all_metrics(rttm_ref, hyp_combined, diarization_turns=nemo_turns, collar=0.0)
    assert res_rttm["cpwer_available"] is False
    assert res_rttm["cpwer_percent"] is None
    assert res_rttm["der_percent"] == res["der_percent"]
    assert res_rttm["jer_percent"] == res["jer_percent"]
