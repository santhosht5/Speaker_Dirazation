"""Unit tests for custom Python cpWER evaluation."""

from src.config import SPEAKER_1, SPEAKER_2
from src.evaluation import compute_cpwer, normalize_text
from src.models import TranscriptSegment


def test_normalize_text_legacy_mode_is_unchanged():
    """The original literal behaviour is still available verbatim."""
    tokens = normalize_text(
        "Hello, world! Don't stop [unintelligible]?",
        drop_fillers=False,
        canonicalise=False,
        collapse_numbers=False,
        keep_unintelligible_marker=True,
    )
    assert tokens == ["hello", "world", "don't", "stop", "unintelligible_marker"]


def test_normalize_text_defaults_fold_annotation_conventions():
    """By default, two renderings of the same speech produce the same tokens."""
    # '(uh)' is an annotator's filler mark; Whisper does not write it.
    assert normalize_text("(uh) Hi there") == normalize_text("Hi there")
    # '[unintelligible]' is a note about the audio, not a spoken word.
    assert normalize_text("Hello [unintelligible] world") == ["hello", "world"]
    # Numbers match whichever way each side spelled them.
    assert normalize_text("70,000 and 95%") == normalize_text(
        "seventy thousand and ninety five percent"
    )
    # Contractions and backchannel spellings are canonicalised.
    assert normalize_text("Don't stop") == normalize_text("Dont stop")
    assert normalize_text("Mm-hmm.") == normalize_text("Mhm")
    assert normalize_text("Yeah, okay") == normalize_text("Yep, OK")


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
