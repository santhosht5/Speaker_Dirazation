"""Step 8 companion: tell apart transcription error from speaker-assignment error.

cpWER answers "how good is the whole system", in one number. It cannot say *why* the
number is high, because it charges a misattributed word twice -- once as a deletion
in the stream the word belonged to, once as an insertion in the stream it landed in.
A single wrongly-labelled 20-word turn therefore adds 40 errors.

This module answers the "why":

    wer       Word Error Rate with speaker labels ignored  -> transcription only.
    cpwer     the headline metric.
    attribution_delta = cpwer - wer                        -> speaker labels only.
    wder      Word Diarization Error Rate: of the words the ASR actually got, the
              fraction filed under the wrong speaker.
    der/jer   time-based diarization metrics, computed from speaker turns alone and
              independent of the transcript.

DER and JER need `pyannote.metrics`; everything else is dependency-free.

IMPORTANT: compute DER/JER on the RAW NeMo turns, not on the combined Whisper
segments. Whisper's segment boundaries come from silence, not from speaker changes,
so a DER measured on them scores Whisper's segmentation as if it were diarization
error.
"""

from __future__ import annotations

import itertools
from typing import Any, Sequence

from src.evaluation import compute_cpwer, levenshtein_alignment, normalize_text
from src.models import TranscriptSegment


def _attr(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _timed_words(
    segments: Sequence[Any],
    **norm_options: Any,
) -> list[tuple[str, str, float, float]]:
    """Flatten segments into (word, speaker, start, end), ordered in time.

    Per-word timestamps are used when present, otherwise the tokens are spread
    evenly across the segment.
    """
    out: list[tuple[str, str, float, float]] = []
    ordered = sorted(segments, key=lambda s: (float(_attr(s, "start")), float(_attr(s, "end"))))
    for seg in ordered:
        speaker = _attr(seg, "speaker") or "Unassigned"
        start, end = float(_attr(seg, "start")), float(_attr(seg, "end"))
        tokens = normalize_text(_attr(seg, "text") or "", **norm_options)
        seg_words = _attr(seg, "words") or []
        if tokens and len(seg_words) == len(tokens):
            for tok, w in zip(tokens, seg_words):
                out.append((tok, str(w.get("speaker") or speaker),
                            float(w.get("start", start)), float(w.get("end", end))))
        elif tokens:
            step = (end - start) / len(tokens) if end > start else 0.0
            for i, tok in enumerate(tokens):
                out.append((tok, speaker, start + i * step, start + (i + 1) * step))
    out.sort(key=lambda t: (t[2], t[3]))
    return out


def compute_wder(
    reference_segments: Sequence[Any],
    hypothesis_segments: Sequence[Any],
    **norm_options: Any,
) -> dict[str, Any]:
    """Word Diarization Error Rate.

    Aligns the two transcripts with speaker labels ignored, then, among the words the
    ASR actually recognised, counts how many carry the wrong speaker under the best
    global speaker mapping. Unlike cpWER this does not double-charge, so it is the
    honest size of the speaker-assignment problem.
    """
    ref = _timed_words(reference_segments, **norm_options)
    hyp = _timed_words(hypothesis_segments, **norm_options)
    _dist, _s, _d, _i, ops = levenshtein_alignment([w[0] for w in ref], [w[0] for w in hyp])

    pairs: list[tuple[int, int]] = []
    r_idx = h_idx = 0
    for op in ops:
        if op["op"] in ("equal", "replace"):
            pairs.append((r_idx, h_idx))
            r_idx += 1
            h_idx += 1
        elif op["op"] == "delete":
            r_idx += 1
        else:
            h_idx += 1

    ref_speakers = sorted({w[1] for w in ref})
    hyp_speakers = sorted({w[1] for w in hyp})

    def errors_for(mapping: dict[str, str]) -> int:
        return sum(1 for ri, hi in pairs if mapping.get(hyp[hi][1]) != ref[ri][1])

    best_mapping: dict[str, str] = {}
    best_errors = len(pairs) + 1
    padded = ref_speakers + [None] * max(0, len(hyp_speakers) - len(ref_speakers))
    for perm in itertools.permutations(padded, len(hyp_speakers)):
        mapping = {h: r for h, r in zip(hyp_speakers, perm) if r is not None}
        err = errors_for(mapping)
        if err < best_errors:
            best_mapping, best_errors = mapping, err

    scored = len(pairs)
    return {
        "wder": round(best_errors / scored, 4) if scored else 0.0,
        "wder_percent": round(100.0 * best_errors / scored, 2) if scored else 0.0,
        "misattributed_words": best_errors,
        "scored_words": scored,
        "speaker_mapping": best_mapping,
    }


def compute_der_jer(
    reference_segments: Sequence[Any],
    hypothesis_turns: Sequence[Any],
    collar: float = 0.25,
    skip_overlap: bool = False,
) -> dict[str, Any]:
    """Time-based DER and JER, with the DER broken into its three components.

    ``hypothesis_turns`` should be the RAW NeMo speaker turns (``speaker_turns.json``),
    not the combined Whisper segments. ``collar`` forgives boundary imprecision either
    side of a reference turn; 0.25 s is the NIST/DIHARD convention. Pass
    ``skip_overlap=True`` to score only single-speaker regions.
    """
    try:
        from pyannote.core import Annotation, Segment
        from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate
    except ImportError:
        return {"available": False,
                "message": "DER/JER need `pyannote.metrics` (`pip install pyannote.metrics`)."}

    def to_annotation(segments: Sequence[Any]) -> Annotation:
        ann = Annotation()
        for i, seg in enumerate(segments):
            start, end = float(_attr(seg, "start")), float(_attr(seg, "end"))
            if end > start:
                ann[Segment(start, end), i] = _attr(seg, "speaker") or "Unassigned"
        return ann

    ref = to_annotation(reference_segments)
    hyp = to_annotation(hypothesis_turns)
    der_metric = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)
    jer_metric = JaccardErrorRate(collar=collar, skip_overlap=skip_overlap)
    components = der_metric.compute_components(ref, hyp)
    total = components["total"] or 1.0
    return {
        "available": True,
        "der": round(der_metric(ref, hyp), 4),
        "der_percent": round(100.0 * der_metric(ref, hyp), 2),
        "jer": round(jer_metric(ref, hyp), 4),
        "jer_percent": round(100.0 * jer_metric(ref, hyp), 2),
        "missed_detection_percent": round(100.0 * components["missed detection"] / total, 2),
        "false_alarm_percent": round(100.0 * components["false alarm"] / total, 2),
        "speaker_confusion_percent": round(100.0 * components["confusion"] / total, 2),
        "reference_speech_sec": round(components["total"], 2),
        "collar_sec": collar,
        "skip_overlap": skip_overlap,
    }


def diagnose(
    reference_segments: list[TranscriptSegment],
    hypothesis_segments: list[TranscriptSegment],
    raw_speaker_turns: Sequence[Any] | None = None,
    collar: float = 0.25,
    **norm_options: Any,
) -> dict[str, Any]:
    """Full diagnosis of one evaluated recording.

    Returns the cpWER result with ``wer`` / ``attribution_delta`` alongside it, the
    WDER, DER/JER when the raw speaker turns are supplied, and a one-line verdict
    naming the dominant error source.
    """
    result = compute_cpwer(reference_segments, hypothesis_segments, **norm_options)
    result["wder_detail"] = compute_wder(reference_segments, hypothesis_segments, **norm_options)

    if raw_speaker_turns is not None:
        result["diarization_time_metrics"] = compute_der_jer(
            reference_segments, raw_speaker_turns, collar=collar
        )

    cpwer_pct = result["cpwer_percent"]
    wer_pct = result["wer_percent"]
    attr_pct = result["attribution_delta_percent"]
    if cpwer_pct <= 0:
        verdict = "No errors."
    elif attr_pct > wer_pct:
        verdict = (
            f"Speaker assignment dominates: of {cpwer_pct:.2f}% cpWER, {wer_pct:.2f}% is "
            f"transcription and {attr_pct:.2f}% comes from words given to the wrong "
            f"speaker ({result['wder_detail']['misattributed_words']} words, "
            f"WDER {result['wder_detail']['wder_percent']:.2f}%). Fix diarization and "
            f"word-level speaker assignment before touching the ASR model."
        )
    else:
        verdict = (
            f"Transcription dominates: of {cpwer_pct:.2f}% cpWER, {wer_pct:.2f}% is "
            f"transcription and only {attr_pct:.2f}% comes from speaker assignment. "
            f"Use a larger Whisper model or domain vocabulary before touching diarization."
        )
    result["verdict"] = verdict
    return result
