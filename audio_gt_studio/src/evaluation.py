"""Step 8: cpWER, DER, and JER evaluation.

Supports:
- cpWER (Concatenated minimum-Permutation Word Error Rate) using word streams per speaker.
- DER (Diarization Error Rate) and JER (Jaccard Error Rate) using pyannote.metrics.
"""

from __future__ import annotations

import itertools
import re
from typing import Any

from src.models import TranscriptSegment


def normalize_text(text: str) -> list[str]:
    """Normalize transcript text into a sequence of comparable word tokens."""
    cleaned = text.lower().strip()
    # Preserve [unintelligible] as a single normalized token if present
    cleaned = cleaned.replace("[unintelligible]", " unintelligible_marker ")
    # Remove punctuation except internal apostrophes
    cleaned = re.sub(r"[^\w\s']", " ", cleaned)
    cleaned = re.sub(r"(?<!\w)'|'(?!\w)", " ", cleaned)
    tokens = [tok for tok in cleaned.split() if tok]
    return tokens


def levenshtein_alignment(
    ref_words: list[str],
    hyp_words: list[str],
) -> tuple[int, int, int, int, list[dict[str, str]]]:
    """Compute exact word-level Levenshtein edit distance and alignment operations.

    Returns:
        (distance, substitutions, deletions, insertions, ops)
        where ops is a list of {"op": "equal"|"replace"|"delete"|"insert", "ref": str, "hyp": str}.
    """
    n = len(ref_words)
    m = len(hyp_words)

    # dp[i][j] = (cost, subs, dels, ins)
    dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    back = [["" for _ in range(m + 1)] for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
        back[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
        back[0][j] = "I"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                back[i][j] = "E"
            else:
                sub_cost = (dp[i - 1][j - 1][0] + 1, dp[i - 1][j - 1][1] + 1, dp[i - 1][j - 1][2], dp[i - 1][j - 1][3])
                del_cost = (dp[i - 1][j][0] + 1, dp[i - 1][j][1], dp[i - 1][j][2] + 1, dp[i - 1][j][3])
                ins_cost = (dp[i][j - 1][0] + 1, dp[i][j - 1][1], dp[i][j - 1][2], dp[i][j - 1][3] + 1)
                best = min(
                    (sub_cost, "S"),
                    (del_cost, "D"),
                    (ins_cost, "I"),
                    key=lambda x: x[0][0],
                )
                dp[i][j] = best[0]
                back[i][j] = best[1]

    ops: list[dict[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = back[i][j]
        if move == "E":
            ops.append({"op": "equal", "ref": ref_words[i - 1], "hyp": hyp_words[j - 1]})
            i -= 1
            j -= 1
        elif move == "S":
            ops.append({"op": "replace", "ref": ref_words[i - 1], "hyp": hyp_words[j - 1]})
            i -= 1
            j -= 1
        elif move == "D":
            ops.append({"op": "delete", "ref": ref_words[i - 1], "hyp": ""})
            i -= 1
        else:
            ops.append({"op": "insert", "ref": "", "hyp": hyp_words[j - 1]})
            j -= 1
    ops.reverse()

    dist, subs, dels, ins = dp[n][m]
    return dist, subs, dels, ins, ops


def _group_words_by_speaker(segments: list[TranscriptSegment]) -> dict[str, list[str]]:
    """Concatenate words per speaker in chronological order."""
    ordered = sorted(segments, key=lambda s: (float(s.start), float(s.end)))
    streams: dict[str, list[str]] = {}
    for seg in ordered:
        spk = seg.speaker or "Unassigned"
        words = normalize_text(seg.text)
        streams.setdefault(spk, []).extend(words)
    return streams


def compute_cpwer(
    reference_segments: list[TranscriptSegment],
    hypothesis_segments: list[TranscriptSegment],
) -> dict[str, Any]:
    """Compute Concatenated minimum-Permutation Word Error Rate (cpWER).

    Tests all valid speaker label pairings between Reference (Ground Truth)
    and Hypothesis (model output) and picks the permutation with minimum WER.
    """
    ref_streams = _group_words_by_speaker(reference_segments)
    hyp_streams = _group_words_by_speaker(hypothesis_segments)

    ref_speakers = sorted(ref_streams.keys())
    hyp_speakers = sorted(hyp_streams.keys())

    # Pad speaker lists so permutations handle missing/extra predicted speakers cleanly
    max_spk = max(len(ref_speakers), len(hyp_speakers), 1)
    padded_ref = ref_speakers + [f"__EMPTY_REF_{i}__" for i in range(max_spk - len(ref_speakers))]
    padded_hyp = hyp_speakers + [f"__EMPTY_HYP_{i}__" for i in range(max_spk - len(hyp_speakers))]

    total_ref_words = sum(len(words) for words in ref_streams.values())
    total_hyp_words = sum(len(words) for words in hyp_streams.values())

    best_result: dict[str, Any] | None = None

    for hyp_perm in itertools.permutations(padded_hyp):
        total_dist = 0
        total_subs = 0
        total_dels = 0
        total_ins = 0
        mapping: dict[str, str] = {}
        per_speaker: list[dict[str, Any]] = []

        for r_spk, h_spk in zip(padded_ref, hyp_perm):
            r_words = ref_streams.get(r_spk, [])
            h_words = hyp_streams.get(h_spk, [])
            if not r_words and not h_words:
                continue

            dist, subs, dels, ins, ops = levenshtein_alignment(r_words, h_words)
            total_dist += dist
            total_subs += subs
            total_dels += dels
            total_ins += ins

            if not r_spk.startswith("__EMPTY_REF_") and not h_spk.startswith("__EMPTY_HYP_"):
                mapping[h_spk] = r_spk

            spk_wer = (dist / len(r_words)) if len(r_words) > 0 else (1.0 if len(h_words) > 0 else 0.0)
            per_speaker.append({
                "ref_speaker": r_spk,
                "hyp_speaker": h_spk,
                "ref_word_count": len(r_words),
                "hyp_word_count": len(h_words),
                "substitutions": subs,
                "deletions": dels,
                "insertions": ins,
                "errors": dist,
                "wer": round(spk_wer, 4),
                "ref_text": " ".join(r_words),
                "hyp_text": " ".join(h_words),
                "alignment_ops": ops,
            })

        cpwer = (total_dist / total_ref_words) if total_ref_words > 0 else (0.0 if total_hyp_words == 0 else 1.0)

        if best_result is None or total_dist < best_result["total_errors"]:
            best_result = {
                "cpwer": round(cpwer, 4),
                "cpwer_percent": round(cpwer * 100.0, 2),
                "total_ref_words": total_ref_words,
                "total_hyp_words": total_hyp_words,
                "total_errors": total_dist,
                "substitutions": total_subs,
                "deletions": total_dels,
                "insertions": total_ins,
                "best_speaker_mapping": mapping,
                "per_speaker_breakdown": per_speaker,
            }

    assert best_result is not None
    return best_result


def _to_annotation(
    segments: list[TranscriptSegment] | list[dict[str, Any]],
    uri: str = "audio",
) -> tuple[Any, float, int]:
    """Convert segments or raw turn dicts into a pyannote Annotation."""
    from pyannote.core import Annotation, Segment

    ann = Annotation(uri=uri)
    max_end = 0.0
    count = 0
    for item in segments:
        if isinstance(item, TranscriptSegment):
            s = float(item.start)
            e = float(item.end)
            spk = str(item.speaker or "Unassigned")
        else:
            s = float(item.get("start", 0.0))
            e = float(item.get("end", 0.0))
            spk = str(item.get("speaker") or item.get("raw_speaker") or "Unassigned")
        if e > s and s >= 0.0:
            ann[Segment(s, e)] = spk
            max_end = max(max_end, e)
            count += 1
    return ann, max_end, count


def compute_der_and_jer(
    reference_segments: list[TranscriptSegment] | list[dict[str, Any]],
    hypothesis_segments: list[TranscriptSegment] | list[dict[str, Any]],
    *,
    collar: float = 0.0,
    skip_overlap: bool = False,
) -> dict[str, Any]:
    """Compute Diarization Error Rate (DER) and Jaccard Error Rate (JER) via pyannote.metrics."""
    from pyannote.core import Segment
    from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

    ref_ann, ref_max, ref_cnt = _to_annotation(reference_segments, uri="audio")
    hyp_ann, hyp_max, hyp_cnt = _to_annotation(hypothesis_segments, uri="audio")

    if ref_cnt == 0:
        err = 0.0 if hyp_cnt == 0 else 1.0
        fa_pct = 0.0 if hyp_cnt == 0 else 100.0
        return {
            "collar_sec": round(float(collar), 3),
            "skip_overlap": bool(skip_overlap),
            "der": round(err, 4),
            "der_percent": round(err * 100.0, 2),
            "jer": round(err, 4),
            "jer_percent": round(err * 100.0, 2),
            "total_speech_sec": 0.0,
            "confusion_sec": 0.0,
            "confusion_rate": 0.0,
            "confusion_percent": 0.0,
            "missed_speech_sec": 0.0,
            "missed_speech_rate": 0.0,
            "missed_speech_percent": 0.0,
            "false_alarm_sec": 0.0,
            "false_alarm_rate": round(err, 4),
            "false_alarm_percent": fa_pct,
            "correct_sec": 0.0,
            "ref_segments_count": ref_cnt,
            "hyp_segments_count": hyp_cnt,
        }

    uem = Segment(0.0, max(ref_max, hyp_max, 0.01))
    der_metric = DiarizationErrorRate(collar=float(collar), skip_overlap=bool(skip_overlap))
    jer_metric = JaccardErrorRate(collar=float(collar), skip_overlap=bool(skip_overlap))

    der_details = der_metric(ref_ann, hyp_ann, uem=uem, detailed=True)
    jer_score = float(jer_metric(ref_ann, hyp_ann, uem=uem))
    der_score = float(der_details.get("diarization error rate", 0.0))

    total_sec = float(der_details.get("total", 0.0))
    conf_sec = float(der_details.get("confusion", 0.0))
    miss_sec = float(der_details.get("missed detection", 0.0))
    fa_sec = float(der_details.get("false alarm", 0.0))
    corr_sec = float(der_details.get("correct", 0.0))

    conf_rate = (conf_sec / total_sec) if total_sec > 0 else 0.0
    miss_rate = (miss_sec / total_sec) if total_sec > 0 else 0.0
    fa_rate = (fa_sec / total_sec) if total_sec > 0 else 0.0

    return {
        "collar_sec": round(float(collar), 3),
        "skip_overlap": bool(skip_overlap),
        "der": round(der_score, 4),
        "der_percent": round(der_score * 100.0, 2),
        "jer": round(jer_score, 4),
        "jer_percent": round(jer_score * 100.0, 2),
        "total_speech_sec": round(total_sec, 3),
        "confusion_sec": round(conf_sec, 3),
        "confusion_rate": round(conf_rate, 4),
        "confusion_percent": round(conf_rate * 100.0, 2),
        "missed_speech_sec": round(miss_sec, 3),
        "missed_speech_rate": round(miss_rate, 4),
        "missed_speech_percent": round(miss_rate * 100.0, 2),
        "false_alarm_sec": round(fa_sec, 3),
        "false_alarm_rate": round(fa_rate, 4),
        "false_alarm_percent": round(fa_rate * 100.0, 2),
        "correct_sec": round(corr_sec, 3),
        "ref_segments_count": ref_cnt,
        "hyp_segments_count": hyp_cnt,
    }


def compute_all_metrics(
    reference_segments: list[TranscriptSegment],
    hypothesis_segments: list[TranscriptSegment],
    diarization_turns: list[dict[str, Any]] | None = None,
    *,
    collar: float = 0.0,
    skip_overlap: bool = False,
) -> dict[str, Any]:
    """Compute cpWER, DER, and JER in a unified evaluation payload.

    - cpWER compares GT words vs `hypothesis_segments` (aligned ASR + speaker output).
    - DER and JER compare GT time intervals vs `diarization_turns` (raw NeMo turns)
      when available, falling back to `hypothesis_segments`.
    """
    has_ref_text = any(normalize_text(seg.text) for seg in reference_segments)
    if has_ref_text:
        result = compute_cpwer(reference_segments, hypothesis_segments)
        result["cpwer_available"] = True
    else:
        hyp_words = sum(len(normalize_text(seg.text)) for seg in hypothesis_segments)
        result = {
            "cpwer_available": False,
            "cpwer": None,
            "cpwer_percent": None,
            "total_ref_words": 0,
            "total_hyp_words": hyp_words,
            "total_errors": 0,
            "substitutions": 0,
            "deletions": 0,
            "insertions": 0,
            "best_speaker_mapping": {},
            "per_speaker_breakdown": [],
        }

    diar_hyp = diarization_turns if diarization_turns else hypothesis_segments
    diar_source = "nemo_turns.json" if diarization_turns else "combined_segments.json"

    primary_dj = compute_der_and_jer(
        reference_segments,
        diar_hyp,
        collar=collar,
        skip_overlap=skip_overlap,
    )
    dj_strict = (
        primary_dj
        if abs(collar - 0.0) < 1e-6
        else compute_der_and_jer(reference_segments, diar_hyp, collar=0.0, skip_overlap=skip_overlap)
    )
    dj_collar_025 = (
        primary_dj
        if abs(collar - 0.25) < 1e-6
        else compute_der_and_jer(reference_segments, diar_hyp, collar=0.25, skip_overlap=skip_overlap)
    )

    result["der"] = primary_dj["der"]
    result["der_percent"] = primary_dj["der_percent"]
    result["jer"] = primary_dj["jer"]
    result["jer_percent"] = primary_dj["jer_percent"]
    result["false_alarm_percent"] = primary_dj["false_alarm_percent"]
    result["missed_speech_percent"] = primary_dj["missed_speech_percent"]
    result["confusion_percent"] = primary_dj["confusion_percent"]
    result["diarization_hyp_source"] = diar_source
    result["der_jer"] = primary_dj
    result["der_jer_collar_0"] = dj_strict
    result["der_jer_collar_025"] = dj_collar_025
    return result
