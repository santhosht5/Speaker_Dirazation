"""Step 8: Custom Python cpWER (Concatenated minimum-Permutation Word Error Rate) evaluation.

Strictly evaluates cpWER only (no DER or other metrics).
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
