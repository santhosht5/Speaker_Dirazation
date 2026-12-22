"""Step 8: cpWER (Concatenated minimum-Permutation Word Error Rate) evaluation.

cpWER charges a single number for two very different failures: getting the words
wrong, and giving the right words to the wrong speaker. ``compute_cpwer`` therefore
also reports the speaker-agnostic WER, so the two can be told apart:

    wer                 transcription error only (speaker labels ignored)
    cpwer               the headline metric
    attribution_delta   cpwer - wer, i.e. the part caused purely by speaker labels

See ``src.diagnostics`` for DER / JER / WDER.
"""

from __future__ import annotations

import itertools
import re
from typing import Any

from src.models import TranscriptSegment

# Hesitation sounds. A human annotator writes them down, Whisper almost never does,
# so scoring them turns annotation convention into word error.
FILLER_WORDS = frozenset({
    "uh", "um", "umm", "uhh", "ah", "ahh", "er", "erm", "hmm", "hm", "mm",
    "mhm", "mmhmm", "mmm", "huh", "eh",
})

# Spellings of the same token that GT and ASR disagree on.
CANONICAL_FORMS = {
    "mmhmm": "mhm", "mmhm": "mhm", "mhmm": "mhm", "uhhuh": "mhm", "mmm": "mm",
    "yeah": "yes", "yep": "yes", "yup": "yes", "ya": "yes", "yah": "yes",
    "okay": "ok",
    "cannot": "can not", "gonna": "going to", "wanna": "want to",
    "gotta": "got to", "kinda": "kind of", "sorta": "sort of",
    "cuz": "because", "coz": "because",
    "alright": "all right", "mister": "mr", "doctor": "dr",
    "percent": "percentage",
}

_NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_NUMBER_WORDS.update({"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40,
                      "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
                      "ninety": 90})
_NUMBER_SCALES = {"hundred": 100, "thousand": 1000, "lakh": 100_000, "lakhs": 100_000,
                  "million": 1_000_000, "crore": 10_000_000, "crores": 10_000_000,
                  "billion": 1_000_000_000}


def _collapse_number_words(tokens: list[str]) -> list[str]:
    """Fold spelled-out numbers into digits, so '70,000' and 'seventy thousand' match.

    Whisper may write either form for the same utterance; the annotator writes the
    other. Collapsing both to digits (the direction Whisper's own
    EnglishNumberNormalizer uses) stops that counting as a substitution.
    """
    out: list[str] = []
    cur = total = 0
    active = False

    def flush() -> None:
        nonlocal cur, total, active
        if active:
            out.append(str(total + cur))
        cur = total = 0
        active = False

    for tok in tokens:
        if tok in _NUMBER_WORDS:
            val = _NUMBER_WORDS[tok]
            if active and cur and cur % 10 == 0 and cur < 100 and val < 10:
                cur += val                       # "twenty five" -> 25
            elif active and cur:
                flush()                          # "five five" -> 5 5 (digit read-out)
                cur, active = val, True
            else:
                cur, active = val, True
        elif tok in _NUMBER_SCALES and active:
            mult = _NUMBER_SCALES[tok]
            if mult == 100:
                cur = (cur or 1) * 100
            else:
                total += (cur or 1) * mult
                cur = 0
        else:
            flush()
            out.append(tok)
    flush()
    return out


def normalize_text(
    text: str,
    *,
    drop_fillers: bool = True,
    canonicalise: bool = True,
    collapse_numbers: bool = True,
    keep_unintelligible_marker: bool = False,
) -> list[str]:
    """Normalize transcript text into a sequence of comparable word tokens.

    Handles the Ground Truth annotation conventions used in this project: '(uh)'
    parenthetical fillers, '[unintelligible]' markers, em-dash stutters, '70,000'
    and '95%'. Both sides of the comparison go through this function, so the aim is
    for identical speech to produce identical tokens whichever way each side chose
    to write it down.

    Pass ``drop_fillers=False, canonicalise=False, collapse_numbers=False,
    keep_unintelligible_marker=True`` for the original, literal behaviour.
    """
    cleaned = text.lower().strip()

    if keep_unintelligible_marker:
        cleaned = cleaned.replace("[unintelligible]", " unintelligible_marker ")
    else:
        cleaned = re.sub(r"\[(unintelligible|inaudible|crosstalk|noise)\]", " ", cleaned)
    # Any other annotation bracket is an annotator's note, not spoken words.
    cleaned = re.sub(r"\[[^\]]*\]", " ", cleaned)
    # "(uh)" marks a filler the annotator heard; unwrap it and let the filler rule decide.
    cleaned = re.sub(r"\(([^)]*)\)", r" \1 ", cleaned)

    cleaned = cleaned.replace("%", " percentage ").replace("&", " and ")
    while re.search(r"(\d),(\d{2,3})(?!\d)", cleaned):
        cleaned = re.sub(r"(\d),(\d{2,3})(?!\d)", r"\1\2", cleaned)
    cleaned = re.sub(r"(\d)\.(\d)", r"\1 point \2", cleaned)
    # Hyphen and dash family: "card-carrying" / "you—you" -> separate tokens.
    cleaned = re.sub(r"[\u2010-\u2015\-/]", " ", cleaned)
    # Remove punctuation except internal apostrophes
    cleaned = re.sub(r"[^\w\s']", " ", cleaned)
    cleaned = re.sub(r"(?<!\w)'|'(?!\w)", " ", cleaned)

    tokens = [tok for tok in cleaned.split() if tok]

    if canonicalise:
        # "don't" and "dont" are the same word said once.
        tokens = [tok.replace("'", "") or tok for tok in tokens]
        tokens = [tok for tok in tokens if tok]
        expanded: list[str] = []
        for tok in tokens:
            expanded.extend(CANONICAL_FORMS.get(tok, tok).split())
        tokens = expanded
    if collapse_numbers:
        tokens = _collapse_number_words(tokens)
    if drop_fillers:
        tokens = [tok for tok in tokens if tok not in FILLER_WORDS]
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


def _group_words_by_speaker(
    segments: list[TranscriptSegment],
    **norm_options: Any,
) -> dict[str, list[str]]:
    """Concatenate words per speaker in chronological order."""
    ordered = sorted(segments, key=lambda s: (float(s.start), float(s.end)))
    streams: dict[str, list[str]] = {}
    for seg in ordered:
        spk = seg.speaker or "Unassigned"
        words = normalize_text(seg.text, **norm_options)
        streams.setdefault(spk, []).extend(words)
    return streams


def _speaker_agnostic_wer(
    reference_segments: list[TranscriptSegment],
    hypothesis_segments: list[TranscriptSegment],
    **norm_options: Any,
) -> dict[str, Any]:
    """WER over every word in time order, ignoring speaker labels.

    This is the transcription-only error: what Whisper got wrong, with the
    diarization taken out of the picture. cpWER minus this is what the speaker
    labels cost.
    """
    def flatten(segments: list[TranscriptSegment]) -> list[str]:
        words: list[str] = []
        for seg in sorted(segments, key=lambda s: (float(s.start), float(s.end))):
            words.extend(normalize_text(seg.text, **norm_options))
        return words

    ref_words = flatten(reference_segments)
    hyp_words = flatten(hypothesis_segments)
    dist, subs, dels, ins, _ops = levenshtein_alignment(ref_words, hyp_words)
    return {
        "wer": (dist / len(ref_words)) if ref_words else (0.0 if not hyp_words else 1.0),
        "errors": dist, "substitutions": subs, "deletions": dels, "insertions": ins,
        "total_ref_words": len(ref_words),
    }


def compute_cpwer(
    reference_segments: list[TranscriptSegment],
    hypothesis_segments: list[TranscriptSegment],
    **norm_options: Any,
) -> dict[str, Any]:
    """Compute Concatenated minimum-Permutation Word Error Rate (cpWER).

    Tests all valid speaker label pairings between Reference (Ground Truth)
    and Hypothesis (model output) and picks the permutation with minimum WER.

    Also reports ``wer`` (the same comparison with speaker labels ignored) and
    ``attribution_delta`` (cpwer - wer), so a high cpWER can be read as either a
    transcription problem or a speaker-assignment problem. ``norm_options`` are
    forwarded to :func:`normalize_text`.
    """
    ref_streams = _group_words_by_speaker(reference_segments, **norm_options)
    hyp_streams = _group_words_by_speaker(hypothesis_segments, **norm_options)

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

    agnostic = _speaker_agnostic_wer(reference_segments, hypothesis_segments, **norm_options)
    cpwer_value = best_result["cpwer"]
    attribution_delta = cpwer_value - agnostic["wer"]
    best_result.update({
        "wer": round(agnostic["wer"], 4),
        "wer_percent": round(agnostic["wer"] * 100.0, 2),
        "wer_substitutions": agnostic["substitutions"],
        "wer_deletions": agnostic["deletions"],
        "wer_insertions": agnostic["insertions"],
        "attribution_delta": round(attribution_delta, 4),
        "attribution_delta_percent": round(attribution_delta * 100.0, 2),
        "attribution_share_percent": (
            round(100.0 * attribution_delta / cpwer_value, 1) if cpwer_value > 0 else 0.0
        ),
    })
    return best_result
