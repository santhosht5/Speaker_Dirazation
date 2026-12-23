"""Speaker-attributed ASR diagnostics: decompose cpWER into transcription vs speaker error.

wer          : speaker-agnostic WER over the time-ordered word stream -> TRANSCRIPTION only.
cpwer        : concatenated minimum-permutation WER (the repo's headline metric).
attr_delta   : cpwer - wer, the part of cpWER caused ONLY by speaker assignment.
wder         : Word Diarization Error Rate - of the words the ASR actually got, how many
               carry the wrong speaker.
der / jer    : time-based diarization metrics (pyannote.metrics), transcript-independent.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Any, Sequence

from rapidfuzz.distance import Levenshtein

# --------------------------------------------------------------------------- #
# Text normalisation
# --------------------------------------------------------------------------- #

_FILLERS = {
    "uh", "um", "umm", "uhh", "ah", "ahh", "er", "erm", "hmm", "hm", "mm",
    "mhm", "mmhmm", "mmm", "huh", "eh", "oh",
}
_CANON = {
    "mmhmm": "mhm", "mmhm": "mhm", "mhmm": "mhm", "uhhuh": "mhm", "mmm": "mm",
    "yeah": "yes", "yep": "yes", "yup": "yes", "ya": "yes", "yah": "yes",
    "okay": "ok", "k": "ok",
    "cannot": "can not", "gonna": "going to", "wanna": "want to",
    "gotta": "got to", "kinda": "kind of", "sorta": "sort of",
    "cuz": "because", "coz": "because", "cos": "because",
    "alright": "all right",
    "mister": "mr", "doctor": "dr", "rupees": "rupee", "percent": "percentage",
}

_SMALL = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_SMALL.update({"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
               "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90})
_SCALE = {"hundred": 100, "thousand": 1000, "lakh": 100_000, "lakhs": 100_000,
          "million": 1_000_000, "crore": 10_000_000, "crores": 10_000_000,
          "billion": 1_000_000_000}


def _words_to_digits(tokens: list[str]) -> list[str]:
    """Collapse spelled-out numbers into digits so '70,000' == 'seventy thousand'.

    Same direction as Whisper's own EnglishNumberNormalizer, so GT and ASR agree
    whichever rendering each happens to use.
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
        if tok in _SMALL:
            val = _SMALL[tok]
            if active and cur and cur % 10 == 0 and cur < 100 and val < 10:
                cur += val                      # "twenty five" -> 25
            elif active and cur:
                flush()                         # "five five" -> 5 5 (digit read-out)
                cur, active = val, True
            else:
                cur, active = val, True
        elif tok in _SCALE and active:
            mult = _SCALE[tok]
            if mult == 100:
                cur = (cur or 1) * 100
            else:
                total += (cur or 1) * mult
                cur = 0
        elif tok == "and" and active and cur == 0 and total:
            continue
        else:
            flush()
            out.append(tok)
    flush()
    return out


def normalize_text(text: str, *, drop_fillers: bool = True, canonicalise: bool = True,
                   expand_numbers: bool = True) -> list[str]:
    """Tokenise a transcript into comparable words.

    Handles the GT annotation conventions in this repo: '(uh)' parenthetical fillers,
    '[unintelligible]' markers, em-dash stutters, '70,000' and '95%'.
    """
    s = text.lower().strip()
    s = re.sub(r"\[(unintelligible|inaudible|crosstalk|noise)\]", " ", s)
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(r"\(([^)]*)\)", r" \1 ", s)
    s = s.replace("%", " percentage ").replace("&", " and ")
    while re.search(r"(\d),(\d{2,3})(?!\d)", s):
        s = re.sub(r"(\d),(\d{2,3})(?!\d)", r"\1\2", s)
    s = re.sub(r"(\d)\.(\d)", r"\1 point \2", s)
    s = re.sub(r"[\u2010-\u2015\-/_]", " ", s)
    s = re.sub(r"[^\w\s']", " ", s)
    s = re.sub(r"(?<!\w)'|'(?!\w)", " ", s)
    s = s.replace("'", "")
    tokens = [t for t in s.split() if t]
    if expand_numbers:
        tokens = _words_to_digits(tokens)
    if canonicalise:
        exp: list[str] = []
        for t in tokens:
            exp += _CANON.get(t, t).split()
        tokens = exp
    if drop_fillers:
        tokens = [t for t in tokens if t not in _FILLERS]
    return tokens


# --------------------------------------------------------------------------- #
# Word streams
# --------------------------------------------------------------------------- #

@dataclass
class Word:
    text: str
    speaker: str
    start: float
    end: float


def _g(obj: Any, k: str) -> Any:
    return obj.get(k) if isinstance(obj, dict) else getattr(obj, k, None)


def segments_to_words(segments: Sequence[Any], **norm_kw: Any) -> list[Word]:
    """Flatten segments into timed, speaker-tagged words (uniform spread if untimed)."""
    words: list[Word] = []
    for seg in sorted(segments, key=lambda s: (float(_g(s, "start")), float(_g(s, "end")))):
        spk = _g(seg, "speaker") or "Unassigned"
        start, end = float(_g(seg, "start")), float(_g(seg, "end"))
        seg_words = _g(seg, "words") or []
        toks = normalize_text(_g(seg, "text") or "", **norm_kw)
        if seg_words and len(seg_words) == len(toks):
            for tok, w in zip(toks, seg_words):
                words.append(Word(tok, str(w.get("speaker") or spk),
                                  float(w.get("start", start)), float(w.get("end", end))))
        elif toks:
            step = (end - start) / len(toks) if end > start else 0.0
            for i, tok in enumerate(toks):
                words.append(Word(tok, spk, start + i * step, start + (i + 1) * step))
    words.sort(key=lambda w: (w.start, w.end))
    return words


# --------------------------------------------------------------------------- #
# Alignment
# --------------------------------------------------------------------------- #

def align(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[str, int | None, int | None]]:
    out: list[tuple[str, int | None, int | None]] = []
    for op in Levenshtein.opcodes(list(ref), list(hyp)):
        if op.tag == "equal":
            for d in range(op.src_end - op.src_start):
                out.append(("equal", op.src_start + d, op.dest_start + d))
        elif op.tag == "replace":
            n = max(op.src_end - op.src_start, op.dest_end - op.dest_start)
            for d in range(n):
                r = op.src_start + d if op.src_start + d < op.src_end else None
                h = op.dest_start + d if op.dest_start + d < op.dest_end else None
                out.append(("replace" if r is not None and h is not None
                            else ("delete" if h is None else "insert"), r, h))
        elif op.tag == "delete":
            for d in range(op.src_end - op.src_start):
                out.append(("delete", op.src_start + d, None))
        else:
            for d in range(op.dest_end - op.dest_start):
                out.append(("insert", None, op.dest_start + d))
    return out


def sdi(ref: Sequence[str], hyp: Sequence[str]) -> dict[str, int]:
    s = d = i = 0
    for tag, _, _ in align(ref, hyp):
        s += tag == "replace"
        d += tag == "delete"
        i += tag == "insert"
    return {"S": s, "D": d, "I": i, "errors": s + d + i, "N": len(ref)}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def concatenated_wer(ref_words: list[Word], hyp_words: list[Word]) -> dict[str, Any]:
    res = sdi([w.text for w in ref_words], [w.text for w in hyp_words])
    res["wer"] = res["errors"] / res["N"] if res["N"] else 0.0
    return res


def cpwer(ref_words: list[Word], hyp_words: list[Word]) -> dict[str, Any]:
    ref_streams: dict[str, list[str]] = {}
    hyp_streams: dict[str, list[str]] = {}
    for w in ref_words:
        ref_streams.setdefault(w.speaker, []).append(w.text)
    for w in hyp_words:
        hyp_streams.setdefault(w.speaker, []).append(w.text)
    r_spk, h_spk = sorted(ref_streams), sorted(hyp_streams)
    k = max(len(r_spk), len(h_spk), 1)
    pr = r_spk + [f"__R{i}" for i in range(k - len(r_spk))]
    ph = h_spk + [f"__H{i}" for i in range(k - len(h_spk))]
    n_ref = sum(len(v) for v in ref_streams.values())

    best: dict[str, Any] | None = None
    for perm in itertools.permutations(ph):
        tot = {"S": 0, "D": 0, "I": 0, "errors": 0}
        mapping, rows = {}, []
        for a, b in zip(pr, perm):
            rw, hw = ref_streams.get(a, []), hyp_streams.get(b, [])
            if not rw and not hw:
                continue
            res = sdi(rw, hw)
            for key in tot:
                tot[key] += res[key]
            if not a.startswith("__R") and not b.startswith("__H"):
                mapping[b] = a
            rows.append({"ref_speaker": a, "hyp_speaker": b, "ref_words": len(rw),
                         "hyp_words": len(hw), **{kk: res[kk] for kk in ("S", "D", "I")}})
        if best is None or tot["errors"] < best["errors"]:
            best = {**tot, "N": n_ref, "cpwer": tot["errors"] / n_ref if n_ref else 0.0,
                    "mapping": mapping, "per_speaker": rows}
    assert best is not None
    return best


def wder(ref_words: list[Word], hyp_words: list[Word]) -> dict[str, Any]:
    """Word Diarization Error Rate: wrong speaker among words the ASR actually placed."""
    pairs = [(ri, hi) for tag, ri, hi in
             align([w.text for w in ref_words], [w.text for w in hyp_words])
             if tag in ("equal", "replace")]
    r_spk = sorted({w.speaker for w in ref_words})
    h_spk = sorted({w.speaker for w in hyp_words})

    def errors_for(m: dict[str, str]) -> int:
        return sum(1 for ri, hi in pairs
                   if m.get(hyp_words[hi].speaker) != ref_words[ri].speaker)

    best_m, best_e = {}, len(pairs) + 1
    for perm in itertools.permutations(r_spk + [None] * max(0, len(h_spk) - len(r_spk)),
                                       len(h_spk)):
        m = {hh: rr for hh, rr in zip(h_spk, perm) if rr is not None}
        e = errors_for(m)
        if e < best_e:
            best_m, best_e = m, e
    n = len(pairs)
    return {"wder": best_e / n if n else 0.0, "misattributed_words": best_e,
            "scored_words": n, "mapping": best_m}


def der_jer(ref_segments: Sequence[Any], hyp_segments: Sequence[Any],
            collar: float = 0.0, skip_overlap: bool = False) -> dict[str, Any]:
    from pyannote.core import Annotation, Segment
    from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

    def to_ann(segs: Sequence[Any]) -> Annotation:
        ann = Annotation()
        for i, s in enumerate(segs):
            st, en = float(_g(s, "start")), float(_g(s, "end"))
            if en > st:
                ann[Segment(st, en), i] = _g(s, "speaker") or "Unassigned"
        return ann

    ref, hyp = to_ann(ref_segments), to_ann(hyp_segments)
    der_m = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)
    jer_m = JaccardErrorRate(collar=collar, skip_overlap=skip_overlap)
    comp = der_m.compute_components(ref, hyp)
    total = comp["total"] or 1.0
    return {"der": der_m(ref, hyp), "jer": jer_m(ref, hyp),
            "missed": comp["missed detection"] / total,
            "false_alarm": comp["false alarm"] / total,
            "confusion": comp["confusion"] / total,
            "ref_speech_sec": round(comp["total"], 2)}


def diagnose(ref_segments: Sequence[Any], hyp_segments: Sequence[Any], *,
             collar: float = 0.25, skip_overlap: bool = False,
             with_der: bool = True, **norm_kw: Any) -> dict[str, Any]:
    rw = segments_to_words(ref_segments, **norm_kw)
    hw = segments_to_words(hyp_segments, **norm_kw)
    w, c, d = concatenated_wer(rw, hw), cpwer(rw, hw), wder(rw, hw)
    out = {
        "ref_words": w["N"], "hyp_words": len(hw),
        "wer": round(w["wer"], 4), "wer_S": w["S"], "wer_D": w["D"], "wer_I": w["I"],
        "cpwer": round(c["cpwer"], 4),
        "cpwer_S": c["S"], "cpwer_D": c["D"], "cpwer_I": c["I"],
        "attribution_delta": round(c["cpwer"] - w["wer"], 4),
        "attribution_share": round((c["cpwer"] - w["wer"]) / c["cpwer"], 4) if c["cpwer"] else 0.0,
        "wder": round(d["wder"], 4), "misattributed_words": d["misattributed_words"],
        "speaker_mapping": c["mapping"], "per_speaker": c["per_speaker"],
    }
    if with_der:
        try:
            out["time"] = {k: (round(v, 4) if isinstance(v, float) else v)
                           for k, v in der_jer(ref_segments, hyp_segments,
                                               collar=collar, skip_overlap=skip_overlap).items()}
        except Exception as exc:
            out["time"] = {"error": str(exc)}
    return out
