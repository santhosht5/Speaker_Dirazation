"""Build realistic Whisper+NeMo-style hypotheses from the repo's verified Ground Truth.

No audio needed: every degradation is applied deliberately, so each experiment isolates
ONE error source and its effect on cpWER can be read off directly.
"""
from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence


@dataclass
class Seg:
    segment_id: str
    start: float
    end: float
    speaker: str
    text: str
    words: list[dict[str, Any]] | None = None


def load_gt_csv(path: str | Path) -> list[Seg]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    segs = [Seg(r.get("segment_id") or f"gt_{i:04d}", float(r["start"]), float(r["end"]),
                r["speaker"].strip(), r["text"].strip()) for i, r in enumerate(rows)]
    return sorted(segs, key=lambda s: (s.start, s.end))


def _spread(seg: Seg) -> list[dict[str, Any]]:
    toks = seg.text.split()
    if not toks:
        return []
    step = (seg.end - seg.start) / len(toks)
    return [{"word": t, "start": round(seg.start + i * step, 3),
             "end": round(seg.start + (i + 1) * step, 3), "speaker": seg.speaker}
            for i, t in enumerate(toks)]


def with_word_times(segs: Sequence[Seg]) -> list[Seg]:
    return [replace(s, words=_spread(s)) for s in segs]


def whisper_segmentation(gt: Sequence[Seg], gap: float = 0.45, max_dur: float = 25.0,
                         drop_overlap_shorter_than: float = 0.0) -> list[Seg]:
    """Re-cut the GT the way Whisper cuts a mono mix: on silence, NOT on speaker turns."""
    words: list[dict[str, Any]] = []
    for s in gt:
        if drop_overlap_shorter_than > 0 and (s.end - s.start) <= drop_overlap_shorter_than:
            if any(o is not s and o.speaker != s.speaker
                   and min(o.end, s.end) - max(o.start, s.start) > 0 for o in gt):
                continue
        words.extend(_spread(s))
    words.sort(key=lambda w: (w["start"], w["end"]))

    out: list[Seg] = []
    buf: list[dict[str, Any]] = []

    def flush() -> None:
        if not buf:
            return
        out.append(Seg(f"hyp_{len(out):04d}", buf[0]["start"], buf[-1]["end"], "",
                       " ".join(w["word"] for w in buf), [dict(w) for w in buf]))
        buf.clear()

    for w in words:
        if buf and (w["start"] - buf[-1]["end"] > gap or w["end"] - buf[0]["start"] > max_dur):
            flush()
        buf.append(w)
    flush()
    return out


def diarizer_turns(gt: Sequence[Seg], *, jitter: float = 0.0, seed: int = 0,
                   extra_speaker_turns: int = 0) -> list[dict[str, Any]]:
    """Speaker turns a diarizer would emit. jitter=0 -> an oracle diarizer."""
    rng = random.Random(seed)
    turns = [{"start": s.start, "end": s.end, "speaker": s.speaker} for s in gt]
    if jitter:
        turns = [{"start": max(0.0, t["start"] + rng.uniform(-jitter, jitter)),
                  "end": t["end"] + rng.uniform(-jitter, jitter), "speaker": t["speaker"]}
                 for t in turns]
        turns = [t for t in turns if t["end"] > t["start"]]
    if extra_speaker_turns:
        for i in rng.sample(range(len(turns)), min(extra_speaker_turns, len(turns))):
            turns[i] = {**turns[i], "speaker": "Unassigned / Needs Review"}
    return sorted(turns, key=lambda t: (t["start"], t["end"]))


def attribute_segment_level(hyp: Sequence[Seg], turns: Sequence[dict[str, Any]]) -> list[Seg]:
    """The repo's current strategy: ONE speaker per Whisper segment (max overlap)."""
    out: list[Seg] = []
    for s in hyp:
        totals: dict[str, float] = {}
        for t in turns:
            ov = min(s.end, t["end"]) - max(s.start, t["start"])
            if ov > 0:
                totals[t["speaker"]] = totals.get(t["speaker"], 0.0) + ov
        spk = max(totals.items(), key=lambda kv: kv[1])[0] if totals else "Unassigned / Needs Review"
        out.append(replace(s, speaker=spk, words=[{**w, "speaker": spk} for w in (s.words or [])]))
    return out


def attribute_word_level(hyp: Sequence[Seg], turns: Sequence[dict[str, Any]]) -> list[Seg]:
    """Proposed fix: speaker per WORD, then re-split the segment at speaker changes."""
    out: list[Seg] = []
    for s in hyp:
        tagged: list[dict[str, Any]] = []
        for w in s.words or []:
            totals: dict[str, float] = {}
            for t in turns:
                ov = min(w["end"], t["end"]) - max(w["start"], t["start"])
                if ov > 0:
                    totals[t["speaker"]] = totals.get(t["speaker"], 0.0) + ov
            if totals:
                spk = max(totals.items(), key=lambda kv: kv[1])[0]
            else:
                mid = (w["start"] + w["end"]) / 2
                best, bd = None, 1e9
                for t in turns:
                    d = 0.0 if t["start"] <= mid <= t["end"] else min(abs(mid - t["start"]),
                                                                     abs(mid - t["end"]))
                    if d < bd:
                        best, bd = t["speaker"], d
                spk = best or "Unassigned / Needs Review"
            tagged.append({**w, "speaker": spk})
        run: list[dict[str, Any]] = []
        for w in tagged:
            if run and w["speaker"] != run[-1]["speaker"]:
                out.append(Seg(f"hyp_{len(out):04d}", run[0]["start"], run[-1]["end"],
                               run[0]["speaker"], " ".join(x["word"] for x in run), list(run)))
                run = []
            run.append(w)
        if run:
            out.append(Seg(f"hyp_{len(out):04d}", run[0]["start"], run[-1]["end"],
                           run[0]["speaker"], " ".join(x["word"] for x in run), list(run)))
    return sorted(out, key=lambda s: (s.start, s.end))


def collapse_minor_speakers(segs: Sequence[Seg], expected: int = 2) -> list[Seg]:
    """Merge Sortformer's extra labels into the nearest primary speaker.

    The repo instead relabels them 'Unassigned / Needs Review', creating a third
    hypothesis stream whose every word becomes an insertion under cpWER.
    """
    dur: dict[str, float] = {}
    for s in segs:
        dur[s.speaker] = dur.get(s.speaker, 0.0) + (s.end - s.start)
    primary = set(sorted(dur, key=lambda k: dur[k], reverse=True)[:expected])
    out = list(segs)
    for i, s in enumerate(out):
        if s.speaker in primary:
            continue
        best, bd = None, 1e9
        for o in out:
            if o.speaker not in primary:
                continue
            d = min(abs(s.start - o.end), abs(o.start - s.end))
            if d < bd:
                best, bd = o.speaker, d
        spk = best or sorted(primary)[0]
        out[i] = replace(s, speaker=spk, words=[{**w, "speaker": spk} for w in (s.words or [])])
    return out


_NUM = {"70000": "seventy thousand", "60000": "sixty thousand", "65": "sixty five",
        "95": "ninety five", "2009": "two thousand nine", "2007": "two thousand seven",
        "2008": "two thousand eight", "20": "twenty", "17": "seventeen", "4": "four",
        "5": "five", "2": "two", "3": "three"}


def render_asr_style(segs: Sequence[Seg], *, drop_fillers: bool = True,
                     spell_numbers: bool = True, normalise_backchannels: bool = True) -> list[Seg]:
    """Rewrite GT text the way Whisper would write the SAME spoken words.

    Whisper omits '(uh)'-type fillers, spells some numbers out, and uses its own
    backchannel spellings. Any cpWER this produces is a measurement artefact.
    """
    out: list[Seg] = []
    for s in segs:
        t = s.text
        if drop_fillers:
            t = re.sub(r"\((?:uh|um|umm|ah|ah\.|er|erm)\)\s*", "", t, flags=re.I)
        if spell_numbers:
            t = re.sub(r"\d[\d,]*", lambda m: _NUM.get(m.group(0).replace(",", ""), m.group(0)), t)
            t = t.replace("%", " percent")
        if normalise_backchannels:
            t = re.sub(r"\bMm-hmm\b", "Mhm", t, flags=re.I)
            t = re.sub(r"\bYeah\b", "Yep", t)
            t = re.sub(r"\bOkay\b", "OK", t)
        t = re.sub(r"\s+", " ", t.replace("\u2014", " ").replace("\u2026", " ")).strip()
        if t:
            out.append(replace(s, text=t, words=None))
    return [replace(s, words=_spread(s)) for s in out]
