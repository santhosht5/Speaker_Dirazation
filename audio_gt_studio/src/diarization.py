"""Step 5b: NVIDIA NeMo Speaker Diarization & Alignment with Whisper segments.

Keeps Whisper transcription and NeMo speaker diarization results separate internally.
Never returns fake diarization results; raises MissingDependencyError if NeMo is missing.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from typing import Any, Callable

from src.config import REVIEW_PENDING, SPEAKER_1, SPEAKER_2, SPEAKER_UNASSIGNED
from src.correction import new_segment_id, refresh_overlap_markers, sort_segments
from src.models import PreprocessInfo, TranscriptSegment
from src.transcription import MissingDependencyError


def check_nemo_available() -> tuple[bool, str]:
    """Check if nemo_toolkit ASR is installed."""
    if importlib.util.find_spec("nemo") is None or importlib.util.find_spec("nemo.collections.asr") is None:
        return (
            False,
            "NVIDIA NeMo (`nemo_toolkit[asr]`) is not installed in this environment.",
        )
    return True, "NVIDIA NeMo ASR toolkit is available."


def _guard_texterrors() -> None:
    """Prevent `texterrors_align` C++ extension from segfaulting inside Windows threads."""
    if "texterrors_align" not in sys.modules:
        sys.modules["texterrors_align"] = types.ModuleType("texterrors_align")
    if "texterrors" not in sys.modules:
        sys.modules["texterrors"] = types.ModuleType("texterrors")


def _normalize_nemo_speaker_map(
    raw_turns: list[dict[str, Any]],
    expected_speakers: int = 2,
) -> list[dict[str, Any]]:
    """Map raw NeMo speaker IDs to Speaker 1 / Speaker 2.

    Ranks speakers by total speaking duration so minor noise/blip labels from 4-speaker
    Sortformer never displace the two primary speakers, then orders the top two
    chronologically by first appearance.
    """
    durations: dict[str, float] = {}
    first_seen: dict[str, float] = {}
    sorted_turns = sorted(raw_turns, key=lambda t: (float(t["start"]), float(t["end"])))

    for turn in sorted_turns:
        lbl = str(turn["raw_speaker"])
        dur = max(0.0, float(turn["end"]) - float(turn["start"]))
        durations[lbl] = durations.get(lbl, 0.0) + dur
        if lbl not in first_seen:
            first_seen[lbl] = float(turn["start"])

    # Pick top `expected_speakers` by total duration, ordered chronologically
    top_labels = sorted(
        sorted(durations.keys(), key=lambda l: durations[l], reverse=True)[: max(1, expected_speakers)],
        key=lambda l: first_seen[l],
    )

    label_to_friendly: dict[str, str] = {}
    for idx, lbl in enumerate(top_labels):
        if idx == 0:
            label_to_friendly[lbl] = SPEAKER_1
        elif idx == 1:
            label_to_friendly[lbl] = SPEAKER_2

    # Minor labels from the 4-speaker Sortformer are blips of one of the two real
    # speakers, not a third person. Absorbing them into the temporally nearest
    # primary speaker keeps the hypothesis at two streams. Relabelling them
    # "Unassigned" instead would create a third stream whose every word is counted
    # as an insertion by cpWER.
    minor = [lbl for lbl in durations if lbl not in label_to_friendly]
    if minor:
        primary_spans = [(float(t["start"]), float(t["end"]),
                          label_to_friendly[str(t["raw_speaker"])])
                         for t in sorted_turns
                         if str(t["raw_speaker"]) in label_to_friendly]
        for lbl in minor:
            spans = [(float(t["start"]), float(t["end"])) for t in sorted_turns
                     if str(t["raw_speaker"]) == lbl]
            mid = sum((s + e) / 2.0 for s, e in spans) / len(spans)
            nearest, best_dist = SPEAKER_UNASSIGNED, float("inf")
            for s, e, friendly in primary_spans:
                dist = 0.0 if s <= mid <= e else min(abs(mid - s), abs(mid - e))
                if dist < best_dist:
                    nearest, best_dist = friendly, dist
            label_to_friendly[lbl] = nearest

    normalized: list[dict[str, Any]] = []
    for turn in sorted_turns:
        lbl = str(turn["raw_speaker"])
        normalized.append({
            "start": round(float(turn["start"]), 3),
            "end": round(float(turn["end"]), 3),
            "raw_speaker": lbl,
            "speaker": label_to_friendly.get(lbl, SPEAKER_UNASSIGNED),
        })
    return normalized


def _parse_sortformer_output(lines: list[Any], offset_sec: float) -> list[dict[str, Any]]:
    """Parse Sortformer diarize() output ('start end speaker_id' strings or 3-tuples)."""
    turns: list[dict[str, Any]] = []
    for entry in lines or []:
        if isinstance(entry, str):
            parts = entry.strip().split()
            if len(parts) < 3:
                continue
            raw_s, raw_e, spk = parts[0], parts[1], parts[2]
        elif isinstance(entry, (list, tuple)) and len(entry) >= 3:
            raw_s, raw_e, spk = entry[0], entry[1], entry[2]
        else:
            continue
        start_t = float(raw_s) + offset_sec
        end_t = float(raw_e) + offset_sec
        if end_t > start_t:
            turns.append({"start": start_t, "end": end_t, "raw_speaker": str(spk)})
    return turns


def diarize_with_nemo(
    preprocess_info: PreprocessInfo,
    model_name: str = "nvidia/diar_streaming_sortformer_4spk-v2.1",
    num_speakers: int = 2,
    progress_callback: Callable[[float, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run NVIDIA NeMo Sortformer speaker diarization on preprocessed audio chunks.

    Uses ``SortformerEncLabelModel`` (``nvidia/diar_streaming_sortformer_4spk-v2.1``),
    which is fast and overlap-aware for two-speaker audio.
    """
    ok, msg = check_nemo_available()
    if not ok:
        raise MissingDependencyError(msg)

    import torch
    _guard_texterrors()
    import nemo.collections.asr as nemo_asr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    chunks = preprocess_info.chunks or [
        {
            "chunk_index": 0,
            "path": preprocess_info.processed_wav_path,
            "original_start_sec": preprocess_info.timeline_offset_sec,
        }
    ]

    raw_turns: list[dict[str, Any]] = []

    if progress_callback:
        progress_callback(0.15, f"Loading NeMo Sortformer model '{model_name}' on {device}...")
    model = nemo_asr.models.SortformerEncLabelModel.from_pretrained(model_name=model_name)
    model.eval()
    model = model.to(torch.device(device))

    for idx, chunk in enumerate(chunks):
        chunk_path = str(chunk["path"])
        offset_sec = float(chunk.get("original_start_sec", 0.0))
        if progress_callback:
            pct = 0.3 + 0.65 * (idx / max(1, len(chunks)))
            progress_callback(pct, f"Diarizing chunk {idx + 1}/{len(chunks)} with NeMo Sortformer...")
        predicted = model.diarize(audio=[chunk_path], batch_size=1, num_workers=0, verbose=False)
        lines = predicted[0] if predicted else []
        raw_turns.extend(_parse_sortformer_output(lines, offset_sec))

    normalized = _normalize_nemo_speaker_map(raw_turns, expected_speakers=num_speakers)
    if progress_callback:
        progress_callback(1.0, f"NVIDIA NeMo Sortformer diarization complete ({len(normalized)} turns).")
    return normalized


def _overlap_totals(
    start: float,
    end: float,
    nemo_turns: list[dict[str, Any]],
) -> dict[str, float]:
    """Total NeMo speaking time per speaker inside [start, end]."""
    totals: dict[str, float] = {}
    for turn in nemo_turns:
        ov = min(end, float(turn["end"])) - max(start, float(turn["start"]))
        if ov > 0.0:
            spk = str(turn["speaker"])
            totals[spk] = totals.get(spk, 0.0) + ov
    return totals


def _nearest_speaker(
    start: float,
    end: float,
    nemo_turns: list[dict[str, Any]],
    max_distance: float = 1.0,
) -> str:
    """Speaker of the closest NeMo turn when nothing overlaps [start, end]."""
    mid = (start + end) / 2.0
    best_spk, best_dist = SPEAKER_UNASSIGNED, max_distance
    for turn in nemo_turns:
        t_s, t_e = float(turn["start"]), float(turn["end"])
        dist = 0.0 if t_s <= mid <= t_e else min(abs(mid - t_s), abs(mid - t_e))
        if dist < best_dist:
            best_spk, best_dist = str(turn["speaker"]), dist
    return best_spk


def assign_word_speakers(
    words: list[dict[str, Any]],
    nemo_turns: list[dict[str, Any]],
    hysteresis_margin_sec: float = 0.10,
    fallback_speaker: str | None = None,
) -> list[dict[str, Any]]:
    """Attach a speaker to every word by maximum temporal overlap with NeMo turns.

    A single-word flip is only kept when the winning speaker beats the speaker of the
    surrounding words by more than ``hysteresis_margin_sec``; that suppresses
    one-word speaker flicker caused by diarization boundary jitter while still
    keeping genuine one-word backchannels ("Yeah.", "Okay.").

    ``fallback_speaker`` is used for a word that no turn overlaps and no turn lies
    near. Pass the enclosing segment's majority speaker: a word is far more likely to
    belong to its own segment's speaker than to a third party, and labelling it
    "Unassigned" instead would open a third hypothesis stream, every word of which
    cpWER scores as an insertion on top of the deletion it already causes.
    """
    tagged: list[dict[str, Any]] = []
    for w in words:
        w_s, w_e = float(w["start"]), float(w["end"])
        totals = _overlap_totals(w_s, w_e, nemo_turns)
        if totals:
            ranked = sorted(totals.items(), key=lambda item: item[1], reverse=True)
            spk, best = ranked[0]
            runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
            margin = best - runner_up
        else:
            spk = _nearest_speaker(w_s, w_e, nemo_turns)
            if spk == SPEAKER_UNASSIGNED and fallback_speaker:
                spk = fallback_speaker
            margin = float("inf")
        tagged.append({**w, "speaker": spk, "_margin": margin, "_totals": totals})

    if hysteresis_margin_sec > 0.0:
        for i in range(1, len(tagged) - 1):
            prev_spk = tagged[i - 1]["speaker"]
            if prev_spk != tagged[i + 1]["speaker"] or tagged[i]["speaker"] == prev_spk:
                continue
            own = tagged[i]["_totals"].get(tagged[i]["speaker"], 0.0)
            neighbour = tagged[i]["_totals"].get(prev_spk, 0.0)
            if own - neighbour <= hysteresis_margin_sec:
                tagged[i]["speaker"] = prev_spk

    for w in tagged:
        w.pop("_margin", None)
        w.pop("_totals", None)
    return tagged


def align_whisper_and_nemo(
    whisper_segments: list[dict[str, Any]],
    nemo_turns: list[dict[str, Any]],
    hysteresis_margin_sec: float = 0.10,
) -> list[TranscriptSegment]:
    """Combine independent Whisper segments and NeMo speaker turns into editable segments.

    Whisper segments on silence and punctuation, not on speaker turns, so one Whisper
    segment regularly spans a turn change. Labelling the whole segment with its
    majority speaker therefore files a whole turn under the wrong speaker, which
    cpWER charges twice (a deletion in the right stream and an insertion in the
    wrong one). So when Whisper supplied word timestamps the speaker is decided per
    WORD and the segment is split at each speaker change; segments without word
    timestamps fall back to majority overlap for the whole segment.
    """
    combined: list[TranscriptSegment] = []

    for w_seg in whisper_segments:
        w_start = float(w_seg["start"])
        w_end = float(w_seg["end"])
        w_text = str(w_seg.get("text", "")).strip()
        if not w_text:
            continue

        seg_totals = _overlap_totals(w_start, w_end, nemo_turns)
        if seg_totals:
            majority_speaker = max(seg_totals.items(), key=lambda item: item[1])[0]
        else:
            majority_speaker = _nearest_speaker(w_start, w_end, nemo_turns)
        if w_seg.get("speaker"):
            # Transcribed from this speaker's own channel, so the label is known.
            majority_speaker = str(w_seg["speaker"])
        active_speakers = [spk for spk, dur in seg_totals.items() if dur >= 0.25]
        seg_is_overlap = len(active_speakers) >= 2

        raw_words: list[dict[str, Any]] = []
        for w in w_seg.get("words") or []:
            tok = str(w.get("word", "")).strip()
            if not tok:
                continue
            raw_words.append({
                "word": tok,
                "start": round(float(w.get("start", w_start)), 3),
                "end": round(float(w.get("end", w_end)), 3),
                "confidence": w.get("probability"),
                "is_inserted": False,
                "low_confidence": (w.get("probability") is not None and float(w["probability"]) < 0.35),
                "timestamp_source": "whisper",
            })

        if not raw_words:
            # No word timestamps: the segment cannot be split, so keep the old behaviour.
            combined.append(
                TranscriptSegment(
                    segment_id=new_segment_id(),
                    start=round(w_start, 3),
                    end=round(max(w_start + 0.05, w_end), 3),
                    speaker=majority_speaker,
                    text=w_text,
                    review_status=REVIEW_PENDING,
                    is_overlap=seg_is_overlap,
                    overlap_flagged=seg_is_overlap,
                    baseline_text=w_text,
                    suggested_speaker=majority_speaker,
                    timestamp_source="model",
                    is_modified=False,
                    words=[],
                )
            )
            continue

        if w_seg.get("speaker"):
            tagged = [{**w, "speaker": majority_speaker} for w in raw_words]
        else:
            tagged = assign_word_speakers(raw_words, nemo_turns, hysteresis_margin_sec,
                                          fallback_speaker=majority_speaker)

        runs: list[list[dict[str, Any]]] = []
        for w in tagged:
            if runs and w["speaker"] == runs[-1][-1]["speaker"]:
                runs[-1].append(w)
            else:
                runs.append([w])

        for run in runs:
            spk = run[0]["speaker"]
            run_start = min(float(w["start"]) for w in run)
            run_end = max(float(w["end"]) for w in run)
            run_text = " ".join(str(w["word"]) for w in run).strip()
            if not run_text:
                continue
            combined.append(
                TranscriptSegment(
                    segment_id=new_segment_id(),
                    start=round(run_start, 3),
                    end=round(max(run_start + 0.05, run_end), 3),
                    speaker=spk,
                    text=run_text,
                    review_status=REVIEW_PENDING,
                    is_overlap=seg_is_overlap,
                    overlap_flagged=seg_is_overlap,
                    baseline_text=run_text,
                    suggested_speaker=spk,
                    timestamp_source="model",
                    is_modified=False,
                    words=run,
                )
            )

    combined = sort_segments(combined)
    return refresh_overlap_markers(combined)


def suggest_speakers_for_interval(
    start: float,
    end: float,
    nemo_turns: list[dict[str, Any]],
    min_overlap_sec: float = 0.05,
) -> list[dict[str, Any]]:
    """Return NeMo speaker turn suggestions overlapping [start, end] (never treated as GT)."""
    suggestions: list[dict[str, Any]] = []
    for turn in nemo_turns or []:
        t_s = float(turn.get("start", 0.0))
        t_e = float(turn.get("end", 0.0))
        ov = min(float(end), t_e) - max(float(start), t_s)
        if ov >= min_overlap_sec:
            suggestions.append({
                "speaker": str(turn.get("speaker", SPEAKER_UNASSIGNED)),
                "start": round(t_s, 3),
                "end": round(t_e, 3),
                "overlap_sec": round(ov, 3),
            })
    return suggestions
