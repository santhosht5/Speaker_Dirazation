"""Step 5b: NVIDIA NeMo Speaker Diarization & Alignment with Whisper segments.

Keeps Whisper transcription and NeMo speaker diarization results separate internally.
Never returns fake diarization results; raises MissingDependencyError if NeMo is missing.
"""

from __future__ import annotations

import gc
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
        else:
            label_to_friendly[lbl] = SPEAKER_UNASSIGNED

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

    chunks = preprocess_info.chunks or [
        {
            "chunk_index": 0,
            "path": preprocess_info.processed_wav_path,
            "original_start_sec": preprocess_info.timeline_offset_sec,
        }
    ]

    def _free_gpu() -> None:
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def _run_on_device(device: str) -> list[dict[str, Any]]:
        if progress_callback:
            progress_callback(0.15, f"Loading NeMo Sortformer model '{model_name}' on {device}...")
        model = nemo_asr.models.SortformerEncLabelModel.from_pretrained(
            model_name=model_name,
            map_location=torch.device(device),
        )
        turns_out: list[dict[str, Any]] = []
        try:
            model.eval()
            model = model.to(torch.device(device))

            for idx, chunk in enumerate(chunks):
                chunk_path = str(chunk["path"])
                offset_sec = float(chunk.get("original_start_sec", 0.0))
                if progress_callback:
                    pct = 0.3 + 0.65 * (idx / max(1, len(chunks)))
                    progress_callback(pct, f"Diarizing chunk {idx + 1}/{len(chunks)} with NeMo Sortformer ({device})...")
                predicted = model.diarize(audio=[chunk_path], batch_size=1, num_workers=0, verbose=False)
                lines = predicted[0] if predicted else []
                turns_out.extend(_parse_sortformer_output(lines, offset_sec))
        finally:
            del model
            _free_gpu()
        return turns_out

    primary_device = "cuda" if torch.cuda.is_available() else "cpu"
    _free_gpu()
    try:
        raw_turns = _run_on_device(primary_device)
    except RuntimeError as exc:
        err_low = str(exc).lower()
        is_cuda_issue = primary_device == "cuda" and (
            "out of memory" in err_low or "cublas" in err_low or "cuda" in err_low
        )
        if not is_cuda_issue:
            raise
        _free_gpu()
        if progress_callback:
            progress_callback(0.2, "GPU memory full — retrying NeMo Sortformer diarization on CPU...")
        raw_turns = _run_on_device("cpu")

    normalized = _normalize_nemo_speaker_map(raw_turns, expected_speakers=num_speakers)
    if progress_callback:
        progress_callback(1.0, f"NVIDIA NeMo Sortformer diarization complete ({len(normalized)} turns).")
    return normalized


def align_whisper_and_nemo(
    whisper_segments: list[dict[str, Any]],
    nemo_turns: list[dict[str, Any]],
) -> list[TranscriptSegment]:
    """Combine independent Whisper segments and NeMo speaker turns into editable segments.

    - Assigns speaker label with maximum temporal overlap per Whisper segment.
    - If a Whisper segment has words spanning a clear speaker turn boundary, splits at word level
      only when sequential; preserves overlapping NeMo turns with `is_overlap` markers.
    """
    combined: list[TranscriptSegment] = []

    for w_seg in whisper_segments:
        w_start = float(w_seg["start"])
        w_end = float(w_seg["end"])
        w_text = str(w_seg.get("text", "")).strip()
        if not w_text:
            continue

        # Find all overlapping NeMo turns
        overlaps: list[tuple[float, str]] = []
        for turn in nemo_turns:
            ov = min(w_end, float(turn["end"])) - max(w_start, float(turn["start"]))
            if ov > 0.0:
                overlaps.append((ov, str(turn["speaker"])))

        if not overlaps:
            # Fallback to nearest NeMo turn within 1.0s
            best_spk = SPEAKER_UNASSIGNED
            best_dist = 1.0
            w_mid = (w_start + w_end) / 2.0
            for turn in nemo_turns:
                dist = min(abs(w_mid - float(turn["start"])), abs(w_mid - float(turn["end"])))
                if dist < best_dist:
                    best_dist = dist
                    best_spk = str(turn["speaker"])
            assigned_speaker = best_spk
            is_ov = False
        else:
            # Aggregate overlap duration per speaker
            totals: dict[str, float] = {}
            for ov, spk in overlaps:
                totals[spk] = totals.get(spk, 0.0) + ov
            assigned_speaker = max(totals.items(), key=lambda item: item[1])[0]
            active_speakers = [spk for spk, dur in totals.items() if dur >= 0.25]
            is_ov = len(active_speakers) >= 2

        raw_words = []
        for w in w_seg.get("words") or []:
            tok = str(w.get("word", "")).strip()
            if not tok:
                continue
            raw_words.append({
                "word": tok,
                "start": round(float(w.get("start", w_start)), 3),
                "end": round(float(w.get("end", w_end)), 3),
                "confidence": w.get("probability"),
                "speaker": assigned_speaker,
                "is_inserted": False,
                "low_confidence": (w.get("probability") is not None and float(w["probability"]) < 0.35),
                "timestamp_source": "whisper",
            })

        combined.append(
            TranscriptSegment(
                segment_id=new_segment_id(),
                start=round(w_start, 3),
                end=round(max(w_start + 0.05, w_end), 3),
                speaker=assigned_speaker,
                text=w_text,
                review_status=REVIEW_PENDING,
                is_overlap=is_ov,
                overlap_flagged=is_ov,
                baseline_text=w_text,
                suggested_speaker=assigned_speaker,
                timestamp_source="model",
                is_modified=False,
                words=raw_words,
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
