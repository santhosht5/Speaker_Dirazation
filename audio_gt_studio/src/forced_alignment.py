"""Word-level forced alignment using torchaudio MMS_FA (CTC forced alignment).

Provides automatic word-level timestamp estimation when reviewers insert missing words
or split mixed speaker segments, while keeping original audio untouched and reporting
low-confidence results, unsupported speech, and failures explicitly.
"""

from __future__ import annotations

import difflib
import importlib.util
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.audio_utils import extract_audio_metadata, load_audio_array

LOW_CONFIDENCE_THRESHOLD = 0.35
MIN_OVERALL_CONFIDENCE_WARN = 0.25

_DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

_ALIGNER_CACHE: dict[str, Any] = {}


@dataclass
class WordTiming:
    word: str
    start: float
    end: float
    confidence: float | None = None
    speaker: str | None = None
    is_inserted: bool = False
    low_confidence: bool = False
    timestamp_source: str = "forced_aligned"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AlignmentResult:
    success: bool
    status: str  # "aligned" | "low_confidence" | "unsupported_speech" | "failed"
    message: str
    words: list[WordTiming] = field(default_factory=list)
    suggested_start: float | None = None
    suggested_end: float | None = None
    mean_confidence: float | None = None
    is_overlap_warning: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "status": self.status,
            "message": self.message,
            "words": [w.to_dict() for w in self.words],
            "suggested_start": self.suggested_start,
            "suggested_end": self.suggested_end,
            "mean_confidence": self.mean_confidence,
            "is_overlap_warning": self.is_overlap_warning,
        }


def check_forced_aligner_available() -> tuple[bool, str]:
    """Return (True, message) if PyTorch and torchaudio MMS_FA forced alignment are available."""
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torchaudio") is None:
        return False, "PyTorch/torchaudio are not installed; forced alignment is unavailable."
    try:
        import torchaudio

        if not hasattr(torchaudio.pipelines, "MMS_FA") or not hasattr(torchaudio.functional, "forced_align"):
            return False, "Installed torchaudio version lacks MMS_FA / forced_align."
        return True, "Forced alignment ready (torchaudio MMS_FA)."
    except Exception as exc:
        return False, f"Forced aligner check failed: {exc}"


def _get_mms_fa_bundle():
    """Load and cache the torchaudio MMS_FA model, tokenizer, and aligner."""
    if "bundle" in _ALIGNER_CACHE:
        return _ALIGNER_CACHE["bundle"]

    import torch
    import torchaudio

    bundle = torchaudio.pipelines.MMS_FA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = bundle.get_model(with_star=False).to(device)
    model.eval()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()
    vocab = bundle.get_dict(star=None)

    loaded = (model, tokenizer, aligner, vocab, device, bundle.sample_rate)
    _ALIGNER_CACHE["bundle"] = loaded
    return loaded


def _norm_diff_token(token: str) -> str:
    return re.sub(r"[^\w']", "", token.lower().strip())


def diff_inserted_words(baseline_text: str | None, corrected_text: str) -> list[bool]:
    """Identify newly inserted or modified words in `corrected_text` relative to `baseline_text`."""
    corr_tokens = corrected_text.split()
    if not corr_tokens:
        return []
    if not baseline_text or not baseline_text.strip():
        return [True] * len(corr_tokens)

    base_norm = [_norm_diff_token(t) for t in baseline_text.split()]
    corr_norm = [_norm_diff_token(t) for t in corr_tokens]
    flags = [False] * len(corr_tokens)

    matcher = difflib.SequenceMatcher(None, base_norm, corr_norm)
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in ("insert", "replace"):
            for j in range(j1, j2):
                flags[j] = True
    return flags


def _normalize_word_for_ctc(raw_word: str, vocab: dict[str, int]) -> str:
    """Normalize a single word token into MMS_FA dictionary characters."""
    if "[unintelligible]" in raw_word.lower():
        return ""
    decomposed = unicodedata.normalize("NFKD", raw_word)
    ascii_str = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    # Expand digits so numbers like '2' align cleanly without failing
    expanded = []
    for ch in ascii_str:
        if ch in _DIGIT_WORDS:
            expanded.append(_DIGIT_WORDS[ch])
        elif ch in vocab:
            expanded.append(ch)
    return "".join(expanded)


def align_segment_words(
    audio_path: str | Path,
    text: str,
    window_start: float,
    window_end: float,
    *,
    baseline_text: str | None = None,
    speaker: str | None = None,
    pad_sec: float = 0.4,
    is_overlap: bool = False,
    audio_duration_sec: float | None = None,
    audio_samples_16k: np.ndarray | None = None,
) -> AlignmentResult:
    """Run CTC forced alignment on an audio slice and return absolute word timings.

    Never modifies the original audio file and never silently overwrites timestamps on failure.
    """
    raw_words = [w for w in str(text or "").split() if w.strip()]
    if not raw_words:
        return AlignmentResult(
            success=False,
            status="unsupported_speech",
            message="Transcript text is empty; add words before running Re-align Timestamps.",
            is_overlap_warning=is_overlap,
        )

    inserted_flags = diff_inserted_words(baseline_text, " ".join(raw_words))

    ok, avail_msg = check_forced_aligner_available()
    if not ok:
        return AlignmentResult(
            success=False,
            status="failed",
            message=avail_msg,
            is_overlap_warning=is_overlap,
        )

    try:
        model, tokenizer, aligner, vocab, device, aligner_sr = _get_mms_fa_bundle()
    except Exception as exc:
        return AlignmentResult(
            success=False,
            status="failed",
            message=f"Could not load forced alignment model: {exc}",
            is_overlap_warning=is_overlap,
        )

    # Prepare alignable tokens (ignoring [unintelligible] or pure punctuation tokens)
    alignable_indices: list[int] = []
    ctc_words: list[str] = []
    for idx, rw in enumerate(raw_words):
        norm_w = _normalize_word_for_ctc(rw, vocab)
        if norm_w:
            alignable_indices.append(idx)
            ctc_words.append(norm_w)

    if not ctc_words:
        return AlignmentResult(
            success=False,
            status="unsupported_speech",
            message=(
                "No alignable speech tokens found (e.g., only `[unintelligible]` or punctuation). "
                "Please adjust timestamps manually."
            ),
            is_overlap_warning=is_overlap,
        )

    # Load only the relevant audio window at 16 kHz mono without altering the original file
    try:
        if audio_samples_16k is not None:
            total_dur = len(audio_samples_16k) / float(aligner_sr)
        else:
            total_dur = (
                float(audio_duration_sec)
                if audio_duration_sec and audio_duration_sec > 0
                else extract_audio_metadata(audio_path).duration_sec
            )
            if total_dur <= 0:
                samples_all, _ = load_audio_array(audio_path, target_sr=aligner_sr, mono=True)
                audio_samples_16k = samples_all
                total_dur = len(samples_all) / float(aligner_sr)

        win_s = max(0.0, float(window_start))
        win_e = min(total_dur, max(win_s + 0.1, float(window_end)))
        pad_start = max(0.0, win_s - max(0.0, float(pad_sec)))
        pad_end = min(total_dur, win_e + max(0.0, float(pad_sec)))

        if pad_end - pad_start < 0.08:
            return AlignmentResult(
                success=False,
                status="failed",
                message="Audio window is too short (< 0.08s) for forced alignment.",
                is_overlap_warning=is_overlap,
            )

        if audio_samples_16k is None:
            samples_all, _ = load_audio_array(audio_path, target_sr=aligner_sr, mono=True)
        else:
            samples_all = np.asarray(audio_samples_16k, dtype=np.float32)

        s_idx = max(0, int(round(pad_start * aligner_sr)))
        e_idx = min(len(samples_all), int(round(pad_end * aligner_sr)))
        audio_slice = np.ascontiguousarray(samples_all[s_idx:e_idx], dtype=np.float32)

        if len(audio_slice) < int(0.08 * aligner_sr):
            return AlignmentResult(
                success=False,
                status="failed",
                message="Audio slice has too few samples for forced alignment.",
                is_overlap_warning=is_overlap,
            )
    except Exception as exc:
        return AlignmentResult(
            success=False,
            status="failed",
            message=f"Could not read original audio slice for alignment: {exc}",
            is_overlap_warning=is_overlap,
        )

    # Run MMS_FA acoustic emissions + CTC forced alignment
    try:
        import torch

        waveform = torch.from_numpy(audio_slice).unsqueeze(0).to(device)
        with torch.inference_mode():
            emission, _ = model(waveform)
            emission_cpu = emission[0].detach().cpu()

        tokenized = tokenizer(ctc_words)
        total_chars = sum(len(t) for t in tokenized)
        if emission_cpu.shape[0] < max(2, total_chars):
            return AlignmentResult(
                success=False,
                status="failed",
                message=(
                    "Audio window is too short to fit all characters in the corrected text. "
                    "Widen Start/End timestamps or split the segment first."
                ),
                is_overlap_warning=is_overlap,
            )

        word_spans = aligner(emission_cpu, tokenized)
    except Exception as exc:
        return AlignmentResult(
            success=False,
            status="failed",
            message=f"Forced alignment failed: {exc}",
            is_overlap_warning=is_overlap,
        )

    frame_dur = (len(audio_slice) / float(aligner_sr)) / float(emission_cpu.shape[0])

    # Map aligned spans back onto alignable indices
    aligned_by_idx: dict[int, WordTiming] = {}
    for pos, raw_idx in enumerate(alignable_indices):
        spans = word_spans[pos] if pos < len(word_spans) else []
        if not spans:
            continue
        w_s = round(max(pad_start, pad_start + spans[0].start * frame_dur), 3)
        w_e = round(min(pad_end, max(w_s + 0.01, pad_start + spans[-1].end * frame_dur)), 3)

        total_frames = sum(max(1, sp.end - sp.start) for sp in spans)
        weighted_score = sum(float(sp.score) * max(1, sp.end - sp.start) for sp in spans)
        conf = round(max(0.0, min(1.0, weighted_score / max(1, total_frames))), 3)
        low_conf = (conf < LOW_CONFIDENCE_THRESHOLD) or ((w_e - w_s) < 0.02)

        aligned_by_idx[raw_idx] = WordTiming(
            word=raw_words[raw_idx],
            start=w_s,
            end=w_e,
            confidence=conf,
            speaker=speaker,
            is_inserted=inserted_flags[raw_idx] if raw_idx < len(inserted_flags) else False,
            low_confidence=low_conf,
            timestamp_source="forced_aligned",
        )

    if not aligned_by_idx:
        return AlignmentResult(
            success=False,
            status="failed",
            message="Forced alignment produced no aligned word spans.",
            is_overlap_warning=is_overlap,
        )

    # Assemble complete word list in original word order, keeping non-alignable tokens visible
    final_words: list[WordTiming] = []
    for idx, rw in enumerate(raw_words):
        if idx in aligned_by_idx:
            final_words.append(aligned_by_idx[idx])
        else:
            prev_t = final_words[-1].end if final_words else round(win_s, 3)
            final_words.append(
                WordTiming(
                    word=rw,
                    start=prev_t,
                    end=round(prev_t + 0.05, 3),
                    confidence=0.0,
                    speaker=speaker,
                    is_inserted=inserted_flags[idx] if idx < len(inserted_flags) else False,
                    low_confidence=True,
                    timestamp_source="unaligned",
                )
            )

    aligned_confs = [w.confidence for w in aligned_by_idx.values() if w.confidence is not None]
    mean_conf = round(sum(aligned_confs) / len(aligned_confs), 3) if aligned_confs else 0.0
    low_count = sum(1 for w in aligned_by_idx.values() if w.low_confidence)

    suggested_start = min(w.start for w in aligned_by_idx.values())
    suggested_end = max(w.end for w in aligned_by_idx.values())

    is_low_overall = (mean_conf < MIN_OVERALL_CONFIDENCE_WARN) or (low_count > len(aligned_by_idx) * 0.5)
    status = "low_confidence" if is_low_overall else "aligned"

    notes: list[str] = [
        f"Aligned {len(aligned_by_idx)}/{len(raw_words)} words (avg confidence: {mean_conf * 100:.0f}%)."
    ]
    if is_low_overall:
        notes.append("Low alignment confidence — listen and verify word & sentence timestamps manually.")
    if is_overlap:
        notes.append("Overlapping speech: verify aligned timestamps manually against the original audio.")

    return AlignmentResult(
        success=True,
        status=status,
        message=" ".join(notes),
        words=final_words,
        suggested_start=round(suggested_start, 3),
        suggested_end=round(max(suggested_start + 0.05, suggested_end), 3),
        mean_confidence=mean_conf,
        is_overlap_warning=is_overlap,
    )
