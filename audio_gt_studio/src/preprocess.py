"""Step 4: Automatic Audio Pre-processing (validity, resampling, stereo handling, fixed-window chunking).

Never trims silence, shortens audio, or splits recordings at silence boundaries.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from src.audio_utils import load_audio_array
from src.config import (
    DEFAULT_CHUNK_OVERLAP_SECONDS,
    DEFAULT_MAX_CHUNK_SECONDS,
    TARGET_SAMPLE_RATE,
)
from src.models import InspectionResult, PreprocessInfo
from src.storage import save_json


def preprocess_audio(
    source_audio_path: str | Path,
    output_dir: str | Path,
    inspection: InspectionResult | None = None,
    target_sr: int = TARGET_SAMPLE_RATE,
    max_chunk_seconds: float = DEFAULT_MAX_CHUNK_SECONDS,
    timeline_offset_sec: float = 0.0,
) -> PreprocessInfo:
    """Validate, convert to 16 kHz PCM WAV, preserve stereo channel cues, and chunk if long.

    Always preserves original timeline timestamps in chunk metadata.
    """
    src_path = Path(source_audio_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & validate
    samples, orig_sr = load_audio_array(src_path, target_sr=None, mono=False)
    is_stereo = samples.ndim == 2 and samples.shape[0] >= 2
    channels_original = int(samples.shape[0]) if samples.ndim == 2 else 1

    if samples.size == 0:
        raise ValueError("Audio file contains zero samples.")
    if not np.all(np.isfinite(samples)):
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)

    notes: list[str] = []
    channel_paths: list[str] = []
    channel_rms_diff_db: float | None = None
    stereo_mode = "mono"

    # 2. Handle stereo without discarding useful speaker-channel information
    if is_stereo:
        ch0 = samples[0]
        ch1 = samples[1]
        rms0 = float(np.sqrt(np.mean(ch0 ** 2)) + 1e-10)
        rms1 = float(np.sqrt(np.mean(ch1 ** 2)) + 1e-10)
        channel_rms_diff_db = round(abs(20.0 * np.log10(rms0 / rms1)), 2)

        # Correlation between L & R channels: low correlation implies separate speaker tracks
        corr = float(np.corrcoef(ch0, ch1)[0, 1]) if np.std(ch0) > 1e-6 and np.std(ch1) > 1e-6 else 1.0
        if corr < 0.85 or channel_rms_diff_db > 3.0:
            stereo_mode = "stereo_mixdown_with_separate_channels"
            notes.append(
                f"Stereo channels carry distinct information (correlation={corr:.2f}, "
                f"RMS diff={channel_rms_diff_db:.1f} dB). Saved separate channel WAVs."
            )
            ch0_16k, _ = _resample_array(ch0, orig_sr, target_sr)
            ch1_16k, _ = _resample_array(ch1, orig_sr, target_sr)
            p0 = out_dir / "channel_1_16k.wav"
            p1 = out_dir / "channel_2_16k.wav"
            sf.write(str(p0), ch0_16k, target_sr, subtype="PCM_16")
            sf.write(str(p1), ch1_16k, target_sr, subtype="PCM_16")
            channel_paths = [str(p0), str(p1)]
        else:
            stereo_mode = "stereo_mixdown"
            notes.append(
                f"Stereo channels are nearly identical (correlation={corr:.2f}); mixed down to mono."
            )
        mono_samples = np.mean(samples[:2], axis=0).astype(np.float32)
    else:
        mono_samples = samples[0] if samples.ndim == 2 else samples
        notes.append("Mono audio input validated.")

    # 3. Resample to 16 kHz PCM WAV if required
    if orig_sr != target_sr:
        notes.append(f"Resampled audio from {orig_sr} Hz to {target_sr} Hz for Whisper & NeMo.")
    else:
        notes.append(f"Sample rate is already {target_sr} Hz.")

    mono_16k, _ = _resample_array(mono_samples, orig_sr, target_sr)
    processed_wav_path = out_dir / "preprocessed_16k_mono.wav"
    sf.write(str(processed_wav_path), mono_16k, target_sr, subtype="PCM_16")

    # 4. Chunk long recordings using fixed-duration windows (never split on silence)
    total_dur = len(mono_16k) / target_sr
    chunks: list[dict[str, Any]] = []
    is_chunked = total_dur > max_chunk_seconds

    if is_chunked:
        chunks_dir = out_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        boundaries = _compute_chunk_boundaries(
            total_dur=total_dur,
            max_chunk_sec=max_chunk_seconds,
            overlap_sec=DEFAULT_CHUNK_OVERLAP_SECONDS,
        )
        for idx, (c_start, c_end) in enumerate(boundaries):
            s_idx = int(round(c_start * target_sr))
            e_idx = int(round(c_end * target_sr))
            chunk_audio = mono_16k[s_idx:e_idx]
            chunk_path = chunks_dir / f"chunk_{idx:03d}.wav"
            sf.write(str(chunk_path), chunk_audio, target_sr, subtype="PCM_16")
            chunks.append({
                "chunk_index": idx,
                "path": str(chunk_path),
                "local_start_sec": 0.0,
                "local_end_sec": round(len(chunk_audio) / target_sr, 3),
                "original_start_sec": round(c_start + timeline_offset_sec, 3),
                "original_end_sec": round(c_end + timeline_offset_sec, 3),
            })
        notes.append(
            f"Recording ({total_dur:.1f}s) split into {len(chunks)} fixed-window chunks without removing silence (original timestamps preserved)."
        )
    else:
        chunks.append({
            "chunk_index": 0,
            "path": str(processed_wav_path),
            "local_start_sec": 0.0,
            "local_end_sec": round(total_dur, 3),
            "original_start_sec": round(timeline_offset_sec, 3),
            "original_end_sec": round(total_dur + timeline_offset_sec, 3),
        })
        notes.append("Single continuous 16 kHz WAV prepared (no chunking needed).")

    save_json(out_dir / "chunks_manifest.json", chunks)

    return PreprocessInfo(
        source_audio_path=str(src_path),
        processed_wav_path=str(processed_wav_path),
        sample_rate=target_sr,
        channels_original=channels_original,
        stereo_mode=stereo_mode,
        channel_paths=channel_paths,
        channel_rms_diff_db=channel_rms_diff_db,
        is_chunked=is_chunked,
        chunks=chunks,
        timeline_offset_sec=round(timeline_offset_sec, 3),
        notes=notes,
    )


def _resample_array(samples: np.ndarray, orig_sr: int, target_sr: int) -> tuple[np.ndarray, int]:
    if orig_sr == target_sr:
        return np.asarray(samples, dtype=np.float32), target_sr
    import librosa

    resampled = librosa.resample(samples, orig_sr=orig_sr, target_sr=target_sr)
    return np.asarray(resampled, dtype=np.float32), target_sr


def _compute_chunk_boundaries(
    total_dur: float,
    max_chunk_sec: float,
    overlap_sec: float,
) -> list[tuple[float, float]]:
    """Split a long recording into fixed-duration windows without splitting on silence."""
    boundaries: list[tuple[float, float]] = []
    cursor = 0.0

    while cursor < total_dur:
        target_end = min(total_dur, cursor + max_chunk_sec)
        if target_end >= total_dur - 1.0:
            boundaries.append((round(cursor, 3), round(total_dur, 3)))
            break

        boundaries.append((round(cursor, 3), round(target_end, 3)))
        cursor = max(cursor + 1.0, target_end - overlap_sec)

    return boundaries
