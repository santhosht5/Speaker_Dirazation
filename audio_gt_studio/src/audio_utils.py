"""Audio loading, metadata inspection, slicing, and waveform peak computation."""

from __future__ import annotations

import io
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src.config import ensure_ffmpeg_on_path
from src.models import AudioMetadata


def extract_audio_metadata(audio_path: str | Path) -> AudioMetadata:
    """Read technical audio metadata without modifying the source file."""
    path = Path(audio_path)
    ensure_ffmpeg_on_path()

    sample_rate = 0
    channels = 0
    duration_sec = 0.0
    format_name = path.suffix.lstrip(".").upper() or "UNKNOWN"

    try:
        info = sf.info(str(path))
        sample_rate = int(info.samplerate)
        channels = int(info.channels)
        duration_sec = float(info.duration)
        if info.format:
            format_name = str(info.format)
    except Exception:
        # Fallback for formats soundfile/libsndfile cannot directly header-parse (e.g., m4a/aac)
        y, sr = librosa.load(str(path), sr=None, mono=False)
        sample_rate = int(sr)
        if y.ndim == 1:
            channels = 1
            duration_sec = float(len(y) / sr) if sr > 0 else 0.0
        else:
            channels = int(y.shape[0])
            duration_sec = float(y.shape[1] / sr) if sr > 0 else 0.0

    return AudioMetadata(
        filename=path.name,
        filepath=str(path),
        duration_sec=round(duration_sec, 3),
        sample_rate=sample_rate,
        channels=channels,
        format_name=format_name,
        file_size_bytes=path.stat().st_size if path.exists() else 0,
    )


def load_audio_array(
    audio_path: str | Path,
    target_sr: int | None = None,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Load audio into a float32 NumPy array in [-1, 1] range.

    When mono=False on stereo audio, shape is (channels, samples).
    """
    ensure_ffmpeg_on_path()
    path = str(audio_path)
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        # soundfile returns (samples, channels)
        if mono:
            samples = np.mean(data, axis=1).astype(np.float32)
        else:
            samples = data.T.astype(np.float32)
            if samples.shape[0] == 1:
                samples = samples[0]
        if target_sr is not None and sr != target_sr:
            samples = librosa.resample(samples, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        return np.asarray(samples, dtype=np.float32), int(sr)
    except Exception:
        y, sr = librosa.load(path, sr=target_sr, mono=mono)
        return np.asarray(y, dtype=np.float32), int(sr)


def slice_audio_to_wav_bytes(
    audio_path: str | Path,
    start_sec: float,
    end_sec: float,
    padding_sec: float = 0.0,
) -> bytes:
    """Extract a time slice from an audio file into in-memory PCM WAV bytes."""
    samples, sr = load_audio_array(audio_path, target_sr=None, mono=True)
    total_dur = len(samples) / sr if sr > 0 else 0.0
    s_t = max(0.0, float(start_sec) - padding_sec)
    e_t = min(total_dur, float(end_sec) + padding_sec)
    if e_t <= s_t:
        e_t = min(total_dur, s_t + 0.25)

    start_idx = int(round(s_t * sr))
    end_idx = int(round(e_t * sr))
    segment = samples[start_idx:end_idx]
    if len(segment) == 0:
        segment = np.zeros(int(0.1 * sr), dtype=np.float32)

    buf = io.BytesIO()
    sf.write(buf, segment, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.read()


def compute_waveform_peaks(
    audio_path: str | Path,
    num_bins: int = 1200,
) -> tuple[list[float], float]:
    """Compute normalized min/max amplitude envelope peaks for fast timeline rendering."""
    samples, sr = load_audio_array(audio_path, target_sr=8000, mono=True)
    duration_sec = float(len(samples) / sr) if sr > 0 else 0.0
    if len(samples) == 0:
        return [0.0] * num_bins, duration_sec

    bins = max(100, min(num_bins, len(samples)))
    chunk_size = max(1, len(samples) // bins)
    trimmed_len = chunk_size * bins
    trimmed = np.abs(samples[:trimmed_len]).reshape(bins, chunk_size)
    peaks = np.max(trimmed, axis=1)
    max_val = float(np.max(peaks))
    if max_val > 1e-6:
        peaks = peaks / max_val
    return [round(float(v), 4) for v in peaks], round(duration_sec, 3)


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.ms (or HH:MM:SS.ms if >= 1 hour)."""
    seconds = max(0.0, float(seconds))
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:05.2f}"
    return f"{mins:02d}:{secs:05.2f}"
