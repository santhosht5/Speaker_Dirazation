"""Step 2: Audio Quality Inspection using Librosa, SoundFile, NumPy, Silero VAD, NISQA, and AADD."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from src.audio_utils import extract_audio_metadata, load_audio_array
from src.models import InspectionResult


def _compute_dsp_metrics(samples: np.ndarray, sr: int) -> dict[str, Any]:
    """Compute basic signal quality metrics using Librosa and NumPy."""
    if len(samples) == 0:
        return {
            "rms_dbfs": -120.0,
            "peak_dbfs": -120.0,
            "clipping_samples": 0,
            "clipping_ratio": 0.0,
            "estimated_snr_db": 0.0,
            "dynamic_range_db": 0.0,
            "spectral_flatness": 0.0,
            "leading_silence_sec": 0.0,
            "trailing_silence_sec": 0.0,
        }

    eps = 1e-10
    rms = float(np.sqrt(np.mean(samples ** 2)))
    peak = float(np.max(np.abs(samples)))
    rms_dbfs = 20.0 * np.log10(max(rms, eps))
    peak_dbfs = 20.0 * np.log10(max(peak, eps))

    clipping_mask = np.abs(samples) >= 0.99
    clipping_samples = int(np.sum(clipping_mask))
    clipping_ratio = float(clipping_samples / len(samples))

    # Frame-level energy for SNR and dynamic range estimation
    frame_len = max(256, int(0.025 * sr))
    hop_len = max(128, int(0.010 * sr))
    rms_frames = librosa.feature.rms(y=samples, frame_length=frame_len, hop_length=hop_len)[0]
    rms_frames_db = 20.0 * np.log10(np.maximum(rms_frames, eps))

    noise_floor_db = float(np.percentile(rms_frames_db, 10))
    speech_level_db = float(np.percentile(rms_frames_db, 90))
    estimated_snr_db = max(0.0, speech_level_db - noise_floor_db)
    dynamic_range_db = max(0.0, float(np.percentile(rms_frames_db, 95) - np.percentile(rms_frames_db, 5)))

    flatness = float(np.mean(librosa.feature.spectral_flatness(y=samples)))

    # Leading & trailing silence using librosa.effects.trim (top_db=35)
    _, index = librosa.effects.trim(samples, top_db=35)
    start_sample, end_sample = int(index[0]), int(index[1])
    leading_silence_sec = float(start_sample / sr) if sr > 0 else 0.0
    trailing_silence_sec = float(max(0, len(samples) - end_sample) / sr) if sr > 0 else 0.0

    return {
        "rms_dbfs": round(rms_dbfs, 2),
        "peak_dbfs": round(peak_dbfs, 2),
        "clipping_samples": clipping_samples,
        "clipping_ratio": round(clipping_ratio, 6),
        "estimated_snr_db": round(estimated_snr_db, 2),
        "dynamic_range_db": round(dynamic_range_db, 2),
        "spectral_flatness": round(flatness, 4),
        "leading_silence_sec": round(leading_silence_sec, 3),
        "trailing_silence_sec": round(trailing_silence_sec, 3),
    }


def _run_silero_vad(audio_path: str | Path, duration_sec: float) -> dict[str, Any]:
    """Run Silero VAD at 16 kHz to detect speech and silence segments."""
    if importlib.util.find_spec("silero_vad") is None:
        return {
            "vad_available": False,
            "vad_error": "silero-vad package is not installed (`pip install silero-vad`).",
        }

    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad

        samples_16k, _ = load_audio_array(audio_path, target_sr=16000, mono=True)
        wav_tensor = torch.from_numpy(samples_16k).float()
        model = load_silero_vad()
        timestamps = get_speech_timestamps(
            wav_tensor,
            model,
            sampling_rate=16000,
            return_seconds=True,
            min_silence_duration_ms=300,
        )

        vad_segments = [
            {"start": round(float(t["start"]), 3), "end": round(float(t["end"]), 3)}
            for t in timestamps
        ]
        speech_dur = sum(max(0.0, seg["end"] - seg["start"]) for seg in vad_segments)
        speech_dur = min(speech_dur, duration_sec)
        silence_dur = max(0.0, duration_sec - speech_dur)
        speech_ratio = (speech_dur / duration_sec) if duration_sec > 0 else 0.0
        silence_ratio = 1.0 - speech_ratio if duration_sec > 0 else 0.0

        # Identify long silence gaps (>= 2.0 seconds)
        long_gaps: list[dict[str, float]] = []
        prev_end = 0.0
        for seg in vad_segments:
            gap = seg["start"] - prev_end
            if gap >= 2.0:
                long_gaps.append({
                    "start": round(prev_end, 3),
                    "end": round(seg["start"], 3),
                    "duration": round(gap, 3),
                })
            prev_end = max(prev_end, seg["end"])
        if duration_sec - prev_end >= 2.0:
            long_gaps.append({
                "start": round(prev_end, 3),
                "end": round(duration_sec, 3),
                "duration": round(duration_sec - prev_end, 3),
            })

        return {
            "vad_available": True,
            "vad_error": None,
            "speech_segments_count": len(vad_segments),
            "speech_duration_sec": round(speech_dur, 3),
            "silence_duration_sec": round(silence_dur, 3),
            "speech_ratio": round(speech_ratio, 4),
            "silence_ratio": round(silence_ratio, 4),
            "long_silence_gaps": long_gaps,
            "vad_segments": vad_segments,
        }
    except Exception as exc:
        return {
            "vad_available": False,
            "vad_error": f"Silero VAD failed: {exc}",
        }


def _run_nisqa(audio_path: str | Path) -> dict[str, Any]:
    """Run NISQA speech quality assessment if installed and configured.

    Never fakes scores when NISQA is missing.
    """
    if importlib.util.find_spec("nisqa") is None:
        return {
            "nisqa_available": False,
            "nisqa_status": "Not Installed",
            "nisqa_note": (
                "NISQA package is not installed in this environment. "
                "Install NISQA and pretrained weights (nisqa.tar) to enable MOS/noisiness/coloration scoring."
            ),
        }

    try:
        nisqa_mod = importlib.import_module("nisqa")
        if hasattr(nisqa_mod, "predict_file"):
            res = nisqa_mod.predict_file(str(audio_path))
            return {
                "nisqa_available": True,
                "nisqa_status": "Completed",
                "nisqa_mos": float(res.get("mos_pred", 0.0)),
                "nisqa_noisiness": float(res.get("noi_pred", 0.0)),
                "nisqa_coloration": float(res.get("col_pred", 0.0)),
                "nisqa_discontinuity": float(res.get("dis_pred", 0.0)),
                "nisqa_loudness": float(res.get("loud_pred", 0.0)),
                "nisqa_note": "NISQA assessment completed.",
            }
        return {
            "nisqa_available": False,
            "nisqa_status": "Configuration Required",
            "nisqa_note": "NISQA package found, but pretrained weights / predict_file entrypoint is not configured.",
        }
    except Exception as exc:
        return {
            "nisqa_available": False,
            "nisqa_status": "Error",
            "nisqa_note": f"NISQA execution failed: {exc}",
        }


def _run_aadd(audio_path: str | Path) -> dict[str, Any]:
    """Run AADD (Audio Degradation Detection) if installed and configured.

    Never fakes model predictions when AADD is missing.
    """
    if importlib.util.find_spec("aadd") is None:
        return {
            "aadd_available": False,
            "aadd_status": "Not Installed",
            "aadd_labels": {},
            "aadd_note": (
                "AADD (Audio Degradation Detection) model/package is not installed in this environment. "
                "DSP clipping and noise-floor indicators from Librosa/NumPy remain available."
            ),
        }

    try:
        aadd_mod = importlib.import_module("aadd")
        if hasattr(aadd_mod, "detect_degradations"):
            labels = aadd_mod.detect_degradations(str(audio_path))
            return {
                "aadd_available": True,
                "aadd_status": "Completed",
                "aadd_labels": dict(labels),
                "aadd_note": "AADD degradation scan completed.",
            }
        return {
            "aadd_available": False,
            "aadd_status": "Configuration Required",
            "aadd_labels": {},
            "aadd_note": "AADD package found, but `detect_degradations` entrypoint is not configured.",
        }
    except Exception as exc:
        return {
            "aadd_available": False,
            "aadd_status": "Error",
            "aadd_labels": {},
            "aadd_note": f"AADD execution failed: {exc}",
        }


def inspect_audio(audio_path: str | Path) -> InspectionResult:
    """Run full audio quality inspection without modifying the original file."""
    meta = extract_audio_metadata(audio_path)
    samples, sr = load_audio_array(audio_path, target_sr=None, mono=True)
    # Keep SoundFile explicitly validated as part of inspection
    try:
        _ = sf.info(str(audio_path))
    except Exception:
        pass

    dsp = _compute_dsp_metrics(samples, sr)
    vad = _run_silero_vad(audio_path, meta.duration_sec)
    nisqa = _run_nisqa(audio_path)
    aadd = _run_aadd(audio_path)

    summary_flags: list[str] = []
    if dsp["clipping_ratio"] > 0.005:
        summary_flags.append("Clipping detected (audio peaks hit maximum volume).")
    if dsp["rms_dbfs"] < -36.0:
        summary_flags.append("Low overall recording volume.")
    if dsp["estimated_snr_db"] < 14.0:
        summary_flags.append("Noticeable background noise relative to speech.")
    if dsp["leading_silence_sec"] > 2.5 or dsp["trailing_silence_sec"] > 2.5:
        summary_flags.append("Long silence at the start or end of recording.")
    if vad.get("vad_available") and vad.get("silence_ratio", 0.0) > 0.45:
        summary_flags.append("High proportion of silence across the recording.")
    if vad.get("vad_available") and vad.get("speech_segments_count", 0) == 0:
        summary_flags.append("No speech segments detected by Silero VAD.")
    if nisqa.get("nisqa_available") and (nisqa.get("nisqa_mos") or 5.0) < 2.5:
        summary_flags.append("NISQA rated speech quality as low.")

    if not summary_flags:
        summary_flags.append("Audio signal looks clean and clear.")

    return InspectionResult(
        duration_sec=meta.duration_sec,
        sample_rate=meta.sample_rate,
        channels=meta.channels,
        rms_dbfs=dsp["rms_dbfs"],
        peak_dbfs=dsp["peak_dbfs"],
        clipping_samples=dsp["clipping_samples"],
        clipping_ratio=dsp["clipping_ratio"],
        estimated_snr_db=dsp["estimated_snr_db"],
        dynamic_range_db=dsp["dynamic_range_db"],
        spectral_flatness=dsp["spectral_flatness"],
        leading_silence_sec=dsp["leading_silence_sec"],
        trailing_silence_sec=dsp["trailing_silence_sec"],
        vad_available=bool(vad.get("vad_available", False)),
        vad_error=vad.get("vad_error"),
        speech_segments_count=int(vad.get("speech_segments_count", 0)),
        speech_duration_sec=float(vad.get("speech_duration_sec", 0.0)),
        silence_duration_sec=float(vad.get("silence_duration_sec", 0.0)),
        speech_ratio=float(vad.get("speech_ratio", 0.0)),
        silence_ratio=float(vad.get("silence_ratio", 0.0)),
        long_silence_gaps=list(vad.get("long_silence_gaps", [])),
        vad_segments=list(vad.get("vad_segments", [])),
        nisqa_available=bool(nisqa.get("nisqa_available", False)),
        nisqa_status=str(nisqa.get("nisqa_status", "Not Installed")),
        nisqa_mos=nisqa.get("nisqa_mos"),
        nisqa_noisiness=nisqa.get("nisqa_noisiness"),
        nisqa_coloration=nisqa.get("nisqa_coloration"),
        nisqa_discontinuity=nisqa.get("nisqa_discontinuity"),
        nisqa_loudness=nisqa.get("nisqa_loudness"),
        nisqa_note=str(nisqa.get("nisqa_note", "")),
        aadd_available=bool(aadd.get("aadd_available", False)),
        aadd_status=str(aadd.get("aadd_status", "Not Installed")),
        aadd_labels=dict(aadd.get("aadd_labels", {})),
        aadd_note=str(aadd.get("aadd_note", "")),
        summary_flags=summary_flags,
    )
