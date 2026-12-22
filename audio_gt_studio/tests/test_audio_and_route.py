"""Unit tests for audio inspection, automatic route selection, and pre-processing."""

from pathlib import Path

import numpy as np
import soundfile as sf

from src.config import (
    ROUTE_ENHANCED,
    ROUTE_MANUAL_REVIEW,
    ROUTE_ORIGINAL,
)
from src.inspection import inspect_audio
from src.models import InspectionResult
from src.preprocess import preprocess_audio
from src.route_selector import recommend_audio_route


def _write_tone_wav(path: Path, sr: int = 22050, dur: float = 3.0, stereo: bool = False) -> None:
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    sig1 = 0.25 * np.sin(2 * np.pi * 220 * t)
    if stereo:
        sig2 = 0.05 * np.sin(2 * np.pi * 440 * t)
        data = np.stack([sig1, sig2], axis=1)
    else:
        data = sig1
    sf.write(str(path), data, sr, subtype="PCM_16")


def test_inspect_audio_reports_real_dsp_and_missing_optional_models(tmp_path: Path):
    wav = tmp_path / "sample.wav"
    _write_tone_wav(wav, sr=22050, dur=2.0)

    res = inspect_audio(wav)
    assert res.sample_rate == 22050
    assert res.channels == 1
    assert 1.9 <= res.duration_sec <= 2.1
    assert res.clipping_samples == 0
    # NISQA & AADD are not installed; must report explicitly rather than faking
    assert res.nisqa_available is False
    assert res.nisqa_mos is None
    assert "Not Installed" in res.nisqa_status
    assert res.aadd_available is False


def test_recommend_audio_routes():
    clean = InspectionResult(
        duration_sec=10.0,
        sample_rate=16000,
        channels=1,
        rms_dbfs=-20.0,
        peak_dbfs=-3.0,
        clipping_samples=0,
        clipping_ratio=0.0,
        estimated_snr_db=25.0,
        dynamic_range_db=30.0,
        spectral_flatness=0.02,
        leading_silence_sec=0.2,
        trailing_silence_sec=0.3,
        vad_available=True,
        speech_segments_count=4,
        speech_ratio=0.78,
        silence_ratio=0.22,
    )
    assert recommend_audio_route(clean).recommended_route == ROUTE_ORIGINAL

    long_silence = InspectionResult(**{**clean.to_dict(), "leading_silence_sec": 4.0, "silence_ratio": 0.55})
    long_silence_decision = recommend_audio_route(long_silence)
    assert long_silence_decision.recommended_route == ROUTE_ORIGINAL
    assert any("without trimming" in r.lower() for r in long_silence_decision.reasons)

    noisy = InspectionResult(**{**clean.to_dict(), "estimated_snr_db": 9.0})
    assert recommend_audio_route(noisy).recommended_route == ROUTE_ENHANCED

    clipped = InspectionResult(**{**clean.to_dict(), "clipping_ratio": 0.08})
    assert recommend_audio_route(clipped).recommended_route == ROUTE_MANUAL_REVIEW


def test_preprocess_preserves_stereo_channels_and_chunks_timestamps(tmp_path: Path):
    wav = tmp_path / "stereo_long.wav"
    _write_tone_wav(wav, sr=24000, dur=6.0, stereo=True)
    out_dir = tmp_path / "processed"

    info = preprocess_audio(
        source_audio_path=wav,
        output_dir=out_dir,
        max_chunk_seconds=2.5,
        timeline_offset_sec=1.25,
    )
    assert info.sample_rate == 16000
    assert info.channels_original == 2
    assert info.stereo_mode == "stereo_mixdown_with_separate_channels"
    assert len(info.channel_paths) == 2
    assert all(Path(p).exists() for p in info.channel_paths)
    assert info.is_chunked is True
    assert len(info.chunks) >= 2
    assert info.chunks[0]["original_start_sec"] == 1.25


def test_preprocess_does_not_trim_silence_or_split_at_silence_boundaries(tmp_path: Path):
    wav = tmp_path / "padded.wav"
    sr = 16000
    silence = np.zeros(int(sr * 3.0), dtype=np.float32)
    tone = 0.3 * np.sin(2 * np.pi * 300 * np.linspace(0, 2.0, int(sr * 2.0), endpoint=False))
    audio = np.concatenate([silence, tone, silence]).astype(np.float32)
    sf.write(str(wav), audio, sr, subtype="PCM_16")
    orig_bytes = wav.read_bytes()

    insp = InspectionResult(
        duration_sec=8.0,
        sample_rate=16000,
        channels=1,
        rms_dbfs=-22.0,
        peak_dbfs=-10.0,
        clipping_samples=0,
        clipping_ratio=0.0,
        estimated_snr_db=25.0,
        dynamic_range_db=30.0,
        spectral_flatness=0.02,
        leading_silence_sec=3.0,
        trailing_silence_sec=3.0,
        vad_available=True,
        speech_segments_count=2,
        speech_duration_sec=2.0,
        silence_duration_sec=6.0,
        speech_ratio=0.25,
        silence_ratio=0.75,
        vad_segments=[{"start": 3.0, "end": 4.0}, {"start": 4.5, "end": 5.0}],
    )
    info = preprocess_audio(
        source_audio_path=wav,
        output_dir=tmp_path / "proc",
        inspection=insp,
        max_chunk_seconds=4.0,
    )
    assert wav.read_bytes() == orig_bytes
    processed_info = sf.info(info.processed_wav_path)
    assert abs(processed_info.duration - 8.0) < 0.05
    assert info.timeline_offset_sec == 0.0
    assert info.chunks[0]["original_start_sec"] == 0.0
    assert info.chunks[0]["original_end_sec"] == 4.0
