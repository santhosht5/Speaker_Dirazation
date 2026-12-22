"""Step 3: Automatic Audio Selection & Processing (Original / Enhanced / Manual Review)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from src.config import (
    ROUTE_ENHANCED,
    ROUTE_MANUAL_REVIEW,
    ROUTE_ORIGINAL,
)
from src.models import InspectionResult, RouteDecision


def is_deepfilternet_installed() -> bool:
    """Return True if DeepFilterNet (`df`) is importable."""
    return importlib.util.find_spec("df") is not None


def recommend_audio_route(inspection: InspectionResult) -> RouteDecision:
    """Combine inspection metrics to recommend Original, Enhanced, or Manual Review."""
    reasons: list[str] = []

    # 1. Check severe degradation or uncertain inspection -> Manual Review
    if inspection.duration_sec <= 0.2:
        reasons.append("Recording is shorter than 0.2 seconds.")
        return RouteDecision(
            recommended_route=ROUTE_MANUAL_REVIEW,
            selected_route=ROUTE_MANUAL_REVIEW,
            explanation="The audio is too short or invalid. Please review the file before proceeding.",
            reasons=reasons,
        )

    if inspection.vad_available and inspection.speech_segments_count == 0:
        reasons.append("Silero VAD detected zero speech segments.")
        return RouteDecision(
            recommended_route=ROUTE_MANUAL_REVIEW,
            selected_route=ROUTE_MANUAL_REVIEW,
            explanation="No clear speech was detected automatically. Please listen and verify the recording.",
            reasons=reasons,
        )

    if inspection.clipping_ratio > 0.02 or inspection.rms_dbfs < -45.0:
        if inspection.clipping_ratio > 0.02:
            reasons.append(f"Heavy clipping detected ({inspection.clipping_ratio * 100:.2f}% of samples).")
        if inspection.rms_dbfs < -45.0:
            reasons.append(f"Extremely low volume (RMS {inspection.rms_dbfs:.1f} dBFS).")
        return RouteDecision(
            recommended_route=ROUTE_MANUAL_REVIEW,
            selected_route=ROUTE_MANUAL_REVIEW,
            explanation=(
                "Audio quality is poor due to severe clipping or very low signal level. "
                "Please listen manually to decide whether the recording is usable."
            ),
            reasons=reasons,
        )

    if inspection.nisqa_available and inspection.nisqa_mos is not None and inspection.nisqa_mos < 2.0:
        reasons.append(f"NISQA MOS score is very low ({inspection.nisqa_mos:.2f} / 5.0).")
        return RouteDecision(
            recommended_route=ROUTE_MANUAL_REVIEW,
            selected_route=ROUTE_MANUAL_REVIEW,
            explanation="NISQA rated the speech quality as poor. Manual review is recommended.",
            reasons=reasons,
        )

    # 2. Check recoverable background noise -> Enhanced (DeepFilterNet)
    noisy_snr = inspection.estimated_snr_db < 15.0
    nisqa_noisy = (
        inspection.nisqa_available
        and inspection.nisqa_noisiness is not None
        and inspection.nisqa_noisiness < 2.8
    )
    aadd_noisy = bool(inspection.aadd_labels.get("noise")) if inspection.aadd_available else False

    if noisy_snr or nisqa_noisy or aadd_noisy:
        if noisy_snr:
            reasons.append(
                f"Estimated SNR is {inspection.estimated_snr_db:.1f} dB (recoverable background noise present)."
            )
        if nisqa_noisy:
            reasons.append(f"NISQA noisiness score indicates background noise ({inspection.nisqa_noisiness:.2f}).")
        if aadd_noisy:
            reasons.append("AADD detected background noise degradation.")
        return RouteDecision(
            recommended_route=ROUTE_ENHANCED,
            selected_route=ROUTE_ENHANCED,
            explanation=(
                "Background noise was detected that may affect transcription. "
                "Noise reduction with DeepFilterNet is recommended, while keeping the original file intact."
            ),
            reasons=reasons,
        )

    # 3. Otherwise -> Original (preserve all speech pauses and silence intact)
    reasons.append(f"Good signal-to-noise ratio ({inspection.estimated_snr_db:.1f} dB).")
    reasons.append(f"Minimal clipping ({inspection.clipping_ratio * 100:.3f}%).")
    if inspection.vad_available:
        reasons.append(f"Active speech ratio is {inspection.speech_ratio * 100:.1f}%.")
    if (
        inspection.leading_silence_sec >= 2.5
        or inspection.trailing_silence_sec >= 2.5
        or (inspection.vad_available and inspection.silence_ratio >= 0.45)
    ):
        reasons.append("Silence and natural pauses are preserved intact without trimming.")
    return RouteDecision(
        recommended_route=ROUTE_ORIGINAL,
        selected_route=ROUTE_ORIGINAL,
        explanation=(
            "The original audio is sufficiently clear with low noise. "
            "Using the Original audio directly preserves all pauses and avoids unnecessary processing artifacts."
        ),
        reasons=reasons,
    )


def create_enhanced_audio_deepfilternet(
    original_path: str | Path,
    output_dir: str | Path,
) -> tuple[Path | None, str]:
    """Enhance noisy audio using DeepFilterNet if installed.

    Never fakes enhancement when DeepFilterNet is missing.
    """
    if not is_deepfilternet_installed():
        return (
            None,
            "DeepFilterNet (`df`) is not installed in this Python environment. "
            "Install `deepfilternet` to generate an enhanced noise-reduced copy, "
            "or choose Original / Manual Review.",
        )

    try:
        from df.enhance import enhance, init_df, load_audio, save_audio

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        enhanced_path = out_dir / "enhanced_deepfilternet.wav"

        model, df_state, _ = init_df()
        audio, _ = load_audio(str(original_path), sr=df_state.sr())
        enhanced = enhance(model, df_state, audio)
        save_audio(str(enhanced_path), enhanced, df_state.sr())
        return enhanced_path, "DeepFilterNet noise reduction completed successfully."
    except Exception as exc:
        return None, f"DeepFilterNet enhancement failed: {exc}"
