"""Step 2 UI: Audio Quality Inspection."""

from __future__ import annotations

import streamlit as st

from src.audio_utils import format_timestamp
from src.config import STATUS_COMPLETED, STATUS_NEEDS_REVIEW
from src.inspection import inspect_audio
from src.models import ProjectState
from src.storage import save_project_state, save_step_artifact
from src.ui.components import render_step_header


def render_step2(project: ProjectState | None) -> ProjectState | None:
    if not project or not project.audio_metadata:
        st.info("Please complete **Step 1 – Upload Audio** first.")
        return project

    render_step_header(
        "Step 2 – Audio Quality Inspection",
        project.step_statuses["step2"],
        "Automatically inspects volume, clipping, noise level, speech/silence balance (Silero VAD), NISQA, and AADD.",
    )

    if st.button("Run Audio Quality Inspection", type="primary"):
        with st.spinner("Inspecting audio properties, Silero VAD, NISQA, and AADD..."):
            result = inspect_audio(project.audio_metadata.filepath)
            project.inspection = result
            needs_attn = (
                result.clipping_ratio > 0.02
                or result.rms_dbfs < -45.0
                or (result.vad_available and result.speech_segments_count == 0)
            )
            project.step_statuses["step2"] = STATUS_NEEDS_REVIEW if needs_attn else STATUS_COMPLETED
            save_step_artifact(project.project_id, "processed", "inspection_report.json", result.to_dict())
            save_project_state(project)
            st.success("Audio quality inspection completed.")
            st.rerun()

    insp = project.inspection
    if insp is None:
        st.info("Click **Run Audio Quality Inspection** above to analyze the uploaded audio.")
        return project

    st.markdown("#### Plain-Language Summary")
    for flag in insp.summary_flags:
        if "clean and clear" in flag.lower():
            st.success(flag)
        else:
            st.warning(flag)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average Volume (RMS)", f"{insp.rms_dbfs:.1f} dBFS")
    c2.metric("Estimated SNR", f"{insp.estimated_snr_db:.1f} dB")
    c3.metric("Clipping", f"{insp.clipping_ratio * 100:.3f}%")
    c4.metric(
        "Active Speech (VAD)",
        f"{insp.speech_ratio * 100:.1f}%" if insp.vad_available else "Unavailable",
    )

    col_vad, col_nisqa, col_aadd = st.columns(3)
    with col_vad:
        st.markdown("**Silero VAD**")
        if insp.vad_available:
            st.write(f"Speech segments: **{insp.speech_segments_count}**")
            st.write(f"Speech duration: **{format_timestamp(insp.speech_duration_sec)}**")
            st.write(f"Silence duration: **{format_timestamp(insp.silence_duration_sec)}**")
            st.write(f"Long gaps (>=2s): **{len(insp.long_silence_gaps)}**")
        else:
            st.warning(insp.vad_error or "Silero VAD unavailable.")

    with col_nisqa:
        st.markdown("**NISQA Quality Assessment**")
        if insp.nisqa_available and insp.nisqa_mos is not None:
            st.write(f"MOS Score: **{insp.nisqa_mos:.2f} / 5.0**")
            st.write(f"Noisiness: **{insp.nisqa_noisiness:.2f}**")
            st.write(f"Coloration: **{insp.nisqa_coloration:.2f}**")
        else:
            st.info(f"Status: **{insp.nisqa_status}**\n\n{insp.nisqa_note}")

    with col_aadd:
        st.markdown("**AADD Degradation Detection**")
        if insp.aadd_available:
            st.json(insp.aadd_labels)
        else:
            st.info(f"Status: **{insp.aadd_status}**\n\n{insp.aadd_note}")

    with st.expander("Advanced Technical Metrics (Librosa / SoundFile / NumPy)"):
        st.write(
            {
                "peak_dbfs": insp.peak_dbfs,
                "clipping_samples": insp.clipping_samples,
                "dynamic_range_db": insp.dynamic_range_db,
                "spectral_flatness": insp.spectral_flatness,
                "leading_silence_sec": insp.leading_silence_sec,
                "trailing_silence_sec": insp.trailing_silence_sec,
                "long_silence_gaps": insp.long_silence_gaps,
            }
        )

    return project
