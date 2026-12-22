"""Step 4 UI: Automatic Audio Pre-processing."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.config import (
    DEFAULT_MAX_CHUNK_SECONDS,
    ROUTE_ENHANCED,
    STATUS_COMPLETED,
)
from src.models import ProjectState
from src.preprocess import preprocess_audio
from src.storage import ensure_project_dirs, save_project_state, save_step_artifact
from src.ui.components import render_step_header


def render_step4(project: ProjectState | None) -> ProjectState | None:
    if not project or not project.audio_metadata:
        st.info("Please complete **Step 1 – Upload Audio** first.")
        return project
    if not project.route_decision or not project.route_decision.approved:
        st.info("Please approve an audio route in **Step 3 – Automatic Audio Selection** first.")
        return project

    render_step_header(
        "Step 4 – Automatic Audio Pre-processing",
        project.step_statuses["step4"],
        "Automatically validates, resamples to 16 kHz PCM WAV, and preserves stereo speaker channels without trimming or splitting on silence.",
    )

    decision = project.route_decision
    source_path = project.audio_metadata.filepath
    offset_sec = 0.0
    if decision.selected_route == ROUTE_ENHANCED and decision.enhanced_audio_path:
        source_path = decision.enhanced_audio_path

    st.write(f"**Source for Pre-processing:** `{Path(source_path).name}` (Route: `{decision.selected_route}`)")

    with st.expander("Pre-processing Settings (Optional)"):
        max_chunk_sec = st.number_input(
            "Maximum chunk length (seconds) before splitting",
            min_value=60,
            max_value=1800,
            value=int(DEFAULT_MAX_CHUNK_SECONDS),
            step=60,
        )

    if st.button("Run Automatic Pre-processing", type="primary"):
        dirs = ensure_project_dirs(project.project_id)
        with st.spinner("Validating, resampling, analyzing stereo channels, and preparing chunks..."):
            info = preprocess_audio(
                source_audio_path=source_path,
                output_dir=dirs["processed"],
                inspection=project.inspection,
                max_chunk_seconds=float(max_chunk_sec),
                timeline_offset_sec=offset_sec,
            )
            project.preprocess_info = info
            project.step_statuses["step4"] = STATUS_COMPLETED
            save_step_artifact(project.project_id, "processed", "preprocess_info.json", info.to_dict())
            save_project_state(project)
            st.success("Pre-processing completed. Original file remains untouched.")
            st.rerun()

    info = project.preprocess_info
    if info:
        st.markdown("#### Pre-processing Summary")
        c1, c2, c3 = st.columns(3)
        c1.metric("Output Sample Rate", f"{info.sample_rate:,} Hz")
        c2.metric("Original Channels", info.channels_original)
        c3.metric("Chunks Created", len(info.chunks))

        for note in info.notes:
            st.write(f"- {note}")

        if info.channel_paths:
            st.markdown("#### Preserved Separate Stereo Channels")
            ch_cols = st.columns(len(info.channel_paths))
            for idx, cp in enumerate(info.channel_paths):
                with ch_cols[idx]:
                    st.caption(f"Channel {idx + 1}")
                    st.audio(cp)

        with st.expander("Chunk & Timestamp Preservation Manifest"):
            st.json(info.chunks)

    return project
