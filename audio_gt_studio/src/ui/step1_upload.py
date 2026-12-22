"""Step 1 UI: Upload Audio."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.audio_utils import extract_audio_metadata, format_timestamp
from src.config import STATUS_COMPLETED, SUPPORTED_AUDIO_EXTENSIONS
from src.models import ProjectState
from src.storage import create_new_project, save_project_state
from src.ui.components import render_step_header


def render_step1(project: ProjectState | None) -> ProjectState | None:
    status = project.step_statuses["step1"] if project else "Pending"
    render_step_header(
        "Step 1 – Upload Audio",
        status,
        "Upload a two-speaker recording (WAV, MP3, FLAC, OGG, M4A). The original file is always preserved untouched.",
    )

    uploaded = st.file_uploader(
        "Choose a two-speaker audio file",
        type=list(SUPPORTED_AUDIO_EXTENSIONS),
        help="Supported formats: WAV, MP3, FLAC, OGG, M4A, AAC, WMA.",
    )

    if uploaded is not None:
        if st.button("Create Project & Save Original Audio", type="primary"):
            with st.spinner("Saving original audio and reading file properties..."):
                raw_bytes = uploaded.getvalue()
                new_state, orig_path = create_new_project(uploaded.name, raw_bytes)
                meta = extract_audio_metadata(orig_path)
                new_state.audio_metadata = meta
                new_state.step_statuses["step1"] = STATUS_COMPLETED
                save_project_state(new_state)

                st.session_state["active_project_id"] = new_state.project_id
                st.session_state["active_step"] = "step1"
                st.session_state["segments"] = []
                st.session_state["segments_project_id"] = new_state.project_id
                st.session_state["eval_result"] = None
                for k in (
                    "step6_focus",
                    "step7_focus",
                    "step6_split_seg_id",
                    "step6_open_words",
                    "step6_align_feedback",
                    "step6_resync_widgets",
                ):
                    st.session_state.pop(k, None)
                st.success(f"Saved original recording `{meta.filename}` without modifying it.")
                st.rerun()

    if project and project.audio_metadata:
        meta = project.audio_metadata
        st.divider()
        st.markdown("#### Original Recording Details")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Filename", meta.filename)
        c2.metric("Duration", format_timestamp(meta.duration_sec))
        c3.metric("Sample Rate", f"{meta.sample_rate:,} Hz")
        c4.metric(
            "Channels",
            "Mono (1 ch)" if meta.channels == 1 else f"Stereo ({meta.channels} ch)",
        )

        orig_path = Path(meta.filepath)
        if orig_path.exists():
            st.markdown("#### Play Original Audio")
            st.audio(str(orig_path))
        else:
            st.error(f"Original file not found at `{orig_path}`.")

        with st.expander("Advanced File Information"):
            st.json(meta.to_dict())

    return project
