"""Step 3 UI: Automatic Audio Selection."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.config import (
    ROUTE_ENHANCED,
    ROUTE_MANUAL_REVIEW,
    ROUTE_ORIGINAL,
    STATUS_COMPLETED,
    STATUS_NEEDS_REVIEW,
)
from src.models import ProjectState
from src.route_selector import (
    create_enhanced_audio_deepfilternet,
    is_deepfilternet_installed,
    recommend_audio_route,
)
from src.storage import ensure_project_dirs, save_project_state, save_step_artifact
from src.ui.components import render_step_header


def render_step3(project: ProjectState | None) -> ProjectState | None:
    if not project or not project.audio_metadata:
        st.info("Please complete **Step 1 – Upload Audio** first.")
        return project
    if not project.inspection:
        st.info("Please run **Step 2 – Audio Quality Inspection** first.")
        return project

    render_step_header(
        "Step 3 – Automatic Audio Selection",
        project.step_statuses["step3"],
        "Recommends Original, Enhanced (DeepFilterNet), or Manual Review. Listen and compare before approving.",
    )

    dirs = ensure_project_dirs(project.project_id)

    if project.route_decision is None:
        project.route_decision = recommend_audio_route(project.inspection)
        save_project_state(project)

    decision = project.route_decision

    if st.button("Re-evaluate Recommended Route"):
        project.route_decision = recommend_audio_route(project.inspection)
        save_project_state(project)
        st.rerun()

    st.info(f"**Recommended Route:** `{decision.recommended_route}`\n\n{decision.explanation}")
    if decision.reasons:
        with st.expander("Why this route was recommended"):
            for r in decision.reasons:
                st.write(f"- {r}")

    st.markdown("#### Prepare & Compare Audio Versions")
    df_ready = is_deepfilternet_installed()
    if st.button("Generate Enhanced Copy (DeepFilterNet)", disabled=not df_ready):
        with st.spinner("Applying DeepFilterNet noise reduction..."):
            enh_path, msg = create_enhanced_audio_deepfilternet(
                project.audio_metadata.filepath,
                dirs["processed"],
            )
            decision.enhanced_audio_path = str(enh_path) if enh_path else None
            decision.enhancement_status = msg
            save_project_state(project)
            if enh_path:
                st.success(msg)
            else:
                st.warning(msg)
            st.rerun()
    if not df_ready:
        st.caption("DeepFilterNet (`df`) is not installed in this Python environment.")

    # Side-by-side playback comparison
    p_orig, p_proc = st.columns(2)
    with p_orig:
        st.markdown("**Original Audio (Untouched)**")
        st.audio(project.audio_metadata.filepath)

    with p_proc:
        st.markdown("**Enhanced Preview (DeepFilterNet)**")
        if decision.enhanced_audio_path and Path(decision.enhanced_audio_path).exists():
            st.caption("Enhanced (DeepFilterNet)")
            st.audio(decision.enhanced_audio_path)
        else:
            st.caption("No enhanced copy generated yet (Original will be used directly without trimming or modifying pauses).")

    st.divider()
    route_options = [ROUTE_ORIGINAL, ROUTE_ENHANCED, ROUTE_MANUAL_REVIEW]
    default_idx = route_options.index(decision.selected_route) if decision.selected_route in route_options else 0
    chosen = st.radio(
        "Select the audio route to approve for pre-processing:",
        options=route_options,
        index=default_idx,
        horizontal=True,
    )

    if chosen == ROUTE_ENHANCED and not (decision.enhanced_audio_path and Path(decision.enhanced_audio_path).exists()):
        st.warning("Enhanced copy has not been generated yet (DeepFilterNet required). Generate it above or select Original.")

    if st.button("Approve Selected Route", type="primary"):
        if chosen == ROUTE_ENHANCED and not (decision.enhanced_audio_path and Path(decision.enhanced_audio_path).exists()):
            st.error("Cannot approve Enhanced route without a DeepFilterNet output file.")
            return project

        decision.selected_route = chosen
        decision.silence_trim_offset_sec = 0.0
        decision.approved = True
        project.step_statuses["step3"] = (
            STATUS_NEEDS_REVIEW if chosen == ROUTE_MANUAL_REVIEW else STATUS_COMPLETED
        )
        save_step_artifact(project.project_id, "processed", "route_decision.json", decision.to_dict())
        save_project_state(project)
        st.success(f"Approved route: **{chosen}**.")
        st.rerun()

    return project
