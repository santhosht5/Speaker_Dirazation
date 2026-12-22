"""Audio GT Studio: Beginner-friendly Two-Speaker Audio Processing, Diarization & Ground Truth Tool."""

from __future__ import annotations

import streamlit as st

from src.config import STATUS_PENDING, WORKFLOW_STEPS, ensure_ffmpeg_on_path
from src.models import ProjectState
from src.storage import list_projects, load_project_state
from src.ui.components import render_status_badge
from src.ui.step1_upload import render_step1
from src.ui.step2_inspect import render_step2
from src.ui.step3_route import render_step3
from src.ui.step4_preprocess import render_step4
from src.ui.step5_pipeline import render_step5
from src.ui.step6_correction import render_step6
from src.ui.step7_ground_truth import render_step7
from src.ui.step8_evaluation import render_step8
from src.ui.step9_export import render_step9

ensure_ffmpeg_on_path()

st.set_page_config(
    page_title="Two-Speaker Audio GT & Diarization Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _clear_project_ui_state() -> None:
    """Clear all per-project transient UI state so a new recording starts completely clean."""
    for key in (
        "segments",
        "segments_project_id",
        "eval_result",
        "step6_focus",
        "step7_focus",
        "step6_split_seg_id",
        "step6_resync_widgets",
    ):
        st.session_state.pop(key, None)


def _infer_resume_step(proj: ProjectState) -> str:
    step_keys = [k for k, _ in WORKFLOW_STEPS]
    last_active = step_keys[0]
    for key in step_keys:
        if proj.step_statuses.get(key, STATUS_PENDING) != STATUS_PENDING:
            last_active = key
    return last_active


def _get_active_project() -> ProjectState | None:
    # Always start fresh at Step 1 on browser refresh so old project data never gets stuck.
    if "active_project_id" not in st.session_state:
        st.session_state["active_project_id"] = None
        st.session_state["active_step"] = "step1"
        _clear_project_ui_state()

    proj_id = st.session_state.get("active_project_id")
    if not proj_id:
        return None
    return load_project_state(proj_id)


def _render_sidebar(project: ProjectState | None) -> str:
    with st.sidebar:
        st.title("🎙️ Audio GT Studio")
        st.caption("Two-Speaker Diarization, Ground Truth & cpWER")

        # Session Resume / New Project switcher
        existing = list_projects()
        proj_options = ["+ New Recording"] + [p.project_id for p in existing]
        labels = {"+ New Recording": "+ Start New Recording"}
        for p in existing:
            fname = p.audio_metadata.filename if p.audio_metadata else p.project_name
            labels[p.project_id] = f"{fname} ({p.project_id[-8:]})"

        current_id = st.session_state.get("active_project_id")
        default_idx = proj_options.index(current_id) if current_id in proj_options else 0

        selected_proj = st.selectbox(
            "Active Session",
            options=proj_options,
            index=default_idx,
            format_func=lambda k: labels.get(k, k),
        )

        if selected_proj == "+ New Recording" and current_id is not None:
            st.session_state["active_project_id"] = None
            st.session_state["active_step"] = "step1"
            _clear_project_ui_state()
            st.rerun()
        elif selected_proj != "+ New Recording" and selected_proj != current_id:
            st.session_state["active_project_id"] = selected_proj
            _clear_project_ui_state()
            loaded_p = load_project_state(selected_proj)
            next_step = _infer_resume_step(loaded_p) if loaded_p else "step1"
            st.session_state["active_step"] = next_step
            st.rerun()

        if current_id is not None:
            if st.button("Load New Audio (Reset View)", use_container_width=True):
                st.session_state["active_project_id"] = None
                st.session_state["active_step"] = "step1"
                _clear_project_ui_state()
                st.rerun()

        st.divider()
        st.markdown("### Workflow Steps")

        if "active_step" not in st.session_state:
            st.session_state["active_step"] = "step1"

        step_keys = [k for k, _ in WORKFLOW_STEPS]
        step_labels = dict(WORKFLOW_STEPS)

        for key, label in WORKFLOW_STEPS:
            status = project.step_statuses.get(key, STATUS_PENDING) if project else STATUS_PENDING
            is_current = st.session_state["active_step"] == key
            c_btn, c_stat = st.columns([3.2, 1.5])
            with c_btn:
                if st.button(
                    label,
                    key=f"nav_{key}",
                    type="primary" if is_current else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["active_step"] = key
                    st.rerun()
            with c_stat:
                st.markdown(
                    f"<div style='padding-top:6px;text-align:right;'>{render_status_badge(status)}</div>",
                    unsafe_allow_html=True,
                )

        if project and project.audio_metadata:
            st.divider()
            st.caption(f"**File:** {project.audio_metadata.filename}")
            if project.route_decision:
                st.caption(f"**Route:** {project.route_decision.selected_route}")
            st.caption(f"**GT Approved:** {'Yes' if project.gt_approved else 'No'}")
            st.caption(f"**Project Saved/Completed:** {'Yes' if project.project_completed else 'No'}")

        return st.session_state.get("active_step", step_keys[0])


def main() -> None:
    project = _get_active_project()
    active_step = _render_sidebar(project)

    step_renderers = {
        "step1": render_step1,
        "step2": render_step2,
        "step3": render_step3,
        "step4": render_step4,
        "step5": render_step5,
        "step6": render_step6,
        "step7": render_step7,
        "step8": render_step8,
        "step9": render_step9,
    }

    renderer = step_renderers.get(active_step, render_step1)
    renderer(project)


if __name__ == "__main__":
    main()
