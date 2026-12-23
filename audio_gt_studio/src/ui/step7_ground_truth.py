"""Step 7 UI: Ground Truth Preparation & Verification Checklist."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.audio_utils import format_timestamp, slice_audio_to_wav_bytes
from src.config import REVIEW_PENDING, REVIEW_VERIFIED, SPEAKER_COLORS, STATUS_COMPLETED
from src.correction import refresh_overlap_markers, sort_segments, validate_ground_truth_segments
from src.models import ProjectState
from src.storage import (
    ensure_project_dirs,
    import_external_ground_truth,
    load_corrected_segments,
    load_ground_truth,
    save_corrected_segments,
    save_ground_truth,
    save_project_state,
    segments_to_csv_str,
    segments_to_json_str,
    segments_to_rttm_str,
    utc_now_iso,
)
from src.ui.components import render_audacity_timeline_player, render_step_header


def render_step7(project: ProjectState | None) -> ProjectState | None:
    if not project or not project.audio_metadata:
        st.info("Please complete **Step 1 – Upload Audio** first.")
        return project

    render_step_header(
        "Step 7 – Verify & Approve Ground Truth",
        project.step_statuses["step7"],
        "Verify every segment against the ORIGINAL audio. Whisper/NeMo outputs are never treated as Ground Truth automatically.",
    )

    orig_path = project.audio_metadata.filepath
    if not Path(orig_path).exists():
        st.error(f"Original audio file missing: `{orig_path}`.")
        return project

    # Always prefer working corrected segments for the active project
    if st.session_state.get("segments_project_id") == project.project_id and st.session_state.get("segments"):
        working_segments = st.session_state["segments"]
    else:
        working_segments = load_corrected_segments(project.project_id)
        st.session_state["segments"] = working_segments
        st.session_state["segments_project_id"] = project.project_id
    working_segments = refresh_overlap_markers(sort_segments(working_segments))

    with st.expander("Upload External Ground Truth File (JSON / CSV / Audacity Label .txt)", expanded=not working_segments):
        st.caption(
            "If you prepared Ground Truth outside (for example in Audacity), upload it here. "
            "The raw uploaded file is saved in this project's `ground_truth/` folder."
        )
        uploaded_gt = st.file_uploader(
            "Choose Ground Truth file (.json, .csv, .txt)",
            type=["json", "csv", "txt"],
            key=f"gt_upload_{project.project_id}",
        )
        if uploaded_gt is not None:
            up_c1, up_c2 = st.columns(2)
            if up_c1.button(
                "Load for Review & Verification",
                type="secondary",
                key=f"load_ext_gt_{project.project_id}",
                use_container_width=True,
            ):
                try:
                    cleaned_ext, saved_src = import_external_ground_truth(
                        project,
                        uploaded_gt.name,
                        uploaded_gt.getvalue(),
                        approve_directly=False,
                    )
                    st.session_state["segments"] = cleaned_ext
                    st.session_state["segments_project_id"] = project.project_id
                    st.session_state["step6_resync_widgets"] = True
                    st.success(
                        f"Loaded {len(cleaned_ext)} segment(s) from `{uploaded_gt.name}` (saved source `{saved_src.name}`)."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not parse uploaded Ground Truth file: {exc}")

            if up_c2.button(
                "Approve & Save Uploaded GT Directly",
                type="primary",
                key=f"approve_ext_gt_{project.project_id}",
                use_container_width=True,
            ):
                try:
                    cleaned_ext, saved_src = import_external_ground_truth(
                        project,
                        uploaded_gt.name,
                        uploaded_gt.getvalue(),
                        approve_directly=True,
                    )
                    st.session_state["segments"] = cleaned_ext
                    st.session_state["segments_project_id"] = project.project_id
                    st.session_state["step6_resync_widgets"] = True
                    st.success(
                        f"Approved & locked {len(cleaned_ext)} segment(s) from `{uploaded_gt.name}` (saved source `{saved_src.name}`)."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not approve uploaded Ground Truth file: {exc}")

    st.warning(
        "Always listen to the **original audio** below when verifying Ground Truth. "
        "Do not guess unclear words — mark them as `[unintelligible]` in Step 6."
    )

    gt_focus = st.session_state.get("step7_focus")
    render_audacity_timeline_player(
        audio_path=orig_path,
        segments=working_segments,
        focus_start=gt_focus[0] if gt_focus else None,
        focus_end=gt_focus[1] if gt_focus else None,
        autoplay_focus=bool(gt_focus[2]) if gt_focus else False,
    )
    if gt_focus:
        st.audio(slice_audio_to_wav_bytes(orig_path, gt_focus[0], gt_focus[1]), format="audio/wav")

    st.markdown("#### Candidate Segments for Ground Truth")
    if not working_segments:
        st.info("No corrected segments available yet. Complete Step 5 & Step 6 first.")
        return project

    for idx, seg in enumerate(working_segments):
        color = SPEAKER_COLORS.get(seg.speaker, "#6B7280")
        c1, c2, c3, c4 = st.columns([1.6, 1.6, 5.5, 1.3])
        c1.markdown(
            f"<span style='font-family:monospace;'>{format_timestamp(seg.start)} → {format_timestamp(seg.end)}</span>",
            unsafe_allow_html=True,
        )
        c2.markdown(
            f"<span style='color:{color};font-weight:700;'>{seg.speaker}</span>"
            + (" *(Overlap)*" if seg.is_overlap else ""),
            unsafe_allow_html=True,
        )
        c3.write(seg.text)
        if c4.button("Listen", key=f"gt_listen_{idx}"):
            st.session_state["step7_focus"] = (seg.start, seg.end, True)
            st.rerun()

    st.divider()
    st.markdown("#### Ground Truth Verification Checklist")

    issues = validate_ground_truth_segments(working_segments, project.audio_metadata.duration_sec)
    pending_count = sum(1 for s in working_segments if s.review_status == REVIEW_PENDING)
    if pending_count > 0:
        st.warning(
            f"{pending_count} segment(s) still have status `Pending`. "
            "Confirm you have manually reviewed and corrected them against the original audio in Step 6."
        )
    if issues:
        for issue in issues:
            st.error(issue)
        if any(s.overlap_flagged for s in working_segments):
            if st.button("Confirm Overlaps Reviewed & Clear Flags", key="step7_clear_ov_flags"):
                for s in working_segments:
                    s.overlap_flagged = False
                save_corrected_segments(project.project_id, working_segments)
                st.session_state["segments"] = working_segments
                st.session_state["step6_resync_widgets"] = True
                st.rerun()
    else:
        st.success("All automated Ground Truth integrity checks passed.")

    chk = project.gt_checklist
    chk["transcript_accuracy"] = st.checkbox(
        "Transcript accuracy: Every word matches the original audio (unclear speech marked `[unintelligible]`).",
        value=chk.get("transcript_accuracy", False),
    )
    chk["speaker_identity"] = st.checkbox(
        "Speaker consistency: Speaker 1 and Speaker 2 are consistent from start to finish.",
        value=chk.get("speaker_identity", False),
    )
    chk["timestamp_accuracy"] = st.checkbox(
        "Segment order: Segments are in chronological playback order (exact word-level timestamps are not required for cpWER).",
        value=chk.get("timestamp_accuracy", False),
    )
    chk["no_missing_speech"] = st.checkbox(
        "No missing speech: Short responses ('yeah', 'okay') and rapid turns are included.",
        value=chk.get("no_missing_speech", False),
    )
    chk["overlapping_speech"] = st.checkbox(
        "Overlapping speech: Simultaneous speech keeps true overlapping timestamps (not forced sequential).",
        value=chk.get("overlapping_speech", False),
    )
    project.gt_checklist = chk
    save_project_state(project)

    all_checked = all(chk.values())
    can_approve = all_checked and len(issues) == 0

    # Non-flag structural blockers (missing speakers, empty text, invalid times)
    non_flag_issues = [iss for iss in issues if "flagged for review" not in iss.lower()]
    can_force_apply = all_checked and len(working_segments) > 0 and len(non_flag_issues) == 0

    btn_c1, btn_c2 = st.columns(2)
    if btn_c1.button("Approve & Save Verified Ground Truth", type="primary", disabled=not can_approve, use_container_width=True):
        ensure_project_dirs(project.project_id)
        gt_json, gt_csv = save_ground_truth(project.project_id, working_segments)
        project.gt_approved = True
        project.gt_approved_at = utc_now_iso()
        project.step_statuses["step7"] = STATUS_COMPLETED
        save_project_state(project)
        st.success(f"Verified Ground Truth locked and saved to `{gt_json.name}` and `{gt_csv.name}`.")
        st.rerun()

    if btn_c2.button(
        "Force Apply & Approve Ground Truth",
        disabled=not can_force_apply,
        help="Marks any remaining Pending segments as Verified, clears overlap flags, and saves Ground Truth in one click.",
        use_container_width=True,
    ):
        ensure_project_dirs(project.project_id)
        for s in working_segments:
            if s.review_status in (REVIEW_PENDING, "Needs Review"):
                s.review_status = REVIEW_VERIFIED
            s.overlap_flagged = False
        save_corrected_segments(project.project_id, working_segments)
        st.session_state["segments"] = working_segments
        st.session_state["step6_resync_widgets"] = True
        gt_json, gt_csv = save_ground_truth(project.project_id, working_segments)
        project.gt_approved = True
        project.gt_approved_at = utc_now_iso()
        project.step_statuses["step6"] = STATUS_COMPLETED
        project.step_statuses["step7"] = STATUS_COMPLETED
        save_project_state(project)
        st.success(f"Force-applied & saved Ground Truth to `{gt_json.name}` and `{gt_csv.name}`.")
        st.rerun()

    if not can_approve:
        st.caption(
            "Tick all 5 checklist boxes above, then click **Approve & Save Verified Ground Truth** "
            "(or **Force Apply & Approve Ground Truth** if only Pending/overlap flags remain)."
        )

    if project.gt_approved:
        locked_gt = load_ground_truth(project.project_id)
        st.info(f"Ground Truth is **APPROVED** ({len(locked_gt)} segments, approved at {project.gt_approved_at}).")
        g1, g2, g3 = st.columns(3)
        g1.download_button(
            "Download GT JSON",
            data=segments_to_json_str(locked_gt),
            file_name=f"{project.project_name}_ground_truth.json",
            mime="application/json",
            use_container_width=True,
            key=f"s7_dl_json_{project.project_id}",
        )
        g2.download_button(
            "Download GT CSV",
            data=segments_to_csv_str(locked_gt),
            file_name=f"{project.project_name}_ground_truth.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"s7_dl_csv_{project.project_id}",
        )
        g3.download_button(
            "Download GT RTTM",
            data=segments_to_rttm_str(locked_gt, uri=project.project_name),
            file_name=f"{project.project_name}_ground_truth.rttm",
            mime="text/plain",
            use_container_width=True,
            key=f"s7_dl_rttm_{project.project_id}",
        )

    return project
