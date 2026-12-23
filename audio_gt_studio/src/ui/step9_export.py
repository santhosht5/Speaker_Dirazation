"""Step 9 UI: Saving, Session Resume, Separate Exports, and Completed Project Archive."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.models import ProjectState
from src.storage import (
    build_project_zip_bytes,
    check_project_completion,
    complete_and_save_project,
    ensure_project_dirs,
    load_corrected_segments,
    load_evaluation_result,
    load_ground_truth,
    load_json,
    load_segments_json,
    load_word_alignments,
    save_corrected_segments,
    save_project_state,
    segments_to_csv_str,
    segments_to_json_str,
    segments_to_rttm_str,
)
from src.ui.components import render_step_header


def render_step9(project: ProjectState | None) -> ProjectState | None:
    if not project or not project.audio_metadata:
        st.info("Please complete **Step 1 – Upload Audio** first.")
        return project

    render_step_header(
        "Step 9 – Save & Export Results",
        project.step_statuses["step9"],
        "Download generated model results, corrected transcripts, verified Ground Truth, and cpWER evaluation — and save the complete project archive once all steps are finished.",
    )

    dirs = ensure_project_dirs(project.project_id)
    combined_segs = load_segments_json(dirs["model_output"] / "combined_segments.json")
    whisper_data = load_json(dirs["model_output"] / "whisper_segments.json")
    nemo_data = load_json(dirs["model_output"] / "nemo_turns.json")
    corrected = (
        st.session_state["segments"]
        if st.session_state.get("segments_project_id") == project.project_id
        and st.session_state.get("segments")
        else load_corrected_segments(project.project_id)
    )
    gt_segments = load_ground_truth(project.project_id)
    eval_res = load_evaluation_result(project.project_id)

    if st.button("Save Current Session Draft"):
        if corrected:
            save_corrected_segments(project.project_id, corrected)
        save_project_state(project)
        st.success(f"Draft state for `{project.project_id}` saved. You can resume it anytime from the sidebar.")

    st.markdown("### Individual Result Downloads")
    col0, col1, col2, col3 = st.columns(4)

    with col0:
        st.markdown("#### Generated Results")
        if combined_segs:
            st.download_button(
                "Generated Combined JSON",
                data=segments_to_json_str(combined_segs),
                file_name=f"{project.project_name}_generated_combined.json",
                mime="application/json",
                use_container_width=True,
                key=f"s9_dl_comb_json_{project.project_id}",
            )
            st.download_button(
                "Generated Combined CSV",
                data=segments_to_csv_str(combined_segs),
                file_name=f"{project.project_name}_generated_combined.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"s9_dl_comb_csv_{project.project_id}",
            )
        if whisper_data is not None:
            st.download_button(
                "Whisper Transcript JSON",
                data=json.dumps(whisper_data, indent=2, ensure_ascii=False),
                file_name=f"{project.project_name}_whisper.json",
                mime="application/json",
                use_container_width=True,
                key=f"s9_dl_whisper_{project.project_id}",
            )
        if nemo_data is not None:
            st.download_button(
                "NeMo Turns JSON",
                data=json.dumps(nemo_data, indent=2, ensure_ascii=False),
                file_name=f"{project.project_name}_nemo_turns.json",
                mime="application/json",
                use_container_width=True,
                key=f"s9_dl_nemo_{project.project_id}",
            )
        if not combined_segs and whisper_data is None and nemo_data is None:
            st.info("Run Step 5 to download generated model outputs.")

    with col1:
        st.markdown("#### Corrected Transcript")
        if corrected:
            st.download_button(
                "Download Corrected JSON",
                data=segments_to_json_str(corrected),
                file_name=f"{project.project_name}_corrected.json",
                mime="application/json",
                use_container_width=True,
            )
            st.download_button(
                "Download Corrected CSV",
                data=segments_to_csv_str(corrected),
                file_name=f"{project.project_name}_corrected.csv",
                mime="text/csv",
                use_container_width=True,
            )
            word_aligns = load_word_alignments(project.project_id)
            if word_aligns:
                st.download_button(
                    "Word Alignments JSON",
                    data=json.dumps(word_aligns, indent=2, ensure_ascii=False),
                    file_name=f"{project.project_name}_word_alignments.json",
                    mime="application/json",
                    use_container_width=True,
                )
        else:
            st.info("No corrected transcript available yet.")

    with col2:
        st.markdown("#### Verified Ground Truth")
        if project.gt_approved and gt_segments:
            st.download_button(
                "Download Ground Truth JSON",
                data=segments_to_json_str(gt_segments),
                file_name=f"{project.project_name}_ground_truth.json",
                mime="application/json",
                use_container_width=True,
            )
            st.download_button(
                "Download Ground Truth CSV",
                data=segments_to_csv_str(gt_segments),
                file_name=f"{project.project_name}_ground_truth.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.download_button(
                "Download Ground Truth RTTM",
                data=segments_to_rttm_str(gt_segments, uri=project.project_name),
                file_name=f"{project.project_name}_ground_truth.rttm",
                mime="text/plain",
                use_container_width=True,
            )
        else:
            st.info("Approve or upload Ground Truth in Step 7/8 to unlock GT exports.")

    with col3:
        st.markdown("#### Evaluation (cpWER, DER, JER)")
        if eval_res:
            st.download_button(
                "Download Evaluation JSON",
                data=json.dumps(eval_res, indent=2, ensure_ascii=False),
                file_name=f"{project.project_name}_evaluation.json",
                mime="application/json",
                use_container_width=True,
            )
        else:
            st.info("Run evaluation in Step 8 to export results.")

    st.divider()
    st.markdown("### Complete Project & Save All Sources")
    ready, missing = check_project_completion(project)
    if not ready:
        st.warning(
            "Complete all workflow steps before finalizing the full project archive. Missing:"
        )
        for item in missing:
            st.write(f"- {item}")
    else:
        st.success("All workflow steps (1 through 8) are complete. Ready to finalize and save all project sources.")

    if st.button(
        "Complete Project & Save All Sources",
        type="primary",
        disabled=not ready,
        key=f"complete_proj_{project.project_id}",
    ):
        try:
            manifest_path = complete_and_save_project(project)
            st.success(f"Project finalized and all sources archived (`{manifest_path.name}`).")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not complete project: {exc}")

    if project.project_completed:
        st.info(f"Project marked **COMPLETED** at `{project.project_completed_at}`. All sources and artifacts are stored in `{dirs['root']}`.")
        zip_bytes = build_project_zip_bytes(project.project_id)
        st.download_button(
            "Download Complete Project Bundle (.zip)",
            data=zip_bytes,
            file_name=f"{project.project_id}_complete.zip",
            mime="application/zip",
            type="primary",
            key=f"dl_proj_zip_{project.project_id}",
        )

    st.divider()
    st.markdown("#### Project Folder Separation")
    st.caption(f"Project Root: `{dirs['root']}`")
    for label, key in [
        ("Original Audio (Untouched)", "original"),
        ("Processed / Step Snapshots", "processed"),
        ("Raw Model Output (Whisper + NeMo)", "model_output"),
        ("Corrected Working Drafts", "corrected"),
        ("Verified & Uploaded Ground Truth", "ground_truth"),
        ("Evaluation Reports", "evaluation"),
    ]:
        files = [f.name for f in Path(dirs[key]).iterdir()] if Path(dirs[key]).exists() else []
        st.write(f"- **{label}** (`{key}/`): {', '.join(files) if files else 'Empty'}")

    return project
