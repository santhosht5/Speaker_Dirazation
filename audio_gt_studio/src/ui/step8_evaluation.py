"""Step 8 UI: cpWER Evaluation (Concatenated minimum-Permutation Word Error Rate)."""

from __future__ import annotations

import html
import json

import streamlit as st

from src.config import STATUS_COMPLETED
from src.evaluation import compute_cpwer
from src.models import ProjectState
from src.storage import (
    ensure_project_dirs,
    import_external_ground_truth,
    load_evaluation_result,
    load_ground_truth,
    load_segments_json,
    save_evaluation_result,
    save_project_state,
)
from src.ui.components import render_step_header


def _render_word_diff_html(ops: list[dict[str, str]]) -> str:
    """Render readable HTML highlighting substitutions, deletions, and insertions."""
    tokens: list[str] = []
    for op in ops:
        kind = op["op"]
        r_word = html.escape(op.get("ref", ""))
        h_word = html.escape(op.get("hyp", ""))
        if kind == "equal":
            tokens.append(f"<span style='padding:1px 3px;'>{r_word}</span>")
        elif kind == "replace":
            tokens.append(
                f"<span style='background:#FEE2E2;color:#991B1B;padding:1px 4px;border-radius:4px;' "
                f"title='Substitution: ref={r_word} vs hyp={h_word}'>"
                f"<del>{r_word}</del> → <b>{h_word}</b></span>"
            )
        elif kind == "delete":
            tokens.append(
                f"<span style='background:#FEF3C7;color:#92400E;padding:1px 4px;border-radius:4px;' "
                f"title='Missing in model output'>"
                f"[-{r_word}]</span>"
            )
        elif kind == "insert":
            tokens.append(
                f"<span style='background:#DBEAFE;color:#1E40AF;padding:1px 4px;border-radius:4px;' "
                f"title='Extra word in model output'>"
                f"[+{h_word}]</span>"
            )
    return " ".join(tokens)


def render_step8(project: ProjectState | None) -> ProjectState | None:
    if not project or not project.audio_metadata:
        st.info("Please complete **Step 1 – Upload Audio** first.")
        return project

    render_step_header(
        "Step 8 – Model Evaluation (cpWER)",
        project.step_statuses["step8"],
        "Evaluates the raw Whisper + NeMo model output against verified Ground Truth (or an uploaded external Ground Truth) using cpWER.",
    )

    with st.expander("Upload External Ground Truth Directly for Evaluation (.json / .csv / .txt)", expanded=not project.gt_approved):
        st.caption(
            "Upload a verified Ground Truth file from outside (Audacity `.txt`, `.json`, or `.csv`). "
            "It is saved inside this project's `ground_truth/` folder."
        )
        ext_gt = st.file_uploader(
            "Choose external Ground Truth (.json, .csv, .txt)",
            type=["json", "csv", "txt"],
            key=f"step8_gt_upload_{project.project_id}",
        )
        if ext_gt is not None:
            if st.button("Use Uploaded Ground Truth & Approve", type="primary", key=f"s8_use_gt_{project.project_id}"):
                try:
                    cleaned_ext, saved_src = import_external_ground_truth(
                        project,
                        ext_gt.name,
                        ext_gt.getvalue(),
                        approve_directly=True,
                    )
                    st.session_state["segments"] = cleaned_ext
                    st.session_state["segments_project_id"] = project.project_id
                    st.session_state["step6_resync_widgets"] = True
                    st.success(
                        f"Saved `{saved_src.name}` and approved {len(cleaned_ext)} Ground Truth segments."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not import Ground Truth: {exc}")

    if not project.gt_approved:
        st.info("Approve Ground Truth in **Step 7 – Verify Ground Truth** or upload one above before running cpWER evaluation.")
        return project

    dirs = ensure_project_dirs(project.project_id)
    hyp_path = dirs["model_output"] / "combined_segments.json"
    if not hyp_path.exists():
        st.warning("No raw model output (`combined_segments.json`) found. Run Step 5 first to compare model output against Ground Truth.")
        return project

    gt_segments = load_ground_truth(project.project_id)
    hyp_segments = load_segments_json(hyp_path)

    if st.button("Calculate cpWER", type="primary"):
        eval_res = compute_cpwer(gt_segments, hyp_segments)
        save_evaluation_result(project.project_id, eval_res)
        project.step_statuses["step8"] = STATUS_COMPLETED
        save_project_state(project)
        st.success("cpWER evaluation computed and saved.")
        st.rerun()

    eval_res = load_evaluation_result(project.project_id)
    if not eval_res:
        st.info("Click **Calculate cpWER** above to evaluate the model output.")
        return project

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Final cpWER", f"{eval_res['cpwer_percent']:.2f}%")
    c2.metric("Reference Words", eval_res["total_ref_words"])
    c3.metric("Substitutions", eval_res["substitutions"])
    c4.metric("Deletions (Missed)", eval_res["deletions"])
    c5.metric("Insertions (Extra)", eval_res["insertions"])

    st.download_button(
        "Download cpWER Evaluation JSON",
        data=json.dumps(eval_res, indent=2, ensure_ascii=False),
        file_name=f"{project.project_name}_cpwer_evaluation.json",
        mime="application/json",
        key=f"s8_dl_eval_{project.project_id}",
    )

    st.markdown("#### Optimal Speaker Permutation Mapping")
    st.write(eval_res.get("best_speaker_mapping", {}))
    st.caption(
        "cpWER checks all valid speaker label pairings (e.g., Speaker 1 ↔ Speaker 2) "
        "and chooses the mapping with minimum error rate."
    )

    st.markdown("#### Reference vs Hypothesis Comparison (Transcription Errors Highlighted)")
    st.caption("Legend: Red = Substitution (`ref → hyp`), Amber = Missing word (`[-word]`), Blue = Extra inserted word (`[+word]`).")

    for spk_row in eval_res.get("per_speaker_breakdown", []):
        with st.container(border=True):
            st.markdown(
                f"**GT `{spk_row['ref_speaker']}` ↔ Model `{spk_row['hyp_speaker']}`** — "
                f"WER: **{spk_row['wer'] * 100:.2f}%** "
                f"(Ref words: {spk_row['ref_word_count']}, Hyp words: {spk_row['hyp_word_count']}, "
                f"S={spk_row['substitutions']}, D={spk_row['deletions']}, I={spk_row['insertions']})"
            )
            diff_html = _render_word_diff_html(spk_row.get("alignment_ops", []))
            st.markdown(
                f"<div style='line-height:1.9;font-size:0.95rem;padding:6px 4px;'>{diff_html}</div>",
                unsafe_allow_html=True,
            )

    return project
