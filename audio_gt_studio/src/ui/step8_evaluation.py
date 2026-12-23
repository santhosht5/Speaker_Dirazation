"""Step 8 UI: Model Evaluation (cpWER, DER, and JER)."""

from __future__ import annotations

import html
import json

import streamlit as st

from src.config import STATUS_COMPLETED
from src.evaluation import compute_all_metrics
from src.models import ProjectState
from src.storage import (
    ensure_project_dirs,
    import_external_ground_truth,
    load_evaluation_result,
    load_ground_truth,
    load_json,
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
        "Step 8 – Model Evaluation (cpWER, DER & JER)",
        project.step_statuses["step8"],
        "Evaluates raw Whisper + NVIDIA NeMo output against verified Ground Truth using cpWER, DER, and JER.",
    )

    with st.expander("Upload External Ground Truth Directly for Evaluation (.json / .csv / .txt / .rttm)", expanded=not project.gt_approved):
        st.caption(
            "Upload a verified Ground Truth file from outside (`.json`, `.csv`, Audacity `.txt`, or `.rttm`). "
            "`.json`/`.csv`/`.txt` evaluate all 3 metrics (cpWER, DER, JER); `.rttm` evaluates DER & JER. "
            "Saved inside this project's `ground_truth/` folder."
        )
        ext_gt = st.file_uploader(
            "Choose external Ground Truth (.json, .csv, .txt, .rttm)",
            type=["json", "csv", "txt", "rttm"],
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
    nemo_turns = load_json(dirs["model_output"] / "nemo_turns.json") or []

    opt1, opt2 = st.columns(2)
    with opt1:
        collar_sec = st.selectbox(
            "DER / JER Boundary Collar",
            options=[0.0, 0.25],
            index=0,
            format_func=lambda v: "0.00s (Strict — no forgiveness collar)" if v == 0.0 else "0.25s (Standard diarization tolerance)",
            key=f"s8_collar_{project.project_id}",
        )
    with opt2:
        include_overlap = st.checkbox(
            "Include overlapping speech in DER & JER",
            value=True,
            key=f"s8_ov_{project.project_id}",
        )

    if st.button("Calculate cpWER, DER & JER", type="primary"):
        eval_res = compute_all_metrics(
            gt_segments,
            hyp_segments,
            diarization_turns=nemo_turns if isinstance(nemo_turns, list) and nemo_turns else None,
            collar=float(collar_sec),
            skip_overlap=not bool(include_overlap),
        )
        save_evaluation_result(project.project_id, eval_res)
        project.step_statuses["step8"] = STATUS_COMPLETED
        save_project_state(project)
        st.success("cpWER, DER, and JER evaluation computed and saved.")
        st.rerun()

    eval_res = load_evaluation_result(project.project_id)
    if not eval_res:
        st.info("Click **Calculate cpWER, DER & JER** above to evaluate the model output.")
        return project

    cpwer_avail = eval_res.get("cpwer_available", eval_res.get("cpwer_percent") is not None)
    der_jer = eval_res.get("der_jer")

    h1, h2, h3, h4, h5 = st.columns(5)
    h1.metric("cpWER", f"{eval_res['cpwer_percent']:.2f}%" if cpwer_avail and eval_res.get("cpwer_percent") is not None else "N/A (RTTM)")
    h2.metric("DER", f"{der_jer['der_percent']:.2f}%" if der_jer else "Recalculate")
    h3.metric("JER", f"{der_jer['jer_percent']:.2f}%" if der_jer else "Recalculate")
    h4.metric("Reference Words", eval_res.get("total_ref_words", 0))
    h5.metric("Ref Active Speech", f"{der_jer['total_speech_sec']:.2f}s" if der_jer else "—")

    st.download_button(
        "Download Evaluation Report JSON (cpWER + DER + JER)",
        data=json.dumps(eval_res, indent=2, ensure_ascii=False),
        file_name=f"{project.project_name}_evaluation.json",
        mime="application/json",
        key=f"s8_dl_eval_{project.project_id}",
    )

    if der_jer:
        st.markdown("#### Diarization Time Metrics (DER & JER)")
        st.caption(
            f"Evaluated against `{eval_res.get('diarization_hyp_source', 'nemo_turns.json')}` "
            f"(Collar: `{der_jer['collar_sec']:.2f}s`, Overlaps: `{'Excluded' if der_jer['skip_overlap'] else 'Included'}`)."
        )
        tot_s = float(der_jer.get("total_speech_sec", 0.0) or 0.0)
        fa_pct = der_jer.get("false_alarm_percent", (der_jer["false_alarm_sec"] / tot_s * 100.0) if tot_s > 0 else 0.0)
        miss_pct = der_jer.get("missed_speech_percent", (der_jer["missed_speech_sec"] / tot_s * 100.0) if tot_s > 0 else 0.0)
        conf_pct = der_jer.get("confusion_percent", (der_jer["confusion_sec"] / tot_s * 100.0) if tot_s > 0 else 0.0)

        st.markdown("**3 Separate DER Components (% of Reference Speech & Duration)**")
        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("1. False Alarm", f"{fa_pct:.2f}%", delta=f"{der_jer['false_alarm_sec']:.2f}s", delta_color="off")
        d2.metric("2. Missed Speech", f"{miss_pct:.2f}%", delta=f"{der_jer['missed_speech_sec']:.2f}s", delta_color="off")
        d3.metric("3. Wrong Speaker / Confusion", f"{conf_pct:.2f}%", delta=f"{der_jer['confusion_sec']:.2f}s", delta_color="off")
        dj_0 = eval_res.get("der_jer_collar_0")
        dj_025 = eval_res.get("der_jer_collar_025")
        d4.metric("DER / JER (0.00s)", f"{dj_0['der_percent']:.2f}% / {dj_0['jer_percent']:.2f}%" if dj_0 else "—")
        d5.metric("DER / JER (0.25s)", f"{dj_025['der_percent']:.2f}% / {dj_025['jer_percent']:.2f}%" if dj_025 else "—")
    else:
        st.info("Saved report only contains legacy cpWER fields. Click **Calculate cpWER, DER & JER** above to compute DER and JER.")

    st.divider()
    if not cpwer_avail:
        st.info("cpWER was skipped because the uploaded `.rttm` Ground Truth has speaker timestamps only (no transcript words). Upload `.json`, `.csv`, or `.txt` to compute all 3 metrics.")
        return project

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final cpWER", f"{eval_res['cpwer_percent']:.2f}%")
    c2.metric("Substitutions (S)", eval_res["substitutions"])
    c3.metric("Deletions / Missed (D)", eval_res["deletions"])
    c4.metric("Insertions (I)", eval_res["insertions"])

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
