"""Step 5 UI: Transcription (Whisper) and Speaker Diarization (NVIDIA NeMo)."""

from __future__ import annotations

import json

import streamlit as st

from src.audio_utils import format_timestamp, slice_audio_to_wav_bytes
from src.config import SPEAKER_COLORS, STATUS_COMPLETED
from src.diarization import align_whisper_and_nemo, check_nemo_available
from src.models import ProjectState, TranscriptSegment
from src.pipeline_worker import run_stage_in_subprocess
from src.storage import (
    ensure_project_dirs,
    load_json,
    load_segments_json,
    save_corrected_segments,
    save_model_outputs,
    save_project_state,
    segments_to_csv_str,
    segments_to_json_str,
)
from src.transcription import (
    MissingDependencyError,
    check_whisper_available,
)
from src.ui.components import render_step_header


def render_step5(project: ProjectState | None) -> ProjectState | None:
    if not project or not project.audio_metadata:
        st.info("Please complete **Step 1 – Upload Audio** first.")
        return project
    if not project.preprocess_info:
        st.info("Please run **Step 4 – Automatic Audio Pre-processing** first.")
        return project

    render_step_header(
        "Step 5 – Transcription & Speaker Diarization",
        project.step_statuses["step5"],
        "Runs OpenAI Whisper for transcription and NVIDIA NeMo for speaker diarization, storing both separately internally.",
    )

    whisper_ok, whisper_msg = check_whisper_available()
    nemo_ok, nemo_msg = check_nemo_available()

    col_w, col_n = st.columns(2)
    with col_w:
        if whisper_ok:
            st.success(f"Whisper: {whisper_msg}")
        else:
            st.error(f"Whisper Missing: {whisper_msg}")
    with col_n:
        if nemo_ok:
            st.success(f"NVIDIA NeMo: {nemo_msg}")
        else:
            st.error(f"NVIDIA NeMo Missing: {nemo_msg}")

    c1, c2 = st.columns(2)
    with c1:
        whisper_model = st.selectbox(
            "Whisper Model",
            options=["tiny", "base", "small", "medium"],
            index=1,
        )
    with c2:
        whisper_lang = st.selectbox(
            "Language",
            options=["auto", "en", "hi", "ta", "es", "fr", "de"],
            index=0,
        )
    st.caption("Speaker Diarization Model: **NVIDIA NeMo Sortformer** (`nvidia/diar_streaming_sortformer_4spk-v2.1`, 2 speakers, overlap-aware)")

    if st.button("Run Whisper + NVIDIA NeMo Pipeline", type="primary", disabled=not (whisper_ok and nemo_ok)):
        progress_bar = st.progress(0.0, text="Starting Whisper + NeMo pipeline...")
        dirs = ensure_project_dirs(project.project_id)
        try:
            def _w_cb(pct: float, msg: str) -> None:
                progress_bar.progress(min(0.49, pct * 0.5), text=msg)

            whisper_segs = run_stage_in_subprocess(
                "whisper",
                {
                    "preprocess_info": project.preprocess_info.to_dict(),
                    "model_name": whisper_model,
                    "language": None if whisper_lang == "auto" else whisper_lang,
                },
                progress_callback=_w_cb,
            )

            def _n_cb(pct: float, msg: str) -> None:
                progress_bar.progress(min(0.95, 0.5 + pct * 0.45), text=msg)

            nemo_model = "nvidia/diar_streaming_sortformer_4spk-v2.1"
            nemo_turns = run_stage_in_subprocess(
                "nemo",
                {
                    "preprocess_info": project.preprocess_info.to_dict(),
                    "model_name": nemo_model,
                    "num_speakers": 2,
                },
                progress_callback=_n_cb,
            )

            progress_bar.progress(0.97, text="Combining Whisper and NeMo outputs...")
            combined = align_whisper_and_nemo(whisper_segs, nemo_turns)

            save_model_outputs(
                project.project_id,
                whisper_segments=whisper_segs,
                nemo_turns=nemo_turns,
                combined_segments=combined,
            )
            # Initialize working corrected draft only if none exists yet (never overwrite manual corrections)
            corr_file = dirs["corrected"] / "corrected_transcript.json"
            preserved_existing = corr_file.exists()
            if not preserved_existing:
                draft_copy = [TranscriptSegment.from_dict(seg.to_dict()) for seg in combined]
                save_corrected_segments(project.project_id, draft_copy)
                st.session_state["segments"] = draft_copy

            project.whisper_model_name = whisper_model
            project.nemo_model_name = nemo_model
            project.step_statuses["step5"] = STATUS_COMPLETED
            save_project_state(project)
            progress_bar.progress(1.0, text="Done!")
            if preserved_existing:
                st.success(
                    f"Updated raw model baseline ({len(combined)} segments). "
                    "Your existing manual corrections in Step 6 were preserved untouched."
                )
            else:
                st.success(f"Generated {len(combined)} speaker-attributed segments.")
            st.rerun()
        except MissingDependencyError as exc:
            detail = str(exc).strip() or repr(exc)
            st.error(f"Missing required model or tool: {detail}")
        except Exception as exc:
            detail = str(exc).strip() or f"{type(exc).__name__} ({repr(exc)})"
            st.error(f"Pipeline execution error: {detail}")

    # Display generated model output if present
    dirs = ensure_project_dirs(project.project_id)
    combined_path = dirs["model_output"] / "combined_segments.json"
    whisper_path = dirs["model_output"] / "whisper_segments.json"
    nemo_path = dirs["model_output"] / "nemo_turns.json"

    if combined_path.exists():
        combined_segs = load_segments_json(combined_path)
        st.divider()
        st.markdown(f"#### Generated Baseline Output ({len(combined_segs)} segments)")
        st.caption("This is raw model output (stored separately from your corrections and Ground Truth). Play or download any generated result below.")

        dl1, dl2, dl3, dl4 = st.columns(4)
        with dl1:
            st.download_button(
                "Download Combined JSON",
                data=segments_to_json_str(combined_segs),
                file_name=f"{project.project_name}_generated_combined.json",
                mime="application/json",
                use_container_width=True,
                key=f"s5_dl_comb_json_{project.project_id}",
            )
        with dl2:
            st.download_button(
                "Download Combined CSV",
                data=segments_to_csv_str(combined_segs),
                file_name=f"{project.project_name}_generated_combined.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"s5_dl_comb_csv_{project.project_id}",
            )
        with dl3:
            whisper_data = load_json(whisper_path) or []
            st.download_button(
                "Download Whisper JSON",
                data=json.dumps(whisper_data, indent=2, ensure_ascii=False),
                file_name=f"{project.project_name}_whisper.json",
                mime="application/json",
                use_container_width=True,
                key=f"s5_dl_whisper_{project.project_id}",
            )
        with dl4:
            nemo_data = load_json(nemo_path) or []
            st.download_button(
                "Download NeMo Turns JSON",
                data=json.dumps(nemo_data, indent=2, ensure_ascii=False),
                file_name=f"{project.project_name}_nemo_turns.json",
                mime="application/json",
                use_container_width=True,
                key=f"s5_dl_nemo_{project.project_id}",
            )

        play_key = f"step5_play_{project.project_id}"
        for idx, seg in enumerate(combined_segs[:50]):
            color = SPEAKER_COLORS.get(seg.speaker, "#6B7280")
            c_meta, c_text, c_btn = st.columns([2, 6, 1.3])
            with c_meta:
                st.markdown(
                    f"<span style='color:{color};font-weight:700;'>{seg.speaker}</span><br>"
                    f"<span style='font-family:monospace;font-size:0.85rem;'>"
                    f"{format_timestamp(seg.start)} - {format_timestamp(seg.end)}</span>",
                    unsafe_allow_html=True,
                )
            with c_text:
                st.write(seg.text)
            with c_btn:
                if st.button("Play", key=f"s5_play_{idx}"):
                    st.session_state[play_key] = (seg.start, seg.end)

        if play_key in st.session_state:
            s_t, e_t = st.session_state[play_key]
            st.caption(f"Playing segment {format_timestamp(s_t)} – {format_timestamp(e_t)}")
            st.audio(slice_audio_to_wav_bytes(project.audio_metadata.filepath, s_t, e_t), format="audio/wav")

        if len(combined_segs) > 50:
            st.info(f"Showing first 50 of {len(combined_segs)} segments. Open Step 6 to view and edit all segments.")

        with st.expander("Separate Raw Outputs (Whisper vs NVIDIA NeMo)"):
            col_rw, col_rn = st.columns(2)
            with col_rw:
                st.markdown("**Raw Whisper Segments**")
                st.json((load_json(whisper_path) or [])[:15])
            with col_rn:
                st.markdown("**Raw NeMo Speaker Turns**")
                st.json((load_json(nemo_path) or [])[:20])

    return project
