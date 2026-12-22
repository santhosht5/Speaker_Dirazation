"""Step 6 UI: cpWER-Focused Audio Review & Ground Truth Correction (Audacity-inspired)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.audio_utils import format_timestamp, slice_audio_to_wav_bytes
from src.config import (
    REVIEW_NEEDS_REVIEW,
    REVIEW_PENDING,
    REVIEW_STATUS_OPTIONS,
    REVIEW_VERIFIED,
    SPEAKER_1,
    SPEAKER_2,
    SPEAKER_COLORS,
    SPEAKER_OPTIONS,
    SPEAKER_UNASSIGNED,
    STATUS_COMPLETED,
    STATUS_NEEDS_REVIEW,
)
from src.correction import (
    add_segment,
    count_review_summary,
    delete_segment,
    detect_overlapping_segments,
    estimate_split_timestamp,
    mark_unintelligible,
    merge_segments,
    refresh_overlap_markers,
    sort_segments,
    split_segment,
)
from src.diarization import suggest_speakers_for_interval
from src.models import ProjectState, TranscriptSegment
from src.storage import (
    ensure_project_dirs,
    load_corrected_segments,
    load_json,
    save_corrected_segments,
    save_project_state,
)
from src.ui.components import render_audacity_timeline_player, render_step_header


def _sync_segment_widgets(seg: TranscriptSegment) -> None:
    """Keep Streamlit widget state aligned after button actions or programmatic updates."""
    st.session_state[f"start_{seg.segment_id}"] = float(seg.start)
    st.session_state[f"end_{seg.segment_id}"] = max(float(seg.start) + 0.05, float(seg.end))
    st.session_state[f"spk_{seg.segment_id}"] = (
        seg.speaker if seg.speaker in SPEAKER_OPTIONS else SPEAKER_UNASSIGNED
    )
    st.session_state[f"stat_{seg.segment_id}"] = (
        seg.review_status if seg.review_status in REVIEW_STATUS_OPTIONS else REVIEW_PENDING
    )
    st.session_state[f"txt_{seg.segment_id}"] = seg.text


def _persist_segments(project: ProjectState, segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    cleaned = refresh_overlap_markers(sort_segments(segments))
    st.session_state["segments"] = cleaned
    save_corrected_segments(project.project_id, cleaned)
    summary = count_review_summary(cleaned)
    if (
        summary["total"] > 0
        and summary["pending"] == 0
        and summary["unassigned_speaker"] == 0
        and summary["flagged_overlaps"] == 0
    ):
        project.step_statuses["step6"] = STATUS_COMPLETED
    elif summary["total"] > 0:
        project.step_statuses["step6"] = STATUS_NEEDS_REVIEW
    save_project_state(project)
    return cleaned


def render_step6(project: ProjectState | None) -> ProjectState | None:
    if not project or not project.audio_metadata:
        st.info("Please complete **Step 1 – Upload Audio** first.")
        return project

    render_step_header(
        "Step 6 – Audio Review & Transcript Correction",
        project.step_statuses["step6"],
        "Listen to the original audio, fix missing or wrong words, assign Speaker 1 / Speaker 2, split mixed speech, and keep overlaps separate for cpWER.",
    )

    # Load segments into session state if not yet loaded for this project
    if st.session_state.get("segments_project_id") != project.project_id:
        loaded = load_corrected_segments(project.project_id)
        cleaned_loaded = refresh_overlap_markers(sort_segments(loaded))
        st.session_state["segments"] = cleaned_loaded
        st.session_state["segments_project_id"] = project.project_id
        st.session_state["step6_resync_widgets"] = True

    segments: list[TranscriptSegment] = st.session_state.get("segments", [])
    # Sync widget keys BEFORE instantiating any widgets on this rerun
    if st.session_state.pop("step6_resync_widgets", False):
        for s in segments:
            _sync_segment_widgets(s)
    dirs = ensure_project_dirs(project.project_id)
    nemo_turns = load_json(dirs["model_output"] / "nemo_turns.json") or []

    # Original audio is default and recommended for Ground Truth accuracy
    orig_path = project.audio_metadata.filepath
    proc_path = (
        project.preprocess_info.processed_wav_path
        if project.preprocess_info and Path(project.preprocess_info.processed_wav_path).exists()
        else None
    )
    audio_choice = st.radio(
        "Player Audio Source",
        options=(
            ["Original Audio (Recommended for accuracy)", "Pre-processed Audio"]
            if proc_path
            else ["Original Audio (Recommended for accuracy)"]
        ),
        horizontal=True,
    )
    active_audio = proc_path if (proc_path and audio_choice.startswith("Pre-processed")) else orig_path

    focus = st.session_state.get("step6_focus")
    focus_start = focus[0] if focus else None
    focus_end = focus[1] if focus else None
    autoplay = bool(focus[2]) if focus else False

    col_player, col_guide = st.columns([3.0, 1.35])
    with col_player:
        render_audacity_timeline_player(
            audio_path=active_audio,
            segments=segments,
            focus_start=focus_start,
            focus_end=focus_end,
            autoplay_focus=autoplay,
        )
        if focus:
            st.caption(f"Focused clip: `{format_timestamp(focus[0])} → {format_timestamp(focus[1])}`")
            st.audio(slice_audio_to_wav_bytes(active_audio, focus[0], focus[1]), format="audio/wav")

    with col_guide:
        with st.container(border=True):
            st.markdown("#### Quick Correction Guide (cpWER)")
            st.markdown(
                """
1. **Listen:** Use **Play / Pause**, **↻ Replay**, or click a speaker block on the timeline.
2. **Fix & Add Words:** Type missing or corrected words directly in the text box. Use **Mark `[unintelligible]`** if unclear.
3. **Fix Speaker:** Choose `Speaker 1` or `Speaker 2` from the **Speaker** dropdown.
4. **Split Mixed Speech:** Click **Split** if two speakers are in one segment (check *overlap* if simultaneous).
5. **Missing Sentence:** Use **+ Add a Missing Segment** for missed turns or short replies (*"yeah"*, *"okay"*).
6. **Verify:** Click **Mark Verified**, then approve Ground Truth in **Step 7**.
                """.strip()
            )

    # Summary bar
    summary = count_review_summary(segments)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Segments", summary["total"])
    m2.metric("Verified", summary["verified"])
    m3.metric("Pending Review", summary["pending"])
    m4.metric("Modified", summary["modified"])
    m5.metric("Overlapping Segments", summary["overlaps"])

    # Overlapping Speech Dedicated Section
    overlaps = detect_overlapping_segments(segments)
    if overlaps:
        with st.expander(
            f"Overlapping Speech Detected ({len(overlaps)} overlap region(s)) — Kept as Separate Speaker Segments",
            expanded=True,
        ):
            st.caption(
                "Overlapping speech stays as separate simultaneous segments (never merged into one speaker)."
            )
            if any(s.overlap_flagged for s in segments):
                if st.button("Clear All Overlap Flags (Overlaps Reviewed)", key="clear_all_ov_flags"):
                    for s in segments:
                        s.overlap_flagged = False
                    _persist_segments(project, segments)
                    st.session_state["step6_resync_widgets"] = True
                    st.rerun()
            for ov_idx, (i, j, ov_s, ov_e) in enumerate(overlaps):
                seg_a = segments[i]
                seg_b = segments[j]
                c_info, c_play, c_flag = st.columns([5, 1.5, 1.8])
                with c_info:
                    st.markdown(
                        f"**Overlap {ov_idx + 1}** (`{format_timestamp(ov_s)} – {format_timestamp(ov_e)}`): "
                        f"**{seg_a.speaker}** *\"{seg_a.text[:45]}\"* ∩ "
                        f"**{seg_b.speaker}** *\"{seg_b.text[:45]}\"*"
                    )
                with c_play:
                    if st.button("Listen Overlap", key=f"play_ov_{ov_idx}"):
                        pad_s = max(0.0, ov_s - 0.3)
                        pad_e = ov_e + 0.3
                        st.session_state["step6_focus"] = (pad_s, pad_e, True)
                        st.rerun()
                with c_flag:
                    flagged = seg_a.overlap_flagged or seg_b.overlap_flagged
                    label = "Clear Flag" if flagged else "Flag for Review"
                    if st.button(label, key=f"flag_ov_{ov_idx}"):
                        seg_a.overlap_flagged = not flagged
                        seg_b.overlap_flagged = not flagged
                        if seg_a.overlap_flagged:
                            seg_a.review_status = REVIEW_NEEDS_REVIEW
                            seg_b.review_status = REVIEW_NEEDS_REVIEW
                        _persist_segments(project, segments)
                        st.session_state["step6_resync_widgets"] = True
                        st.rerun()

    # Toolbar: Filter + Jump
    t1, t2, t3 = st.columns([2, 2, 1.5])
    with t1:
        filter_mode = st.selectbox(
            "Filter segments",
            options=[
                "All Segments",
                "Pending / Needs Review",
                "Modified Only",
                "Speaker 1 Only",
                "Speaker 2 Only",
                "Unassigned Speaker",
                "Overlapping Only",
            ],
        )
    with t2:
        jump_sec = st.number_input(
            "Navigate to timestamp (seconds)",
            min_value=0.0,
            max_value=max(1.0, float(project.audio_metadata.duration_sec)),
            value=0.0,
            step=1.0,
        )
    with t3:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        if st.button("Jump & Play", use_container_width=True):
            st.session_state["step6_focus"] = (float(jump_sec), float(jump_sec) + 5.0, True)
            st.rerun()

    with st.expander("+ Add a Missing Segment"):
        with st.form("add_segment_form", clear_on_submit=True):
            default_t = round(float(segments[-1].end), 2) if segments else 0.0
            a1, a2, a3 = st.columns(3)
            new_spk = a1.selectbox("Speaker", options=SPEAKER_OPTIONS)
            new_start = a2.number_input("Start (s, optional)", min_value=0.0, value=default_t, step=0.2, format="%.2f")
            new_end = a3.number_input("End (s, optional)", min_value=0.1, value=round(default_t + 2.0, 2), step=0.2, format="%.2f")
            new_txt = st.text_input("Spoken text (or leave blank and mark [unintelligible])")
            if st.form_submit_button("Add Segment", type="primary"):
                updated = add_segment(segments, new_start, new_end, new_spk, new_txt)
                _persist_segments(project, updated)
                st.session_state["step6_resync_widgets"] = True
                st.success("Added new segment.")
                st.rerun()

    # Filter view
    filtered_indices: list[int] = []
    for idx, seg in enumerate(segments):
        if filter_mode == "Pending / Needs Review" and seg.review_status not in (REVIEW_PENDING, REVIEW_NEEDS_REVIEW):
            continue
        if filter_mode == "Modified Only" and not seg.is_modified:
            continue
        if filter_mode == "Speaker 1 Only" and seg.speaker != SPEAKER_1:
            continue
        if filter_mode == "Speaker 2 Only" and seg.speaker != SPEAKER_2:
            continue
        if filter_mode == "Unassigned Speaker" and seg.speaker != SPEAKER_UNASSIGNED:
            continue
        if filter_mode == "Overlapping Only" and not seg.is_overlap:
            continue
        filtered_indices.append(idx)

    st.markdown(f"#### Transcript Segments ({len(filtered_indices)} shown of {len(segments)})")

    if not filtered_indices:
        st.info("No segments match the current filter. Use '+ Add a Missing Segment' or run Step 5 first.")
    else:
        page_size = 20
        total_pages = max(1, (len(filtered_indices) + page_size - 1) // page_size)
        page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1) if total_pages > 1 else 1
        start_i = (page - 1) * page_size
        page_indices = filtered_indices[start_i : start_i + page_size]

        for idx in page_indices:
            seg = segments[idx]
            spk_color = SPEAKER_COLORS.get(seg.speaker, "#6B7280")
            badges: list[str] = []
            if seg.is_modified:
                badges.append("<span style='color:#2563EB;font-weight:700;'>MODIFIED</span>")
            if seg.review_status == REVIEW_VERIFIED:
                badges.append("<span style='color:#15803D;font-weight:700;'>VERIFIED</span>")
            else:
                badges.append("<span style='color:#B45309;font-weight:700;'>UNVERIFIED</span>")
            if seg.is_overlap:
                badges.append("<span style='color:#7C3AED;font-weight:700;'>OVERLAP</span>")
            if seg.overlap_flagged:
                badges.append("<span style='color:#B45309;font-weight:700;'>FLAGGED</span>")

            badge_str = (" | " + " | ".join(badges)) if badges else ""

            with st.container(border=True):
                h_left, h_right = st.columns([5, 1.5])
                with h_left:
                    st.markdown(
                        f"<span style='border-left:5px solid {spk_color};padding-left:8px;font-weight:700;'>"
                        f"#{idx + 1} · {seg.speaker}</span> "
                        f"<span style='font-family:monospace;color:#64748B;'>"
                        f"[{format_timestamp(seg.start)} → {format_timestamp(seg.end)}]</span>"
                        f"{badge_str}",
                        unsafe_allow_html=True,
                    )
                with h_right:
                    if st.button("▶ Play Clip", key=f"play_{seg.segment_id}", use_container_width=True):
                        st.session_state["step6_focus"] = (seg.start, seg.end, True)
                        st.rerun()

                # Diarization suggestions if NeMo detected multiple or differing speakers here
                if nemo_turns:
                    sugg = suggest_speakers_for_interval(seg.start, seg.end, nemo_turns)
                    sugg_speakers = {s["speaker"] for s in sugg}
                    if len(sugg_speakers) > 1 or (sugg_speakers and seg.speaker not in sugg_speakers):
                        sugg_desc = ", ".join(
                            f"{s['speaker']} ({s['start']:.2f}–{s['end']:.2f}s)" for s in sugg[:3]
                        )
                        st.caption(f"Speaker suggestion (confirm manually): {sugg_desc}")

                # Primary cpWER editing: Speaker, Status, and supporting Start/End timestamps
                c_spk, c_stat, c_s, c_e = st.columns([2.0, 1.8, 1.2, 1.2])
                spk_idx = SPEAKER_OPTIONS.index(seg.speaker) if seg.speaker in SPEAKER_OPTIONS else 2
                new_spk = c_spk.selectbox(
                    "Speaker",
                    options=SPEAKER_OPTIONS,
                    index=spk_idx,
                    key=f"spk_{seg.segment_id}",
                )
                stat_idx = REVIEW_STATUS_OPTIONS.index(seg.review_status) if seg.review_status in REVIEW_STATUS_OPTIONS else 0
                new_stat = c_stat.selectbox(
                    "Review Status",
                    options=REVIEW_STATUS_OPTIONS,
                    index=stat_idx,
                    key=f"stat_{seg.segment_id}",
                )
                new_s = c_s.number_input(
                    "Start (s)",
                    min_value=0.0,
                    value=float(seg.start),
                    step=0.1,
                    format="%.2f",
                    key=f"start_{seg.segment_id}",
                )
                new_e = c_e.number_input(
                    "End (s)",
                    min_value=0.05,
                    value=max(float(seg.start) + 0.05, float(seg.end)),
                    step=0.1,
                    format="%.2f",
                    key=f"end_{seg.segment_id}",
                )

                new_text = st.text_area(
                    "Transcript Text",
                    value=seg.text,
                    height=68,
                    key=f"txt_{seg.segment_id}",
                    label_visibility="collapsed",
                )
                if seg.baseline_text and seg.baseline_text.strip() != seg.text.strip():
                    st.caption(f"Original model text: *\"{seg.baseline_text}\"*")

                # Clean single-row actions prioritizing cpWER tasks
                b1, b2, b3, b4, b5 = st.columns([1.2, 1.3, 1.4, 1.2, 0.9])
                clicked_split_toggle = b1.button("✂ Split", key=f"split_btn_{seg.segment_id}", use_container_width=True)
                clicked_verify = b2.button("Mark Verified", key=f"ver_{seg.segment_id}", use_container_width=True)
                clicked_unintel = b3.button("Mark [unintelligible]", key=f"unin_{seg.segment_id}", use_container_width=True)
                ov_btn_label = "Unflag Overlap" if seg.overlap_flagged else "Flag Overlap"
                clicked_flag = b4.button(ov_btn_label, key=f"ovf_{seg.segment_id}", use_container_width=True)
                clicked_delete = b5.button("Delete", key=f"del_{seg.segment_id}", use_container_width=True)

                if clicked_delete:
                    updated = delete_segment(segments, seg.segment_id)
                    _persist_segments(project, updated)
                    st.rerun()

                if clicked_split_toggle:
                    cur_split = st.session_state.get("step6_split_seg_id")
                    st.session_state["step6_split_seg_id"] = None if cur_split == seg.segment_id else seg.segment_id
                    st.rerun()

                time_changed = abs(new_s - seg.start) > 1e-4 or abs(new_e - seg.end) > 1e-4
                other_changed = new_spk != seg.speaker or new_stat != seg.review_status or new_text != seg.text
                changed = time_changed or other_changed

                if changed or clicked_verify or clicked_unintel or clicked_flag:
                    seg.start = round(float(new_s), 3)
                    seg.end = round(max(float(new_s) + 0.05, float(new_e)), 3)
                    seg.speaker = new_spk
                    seg.review_status = new_stat
                    seg.text = new_text
                    if time_changed:
                        seg.timestamp_source = "manual"
                    if changed:
                        seg.is_modified = True

                    if clicked_verify or new_stat == REVIEW_VERIFIED:
                        seg.review_status = REVIEW_VERIFIED
                        seg.overlap_flagged = False
                    if clicked_unintel:
                        mark_unintelligible(seg)
                        seg.is_modified = True
                    if clicked_flag:
                        seg.overlap_flagged = not seg.overlap_flagged
                        seg.is_modified = True
                        if seg.overlap_flagged:
                            seg.review_status = REVIEW_NEEDS_REVIEW

                    _persist_segments(project, segments)
                    st.session_state["step6_resync_widgets"] = True
                    st.rerun()

                # Inline Split Mixed-Speaker Segment Panel
                if st.session_state.get("step6_split_seg_id") == seg.segment_id:
                    with st.container(border=True):
                        st.markdown("**Split Mixed-Speaker Segment**")
                        tokens = seg.text.split()
                        if len(tokens) >= 2:
                            split_opts = ["(Custom text split below)"] + [
                                f"After word {wi + 1}: \"{' '.join(tokens[: wi + 1])} | {' '.join(tokens[wi + 1 :])}\""
                                for wi in range(len(tokens) - 1)
                            ]
                            chosen_split_idx = st.selectbox(
                                "Quick split point",
                                options=list(range(len(split_opts))),
                                format_func=lambda k: split_opts[k],
                                key=f"split_word_{seg.segment_id}",
                            )
                        else:
                            chosen_split_idx = 0

                        default_p1 = " ".join(tokens[:chosen_split_idx]) if chosen_split_idx > 0 else seg.text
                        default_p2 = " ".join(tokens[chosen_split_idx:]) if chosen_split_idx > 0 else ""

                        sp_col1, sp_col2 = st.columns(2)
                        with sp_col1:
                            p1_text = st.text_area(
                                "First speaker words",
                                value=default_p1,
                                height=65,
                                key=f"sp1_txt_{seg.segment_id}_{chosen_split_idx}",
                            )
                            p1_spk = st.selectbox(
                                "First speaker",
                                options=SPEAKER_OPTIONS,
                                index=SPEAKER_OPTIONS.index(seg.speaker) if seg.speaker in SPEAKER_OPTIONS else 0,
                                key=f"sp1_spk_{seg.segment_id}",
                            )
                        with sp_col2:
                            p2_text = st.text_area(
                                "Second speaker words",
                                value=default_p2,
                                height=65,
                                key=f"sp2_txt_{seg.segment_id}_{chosen_split_idx}",
                            )
                            other_spk_default = 1 if seg.speaker == SPEAKER_1 else 0
                            p2_spk = st.selectbox(
                                "Second speaker",
                                options=SPEAKER_OPTIONS,
                                index=other_spk_default,
                                key=f"sp2_spk_{seg.segment_id}",
                            )

                        is_simul = st.checkbox(
                            "Speakers overlap (simultaneous speech — keep overlapping times)",
                            value=False,
                            key=f"sp_ov_{seg.segment_id}",
                        )
                        est_mid = estimate_split_timestamp(seg, p1_text, p2_text)
                        p1_s = float(seg.start)
                        p1_e = float(seg.end) if is_simul else float(est_mid)
                        p2_s = float(seg.start) if is_simul else float(est_mid)
                        p2_e = float(seg.end)

                        if st.checkbox("Adjust split timestamps manually (optional)", value=False, key=f"sp_ts_{seg.segment_id}"):
                            t_c1, t_c2, t_c3, t_c4 = st.columns(4)
                            p1_s = t_c1.number_input("Part 1 Start", min_value=0.0, value=p1_s, step=0.05, format="%.2f", key=f"sp1_s_{seg.segment_id}")
                            p1_e = t_c2.number_input("Part 1 End", min_value=0.05, value=p1_e, step=0.05, format="%.2f", key=f"sp1_e_{seg.segment_id}_{is_simul}_{chosen_split_idx}")
                            p2_s = t_c3.number_input("Part 2 Start", min_value=0.0, value=p2_s, step=0.05, format="%.2f", key=f"sp2_s_{seg.segment_id}_{is_simul}_{chosen_split_idx}")
                            p2_e = t_c4.number_input("Part 2 End", min_value=0.05, value=p2_e, step=0.05, format="%.2f", key=f"sp2_e_{seg.segment_id}")

                        sb1, sb2 = st.columns(2)
                        do_split = sb1.button("Confirm Split", type="primary", key=f"do_sp_{seg.segment_id}", use_container_width=True)
                        do_cancel_split = sb2.button("Cancel", key=f"cancel_sp_{seg.segment_id}", use_container_width=True)

                        if do_cancel_split:
                            st.session_state["step6_split_seg_id"] = None
                            st.rerun()

                        if do_split:
                            if not p1_text.strip() or not p2_text.strip():
                                st.error("Enter words for both Part 1 and Part 2 before splitting.")
                            else:
                                updated = split_segment(
                                    segments,
                                    seg.segment_id,
                                    part1_text=p1_text,
                                    part1_speaker=p1_spk,
                                    part2_text=p2_text,
                                    part2_speaker=p2_spk,
                                    part1_start=p1_s,
                                    part1_end=p1_e,
                                    part2_start=p2_s,
                                    part2_end=p2_e,
                                    allow_overlap=is_simul,
                                )
                                _persist_segments(project, updated)
                                st.session_state["step6_resync_widgets"] = True
                                st.session_state["step6_split_seg_id"] = None
                                st.rerun()

                # Merge with next same-speaker segment if adjacent
                next_seg = segments[idx + 1] if idx + 1 < len(segments) else None
                if next_seg is not None and next_seg.speaker == seg.speaker:
                    if st.button(
                        "⊕ Merge with Next Segment",
                        key=f"merge_{seg.segment_id}",
                        help="Merge this segment with the next segment of the same speaker.",
                    ):
                        updated = merge_segments(segments, seg.segment_id, next_seg.segment_id)
                        _persist_segments(project, updated)
                        st.session_state["step6_resync_widgets"] = True
                        st.rerun()

    st.divider()
    sc1, sc2 = st.columns(2)
    if sc1.button("Save All Corrections Now", type="primary", use_container_width=True):
        _persist_segments(project, segments)
        st.success(f"Saved {len(segments)} segments to `{dirs['corrected'] / 'corrected_transcript.json'}`.")
    if sc2.button("Mark All Remaining as Verified", use_container_width=True):
        for s in segments:
            if s.speaker in (SPEAKER_1, SPEAKER_2) and s.text.strip():
                if s.review_status in (REVIEW_PENDING, REVIEW_NEEDS_REVIEW):
                    s.review_status = REVIEW_VERIFIED
                s.overlap_flagged = False
        _persist_segments(project, segments)
        st.session_state["step6_resync_widgets"] = True
        st.rerun()

    return project
