"""Unit tests for overlap preservation, Ground Truth validation, storage separation, and exports."""

import json
from pathlib import Path

from src.config import REVIEW_VERIFIED, SPEAKER_1, SPEAKER_2, SPEAKER_UNASSIGNED
from src.correction import (
    add_segment,
    detect_overlapping_segments,
    mark_unintelligible,
    refresh_overlap_markers,
    validate_ground_truth_segments,
)
from src.models import (
    AudioMetadata,
    InspectionResult,
    PreprocessInfo,
    RouteDecision,
    TranscriptSegment,
)
from src.storage import (
    build_project_zip_bytes,
    check_project_completion,
    complete_and_save_project,
    create_new_project,
    ensure_project_dirs,
    import_external_ground_truth,
    load_ground_truth,
    load_project_state,
    parse_uploaded_ground_truth,
    save_corrected_segments,
    save_evaluation_result,
    save_ground_truth,
    save_model_outputs,
    save_project_state,
    segments_to_csv_str,
    segments_to_json_str,
    segments_to_rttm_str,
)


def test_overlapping_speech_is_preserved_not_forced_sequential():
    segs = [
        TranscriptSegment("s1", 12.40, 15.10, SPEAKER_1, "We scheduled the deployment for tomorrow morning."),
        TranscriptSegment("s2", 13.80, 16.20, SPEAKER_2, "Right, let us verify the checklist first."),
    ]
    overlaps = detect_overlapping_segments(segs)
    assert len(overlaps) == 1
    assert overlaps[0] == (0, 1, 13.80, 15.10)

    updated = refresh_overlap_markers(segs)
    assert updated[0].is_overlap is True
    assert updated[1].is_overlap is True
    # Timestamps remain strictly intact
    assert updated[0].start == 12.40 and updated[0].end == 15.10
    assert updated[1].start == 13.80 and updated[1].end == 16.20


def test_add_segment_and_mark_unintelligible():
    segs = add_segment([], 1.0, 3.0, SPEAKER_1, "hello")
    assert len(segs) == 1
    mark_unintelligible(segs[0])
    assert "[unintelligible]" in segs[0].text


def test_ground_truth_validation_catches_issues():
    segs = [
        TranscriptSegment("s1", 0.0, 2.0, SPEAKER_UNASSIGNED, "hello", REVIEW_VERIFIED),
        TranscriptSegment("s2", 2.0, 4.0, SPEAKER_2, "   ", REVIEW_VERIFIED),
    ]
    issues = validate_ground_truth_segments(segs, audio_duration_sec=10.0)
    assert len(issues) == 2

    # Verified segment with stale overlap_flagged should not block GT approval
    verified_ov = [
        TranscriptSegment("s3", 0.0, 2.0, SPEAKER_1, "hello", REVIEW_VERIFIED, is_overlap=True, overlap_flagged=True)
    ]
    assert validate_ground_truth_segments(verified_ov, audio_duration_sec=10.0) == []


def test_storage_separation_and_session_resume(tmp_path: Path):
    raw_audio = b"RIFFfakewavbytes"
    state, orig_path = create_new_project("meeting.wav", raw_audio, base_dir=tmp_path)
    dirs = ensure_project_dirs(state.project_id, base_dir=tmp_path)

    model_segs = [TranscriptSegment("m1", 0.0, 2.0, SPEAKER_1, "raw output")]
    corr_segs = [TranscriptSegment("m1", 0.0, 2.0, SPEAKER_1, "corrected output", REVIEW_VERIFIED)]
    gt_segs = [TranscriptSegment("m1", 0.0, 2.0, SPEAKER_1, "verified gt", REVIEW_VERIFIED)]

    save_model_outputs(state.project_id, [{"start": 0.0, "end": 2.0, "text": "raw output"}], [], model_segs, base_dir=tmp_path)
    save_corrected_segments(state.project_id, corr_segs, base_dir=tmp_path)
    save_ground_truth(state.project_id, gt_segs, base_dir=tmp_path)

    assert orig_path.read_bytes() == raw_audio
    assert (dirs["model_output"] / "whisper_segments.json").exists()
    assert (dirs["model_output"] / "nemo_turns.json").exists()
    assert (dirs["corrected"] / "corrected_transcript.json").exists()
    assert (dirs["ground_truth"] / "ground_truth.json").exists()

    resumed_state = load_project_state(state.project_id, base_dir=tmp_path)
    assert resumed_state is not None
    assert resumed_state.project_id == state.project_id

    loaded_gt = load_ground_truth(state.project_id, base_dir=tmp_path)
    assert loaded_gt[0].text == "verified gt"

    exported = json.loads(segments_to_json_str(gt_segs))
    assert set(["segment_id", "start", "end", "speaker", "text", "review_status"]).issubset(exported[0].keys())
    csv_out = segments_to_csv_str(gt_segs)
    assert "segment_id,start,end,speaker,text,review_status" in csv_out


def test_parse_uploaded_ground_truth_json_csv_and_audacity_txt():
    # JSON upload with raw SPEAKER_00 / SPEAKER_01 labels
    raw_json = json.dumps([
        {"start": 0.5, "end": 2.1, "speaker": "SPEAKER_00", "text": "Hello there."},
        {"start": 2.0, "end": 3.5, "speaker": "SPEAKER_01", "text": "Hi!"},
    ]).encode("utf-8")
    segs_j = parse_uploaded_ground_truth("gt.json", raw_json)
    assert len(segs_j) == 2
    assert segs_j[0].speaker == SPEAKER_1 and segs_j[1].speaker == SPEAKER_2

    # CSV upload
    raw_csv = b"start,end,speaker,text\n1.0,2.5,Speaker 1,First line\n2.6,4.0,Speaker 2,Second line\n"
    segs_c = parse_uploaded_ground_truth("gt.csv", raw_csv)
    assert len(segs_c) == 2
    assert segs_c[1].text == "Second line"

    # Audacity label track .txt upload
    raw_txt = b"12.40\t15.10\tSpeaker 1: We scheduled deployment.\n13.80\t16.20\tSpeaker 2 | Let us verify first.\n"
    segs_t = parse_uploaded_ground_truth("labels.txt", raw_txt)
    assert len(segs_t) == 2
    assert segs_t[0].speaker == SPEAKER_1 and segs_t[0].text == "We scheduled deployment."
    assert segs_t[1].speaker == SPEAKER_2 and segs_t[1].text == "Let us verify first."

    # External JSON wrapper with speaker_id / role instead of speaker
    raw_ext = json.dumps({
        "file_name": "call.wav",
        "segments": [
            {"start": 1.0, "end": 2.0, "role": "customer", "speaker_id": "spk_a", "text": "Hi"},
            {"start": 2.5, "end": 3.5, "role": "agent", "speaker_id": "spk_b", "text": "Hello"},
        ],
    }).encode("utf-8")
    segs_e = parse_uploaded_ground_truth("ext.json", raw_ext)
    assert segs_e[0].speaker == SPEAKER_1 and segs_e[1].speaker == SPEAKER_2

    # RTTM roundtrip upload/export
    rttm_str = segments_to_rttm_str(segs_j, uri="demo_call")
    assert "SPEAKER demo_call 1 0.500 1.600 <NA> <NA> Speaker_1 <NA> <NA>" in rttm_str
    segs_r = parse_uploaded_ground_truth("gt.rttm", rttm_str.encode("utf-8"))
    assert len(segs_r) == 2
    assert segs_r[0].speaker == SPEAKER_1 and segs_r[1].speaker == SPEAKER_2
    assert segs_r[0].notes == "rttm"


def test_external_gt_source_and_project_completion_archive(tmp_path: Path):
    import io
    import zipfile
    import pytest

    raw_audio = b"RIFFfakewavbytes"
    state, orig_path = create_new_project("call_test.wav", raw_audio, base_dir=tmp_path)
    state.audio_metadata = AudioMetadata(
        filename="call_test.wav",
        filepath=str(orig_path),
        duration_sec=10.0,
        sample_rate=16000,
        channels=1,
        format_name="WAV",
        file_size_bytes=len(raw_audio),
    )

    # Not ready yet — missing inspection, route, preprocess, model_output, GT, evaluation
    ready, missing = check_project_completion(state, base_dir=tmp_path)
    assert ready is False and len(missing) >= 6
    with pytest.raises(ValueError):
        complete_and_save_project(state, base_dir=tmp_path)

    # Populate Steps 2, 3, 4, 5
    state.inspection = InspectionResult(
        duration_sec=10.0,
        sample_rate=16000,
        channels=1,
        rms_dbfs=-20.0,
        peak_dbfs=-3.0,
        clipping_samples=0,
        clipping_ratio=0.0,
        estimated_snr_db=25.0,
        dynamic_range_db=30.0,
        spectral_flatness=0.1,
        leading_silence_sec=0.2,
        trailing_silence_sec=0.2,
        vad_available=True,
    )
    state.route_decision = RouteDecision(
        recommended_route="Original",
        selected_route="Original",
        explanation="Clean audio",
        approved=True,
    )
    state.preprocess_info = PreprocessInfo(
        source_audio_path=str(orig_path),
        processed_wav_path=str(orig_path),
        sample_rate=16000,
        channels_original=1,
        stereo_mode="mono",
    )
    save_model_outputs(
        state.project_id,
        [{"start": 0.5, "end": 2.0, "text": "Hello"}],
        [{"start": 0.5, "end": 2.0, "speaker": "SPEAKER_00"}],
        [TranscriptSegment("m1", 0.5, 2.0, SPEAKER_1, "Hello")],
        base_dir=tmp_path,
    )

    # Import external GT and approve directly
    ext_csv = b"start,end,speaker,text\n0.5,2.0,Speaker 1,Hello\n2.2,4.0,Speaker 2,Hi there\n"
    cleaned, saved_src = import_external_ground_truth(
        state, "external_gt.csv", ext_csv, approve_directly=True, base_dir=tmp_path
    )
    assert saved_src.exists() and saved_src.name == "uploaded_external_gt.csv"
    assert state.gt_approved is True and state.external_gt_source == "external_gt.csv"
    assert len(cleaned) == 2

    # Save Step 8 evaluation
    save_evaluation_result(state.project_id, {"cpwer_percent": 0.0}, base_dir=tmp_path)
    save_project_state(state, base_dir=tmp_path)

    # Now project completion unlocks and builds manifest + ZIP archive
    ready, missing = check_project_completion(state, base_dir=tmp_path)
    assert ready is True and missing == []

    manifest_path = complete_and_save_project(state, base_dir=tmp_path)
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["external_gt_source"] == "external_gt.csv"
    assert "uploaded_external_gt.csv" in [f["name"] for f in manifest["stored_files"]["ground_truth"]]

    zip_bytes = build_project_zip_bytes(state.project_id, base_dir=tmp_path)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
    assert f"{state.project_id}/original/call_test.wav" in names
    assert f"{state.project_id}/processed/inspection_report.json" in names
    assert f"{state.project_id}/model_output/combined_segments.json" in names
    assert f"{state.project_id}/ground_truth/uploaded_external_gt.csv" in names
    assert f"{state.project_id}/ground_truth/ground_truth.json" in names
    assert f"{state.project_id}/evaluation/cpwer_evaluation.json" in names
    assert f"{state.project_id}/project_manifest.json" in names
