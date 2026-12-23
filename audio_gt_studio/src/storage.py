"""Project storage, session persistence, and JSON/CSV export helpers.

Strictly separates original, processed, model_output, corrected, ground_truth,
and evaluation directories so original recordings and model baselines are never overwritten.
"""

from __future__ import annotations

import csv
import io
import json
import re
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import (
    PROJECTS_DIR,
    REVIEW_PENDING,
    REVIEW_VERIFIED,
    SPEAKER_1,
    SPEAKER_2,
    SPEAKER_UNASSIGNED,
    STATUS_COMPLETED,
    STATUS_NEEDS_REVIEW,
)
from src.correction import refresh_overlap_markers, sort_segments, validate_ground_truth_segments
from src.models import ProjectState, TranscriptSegment

SUBDIRS = (
    "original",
    "processed",
    "model_output",
    "corrected",
    "ground_truth",
    "evaluation",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return slug[:48] or "recording"


def get_project_dir(project_id: str, base_dir: Path | None = None) -> Path:
    root = base_dir if base_dir is not None else PROJECTS_DIR
    return root / project_id


def ensure_project_dirs(project_id: str, base_dir: Path | None = None) -> dict[str, Path]:
    pdir = get_project_dir(project_id, base_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {"root": pdir}
    for sub in SUBDIRS:
        sub_path = pdir / sub
        sub_path.mkdir(parents=True, exist_ok=True)
        paths[sub] = sub_path
    return paths


def create_new_project(
    filename: str,
    raw_bytes: bytes,
    base_dir: Path | None = None,
) -> tuple[ProjectState, Path]:
    """Create a brand-new project and save the untouched original audio bytes."""
    stem = sanitize_slug(Path(filename).stem)
    short_uid = uuid.uuid4().hex[:8]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project_id = f"{stem}_{timestamp}_{short_uid}"

    dirs = ensure_project_dirs(project_id, base_dir)
    safe_filename = Path(filename).name
    original_path = dirs["original"] / safe_filename
    original_path.write_bytes(raw_bytes)

    now = utc_now_iso()
    state = ProjectState(
        project_id=project_id,
        project_name=Path(filename).stem,
        created_at=now,
        updated_at=now,
    )
    save_project_state(state, base_dir)
    return state, original_path


def save_project_state(state: ProjectState, base_dir: Path | None = None) -> Path:
    dirs = ensure_project_dirs(state.project_id, base_dir)
    state.updated_at = utc_now_iso()
    project_json = dirs["root"] / "project.json"
    project_json.write_text(
        json.dumps(state.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return project_json


def load_project_state(project_id: str, base_dir: Path | None = None) -> ProjectState | None:
    pdir = get_project_dir(project_id, base_dir)
    project_json = pdir / "project.json"
    if not project_json.exists():
        return None
    data = json.loads(project_json.read_text(encoding="utf-8"))
    return ProjectState.from_dict(data)


def list_projects(base_dir: Path | None = None) -> list[ProjectState]:
    root = base_dir if base_dir is not None else PROJECTS_DIR
    if not root.exists():
        return []
    projects: list[ProjectState] = []
    for child in sorted(root.iterdir(), reverse=True):
        if child.is_dir():
            state = load_project_state(child.name, base_dir)
            if state is not None:
                projects.append(state)
    projects.sort(key=lambda p: p.updated_at, reverse=True)
    return projects


def save_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_segments_json(path: Path, segments: list[TranscriptSegment]) -> Path:
    return save_json(path, [seg.to_dict() for seg in segments])


def load_segments_json(path: Path) -> list[TranscriptSegment]:
    data = load_json(path)
    if not data:
        return []
    return [TranscriptSegment.from_dict(item) for item in data]


def segments_to_json_str(segments: list[TranscriptSegment]) -> str:
    return json.dumps([seg.to_dict() for seg in segments], indent=2, ensure_ascii=False)


def segments_to_csv_str(segments: list[TranscriptSegment]) -> str:
    buffer = io.StringIO()
    fieldnames = [
        "segment_id",
        "start",
        "end",
        "speaker",
        "text",
        "review_status",
        "is_overlap",
        "overlap_flagged",
        "notes",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for seg in segments:
        row = seg.to_dict()
        writer.writerow({k: row.get(k, "") for k in fieldnames})
    return buffer.getvalue()


def save_model_outputs(
    project_id: str,
    whisper_segments: list[dict[str, Any]],
    nemo_turns: list[dict[str, Any]],
    combined_segments: list[TranscriptSegment],
    base_dir: Path | None = None,
) -> dict[str, Path]:
    """Keep Whisper, NeMo, and aligned combined baseline separate internally."""
    dirs = ensure_project_dirs(project_id, base_dir)
    mo_dir = dirs["model_output"]
    whisper_path = save_json(mo_dir / "whisper_segments.json", whisper_segments)
    nemo_path = save_json(mo_dir / "nemo_turns.json", nemo_turns)
    combined_path = save_segments_json(mo_dir / "combined_segments.json", combined_segments)
    return {
        "whisper": whisper_path,
        "nemo": nemo_path,
        "combined": combined_path,
    }


def save_corrected_segments(
    project_id: str,
    segments: list[TranscriptSegment],
    base_dir: Path | None = None,
) -> tuple[Path, Path]:
    dirs = ensure_project_dirs(project_id, base_dir)
    json_path = save_segments_json(dirs["corrected"] / "corrected_transcript.json", segments)
    csv_path = dirs["corrected"] / "corrected_transcript.csv"
    csv_path.write_text(segments_to_csv_str(segments), encoding="utf-8")
    save_word_alignments(project_id, segments, base_dir=base_dir)
    return json_path, csv_path


def save_word_alignments(
    project_id: str,
    segments: list[TranscriptSegment],
    base_dir: Path | None = None,
) -> Path:
    """Persist word-level alignment metadata separately from sentence-level exports."""
    dirs = ensure_project_dirs(project_id, base_dir)
    payload = [
        {
            "segment_id": seg.segment_id,
            "start": round(float(seg.start), 3),
            "end": round(float(seg.end), 3),
            "speaker": seg.speaker,
            "timestamp_source": seg.timestamp_source,
            "words": list(seg.words),
        }
        for seg in segments
        if seg.words
    ]
    return save_json(dirs["corrected"] / "word_alignments.json", payload)


def load_word_alignments(
    project_id: str,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    dirs = ensure_project_dirs(project_id, base_dir)
    return list(load_json(dirs["corrected"] / "word_alignments.json") or [])


def load_corrected_segments(
    project_id: str,
    base_dir: Path | None = None,
) -> list[TranscriptSegment]:
    dirs = ensure_project_dirs(project_id, base_dir)
    corr_path = dirs["corrected"] / "corrected_transcript.json"
    if corr_path.exists():
        return load_segments_json(corr_path)
    combined_path = dirs["model_output"] / "combined_segments.json"
    if combined_path.exists():
        return load_segments_json(combined_path)
    return []


def segments_to_rttm_str(segments: list[TranscriptSegment], uri: str = "audio") -> str:
    """Serialize Ground Truth segments into standard NIST RTTM lines for DER/JER."""
    safe_uri = re.sub(r"\s+", "_", str(uri or "audio").strip()) or "audio"
    lines: list[str] = []
    for seg in segments:
        s = float(seg.start)
        e = float(seg.end)
        dur = round(e - s, 3)
        if dur <= 0:
            continue
        spk_lbl = re.sub(r"\s+", "_", str(seg.speaker or SPEAKER_UNASSIGNED).strip())
        lines.append(f"SPEAKER {safe_uri} 1 {s:.3f} {dur:.3f} <NA> <NA> {spk_lbl} <NA> <NA>")
    return ("\n".join(lines) + "\n") if lines else ""


def save_ground_truth(
    project_id: str,
    segments: list[TranscriptSegment],
    base_dir: Path | None = None,
) -> tuple[Path, Path]:
    dirs = ensure_project_dirs(project_id, base_dir)
    json_path = save_segments_json(dirs["ground_truth"] / "ground_truth.json", segments)
    csv_path = dirs["ground_truth"] / "ground_truth.csv"
    csv_path.write_text(segments_to_csv_str(segments), encoding="utf-8")
    rttm_path = dirs["ground_truth"] / "ground_truth.rttm"
    rttm_path.write_text(segments_to_rttm_str(segments, uri=project_id), encoding="utf-8")
    return json_path, csv_path


def load_ground_truth(
    project_id: str,
    base_dir: Path | None = None,
) -> list[TranscriptSegment]:
    dirs = ensure_project_dirs(project_id, base_dir)
    gt_path = dirs["ground_truth"] / "ground_truth.json"
    return load_segments_json(gt_path)


def _normalize_uploaded_speaker(raw_speaker: str | None) -> str:
    val = str(raw_speaker or "").strip()
    low = val.lower()
    if low in ("speaker 1", "speaker_1", "speaker_0", "speaker_00", "spk1", "s1", "1"):
        return SPEAKER_1
    if low in ("speaker 2", "speaker_2", "speaker_01", "spk2", "s2", "2"):
        return SPEAKER_2
    if val in (SPEAKER_1, SPEAKER_2, SPEAKER_UNASSIGNED):
        return val
    return SPEAKER_UNASSIGNED


def parse_uploaded_ground_truth(filename: str, raw_bytes: bytes) -> list[TranscriptSegment]:
    """Parse external Ground Truth from .json, .csv, or Audacity label .txt."""
    text_body = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text_body:
        raise ValueError("Uploaded file is empty.")

    ext = Path(filename).suffix.lower()
    segments: list[TranscriptSegment] = []

    if ext == ".json":
        payload = json.loads(text_body)
        if isinstance(payload, dict) and "segments" in payload:
            payload = payload["segments"]
        if not isinstance(payload, list):
            raise ValueError("JSON Ground Truth must be a list of segment objects.")
        raw_speaker_ids: list[str] = []
        for item in payload:
            if isinstance(item, dict) and not item.get("speaker"):
                fallback_id = str(item.get("speaker_id") or item.get("role") or "").strip()
                if fallback_id and fallback_id not in raw_speaker_ids:
                    raw_speaker_ids.append(fallback_id)
        dynamic_speaker_map: dict[str, str] = {}
        for idx_s, sid in enumerate(raw_speaker_ids):
            if idx_s == 0:
                dynamic_speaker_map[sid] = SPEAKER_1
            elif idx_s == 1:
                dynamic_speaker_map[sid] = SPEAKER_2
            else:
                dynamic_speaker_map[sid] = SPEAKER_UNASSIGNED

        for idx, item in enumerate(payload):
            if not isinstance(item, dict):
                continue
            start_t = float(item.get("start", 0.0))
            end_t = max(start_t + 0.05, float(item.get("end", start_t + 0.5)))
            raw_spk = item.get("speaker")
            if raw_spk:
                spk = _normalize_uploaded_speaker(raw_spk)
            else:
                fallback_id = str(item.get("speaker_id") or item.get("role") or "").strip()
                spk = dynamic_speaker_map.get(fallback_id, SPEAKER_UNASSIGNED)
            role_note = str(item.get("role") or "").strip()
            spk_id_note = str(item.get("speaker_id") or "").strip()
            default_note = f"{role_note} ({spk_id_note})".strip() if (role_note or spk_id_note) else ""
            segments.append(
                TranscriptSegment(
                    segment_id=str(item.get("segment_id") or f"ext_{idx + 1}_{uuid.uuid4().hex[:6]}"),
                    start=round(start_t, 3),
                    end=round(end_t, 3),
                    speaker=spk,
                    text=str(item.get("text", "")).strip(),
                    review_status=str(item.get("review_status") or REVIEW_PENDING),
                    notes=str(item.get("notes") or default_note),
                    timestamp_source="manual",
                    is_modified=True,
                )
            )
    elif ext == ".csv":
        reader = csv.DictReader(io.StringIO(text_body))
        if not reader.fieldnames:
            raise ValueError("CSV file has no header row.")
        for idx, row in enumerate(reader):
            row_low = {k.strip().lower(): v for k, v in row.items() if k is not None}
            if not any(str(v or "").strip() for v in row_low.values()):
                continue
            start_t = float(row_low.get("start") or 0.0)
            end_t = max(start_t + 0.05, float(row_low.get("end") or (start_t + 0.5)))
            segments.append(
                TranscriptSegment(
                    segment_id=str(row_low.get("segment_id") or f"ext_{idx + 1}_{uuid.uuid4().hex[:6]}"),
                    start=round(start_t, 3),
                    end=round(end_t, 3),
                    speaker=_normalize_uploaded_speaker(row_low.get("speaker")),
                    text=str(row_low.get("text") or "").strip(),
                    review_status=str(row_low.get("review_status") or REVIEW_PENDING),
                    notes=str(row_low.get("notes") or ""),
                    timestamp_source="manual",
                    is_modified=True,
                )
            )
    elif ext == ".txt":
        # Audacity Label Track format: start<TAB>end<TAB>label
        for idx, line in enumerate(text_body.splitlines()):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            start_t = float(parts[0].strip())
            end_t = max(start_t + 0.05, float(parts[1].strip()))
            label = "\t".join(parts[2:]).strip()
            spk = SPEAKER_UNASSIGNED
            spoken = label
            m = re.match(r"^\[?(Speaker\s*[12]|SPEAKER_0[01]|S[12])\]?\s*[:|\-]\s*(.*)$", label, re.IGNORECASE)
            if m:
                spk = _normalize_uploaded_speaker(m.group(1))
                spoken = m.group(2).strip()
            segments.append(
                TranscriptSegment(
                    segment_id=f"ext_{idx + 1}_{uuid.uuid4().hex[:6]}",
                    start=round(start_t, 3),
                    end=round(end_t, 3),
                    speaker=spk,
                    text=spoken,
                    review_status=REVIEW_PENDING,
                    timestamp_source="manual",
                    is_modified=True,
                )
            )
    elif ext == ".rttm":
        # Standard NIST RTTM format: SPEAKER <uri> <ch> <start> <dur> <NA> <NA> <speaker> <NA> <NA>
        for idx, line in enumerate(text_body.splitlines()):
            line = line.strip()
            if not line or line.startswith("#") or line.startswith(";"):
                continue
            parts = line.split()
            if len(parts) < 8 or parts[0].upper() != "SPEAKER":
                continue
            start_t = float(parts[3])
            dur_t = float(parts[4])
            if dur_t <= 0:
                continue
            end_t = start_t + dur_t
            spk = _normalize_uploaded_speaker(parts[7])
            segments.append(
                TranscriptSegment(
                    segment_id=f"ext_{idx + 1}_{uuid.uuid4().hex[:6]}",
                    start=round(start_t, 3),
                    end=round(end_t, 3),
                    speaker=spk,
                    text="",
                    review_status=REVIEW_PENDING,
                    notes="rttm",
                    timestamp_source="manual",
                    is_modified=True,
                )
            )
    else:
        raise ValueError(
            f"Unsupported Ground Truth file format '{ext}'. Upload .json, .csv, Audacity .txt, or .rttm."
        )

    if not segments:
        raise ValueError("No valid transcript segments found in the uploaded file.")
    return segments


def save_evaluation_result(
    project_id: str,
    eval_payload: dict[str, Any],
    base_dir: Path | None = None,
) -> Path:
    dirs = ensure_project_dirs(project_id, base_dir)
    return save_json(dirs["evaluation"] / "cpwer_evaluation.json", eval_payload)


def load_evaluation_result(
    project_id: str,
    base_dir: Path | None = None,
) -> dict[str, Any] | None:
    dirs = ensure_project_dirs(project_id, base_dir)
    return load_json(dirs["evaluation"] / "cpwer_evaluation.json")


def save_uploaded_ground_truth_source(
    project_id: str,
    filename: str,
    raw_bytes: bytes,
    base_dir: Path | None = None,
) -> Path:
    """Persist the raw uploaded external Ground Truth source file inside the project."""
    dirs = ensure_project_dirs(project_id, base_dir)
    safe_name = Path(filename).name
    target = dirs["ground_truth"] / f"uploaded_{safe_name}"
    target.write_bytes(raw_bytes)
    return target


def import_external_ground_truth(
    project: ProjectState,
    filename: str,
    raw_bytes: bytes,
    approve_directly: bool = False,
    base_dir: Path | None = None,
) -> tuple[list[TranscriptSegment], Path]:
    """Parse an external GT file, store its raw copy in ground_truth/, and persist segments.

    When ``approve_directly`` is True, validates structural integrity, marks segments
    Verified, locks ``ground_truth.json`` / ``ground_truth.csv``, and marks Step 7 completed.
    """
    parsed = parse_uploaded_ground_truth(filename, raw_bytes)
    cleaned = refresh_overlap_markers(sort_segments(parsed))
    saved_source = save_uploaded_ground_truth_source(
        project.project_id, filename, raw_bytes, base_dir=base_dir
    )

    if approve_directly:
        is_rttm_only = all(seg.notes == "rttm" and not seg.text.strip() for seg in cleaned)
        for seg in cleaned:
            if seg.review_status in (REVIEW_PENDING, "Needs Review"):
                seg.review_status = REVIEW_VERIFIED
            seg.overlap_flagged = False
        dur = project.audio_metadata.duration_sec if project.audio_metadata else None
        if is_rttm_only:
            # RTTM provides speaker timestamps only (for DER/JER), without spoken text
            non_empty_issues = [
                iss for iss in validate_ground_truth_segments(cleaned, dur) if "empty text" not in iss.lower()
            ]
            issues = non_empty_issues
        else:
            issues = validate_ground_truth_segments(cleaned, dur)
        if issues:
            raise ValueError("Uploaded Ground Truth has validation issues: " + "; ".join(issues))
        save_corrected_segments(project.project_id, cleaned, base_dir=base_dir)
        save_ground_truth(project.project_id, cleaned, base_dir=base_dir)
        project.gt_approved = True
        project.gt_approved_at = utc_now_iso()
        project.step_statuses["step7"] = STATUS_COMPLETED
    else:
        save_corrected_segments(project.project_id, cleaned, base_dir=base_dir)
        project.gt_approved = False
        project.step_statuses["step7"] = STATUS_NEEDS_REVIEW

    project.external_gt_source = Path(filename).name
    save_project_state(project, base_dir=base_dir)
    return cleaned, saved_source


def save_step_artifact(
    project_id: str,
    subdir: str,
    filename: str,
    payload: Any,
    base_dir: Path | None = None,
) -> Path:
    """Persist an intermediate step JSON artifact inside the project folder."""
    dirs = ensure_project_dirs(project_id, base_dir)
    target_dir = dirs.get(subdir, dirs["processed"])
    return save_json(target_dir / filename, payload)


def check_project_completion(
    project: ProjectState,
    base_dir: Path | None = None,
) -> tuple[bool, list[str]]:
    """Return (ready_to_complete, missing_items) across all workflow stages."""
    dirs = ensure_project_dirs(project.project_id, base_dir)
    missing: list[str] = []

    if not project.audio_metadata or not Path(project.audio_metadata.filepath).exists():
        missing.append("Step 1: Original audio file")
    if project.inspection is None:
        missing.append("Step 2: Audio quality inspection")
    if not project.route_decision or not project.route_decision.approved:
        missing.append("Step 3: Approved audio route")
    if project.preprocess_info is None:
        missing.append("Step 4: Audio pre-processing")
    if not (dirs["model_output"] / "combined_segments.json").exists():
        missing.append("Step 5: Whisper + NVIDIA NeMo generated baseline")
    if not project.gt_approved or not (dirs["ground_truth"] / "ground_truth.json").exists():
        missing.append("Step 7: Verified & approved Ground Truth")
    if not (dirs["evaluation"] / "cpwer_evaluation.json").exists():
        missing.append("Step 8: cpWER evaluation result")

    return (len(missing) == 0), missing


def complete_and_save_project(
    project: ProjectState,
    base_dir: Path | None = None,
) -> Path:
    """Finalize the project only when all workflow steps are done and write project_manifest.json."""
    ready, missing = check_project_completion(project, base_dir=base_dir)
    if not ready:
        raise ValueError("Cannot complete project until these items are finished: " + "; ".join(missing))

    dirs = ensure_project_dirs(project.project_id, base_dir)

    # Ensure step snapshots exist inside processed/ for complete self-contained archiving.
    if project.inspection is not None:
        save_json(dirs["processed"] / "inspection_report.json", project.inspection.to_dict())
    if project.route_decision is not None:
        save_json(dirs["processed"] / "route_decision.json", project.route_decision.to_dict())
    if project.preprocess_info is not None:
        save_json(dirs["processed"] / "preprocess_info.json", project.preprocess_info.to_dict())

    project.project_completed = True
    project.project_completed_at = utc_now_iso()
    project.step_statuses["step9"] = STATUS_COMPLETED
    save_project_state(project, base_dir=base_dir)

    stored_files: dict[str, list[dict[str, Any]]] = {}
    for sub in SUBDIRS:
        sub_dir = dirs[sub]
        entries = []
        for f in sorted(sub_dir.iterdir()):
            if f.is_file():
                entries.append({"name": f.name, "size_bytes": f.stat().st_size})
        stored_files[sub] = entries

    manifest = {
        "project_id": project.project_id,
        "project_name": project.project_name,
        "completed_at": project.project_completed_at,
        "audio_file": project.audio_metadata.filename if project.audio_metadata else None,
        "whisper_model": project.whisper_model_name,
        "nemo_model": project.nemo_model_name,
        "external_gt_source": project.external_gt_source,
        "step_statuses": project.step_statuses,
        "gt_approved": project.gt_approved,
        "stored_files": stored_files,
    }
    return save_json(dirs["root"] / "project_manifest.json", manifest)


def build_project_zip_bytes(
    project_id: str,
    base_dir: Path | None = None,
) -> bytes:
    """Package the entire project folder (sources, step artifacts, GT, evaluation) into a ZIP archive."""
    pdir = get_project_dir(project_id, base_dir)
    if not pdir.exists():
        raise FileNotFoundError(f"Project folder not found: {pdir}")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(pdir.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(pdir)
                zf.write(file_path, arcname=f"{project_id}/{rel.as_posix()}")
    return buf.getvalue()
