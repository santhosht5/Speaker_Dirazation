"""Step 6 & 7: Transcript correction, overlap detection, and Ground Truth validation helpers."""

from __future__ import annotations

import uuid

from src.config import (
    REVIEW_NEEDS_REVIEW,
    REVIEW_PENDING,
    REVIEW_UNINTELLIGIBLE,
    REVIEW_VERIFIED,
    SPEAKER_1,
    SPEAKER_2,
    SPEAKER_UNASSIGNED,
)
from src.models import TranscriptSegment

UNINTELLIGIBLE_MARKER = "[unintelligible]"


def new_segment_id() -> str:
    return f"seg_{uuid.uuid4().hex[:8]}"


def sort_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Sort segments chronologically without altering overlapping timestamps."""
    return sorted(segments, key=lambda s: (float(s.start), float(s.end), s.segment_id))


def detect_overlapping_segments(
    segments: list[TranscriptSegment],
    min_overlap_sec: float = 0.05,
) -> list[tuple[int, int, float, float]]:
    """Detect pairs of segments with overlapping timestamps.

    Does NOT modify or force segments to be sequential.
    Returns list of (index_a, index_b, overlap_start, overlap_end).
    """
    overlaps: list[tuple[int, int, float, float]] = []
    n = len(segments)
    for i in range(n):
        for j in range(i + 1, n):
            a = segments[i]
            b = segments[j]
            ov_start = max(float(a.start), float(b.start))
            ov_end = min(float(a.end), float(b.end))
            if ov_end - ov_start >= min_overlap_sec:
                overlaps.append((i, j, round(ov_start, 3), round(ov_end, 3)))
    return overlaps


def refresh_overlap_markers(
    segments: list[TranscriptSegment],
    min_overlap_sec: float = 0.05,
) -> list[TranscriptSegment]:
    """Update `is_overlap` flags on all segments based on true timestamp overlaps."""
    overlap_pairs = detect_overlapping_segments(segments, min_overlap_sec=min_overlap_sec)
    overlapping_indices = set()
    for i, j, _, _ in overlap_pairs:
        overlapping_indices.add(i)
        overlapping_indices.add(j)

    for idx, seg in enumerate(segments):
        seg.is_overlap = idx in overlapping_indices
    return segments


def add_segment(
    segments: list[TranscriptSegment],
    start: float,
    end: float,
    speaker: str = SPEAKER_1,
    text: str = "",
    review_status: str = REVIEW_PENDING,
) -> list[TranscriptSegment]:
    """Insert a new transcript segment and preserve overlapping timestamps."""
    s = max(0.0, round(float(start), 3))
    e = max(s + 0.1, round(float(end), 3))
    seg = TranscriptSegment(
        segment_id=new_segment_id(),
        start=s,
        end=e,
        speaker=speaker,
        text=text.strip(),
        review_status=review_status,
        baseline_text=None,
        suggested_speaker=None,
        timestamp_source="manual",
        is_modified=True,
    )
    updated = sort_segments(list(segments) + [seg])
    return refresh_overlap_markers(updated)


def estimate_split_timestamp(seg: TranscriptSegment, part1_text: str, part2_text: str) -> float:
    """Estimate a reasonable split point in [seg.start, seg.end] using word timings or character ratio."""
    s = float(seg.start)
    e = max(s + 0.1, float(seg.end))
    p1_words = part1_text.split()
    p2_words = part2_text.split()
    if not p1_words or not p2_words:
        return round((s + e) / 2.0, 3)

    if seg.words and len(seg.words) >= len(p1_words) + 1:
        split_idx = min(len(seg.words) - 1, len(p1_words) - 1)
        w_end = float(seg.words[split_idx].get("end", (s + e) / 2.0))
        next_start = float(seg.words[split_idx + 1].get("start", w_end))
        mid = (w_end + next_start) / 2.0
        if s + 0.05 < mid < e - 0.05:
            return round(mid, 3)

    ratio = len(part1_text.strip()) / max(1, len(part1_text.strip()) + len(part2_text.strip()))
    ratio = min(0.9, max(0.1, ratio))
    return round(s + (e - s) * ratio, 3)


def split_segment(
    segments: list[TranscriptSegment],
    segment_id: str,
    part1_text: str,
    part1_speaker: str,
    part2_text: str,
    part2_speaker: str,
    *,
    part1_start: float | None = None,
    part1_end: float | None = None,
    part2_start: float | None = None,
    part2_end: float | None = None,
    allow_overlap: bool = False,
) -> list[TranscriptSegment]:
    """Split one mixed segment into two segments (sequential or overlapping).

    Never auto-marks split segments as Verified; sets review_status to Needs Review.
    """
    target = next((s for s in segments if s.segment_id == segment_id), None)
    if target is None:
        return segments

    t1_text = part1_text.strip()
    t2_text = part2_text.strip()
    if not t1_text or not t2_text:
        raise ValueError("Both parts must have non-empty text to split a segment.")

    orig_s = float(target.start)
    orig_e = max(orig_s + 0.1, float(target.end))

    if allow_overlap:
        s1 = orig_s if part1_start is None else max(0.0, float(part1_start))
        e1 = orig_e if part1_end is None else max(s1 + 0.05, float(part1_end))
        s2 = orig_s if part2_start is None else max(0.0, float(part2_start))
        e2 = orig_e if part2_end is None else max(s2 + 0.05, float(part2_end))
    else:
        mid = estimate_split_timestamp(target, t1_text, t2_text)
        s1 = orig_s if part1_start is None else max(0.0, float(part1_start))
        e1 = mid if part1_end is None else max(s1 + 0.05, float(part1_end))
        s2 = e1 if part2_start is None else max(0.0, float(part2_start))
        e2 = max(s2 + 0.05, orig_e if part2_end is None else float(part2_end))

    seg1 = TranscriptSegment(
        segment_id=new_segment_id(),
        start=round(s1, 3),
        end=round(e1, 3),
        speaker=part1_speaker,
        text=t1_text,
        review_status=REVIEW_NEEDS_REVIEW,
        baseline_text=target.baseline_text,
        suggested_speaker=target.suggested_speaker,
        timestamp_source="manual" if (part1_start is not None or part1_end is not None) else target.timestamp_source,
        is_modified=True,
    )
    seg2 = TranscriptSegment(
        segment_id=new_segment_id(),
        start=round(s2, 3),
        end=round(e2, 3),
        speaker=part2_speaker,
        text=t2_text,
        review_status=REVIEW_NEEDS_REVIEW,
        baseline_text=None,
        suggested_speaker=target.suggested_speaker,
        timestamp_source="manual" if (part2_start is not None or part2_end is not None) else target.timestamp_source,
        is_modified=True,
    )

    remaining = [s for s in segments if s.segment_id != segment_id]
    updated = sort_segments(remaining + [seg1, seg2])
    return refresh_overlap_markers(updated)


def split_segment_by_word_speakers(
    segments: list[TranscriptSegment],
    segment_id: str,
) -> list[TranscriptSegment]:
    """Split a segment into speaker-homogeneous groups using per-word `speaker` tags."""
    target = next((s for s in segments if s.segment_id == segment_id), None)
    if target is None or not target.words:
        return segments

    groups: list[list[dict[str, object]]] = []
    for w in target.words:
        w_spk = str(w.get("speaker") or target.speaker)
        if not groups or str(groups[-1][0].get("speaker") or target.speaker) != w_spk:
            groups.append([dict(w, speaker=w_spk)])
        else:
            groups[-1].append(dict(w, speaker=w_spk))

    if len(groups) <= 1:
        return segments

    new_segs: list[TranscriptSegment] = []
    for grp in groups:
        grp_text = " ".join(str(w.get("word", "")).strip() for w in grp if str(w.get("word", "")).strip())
        if not grp_text:
            continue
        g_start = min(float(w.get("start", target.start)) for w in grp)
        g_end = max(float(w.get("end", target.end)) for w in grp)
        new_segs.append(
            TranscriptSegment(
                segment_id=new_segment_id(),
                start=round(g_start, 3),
                end=round(max(g_start + 0.05, g_end), 3),
                speaker=str(grp[0].get("speaker") or target.speaker),
                text=grp_text,
                review_status=REVIEW_NEEDS_REVIEW,
                baseline_text=target.baseline_text,
                suggested_speaker=target.suggested_speaker,
                timestamp_source=target.timestamp_source,
                is_modified=True,
                words=grp,
            )
        )

    if len(new_segs) <= 1:
        return segments

    remaining = [s for s in segments if s.segment_id != segment_id]
    return refresh_overlap_markers(sort_segments(remaining + new_segs))


def merge_segments(
    segments: list[TranscriptSegment],
    segment_id_a: str,
    segment_id_b: str,
) -> list[TranscriptSegment]:
    """Merge two segments (e.g., same-speaker split sentences) into one chronological segment."""
    seg_a = next((s for s in segments if s.segment_id == segment_id_a), None)
    seg_b = next((s for s in segments if s.segment_id == segment_id_b), None)
    if seg_a is None or seg_b is None or seg_a.segment_id == seg_b.segment_id:
        return segments

    first, second = sorted([seg_a, seg_b], key=lambda s: (float(s.start), float(s.end)))
    merged_text = " ".join(part for part in (first.text.strip(), second.text.strip()) if part)
    merged_words = list(first.words) + list(second.words)
    merged_baseline = None
    if first.baseline_text or second.baseline_text:
        merged_baseline = " ".join(
            part for part in ((first.baseline_text or "").strip(), (second.baseline_text or "").strip()) if part
        )

    merged = TranscriptSegment(
        segment_id=first.segment_id,
        start=round(min(float(first.start), float(second.start)), 3),
        end=round(max(float(first.end), float(second.end)), 3),
        speaker=first.speaker,
        text=merged_text,
        review_status=REVIEW_NEEDS_REVIEW,
        baseline_text=merged_baseline,
        suggested_speaker=first.suggested_speaker,
        timestamp_source="manual" if (first.timestamp_source == "manual" or second.timestamp_source == "manual") else first.timestamp_source,
        is_modified=True,
        words=merged_words,
    )

    updated: list[TranscriptSegment] = []
    for s in segments:
        if s.segment_id == first.segment_id:
            updated.append(merged)
        elif s.segment_id == second.segment_id:
            continue
        else:
            updated.append(s)
    return refresh_overlap_markers(sort_segments(updated))


def apply_word_bounds_to_segment(seg: TranscriptSegment) -> TranscriptSegment:
    """Update sentence-level start/end timestamps from verified word timings."""
    valid_words = [
        w for w in seg.words
        if w.get("start") is not None and w.get("end") is not None and float(w["end"]) > float(w["start"])
    ]
    if valid_words:
        seg.start = round(min(float(w["start"]) for w in valid_words), 3)
        seg.end = round(max(seg.start + 0.05, max(float(w["end"]) for w in valid_words)), 3)
        seg.is_modified = True
    return seg


def delete_segment(segments: list[TranscriptSegment], segment_id: str) -> list[TranscriptSegment]:
    updated = [s for s in segments if s.segment_id != segment_id]
    return refresh_overlap_markers(updated)


def mark_unintelligible(seg: TranscriptSegment) -> TranscriptSegment:
    """Mark unclear speech as [unintelligible] instead of guessing."""
    if UNINTELLIGIBLE_MARKER not in seg.text:
        seg.text = f"{seg.text.strip()} {UNINTELLIGIBLE_MARKER}".strip() if seg.text.strip() else UNINTELLIGIBLE_MARKER
    seg.review_status = REVIEW_UNINTELLIGIBLE
    return seg


def validate_ground_truth_segments(
    segments: list[TranscriptSegment],
    audio_duration_sec: float,
) -> list[str]:
    """Run integrity checks on Ground Truth segments before final approval."""
    issues: list[str] = []
    if not segments:
        issues.append("No transcript segments exist.")
        return issues

    unassigned = [s for s in segments if s.speaker not in (SPEAKER_1, SPEAKER_2)]
    if unassigned:
        issues.append(
            f"{len(unassigned)} segment(s) still have speaker '{SPEAKER_UNASSIGNED}'. "
            "Every segment should be assigned to Speaker 1 or Speaker 2."
        )

    empty_text = [s for s in segments if not s.text.strip()]
    if empty_text:
        issues.append(
            f"{len(empty_text)} segment(s) have empty text. "
            "Fill in spoken words, mark `[unintelligible]`, or delete empty rows."
        )

    bad_times = [
        s for s in segments
        if s.start < 0 or s.end <= s.start or (audio_duration_sec > 0 and s.end > audio_duration_sec + 1.0)
    ]
    if bad_times:
        issues.append(f"{len(bad_times)} segment(s) have invalid or out-of-range timestamps.")

    flagged_overlaps = [
        s for s in segments
        if s.overlap_flagged and s.review_status != REVIEW_VERIFIED
    ]
    if flagged_overlaps:
        issues.append(
            f"{len(flagged_overlaps)} unverified overlapping segment(s) are still flagged for review."
        )

    return issues


def count_review_summary(segments: list[TranscriptSegment]) -> dict[str, int]:
    return {
        "total": len(segments),
        "verified": sum(1 for s in segments if s.review_status == REVIEW_VERIFIED),
        "pending": sum(1 for s in segments if s.review_status == REVIEW_PENDING),
        "modified": sum(1 for s in segments if s.is_modified),
        "unassigned_speaker": sum(1 for s in segments if s.speaker == SPEAKER_UNASSIGNED),
        "overlaps": sum(1 for s in segments if s.is_overlap),
        "flagged_overlaps": sum(1 for s in segments if s.overlap_flagged),
    }
