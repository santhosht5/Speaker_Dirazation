"""Data models and JSON schemas for Audio GT Studio."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from src.config import (
    REVIEW_PENDING,
    SPEAKER_UNASSIGNED,
    STATUS_PENDING,
    WORKFLOW_STEPS,
)


@dataclass
class AudioMetadata:
    filename: str
    filepath: str
    duration_sec: float
    sample_rate: int
    channels: int
    format_name: str
    file_size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioMetadata:
        return cls(**data)


@dataclass
class InspectionResult:
    # Basic Librosa / SoundFile / NumPy properties
    duration_sec: float
    sample_rate: int
    channels: int
    rms_dbfs: float
    peak_dbfs: float
    clipping_samples: int
    clipping_ratio: float
    estimated_snr_db: float
    dynamic_range_db: float
    spectral_flatness: float
    leading_silence_sec: float
    trailing_silence_sec: float

    # Silero VAD metrics
    vad_available: bool
    vad_error: str | None = None
    speech_segments_count: int = 0
    speech_duration_sec: float = 0.0
    silence_duration_sec: float = 0.0
    speech_ratio: float = 0.0
    silence_ratio: float = 0.0
    long_silence_gaps: list[dict[str, float]] = field(default_factory=list)
    vad_segments: list[dict[str, float]] = field(default_factory=list)

    # NISQA quality assessment
    nisqa_available: bool = False
    nisqa_status: str = "Not Installed"
    nisqa_mos: float | None = None
    nisqa_noisiness: float | None = None
    nisqa_coloration: float | None = None
    nisqa_discontinuity: float | None = None
    nisqa_loudness: float | None = None
    nisqa_note: str = ""

    # AADD degradation detection
    aadd_available: bool = False
    aadd_status: str = "Not Installed"
    aadd_labels: dict[str, Any] = field(default_factory=dict)
    aadd_note: str = ""

    # Summary indicators for non-technical users
    summary_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InspectionResult:
        return cls(**data)


@dataclass
class RouteDecision:
    recommended_route: str  # Original | Enhanced | Manual Review
    selected_route: str     # User-approved route
    explanation: str
    reasons: list[str] = field(default_factory=list)
    refined_audio_path: str | None = None
    enhanced_audio_path: str | None = None
    enhancement_status: str = ""
    silence_trim_offset_sec: float = 0.0
    approved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RouteDecision:
        return cls(**data)


@dataclass
class PreprocessInfo:
    source_audio_path: str
    processed_wav_path: str
    sample_rate: int
    channels_original: int
    stereo_mode: str  # "mono", "stereo_mixdown_with_separate_channels", "stereo_mixdown"
    channel_paths: list[str] = field(default_factory=list)
    channel_rms_diff_db: float | None = None
    is_chunked: bool = False
    chunks: list[dict[str, Any]] = field(default_factory=list)
    timeline_offset_sec: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PreprocessInfo:
        return cls(**data)


@dataclass
class TranscriptSegment:
    segment_id: str
    start: float
    end: float
    speaker: str = SPEAKER_UNASSIGNED
    text: str = ""
    review_status: str = REVIEW_PENDING
    is_overlap: bool = False
    overlap_flagged: bool = False
    confidence: float | None = None
    notes: str = ""
    baseline_text: str | None = None
    suggested_speaker: str | None = None
    timestamp_source: str = "model"  # "model" | "forced_aligned" | "manual"
    is_modified: bool = False
    words: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "segment_id": self.segment_id,
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "speaker": self.speaker,
            "text": self.text,
            "review_status": self.review_status,
            "is_overlap": bool(self.is_overlap),
            "overlap_flagged": bool(self.overlap_flagged),
            "confidence": self.confidence,
            "notes": self.notes,
            "baseline_text": self.baseline_text,
            "suggested_speaker": self.suggested_speaker,
            "timestamp_source": self.timestamp_source,
            "is_modified": bool(self.is_modified),
        }
        if self.words:
            payload["words"] = list(self.words)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptSegment:
        return cls(
            segment_id=str(data["segment_id"]),
            start=float(data["start"]),
            end=float(data["end"]),
            speaker=str(data.get("speaker", SPEAKER_UNASSIGNED)),
            text=str(data.get("text", "")),
            review_status=str(data.get("review_status", REVIEW_PENDING)),
            is_overlap=bool(data.get("is_overlap", False)),
            overlap_flagged=bool(data.get("overlap_flagged", False)),
            confidence=data.get("confidence"),
            notes=str(data.get("notes", "")),
            baseline_text=data.get("baseline_text"),
            suggested_speaker=data.get("suggested_speaker"),
            timestamp_source=str(data.get("timestamp_source", "model")),
            is_modified=bool(data.get("is_modified", False)),
            words=list(data.get("words") or []),
        )


@dataclass
class ProjectState:
    project_id: str
    project_name: str
    created_at: str
    updated_at: str
    audio_metadata: AudioMetadata | None = None
    inspection: InspectionResult | None = None
    route_decision: RouteDecision | None = None
    preprocess_info: PreprocessInfo | None = None
    step_statuses: dict[str, str] = field(
        default_factory=lambda: {key: STATUS_PENDING for key, _ in WORKFLOW_STEPS}
    )
    gt_checklist: dict[str, bool] = field(
        default_factory=lambda: {
            "transcript_accuracy": False,
            "speaker_identity": False,
            "no_missing_speech": False,
            "timestamp_accuracy": False,
            "overlapping_speech": False,
        }
    )
    gt_approved: bool = False
    gt_approved_at: str | None = None
    whisper_model_name: str | None = None
    nemo_model_name: str | None = None
    external_gt_source: str | None = None
    project_completed: bool = False
    project_completed_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "project_name": self.project_name,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "audio_metadata": self.audio_metadata.to_dict() if self.audio_metadata else None,
            "inspection": self.inspection.to_dict() if self.inspection else None,
            "route_decision": self.route_decision.to_dict() if self.route_decision else None,
            "preprocess_info": self.preprocess_info.to_dict() if self.preprocess_info else None,
            "step_statuses": self.step_statuses,
            "gt_checklist": self.gt_checklist,
            "gt_approved": self.gt_approved,
            "gt_approved_at": self.gt_approved_at,
            "whisper_model_name": self.whisper_model_name,
            "nemo_model_name": self.nemo_model_name,
            "external_gt_source": self.external_gt_source,
            "project_completed": self.project_completed,
            "project_completed_at": self.project_completed_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectState:
        default_statuses = {key: STATUS_PENDING for key, _ in WORKFLOW_STEPS}
        default_statuses.update(data.get("step_statuses", {}))
        default_checklist = {
            "transcript_accuracy": False,
            "speaker_identity": False,
            "no_missing_speech": False,
            "timestamp_accuracy": False,
            "overlapping_speech": False,
        }
        default_checklist.update(data.get("gt_checklist", {}))
        return cls(
            project_id=data["project_id"],
            project_name=data["project_name"],
            created_at=data["created_at"],
            updated_at=data["updated_at"],
            audio_metadata=(
                AudioMetadata.from_dict(data["audio_metadata"])
                if data.get("audio_metadata")
                else None
            ),
            inspection=(
                InspectionResult.from_dict(data["inspection"])
                if data.get("inspection")
                else None
            ),
            route_decision=(
                RouteDecision.from_dict(data["route_decision"])
                if data.get("route_decision")
                else None
            ),
            preprocess_info=(
                PreprocessInfo.from_dict(data["preprocess_info"])
                if data.get("preprocess_info")
                else None
            ),
            step_statuses=default_statuses,
            gt_checklist=default_checklist,
            gt_approved=bool(data.get("gt_approved", False)),
            gt_approved_at=data.get("gt_approved_at"),
            whisper_model_name=data.get("whisper_model_name"),
            nemo_model_name=data.get("nemo_model_name"),
            external_gt_source=data.get("external_gt_source"),
            project_completed=bool(data.get("project_completed", False)),
            project_completed_at=data.get("project_completed_at"),
        )
