"""Configuration, constants, and Windows environment helpers."""

from __future__ import annotations

import os
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = APP_ROOT / "data"
PROJECTS_DIR = DATA_DIR / "projects"

SUPPORTED_AUDIO_EXTENSIONS = ("wav", "mp3", "flac", "ogg", "m4a", "aac", "wma")

TARGET_SAMPLE_RATE = 16000
DEFAULT_MAX_CHUNK_SECONDS = 600.0  # 10 minutes
DEFAULT_CHUNK_OVERLAP_SECONDS = 2.0

# Speaker labels used across the application
SPEAKER_1 = "Speaker 1"
SPEAKER_2 = "Speaker 2"
SPEAKER_UNASSIGNED = "Unassigned / Needs Review"
SPEAKER_OPTIONS = [SPEAKER_1, SPEAKER_2, SPEAKER_UNASSIGNED]

SPEAKER_COLORS = {
    SPEAKER_1: "#2563EB",          # Blue
    SPEAKER_2: "#D97706",          # Amber / Orange
    SPEAKER_UNASSIGNED: "#6B7280", # Slate Gray
    "Overlap": "#7C3AED",          # Violet
}

# Review statuses for segments
REVIEW_PENDING = "Pending"
REVIEW_VERIFIED = "Verified"
REVIEW_NEEDS_REVIEW = "Needs Review"
REVIEW_UNINTELLIGIBLE = "Unintelligible"
REVIEW_STATUS_OPTIONS = [
    REVIEW_PENDING,
    REVIEW_VERIFIED,
    REVIEW_NEEDS_REVIEW,
    REVIEW_UNINTELLIGIBLE,
]

# Step statuses
STATUS_PENDING = "Pending"
STATUS_PROCESSING = "Processing"
STATUS_COMPLETED = "Completed"
STATUS_NEEDS_REVIEW = "Needs Review"

# Audio routes (Step 3)
ROUTE_ORIGINAL = "Original"
ROUTE_ENHANCED = "Enhanced"
ROUTE_MANUAL_REVIEW = "Manual Review"

WORKFLOW_STEPS = [
    ("step1", "1. Upload Audio"),
    ("step2", "2. Inspect Quality"),
    ("step3", "3. Select Audio Route"),
    ("step4", "4. Pre-process Audio"),
    ("step5", "5. Whisper + NeMo"),
    ("step6", "6. Review & Correct"),
    ("step7", "7. Verify Ground Truth"),
    ("step8", "8. Evaluate (cpWER/DER/JER)"),
    ("step9", "9. Save & Export"),
]


def ensure_ffmpeg_on_path() -> str | None:
    """Ensure an `ffmpeg.exe` binary is discoverable on PATH using imageio-ffmpeg fallback.

    Returns the path to the ffmpeg executable if found, otherwise None.
    """
    import shutil

    existing = shutil.which("ffmpeg")
    if existing:
        return existing

    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        if ffmpeg_exe and os.path.isfile(ffmpeg_exe):
            ffmpeg_dir = str(Path(ffmpeg_exe).parent)
            alias_exe = Path(ffmpeg_dir) / "ffmpeg.exe"
            if not alias_exe.exists() and Path(ffmpeg_exe).name != "ffmpeg.exe":
                try:
                    shutil.copy2(ffmpeg_exe, alias_exe)
                except OSError:
                    bin_dir = DATA_DIR / "bin"
                    bin_dir.mkdir(parents=True, exist_ok=True)
                    alias_exe = bin_dir / "ffmpeg.exe"
                    if not alias_exe.exists():
                        shutil.copy2(ffmpeg_exe, alias_exe)
                    ffmpeg_dir = str(bin_dir)

            current_path = os.environ.get("PATH", "")
            if ffmpeg_dir not in current_path.split(os.pathsep):
                os.environ["PATH"] = ffmpeg_dir + os.pathsep + current_path
            os.environ["IMAGEIO_FFMPEG_EXE"] = str(alias_exe if alias_exe.exists() else ffmpeg_exe)
            return str(alias_exe if alias_exe.exists() else ffmpeg_exe)
    except Exception:
        pass
    return None
