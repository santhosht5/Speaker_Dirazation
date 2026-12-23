"""Step 5a: OpenAI Whisper Speech-to-Text integration.

Never returns fake transcription results. If Whisper or ffmpeg is missing,
raises MissingDependencyError with clear installation instructions.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.audio_utils import load_audio_array
from src.config import SPEAKER_1, SPEAKER_2, TARGET_SAMPLE_RATE, ensure_ffmpeg_on_path
from src.models import PreprocessInfo


class MissingDependencyError(RuntimeError):
    """Raised when a required ML package or runtime tool is missing."""


def check_whisper_available() -> tuple[bool, str]:
    """Check if openai-whisper and ffmpeg are available."""
    if importlib.util.find_spec("faster_whisper") is not None:
        return True, "faster-whisper ready."
    if importlib.util.find_spec("whisper") is None:
        return (
            False,
            "OpenAI Whisper is not installed. Install it with `pip install openai-whisper`.",
        )
    ffmpeg_path = ensure_ffmpeg_on_path()
    if ffmpeg_path is None:
        return (
            False,
            "FFmpeg executable was not found. Install FFmpeg or `pip install imageio-ffmpeg`.",
        )
    return True, f"OpenAI Whisper ready (ffmpeg: {ffmpeg_path})."


def _split_on_pauses(segment: dict[str, Any], max_gap_sec: float = 0.8) -> list[dict[str, Any]]:
    """Split a long segment wherever the speaker pauses, so segments stay reviewable."""
    words = segment["words"]
    if not words:
        return [segment]
    groups = [[words[0]]]
    for word in words[1:]:
        if word["start"] - groups[-1][-1]["end"] > max_gap_sec:
            groups.append([])
        groups[-1].append(word)
    if len(groups) == 1:
        return [segment]
    return [
        {**segment, "start": g[0]["start"], "end": g[-1]["end"],
         "text": " ".join(w["word"] for w in g), "words": g}
        for g in groups
    ]


def _drop_chunk_overlap(segments: list[dict[str, Any]], covered_until: float) -> list[dict[str, Any]]:
    """Remove words the previous chunk already transcribed (chunks overlap by 2 s)."""
    kept: list[dict[str, Any]] = []
    for seg in segments:
        if not seg["words"]:
            if (seg["start"] + seg["end"]) / 2.0 >= covered_until:
                kept.append(seg)
            continue
        words = [w for w in seg["words"] if (w["start"] + w["end"]) / 2.0 >= covered_until]
        if len(words) == len(seg["words"]):
            kept.append(seg)
        elif words:
            kept.append({**seg, "start": words[0]["start"], "words": words,
                         "text": " ".join(w["word"] for w in words)})
    return kept


def speaker_channel_paths(info: PreprocessInfo, max_correlation: float = 0.2) -> list[str]:
    """Channel files, but only when each channel really is a different speaker.

    Ordinary stereo also has channels that differ a bit. Separately recorded speakers
    are essentially uncorrelated, so anything above ``max_correlation`` is treated as
    one shared recording and goes through diarization as usual.
    """
    paths = [p for p in info.channel_paths if Path(p).exists()]
    if len(paths) != 2:
        return []
    a, b = (load_audio_array(Path(p), target_sr=TARGET_SAMPLE_RATE, mono=True)[0].reshape(-1) for p in paths)
    n = min(len(a), len(b))
    if n == 0 or np.std(a[:n]) < 1e-5 or np.std(b[:n]) < 1e-5:
        return []
    return paths if abs(float(np.corrcoef(a[:n], b[:n])[0, 1])) <= max_correlation else []


def _join_word_pieces(raw_words: list[Any]) -> list[dict[str, Any]]:
    """Glue pieces Whisper splits mid-word: ' 70' + ',000' -> '70,000'.

    A real word starts with a space. Without this the pieces are later joined with
    spaces and '70,000' turns into '70 ,000', which scores as two wrong words.
    """
    words: list[dict[str, Any]] = []
    for text, start, end, prob in raw_words:
        text = str(text)
        if not text.strip():
            continue
        if words and not text[0].isspace():
            words[-1]["word"] += text.strip()
            words[-1]["end"] = round(float(end), 3)
            words[-1]["probability"] = min(words[-1]["probability"], round(float(prob), 4))
        else:
            words.append({"word": text.strip(), "start": round(float(start), 3),
                          "end": round(float(end), 3), "probability": round(float(prob), 4)})
    return words


def _to_segment(start: float, end: float, text: str, words: list[Any], language: str) -> dict[str, Any]:
    return {
        "start": round(float(start), 3),
        "end": round(float(end), 3),
        "text": text.strip(),
        "words": _join_word_pieces(words),
        "chunk_index": 0,
        "language": language,
    }


def _faster_whisper_runner(model_name: str, language: str | None) -> Callable[[np.ndarray], list[dict[str, Any]]]:
    """Whole recording in one pass, with silence skipped by VAD."""
    import torch
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WhisperModel(model_name, device=device, compute_type="float16" if device == "cuda" else "int8")
    pipeline = BatchedInferencePipeline(model)

    def run(audio: np.ndarray) -> list[dict[str, Any]]:
        segments, info = pipeline.transcribe(
            audio, language=language, beam_size=5, batch_size=4, word_timestamps=True,
            vad_filter=True, condition_on_previous_text=False,
        )
        return [
            _to_segment(s.start, s.end, s.text,
                        [(w.word, w.start, w.end, w.probability) for w in s.words or []],
                        info.language)
            for s in segments if s.text.strip()
        ]

    return run


def _openai_whisper_runner(model_name: str, language: str | None) -> Callable[[np.ndarray], list[dict[str, Any]]]:
    import torch
    import whisper

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(model_name, device=device)

    def run(audio: np.ndarray) -> list[dict[str, Any]]:
        # condition_on_previous_text feeds earlier output back in as a prompt. On quiet or
        # sparse speech that locks Whisper into repeating one word for minutes.
        kwargs: dict[str, Any] = {
            "fp16": device == "cuda", "word_timestamps": True, "verbose": False,
            "condition_on_previous_text": False,
        }
        if language:
            kwargs["language"] = language
        result = model.transcribe(audio, **kwargs)
        return [
            _to_segment(s["start"], s["end"], str(s.get("text", "")),
                        [(w["word"], w["start"], w["end"], w.get("probability", 0.0)) for w in s.get("words") or []],
                        result.get("language", language or "unknown"))
            for s in result.get("segments", []) if str(s.get("text", "")).strip()
        ]

    return run


def _shift(segment: dict[str, Any], offset: float, chunk_index: int) -> dict[str, Any]:
    return {
        **segment, "chunk_index": chunk_index,
        "start": round(segment["start"] + offset, 3), "end": round(segment["end"] + offset, 3),
        "words": [{**w, "start": round(w["start"] + offset, 3), "end": round(w["end"] + offset, 3)}
                  for w in segment["words"]],
    }


def _read_mono(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Preprocessed audio not found: {path}")
    audio, _ = load_audio_array(path, target_sr=TARGET_SAMPLE_RATE, mono=True)
    return np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)


def transcribe_with_whisper(
    preprocess_info: PreprocessInfo,
    model_name: str = "large-v3-turbo",
    language: str | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Transcribe preprocessed audio, with word timestamps on the original timeline.

    Uses faster-whisper when installed, otherwise openai-whisper. When each speaker was
    recorded on their own channel, the channels are transcribed separately and every
    segment carries a ``speaker``, which alignment then uses instead of diarization.

    [{"start", "end", "text", "words", "chunk_index", "language", ("speaker")}, ...]
    """
    ok, msg = check_whisper_available()
    if not ok:
        raise MissingDependencyError(msg)

    def report(pct: float, text: str) -> None:
        if progress_callback:
            progress_callback(pct, text)

    lang = language if language and language.lower() != "auto" else None
    use_faster = importlib.util.find_spec("faster_whisper") is not None
    report(0.1, f"Loading Whisper '{model_name}'...")
    run = (_faster_whisper_runner if use_faster else _openai_whisper_runner)(model_name, lang)

    base_offset = float(preprocess_info.timeline_offset_sec)
    channels = speaker_channel_paths(preprocess_info)
    if channels:
        sources = list(zip(channels, (SPEAKER_1, SPEAKER_2)))
    else:
        sources = [(preprocess_info.processed_wav_path, None)]

    # Only openai-whisper needs the chunk windows; faster-whisper streams the whole file.
    windows = [(0.0, None)]
    if not use_faster and preprocess_info.chunks:
        windows = [(float(c.get("original_start_sec", 0.0)) - base_offset,
                    float(c["original_end_sec"]) - base_offset if "original_end_sec" in c else None)
                   for c in preprocess_info.chunks]

    all_segments: list[dict[str, Any]] = []
    total = len(sources) * len(windows)
    done = 0
    for path, speaker in sources:
        audio = _read_mono(Path(path))
        covered_until = 0.0
        for idx, (w_start, w_end) in enumerate(windows):
            report(0.2 + 0.75 * done / total, f"Transcribing part {done + 1}/{total} with Whisper...")
            stop = None if w_end is None else int(round(w_end * TARGET_SAMPLE_RATE))
            segments = [_shift(s, w_start, idx) for s in run(audio[int(round(w_start * TARGET_SAMPLE_RATE)):stop])]
            if idx > 0:
                segments = _drop_chunk_overlap(segments, covered_until)
            covered_until = w_end if w_end is not None else covered_until
            for seg in segments:
                for part in _split_on_pauses(seg):
                    part = _shift(part, base_offset, idx)
                    if speaker:
                        part["speaker"] = speaker
                    all_segments.append(part)
            done += 1

    all_segments.sort(key=lambda s: (s["start"], s["end"]))
    report(1.0, f"Whisper transcription complete ({len(all_segments)} segments).")
    return all_segments
