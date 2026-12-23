"""Run the app's pipeline on one recording without opening the UI.

    python cpwer_analysis/run_pipeline.py path/to/audio_01.wav

Writes whisper_segments.json, nemo_turns.json and combined_segments.json to
results/<name>/. Score them afterwards with score_results.py.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "audio_gt_studio"))

from src.diarization import align_whisper_and_nemo, diarize_with_nemo  # noqa: E402
from src.preprocess import preprocess_audio  # noqa: E402
from src.transcription import speaker_channel_paths, transcribe_with_whisper  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--language", default="en")
    ap.add_argument("--out", type=Path, default=REPO / "results")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        info = preprocess_audio(args.audio, tmp)
        print("one speaker per channel:", bool(speaker_channel_paths(info)))
        whisper = transcribe_with_whisper(info, args.model, args.language)
        turns = diarize_with_nemo(info)
    combined = [s.to_dict() for s in align_whisper_and_nemo(whisper, turns)]

    out = args.out / args.audio.stem
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("whisper_segments", whisper), ("nemo_turns", turns), ("combined_segments", combined)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(combined)} segments saved in {out}")


if __name__ == "__main__":
    main()
