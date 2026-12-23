"""Diagnose one real evaluation run.

Usage:
    python check_run.py <ground_truth.json|.csv> <combined_segments.json>

Answers three questions:
  1. Did the per-word speaker fix actually engage, or silently fall back?
  2. Of the cpWER, how much is transcription vs speaker assignment?
  3. Is anything structurally wrong (extra speaker stream, denominator shift)?
"""
from __future__ import annotations
import csv, json, sys, types
from pathlib import Path

# Works from inside the repo (cpwer_analysis/ next to audio_gt_studio/), and also
# honours AUDIO_GT_STUDIO if the app lives elsewhere.
import os
APP = Path(os.environ.get("AUDIO_GT_STUDIO")
           or (Path(__file__).resolve().parent.parent / "audio_gt_studio"))
if not (APP / "src" / "diagnostics.py").exists():
    sys.exit(f"Could not find audio_gt_studio at {APP}. "
             f"Set AUDIO_GT_STUDIO to its path.")
sys.path.insert(0, str(APP))
for _n in ("librosa", "soundfile"):
    try: __import__(_n)
    except Exception: sys.modules[_n] = types.ModuleType(_n)

from src.models import TranscriptSegment
from src.diagnostics import diagnose


def load(path: Path) -> list[TranscriptSegment]:
    if path.suffix.lower() == ".csv":
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
    else:
        data = json.load(open(path, encoding="utf-8"))
        rows = data.get("segments", data) if isinstance(data, dict) else data
    out = []
    for i, r in enumerate(rows):
        out.append(TranscriptSegment(
            segment_id=str(r.get("segment_id") or f"s{i:04d}"),
            start=float(r.get("start", 0.0)), end=float(r.get("end", 0.0)),
            speaker=str(r.get("speaker") or "Unassigned"),
            text=str(r.get("text") or ""), words=r.get("words") or []))
    return out


gt_path, hyp_path = Path(sys.argv[1]), Path(sys.argv[2])
gt, hyp = load(gt_path), load(hyp_path)

n_with_words = sum(1 for s in hyp if s.words)
print("=" * 78)
print("1. DID THE PER-WORD SPEAKER FIX ENGAGE?")
print("=" * 78)
print(f"   hypothesis segments               : {len(hyp)}")
print(f"   ...carrying word timestamps       : {n_with_words}")
if n_with_words == 0:
    print("   >> NO. Every segment fell back to the old whole-segment labelling.")
    print("      Whisper must run with word_timestamps=True and the words must reach")
    print("      align_whisper_and_nemo(). The fix cannot do anything without them.")
elif n_with_words < len(hyp):
    print(f"   >> PARTIALLY ({100 * n_with_words / len(hyp):.0f}% of segments).")
else:
    print("   >> YES, on every segment.")

spk = sorted({s.speaker for s in hyp})
print(f"\n   speakers in hypothesis            : {spk}")
if len(spk) > 2:
    print("   >> MORE THAN TWO STREAMS. Every word of the extra stream is scored as an")
    print("      insertion by cpWER. Check _normalize_nemo_speaker_map.")

res = diagnose(gt, hyp)
print("\n" + "=" * 78)
print("2. WHERE DOES THE ERROR LIVE?")
print("=" * 78)
print(f"   reference words (denominator N)   : {res['total_ref_words']}")
print(f"   hypothesis words                  : {res['total_hyp_words']}")
print(f"   cpWER                             : {res['cpwer_percent']:.2f}%")
print(f"     of which transcription (WER)    : {res['wer_percent']:.2f}%")
print(f"     of which speaker assignment     : {res['attribution_delta_percent']:.2f}%"
      f"  ({res['attribution_share_percent']:.0f}% of the total)")
w = res["wder_detail"]
print(f"   WDER (misattributed words)        : {w['wder_percent']:.2f}%"
      f"  ({w['misattributed_words']} of {w['scored_words']} recognised words)")
print(f"   S / D / I                         : {res['substitutions']} / "
      f"{res['deletions']} / {res['insertions']}")
print(f"   speaker mapping chosen            : {res['best_speaker_mapping']}")

print("\n" + "=" * 78)
print("3. VERDICT")
print("=" * 78)
for line in [res["verdict"][i:i + 74] for i in range(0, len(res["verdict"]), 74)]:
    print("   " + line)

hyp_n, ref_n = res["total_hyp_words"], res["total_ref_words"]
if ref_n and abs(hyp_n - ref_n) / ref_n > 0.15:
    print(f"\n   WARNING: hypothesis has {100 * (hyp_n - ref_n) / ref_n:+.0f}% the words of the")
    print("   reference. A gap that large usually means the ground truth and the audio")
    print("   do not describe the same thing - check the GT before trusting the cpWER.")
