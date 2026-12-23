"""Validate the PATCHED repo code against the real verified Ground Truth.

Feeds Whisper-like segments + NeMo-like turns through the repo's own
align_whisper_and_nemo() and scores with the repo's own compute_cpwer(),
comparing the original implementation against the patched one.
"""
from __future__ import annotations
import subprocess, sys, types, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent / "repo"
sys.path.insert(0, str(REPO / "audio_gt_studio")); sys.path.insert(0, str(ROOT))
for _n in ("librosa", "soundfile"):
    try: __import__(_n)
    except Exception: sys.modules[_n] = types.ModuleType(_n)

import simulate as sim
from src.models import TranscriptSegment


def whisper_payload(segs):
    """Exactly the shape transcribe_with_whisper() returns."""
    return [{"start": s.start, "end": s.end, "text": s.text,
             "words": [{"word": w["word"], "start": w["start"], "end": w["end"],
                        "probability": 0.9} for w in (s.words or [])]} for s in segs]


def raw_nemo_turns(gt, **kw):
    """Raw Sortformer-style turns, with raw speaker ids, BEFORE normalisation.

    Routing these through each version's own _normalize_nemo_speaker_map() is what
    exercises the third-label handling.
    """
    label = {}
    out = []
    for t in sim.diarizer_turns(gt, **kw):
        if t["speaker"] not in label:
            label[t["speaker"]] = f"speaker_{len(label)}"
        out.append({"start": t["start"], "end": t["end"],
                    "raw_speaker": label[t["speaker"]]})
    return out


def ts(segs):
    return [TranscriptSegment(segment_id=s.segment_id, start=s.start, end=s.end,
                              speaker=s.speaker, text=s.text, words=s.words or []) for s in segs]


rows = {}
for p in sorted(REPO.glob("*.csv")):
    gt = sim.with_word_times(sim.load_gt_csv(p))
    gt_ts = ts(gt)
    rendered = sim.render_asr_style(gt)
    w_clean = whisper_payload(sim.whisper_segmentation(gt, gap=0.45))
    w_real = whisper_payload(sim.whisper_segmentation(rendered, drop_overlap_shorter_than=0.8))
    raw_oracle = raw_nemo_turns(gt)
    raw_noisy = raw_nemo_turns(gt, jitter=0.3, seed=7, extra_speaker_turns=6)

    out = {}
    for tag, align_mod in (("before", "HEAD"), ("after", "WORKTREE")):
        if tag == "before":
            # import the ORIGINAL implementation from the pristine commit
            base = ROOT / "_base_src"
            if not base.exists():
                subprocess.run(["git", "-C", str(REPO), "worktree", "add", "-q",
                                str(base), "e67057e"], check=True)
            sys.path.insert(0, str(base / "audio_gt_studio"))
            for m in [k for k in sys.modules if k.startswith("src.")] + ["src"]:
                sys.modules.pop(m, None)
            from src.diarization import align_whisper_and_nemo as align
            from src.diarization import _normalize_nemo_speaker_map as normmap
            from src.evaluation import compute_cpwer as score
            sys.path.pop(0)
        else:
            for m in [k for k in sys.modules if k.startswith("src.")] + ["src"]:
                sys.modules.pop(m, None)
            from src.diarization import align_whisper_and_nemo as align
            from src.diarization import _normalize_nemo_speaker_map as normmap
            from src.evaluation import compute_cpwer as score

        turns_oracle = normmap(raw_oracle, expected_speakers=2)
        turns_noisy = normmap(raw_noisy, expected_speakers=2)
        res = {}
        for scenario, wp, tp in (("clean text + oracle diarizer", w_clean, turns_oracle),
                                 ("realistic (ASR text + jittered dz + 3rd label)", w_real, turns_noisy)):
            combined = align(wp, tp)
            r = score(gt_ts, combined)
            res[scenario] = {"cpwer": r["cpwer_percent"], "wer": r.get("wer_percent"),
                             "attr": r.get("attribution_delta_percent"),
                             "S": r["substitutions"], "D": r["deletions"], "I": r["insertions"],
                             "segs": len(combined),
                             "spk": sorted({s.speaker for s in combined})}
        out[tag] = res
    rows[p.name] = out

    print("\n" + "=" * 104); print(p.name); print("=" * 104)
    for scenario in out["after"]:
        b, a = out["before"][scenario], out["after"][scenario]
        print(f"\n  {scenario}")
        print(f"    {'':<10}{'cpWER':>9}{'S':>7}{'D':>7}{'I':>7}{'#segs':>7}   speakers in hypothesis")
        print(f"    {'before':<10}{b['cpwer']:>8.2f}%{b['S']:>7}{b['D']:>7}{b['I']:>7}{b['segs']:>7}   {b['spk']}")
        print(f"    {'after':<10}{a['cpwer']:>8.2f}%{a['S']:>7}{a['D']:>7}{a['I']:>7}{a['segs']:>7}   {a['spk']}")
        print(f"    -> cpWER {b['cpwer']:.2f}% -> {a['cpwer']:.2f}%  "
              f"({100 * (b['cpwer'] - a['cpwer']) / b['cpwer']:.0f}% relative reduction)"
              if b['cpwer'] else "")
        if a.get("wer") is not None:
            print(f"    -> after: transcription {a['wer']:.2f}% + speaker assignment {a['attr']:.2f}%")
(ROOT / "results_patch_validation.json").write_text(json.dumps(rows, indent=2))
print(f"\nWritten: {ROOT / 'results_patch_validation.json'}")
