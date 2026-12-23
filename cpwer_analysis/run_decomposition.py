"""Experiment 3: textbook decomposition of cpWER with meeteval (CHiME/NOTSOFAR tooling).

  DI-cpWER : speaker labels are free            -> pure TRANSCRIPTION error floor
  ORC-WER  : whole hyp segments may be re-assigned -> error left if segment->speaker
                                                      assignment were perfect
  cpWER    : the headline number

  cpWER  - ORC-WER   = cost of assigning segments to the WRONG speaker
  ORC-WER- DI-cpWER  = cost of segments that CONTAIN two speakers (unfixable without
                       splitting the segment: exactly the repo's bug)
"""
from __future__ import annotations
import logging, json
from dataclasses import replace
logging.disable(logging.WARNING)
import meeteval.wer as W
from meeteval.io.seglst import SegLST
from _common import ROOT, REPO, repo_cpwer, ts, diag, sim, GOOD_NORM


def seglst(segs, per_word=False):
    rows = []
    for i, s in enumerate(sorted(segs, key=lambda x: (x.start, x.end))):
        toks = diag.normalize_text(s.text, **GOOD_NORM)
        if not toks:
            continue
        if per_word:
            for t in toks:
                rows.append({"session_id": "s", "speaker": s.speaker, "words": t,
                             "segment_index": len(rows), "start_time": s.start, "end_time": s.end})
        else:
            rows.append({"session_id": "s", "speaker": s.speaker, "words": " ".join(toks),
                         "segment_index": i, "start_time": s.start, "end_time": s.end})
    return SegLST(rows)


def decompose(gt, hyp, with_dicp=True):
    r, h = seglst(gt), seglst(hyp)
    cp = W.cp_word_error_rate(r, h)
    orc = W.orc_word_error_rate(r, h)
    # Per-word DI-cpWER is the expensive one; the speaker-agnostic WER is a cheap
    # stand-in for the same quantity and agrees with it closely.
    dicp = (W.greedy_di_cp_word_error_rate(seglst(gt, True), seglst(hyp, True)) if with_dicp
            else type("X", (), {"error_rate": diag.diagnose(gt, hyp, with_der=False, **GOOD_NORM)["wer"]})())
    return {"cpwer": cp.error_rate, "orcwer": orc.error_rate, "dicpwer": dicp.error_rate,
            "cp_S": cp.substitutions, "cp_D": cp.deletions, "cp_I": cp.insertions, "N": cp.length}


def per_channel_hypothesis(gt):
    out = []
    for spk in sorted({s.speaker for s in gt}):
        for s in sim.whisper_segmentation([x for x in gt if x.speaker == spk], gap=0.45):
            out.append(replace(s, speaker=spk, segment_id=f"{spk}_{s.segment_id}",
                               words=[{**w, "speaker": spk} for w in (s.words or [])]))
    return sorted(out, key=lambda s: (s.start, s.end))


out_all = {}
for p in sorted(REPO.glob("*.csv")):
    gt = sim.with_word_times(sim.load_gt_csv(p))
    oracle = sim.diarizer_turns(gt)
    noisy = sim.diarizer_turns(gt, jitter=0.3, seed=7, extra_speaker_turns=6)
    rendered = sim.render_asr_style(gt)
    w = sim.whisper_segmentation(gt, gap=0.45)
    wr = sim.whisper_segmentation(rendered, drop_overlap_shorter_than=0.8)

    variants = {
        "V0 hyp == GT": gt,
        "V1 segment-level attr (perfect text, oracle dz)": sim.attribute_segment_level(w, oracle),
        "V2 word-level attr (perfect text, oracle dz)": sim.attribute_word_level(w, oracle),
        "V4 realistic, current code": sim.attribute_segment_level(wr, noisy),
        "V5 realistic + both fixes": sim.collapse_minor_speakers(
            sim.attribute_word_level(wr, noisy), 2),
        "V7 dual-channel (1 Whisper pass per channel)": per_channel_hypothesis(gt),
    }
    print("\n" + "=" * 122); print(p.name); print("=" * 122)
    print(f"{'variant':<50}{'repo':>8}{'cpWER':>8}{'ORC':>8}{'DI-cp':>8}"
          f"{'wrong-speaker':>16}{'mixed-segment':>15}{'transcription':>15}")
    print("-" * 122)
    rows = {}
    for name, h in variants.items():
        d = decompose(gt, h, with_dicp=name.startswith(("V0", "V1", "V2")))
        rp = repo_cpwer(ts(gt), ts(h))["cpwer_percent"]
        wrong, mixed = d["cpwer"] - d["orcwer"], d["orcwer"] - d["dicpwer"]
        rows[name] = {**d, "repo_cpwer": rp, "wrong_speaker": wrong, "mixed_segment": mixed}
        print(f"{name:<50}{rp:>7.1f}%{d['cpwer'] * 100:>7.2f}%{d['orcwer'] * 100:>7.2f}%"
              f"{d['dicpwer'] * 100:>7.2f}%{wrong * 100:>15.2f}%{mixed * 100:>14.2f}%"
              f"{d['dicpwer'] * 100:>14.2f}%", flush=True)
    out_all[p.name] = rows
(ROOT / "results_decomposition.json").write_text(json.dumps(out_all, indent=2))
print(f"\nWritten: {ROOT / 'results_decomposition.json'}")
