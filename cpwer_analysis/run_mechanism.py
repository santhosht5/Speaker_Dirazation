"""Experiment 2: WHY segment-level attribution is costly, and what the channels would give."""
from __future__ import annotations
from dataclasses import replace
from _common import REPO, repo_cpwer, ts, diag, sim, GOOD_NORM


def overlap_stats(gt):
    total = sum(s.end - s.start for s in gt)
    ov = 0.0
    for i, a in enumerate(gt):
        for b in gt[i + 1:]:
            if b.start >= a.end:
                break
            if b.speaker != a.speaker:
                ov += max(0.0, min(a.end, b.end) - max(a.start, b.start))
    span = max(s.end for s in gt) - min(s.start for s in gt)
    return (f"speech {total:.0f}s over {span:.0f}s, cross-speaker overlap "
            f"{ov:.1f}s = {100 * ov / total:.2f}% of speech")


def per_channel_hypothesis(gt):
    """Dual-channel route: one Whisper pass per channel; speaker = channel. No diarizer."""
    out = []
    for spk in sorted({s.speaker for s in gt}):
        for s in sim.whisper_segmentation([x for x in gt if x.speaker == spk], gap=0.45):
            out.append(replace(s, speaker=spk, segment_id=f"{spk}_{s.segment_id}",
                               words=[{**w, "speaker": spk} for w in (s.words or [])]))
    return sorted(out, key=lambda s: (s.start, s.end))


for p in sorted(REPO.glob("*.csv")):
    gt = sim.with_word_times(sim.load_gt_csv(p))
    oracle = sim.diarizer_turns(gt)
    print("\n" + "=" * 104); print(p.name); print("=" * 104)
    print("  GT:", overlap_stats(gt))

    print("\n  (a) Whisper gap sensitivity - perfect text + ORACLE diarizer, repo's segment-level attribution")
    print(f"      {'gap(s)':>7}{'#hypSeg':>9}{'turn-crossing segs':>21}{'repo cpWER':>12}{'cpWER':>8}{'WER':>8}{'WDER':>8}")
    for gap in (0.2, 0.45, 0.8, 1.5, 3.0):
        w = sim.whisper_segmentation(gt, gap=gap)
        cross = sum(len({x["speaker"] for x in s.words}) > 1 for s in w)
        h = sim.attribute_segment_level(w, oracle)
        d = diag.diagnose(gt, h, with_der=False, **GOOD_NORM)
        r = repo_cpwer(ts(gt), ts(h))
        print(f"      {gap:>7}{len(w):>9}{f'{cross} ({100 * cross / len(w):.0f}%)':>21}"
              f"{r['cpwer_percent']:>11.2f}%{d['cpwer'] * 100:>7.2f}%{d['wer'] * 100:>7.2f}%{d['wder'] * 100:>7.2f}%")

    print("\n  (b) Routes - perfect text throughout, so every point below is speaker-assignment cost")
    w = sim.whisper_segmentation(gt, gap=0.45)
    routes = {
        "mono + segment-level speaker (current code)": sim.attribute_segment_level(w, oracle),
        "mono + word-level speaker (fix 1)": sim.attribute_word_level(w, oracle),
        "dual-channel, one Whisper pass per channel": per_channel_hypothesis(gt),
    }
    print(f"      {'route':<46}{'repo cpWER':>12}{'cpWER':>8}{'WER':>8}{'WDER':>8}{'DER':>8}")
    for name, h in routes.items():
        d = diag.diagnose(gt, h, collar=0.25, **GOOD_NORM)
        r = repo_cpwer(ts(gt), ts(h))
        der = d.get("time", {}).get("der")
        print(f"      {name:<46}{r['cpwer_percent']:>11.2f}%{d['cpwer'] * 100:>7.2f}%"
              f"{d['wer'] * 100:>7.2f}%{d['wder'] * 100:>7.2f}%"
              f"{(der * 100 if der is not None else float('nan')):>7.2f}%")
