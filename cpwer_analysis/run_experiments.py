"""Experiment 1: where does the high cpWER actually come from?"""
from __future__ import annotations
import json
from _common import ROOT, REPO, repo_cpwer, ts, diag, sim, REPO_NORM, GOOD_NORM


def run(gt, hyp, label):
    r = repo_cpwer(ts(gt), ts(hyp))
    d_repo = diag.diagnose(gt, hyp, with_der=False, **REPO_NORM)
    d = diag.diagnose(gt, hyp, collar=0.25, **GOOD_NORM)
    return {"variant": label, "repo_cpwer": r["cpwer_percent"],
            "repo_S": r["substitutions"], "repo_D": r["deletions"], "repo_I": r["insertions"],
            "hyp_speakers": len({s.speaker for s in hyp}),
            "cpwer_repo_norm": round(d_repo["cpwer"] * 100, 2),
            "cpwer": round(d["cpwer"] * 100, 2), "wer": round(d["wer"] * 100, 2),
            "attr_delta": round(d["attribution_delta"] * 100, 2),
            "attr_share": round(d["attribution_share"] * 100, 1),
            "wder": round(d["wder"] * 100, 2), "misattr_words": d["misattributed_words"],
            "der": round(d["time"]["der"] * 100, 2) if "der" in d.get("time", {}) else None,
            "jer": round(d["time"]["jer"] * 100, 2) if "jer" in d.get("time", {}) else None,
            "ref_words": d["ref_words"], "hyp_words": d["hyp_words"], "n_hyp_segments": len(hyp)}


def experiments(gt_path):
    gt = sim.with_word_times(sim.load_gt_csv(gt_path))
    oracle = sim.diarizer_turns(gt)
    w = sim.whisper_segmentation(gt)
    rendered = sim.render_asr_style(gt)
    wr = sim.whisper_segmentation(rendered, drop_overlap_shorter_than=0.8)
    noisy = sim.diarizer_turns(gt, jitter=0.3, seed=7, extra_speaker_turns=6)
    v6 = sim.attribute_segment_level(w, sim.diarizer_turns(gt, extra_speaker_turns=6, seed=7))
    return [
        run(gt, gt, "V0 oracle (hyp == GT)"),
        run(gt, sim.attribute_segment_level(w, oracle),
            "V1 segment-level attribution (perfect text, oracle dz)"),
        run(gt, sim.attribute_word_level(w, oracle),
            "V2 word-level attribution (perfect text, oracle dz)"),
        run(gt, rendered, "V3 ASR text rendering only (perfect speakers)"),
        run(gt, sim.attribute_segment_level(wr, noisy), "V4 realistic pipeline (today's code)"),
        run(gt, sim.collapse_minor_speakers(sim.attribute_word_level(wr, noisy), 2),
            "V5 + word-level attribution + collapse extra speakers"),
        run(gt, v6, "V6 3rd Sortformer label -> 'Unassigned' stream"),
        run(gt, sim.collapse_minor_speakers(v6, 2), "V6b same, extra label collapsed"),
    ]


def main():
    allrows = {}
    for p in sorted(REPO.glob("*.csv")):
        print("\n" + "=" * 120); print(f"GROUND TRUTH: {p.name}"); print("=" * 120)
        rows = experiments(p); allrows[p.name] = rows
        hdr = (f"{'variant':<56}{'repoCPWER':>11}{'cpWER':>8}{'WER':>8}"
               f"{'attrD':>8}{'attr%':>7}{'WDER':>7}{'DER':>7}{'JER':>7}")
        print(hdr); print("-" * len(hdr))
        for r in rows:
            print(f"{r['variant']:<56}{r['repo_cpwer']:>10.2f}%{r['cpwer']:>7.2f}%{r['wer']:>7.2f}%"
                  f"{r['attr_delta']:>7.2f}%{r['attr_share']:>6.1f}%{r['wder']:>6.2f}%"
                  f"{(r['der'] if r['der'] is not None else float('nan')):>6.2f}%"
                  f"{(r['jer'] if r['jer'] is not None else float('nan')):>6.2f}%")
    (ROOT / "results_experiments.json").write_text(json.dumps(allrows, indent=2))
    print(f"\nWritten: {ROOT / 'results_experiments.json'}")


main()
