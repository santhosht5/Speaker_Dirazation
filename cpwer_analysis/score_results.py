"""Score everything in results/ against the ground truth and write the cpWER reports.

    python cpwer_analysis/score_results.py

Needs no audio and no models. For each recording folder it scores
combined_segments.json (now) and before/combined_segments.json (original code), and
writes a cpwer_report.json next to each, plus results/summary.csv.
"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
sys.path.insert(0, str(REPO / "audio_gt_studio"))

from src.evaluation import compute_cpwer  # noqa: E402
from src.models import TranscriptSegment  # noqa: E402

# The scoring rules the app had originally: only lowercase and punctuation removal.
STRICT = {"drop_fillers": False, "canonicalise": False, "collapse_numbers": False,
          "keep_unintelligible_marker": True}


def load(path: Path) -> list[TranscriptSegment]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["segments"] if isinstance(data, dict) else data
    return [TranscriptSegment(str(i), r["start"], r["end"], r["speaker"], r["text"]) for i, r in enumerate(rows)]


def score(hyp_path: Path) -> dict:
    name = hyp_path.relative_to(RESULTS).parts[0]
    ref, hyp = load(RESULTS / name / "ground_truth.json"), load(hyp_path)
    report = compute_cpwer(ref, hyp)
    strict = compute_cpwer(ref, hyp, **STRICT)
    report["strict_cpwer_percent"] = strict["cpwer_percent"]
    hyp_path.with_name("cpwer_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return {
        "recording": name, "version": "before" if hyp_path.parent.name == "before" else "now",
        "cpwer_percent": report["cpwer_percent"], "strict_cpwer_percent": strict["cpwer_percent"],
        "errors": report["total_errors"], "wrong_words": report["substitutions"],
        "missed_words": report["deletions"], "extra_words": report["insertions"],
        "ground_truth_words": report["total_ref_words"],
    }


def main() -> None:
    paths = sorted(p for p in RESULTS.rglob("combined_segments.json")
                   if (RESULTS / p.relative_to(RESULTS).parts[0] / "ground_truth.json").exists())
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = sorted(pool.map(score, paths), key=lambda r: (r["recording"], r["version"]))
    with open(RESULTS / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['recording']}  {r['version']:6}  cpWER {r['cpwer_percent']:6.2f}%   strict {r['strict_cpwer_percent']:6.2f}%   errors {r['errors']}")


if __name__ == "__main__":
    main()
