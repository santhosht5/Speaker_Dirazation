import sys, types
from pathlib import Path
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent / "repo"
sys.path.insert(0, str(REPO / "audio_gt_studio")); sys.path.insert(0, str(ROOT))
for _n in ("librosa", "soundfile"):
    try: __import__(_n)
    except Exception: sys.modules[_n] = types.ModuleType(_n)
from src.evaluation import compute_cpwer as repo_cpwer     # noqa: E402
from src.models import TranscriptSegment                    # noqa: E402
import diag, simulate as sim                                # noqa: E402

REPO_NORM = dict(drop_fillers=False, canonicalise=False, expand_numbers=False)
GOOD_NORM = dict(drop_fillers=True, canonicalise=True, expand_numbers=True)

def ts(segs):
    return [TranscriptSegment(segment_id=s.segment_id, start=s.start, end=s.end,
                              speaker=s.speaker, text=s.text, words=s.words or []) for s in segs]
