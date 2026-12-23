# cpWER analysis harness

Supporting scripts for [`../CPWER_ANALYSIS.md`](../CPWER_ANALYSIS.md). Not part of the
application - these exist to measure and reproduce the cpWER findings.

## Diagnose a real run

```bash
pip install pyannote.metrics rapidfuzz
python check_run.py <ground_truth.json|.csv> <data/projects/<id>/model_output/combined_segments.json>
```

Prints whether the per-word speaker fix engaged, whether an extra speaker stream crept
in, and how the cpWER splits into transcription vs speaker-assignment error.

## Reproduce the experiments

| script | purpose |
|---|---|
| `simulate.py` | builds Whisper/NeMo-style hypotheses from the ground truth, one error source at a time |
| `diag.py` | standalone WER / cpWER / WDER / DER / JER |
| `run_experiments.py` | the V0–V6 variant table |
| `run_mechanism.py` | gap sensitivity, turn-crossing rates, route comparison |
| `run_decomposition.py` | `meeteval` cpWER / ORC-WER / DI-cpWER cross-check (`pip install meeteval`) |
| `run_patch_validation.py` | before/after through the repo's own `align_whisper_and_nemo` and `compute_cpwer` |

`_common.py` stubs `librosa`/`soundfile` so the repo's modules import without the full
audio stack.

## Caveat

The hypotheses are **simulated from the ground truth**, not produced by a real
Whisper+NeMo run - the `.wav` files are gitignored. The mechanism and direction are
sound; absolute percentages on real audio will differ. See section 10 of the analysis.

## Results

`results_experiments.json` and `results_patch_validation.json` hold the raw numbers
behind the tables in the analysis document.
