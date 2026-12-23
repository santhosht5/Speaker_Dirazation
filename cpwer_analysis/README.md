# cpWER scripts

Start with [`../CPWER_ANALYSIS.md`](../CPWER_ANALYSIS.md). It has the problem, the fix, the
results and how to run everything.

| Script | What it does |
|---|---|
| `run_pipeline.py` | runs Whisper + NeMo on a recording and saves the output in `results/` |
| `score_results.py` | scores everything in `results/` and writes the cpWER reports |
| `check_run.py` | shows if the errors in one run come from the words or the speakers |

The other scripts and the two `results_*.json` files here are from early experiments on
simulated data. They are not the real results.
