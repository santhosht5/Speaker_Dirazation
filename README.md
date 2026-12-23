# Two-Speaker Audio Transcription, Diarization & cpWER Evaluation

This repository contains **Audio GT Studio** ([`audio_gt_studio/`](audio_gt_studio/)), a Streamlit application for two-speaker audio inspection, OpenAI Whisper transcription, NVIDIA NeMo speaker diarization, Audacity-style Ground Truth preparation, and **cpWER** evaluation — along with sample verified Ground Truth files (`.json` / `.csv`).

## Repository Contents

| Path | Description |
| --- | --- |
| [`audio_gt_studio/`](audio_gt_studio/) | Main Streamlit web application (`app.py`, 9-step UI in `src/ui/`, core pipeline in `src/`, unit tests in `tests/`) |
| [`CPWER_ANALYSIS.md`](CPWER_ANALYSIS.md) | Why cpWER was high, what was fixed, final results and how to run it |
| [`results/`](results/) | Model output and cpWER reports for `audio_01` and `audio_02` |
| `*_verified_ground_truth.*` / `*_gt.*` | Sample manually verified Ground Truth transcripts (`.json` / `.csv`) ready to upload in Step 7 or Step 8 |

> Large `.wav` / `.mp3` / `.zip` recordings and runtime session folders (`audio_gt_studio/data/`) are excluded via [`.gitignore`](.gitignore) so the repository stays lightweight for GitHub.

## How the Workflow Runs

1. **Upload & Inspect (`Steps 1–2`)**: Keeps the original audio untouched while analyzing RMS loudness, SNR, clipping, and Silero VAD speech/silence balance.
2. **Route & Pre-process (`Steps 3–4`)**: Selects Original vs. Enhanced audio (optional DeepFilterNet), converts to 16 kHz PCM WAV, preserves stereo channels, and chunks long recordings (>600s with 2s overlap) without trimming silence.
3. **Transcribe & Diarize (`Step 5`)**: Runs **OpenAI Whisper** (`word_timestamps=True`) and **NVIDIA NeMo Sortformer** (`nvidia/diar_streaming_sortformer_4spk-v2.1`), saving raw model outputs separately.
4. **Correct & Verify Ground Truth (`Steps 6–7`)**: Provides segment audio playback, word editing, `Speaker 1` / `Speaker 2` assignment, split/merge, overlap flags, and external GT import (`.json`, `.csv`, or Audacity `.txt`) without requiring word-level timestamps.
5. **Evaluate & Export (`Steps 8–9`)**: Computes permutation-invariant **cpWER** (`(S + D + I) / N_ref`, with no DER or timestamp-based diagnostics) comparing raw model output against verified Ground Truth, and exports individual artifacts or a complete `.zip` project archive.

See [`audio_gt_studio/README.md`](audio_gt_studio/README.md) for detailed architecture and module documentation.

## Running Locally (Windows PowerShell)

```powershell
cd audio_gt_studio
powershell -ExecutionPolicy Bypass -File .\run_app.ps1 -Port 8502
```

If setting up from scratch on a new machine:

```powershell
cd audio_gt_studio
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
powershell -ExecutionPolicy Bypass -File .\run_app.ps1 -Port 8502
```

Run tests:

```powershell
cd audio_gt_studio
.\.venv\Scripts\python.exe -m pytest -q
```
