# Two-Speaker Audio Transcription, Diarization & Ground Truth Studio

A modular **Streamlit** web application (`audio_gt_studio`) for end-to-end two-speaker audio inspection, preprocessing, speech-to-text transcription (**OpenAI Whisper**), speaker diarization (**NVIDIA NeMo**), Audacity-style timeline review/correction, Ground Truth verification, and **cpWER** (Concatenated minimum-Permutation Word Error Rate) evaluation.

---

## How It Works (Architecture & 9-Step Pipeline)

Each uploaded audio recording gets its own isolated project folder under `audio_gt_studio/data/projects/<project_id>/` (`original/`, `processed/`, `model_output/`, `corrected/`, `ground_truth/`, `evaluation/`, `exports/`) so original audio, raw model baselines, manual corrections, and locked Ground Truth never overwrite one another.

```
Step 1: Upload Audio
   │  (Saves untouched copy in original/, extracts sample rate, channels, duration)
   ▼
Step 2: Audio Quality Inspection
   │  (RMS loudness, estimated SNR, clipping ratio, Silero VAD speech/silence, optional NISQA & AADD)
   ▼
Step 3: Select Audio Route
   │  (Recommends Original, Enhanced via DeepFilterNet if installed, or Manual Review)
   ▼
Step 4: Automatic Pre-processing
   │  (Validates audio, resamples to 16 kHz PCM WAV, preserves stereo channels, chunks >600s with 2s overlap)
   ▼
Step 5: Whisper + NVIDIA NeMo Sortformer Baseline
   │  (OpenAI Whisper word-level ASR + NeMo Sortformer diarization, aligned into baseline segments)
   ▼
Step 6: Review & Correct (Audacity-Inspired Timeline)
   │  (Segment playback, text correction, Speaker 1/2 assignment, split/merge, overlap flags)
   ▼
Step 7: Verify Ground Truth
   │  (Validation checks + upload external .json/.csv/.txt GT or lock verified segments into ground_truth/)
   ▼
Step 8: cpWER Evaluation
   │  (Permutation-invariant Levenshtein WER per speaker: S, D, I, and cpWER %)
   ▼
Step 9: Save & Export
      (Separate downloads for raw model output, corrected draft, verified GT, cpWER report, and full ZIP archive)
```

### Step-by-Step Breakdown

1. **Upload Audio ([`src/ui/step1_upload.py`](src/ui/step1_upload.py))**: Accepts `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`, `.aac`, or `.wma`. Copies the exact file untouched into `original/` and records `AudioMetadata`.
2. **Inspect Quality ([`src/inspection.py`](src/inspection.py))**: Computes RMS level (`dBFS`), estimated SNR (`dB`), clipping ratio, and active speech ratio via **Silero VAD** (plus optional **NISQA** / **AADD** if installed — never fakes scores when optional packages are missing).
3. **Select Audio Route ([`src/route_selector.py`](src/route_selector.py))**: Recommends `Original`, `Enhanced` (using **DeepFilterNet** if installed), or `Manual Review` based on SNR, clipping, and loudness thresholds.
4. **Pre-process Audio ([`src/preprocess.py`](src/preprocess.py))**: Converts audio to 16 kHz PCM WAV without trimming or splitting on silence, preserves separated stereo channels (`channel_1_16k.wav` / `channel_2_16k.wav`), and splits recordings longer than `max_chunk_seconds` (default `600s`) with `2.0s` overlap so long files do not run out of memory.
5. **Whisper + NeMo Pipeline ([`src/transcription.py`](src/transcription.py), [`src/diarization.py`](src/diarization.py))**:
   - Runs **Whisper** (`large-v3-turbo` by default) with word timestamps, through `faster-whisper` when installed. If each speaker is on their own channel, the channels are transcribed separately.
   - Runs **NVIDIA NeMo Sortformer** (`nvidia/diar_streaming_sortformer_4spk-v2.1`, overlap-aware 2-speaker diarization).
   - Stores raw `whisper_segments.json`, `nemo_turns.json`, and aligned `combined_segments.json` in `model_output/`.
6. **Review & Correct ([`src/correction.py`](src/correction.py), [`src/ui/step6_correction.py`](src/ui/step6_correction.py))**:
   - Audacity-style timeline player (`render_audacity_timeline_player`) with per-segment audio slicing (`slice_audio_to_wav_bytes`).
   - Edit text (fix wrong words, add missing words, remove extra words), switch `Speaker 1` / `Speaker 2`, split mixed-speaker segments, merge adjacent same-speaker segments, or mark `[unintelligible]` — with no manual word-level timestamp annotation required.
   - **Overlapping Speech Preservation**: True overlapping speech intervals are preserved separately with their own start/end timestamps and speaker labels (`detect_overlapping_segments`) instead of forcing sequential non-overlapping boundaries.
7. **Verify Ground Truth ([`src/ui/step7_ground_truth.py`](src/ui/step7_ground_truth.py), [`src/storage.py`](src/storage.py))**:
   - Checks that all segments have valid timestamps, non-empty text, assigned speakers (`Speaker 1` or `Speaker 2`), and reviewed overlaps (`validate_ground_truth_segments`).
   - Supports importing external Ground Truth files (`.json`, `.csv`, or Audacity label `.txt`) via `parse_uploaded_ground_truth`.
8. **cpWER Evaluation ([`src/evaluation.py`](src/evaluation.py), [`src/ui/step8_evaluation.py`](src/ui/step8_evaluation.py))**:
   - Concatenates normalized words (`normalize_text`) chronologically per speaker for Reference (Ground Truth) and Hypothesis (raw `combined_segments.json`).
   - Evaluates all valid speaker label permutations (`itertools.permutations`) using Levenshtein word alignment (`levenshtein_alignment`) and selects the permutation with the lowest total edit distance (`S + D + I`):
     $$\text{cpWER} = \frac{S + D + I}{N_{\text{ref}}}$$
   - Reports overall `cpWER %`, speaker-wise WER breakdown (`S`, `D`, `I`), optimal speaker permutation mapping, and word-level diff HTML (no DER or timestamp-based mismatch diagnostics).
9. **Save & Export ([`src/ui/step9_export.py`](src/ui/step9_export.py))**: Exports JSON/CSV files individually or packages the entire project (audio, outputs, Ground Truth, evaluation) into a downloadable `.zip` archive (`build_project_zip_bytes`).

---

## Project Structure

```
audio_gt_studio/
├── app.py                   # Streamlit entrypoint, sidebar session switcher & 9-step router
├── requirements.txt         # Core Python dependencies
├── setup_env.ps1            # Windows PowerShell virtual environment setup
├── run_app.ps1              # Windows PowerShell launcher (default port 8502)
├── pytest.ini               # Pytest configuration
├── .gitignore               # Excludes .venv/, local data/, media files, caches
├── src/
│   ├── config.py            # Constants, speaker labels, workflow steps, FFmpeg PATH helper
│   ├── models.py            # ProjectState, TranscriptSegment, AudioMetadata dataclasses
│   ├── storage.py           # Project persistence, external GT parsing (.json/.csv/.txt), ZIP export
│   ├── audio_utils.py       # WAV slicing, waveform peaks, metadata extraction
│   ├── inspection.py        # Audio metrics + Silero VAD + optional NISQA/AADD
│   ├── route_selector.py    # Quality-based routing + optional DeepFilterNet enhancement
│   ├── preprocess.py        # 16 kHz PCM conversion, stereo extraction, chunking manifest
│   ├── transcription.py     # OpenAI Whisper transcription with word timestamps
│   ├── diarization.py       # NVIDIA NeMo Sortformer diarization + Whisper/NeMo alignment
│   ├── correction.py        # Segment edit/split/merge, overlap detection, GT validation
│   ├── evaluation.py        # Permutation-invariant Levenshtein cpWER evaluator
│   └── ui/                  # Step 1–9 Streamlit UI modules & timeline player component
└── tests/                   # Automated unit & integration tests (pytest)
```

---

## Quick Start (Windows PowerShell)

### 1. Create or reuse environment
```powershell
cd audio_gt_studio
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
```

> **Note:** On Windows with NVIDIA GPUs, install the matching CUDA build of PyTorch before or alongside `requirements.txt` if you want GPU acceleration for Whisper and NeMo. `ffmpeg` is handled automatically via `imageio-ffmpeg` (`ensure_ffmpeg_on_path`) if system `ffmpeg` is not on `PATH`.

### 2. Launch the Streamlit app
```powershell
cd audio_gt_studio
powershell -ExecutionPolicy Bypass -File .\run_app.ps1 -Port 8502
```
Open **http://localhost:8502** in your browser.

### 3. Run automated tests
```powershell
cd audio_gt_studio
.\.venv\Scripts\python.exe -m pytest -q
```
