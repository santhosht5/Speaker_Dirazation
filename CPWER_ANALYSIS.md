# Why cpWER was high, and how we fixed it

Everything about the cpWER problem is in this one file: what went wrong, what we changed,
the final results, and how to run it yourself.

## The short version

- cpWER was high because of **both** problems: words given to the wrong speaker, and words
  transcribed wrongly.
- We fixed both and tested on two real recordings, `audio_01` and `audio_02`.
- Total errors dropped from **615 to 411, which is 33% fewer**.

| Recording | cpWER before | cpWER now | Errors before | Errors now |
|---|---|---|---|---|
| audio_01 | 17.16% | **14.37%** | 326 | 273 |
| audio_02 | 13.83% | **6.61%** | 289 | 138 |
| Both together | 15.42% | **10.30%** | 615 | 411 |

Lower is better.

## What the words mean

- **Ground truth (GT):** the correct transcript, with the correct speaker on every line. We
  compare the model's output against it.
- **WER:** how many words are wrong, ignoring who said them.
- **cpWER:** how many words are wrong *or* given to the wrong speaker. A correct word under
  the wrong speaker counts as two errors: missing for one person, extra for the other.

## What went wrong, and the fix

| # | Problem | Fix |
|---|---|---|
| 1 | Whisper's segments sometimes contain both speakers, but the whole segment got one speaker label. | Each word now gets its own speaker, and the segment is split where the speaker changes. |
| 2 | The `base` Whisper model was too weak and misheard a lot of words. | The default is now `large-v3-turbo`, run through `faster-whisper`. |
| 3 | When each person was on their own channel, we mixed the channels together and then tried to separate the voices again. | If the two channels really are two different speakers, each one is transcribed separately. The channel tells us the speaker. |
| 4 | Whisper could get stuck. In one test it repeated "Yeah." for almost 10 minutes. | Whisper no longer uses its earlier output as a hint for the next part. |
| 5 | Long files are cut into chunks that overlap by 2 seconds, so words in the overlap could appear twice. | The repeated words are removed. |
| 6 | Harmless differences counted as errors, such as "okay" vs "ok", "um", or how a number is written. | Both transcripts are cleaned the same way before scoring. |

Our first version of fix 1 had two bugs of its own, now fixed. Some words ended up under
"Unassigned / Needs Review", and `70,000` was broken into `70 ,000`.

The changes are in `audio_gt_studio/src/`: `transcription.py` (2, 3, 4, 5), `diarization.py` (1)
and `evaluation.py` (6). The model choice is in `ui/step5_pipeline.py`.

## Results in detail

| Recording | Version | Wrong words | Missed words | Extra words | Total | GT words |
|---|---|---|---|---|---|---|
| audio_01 | before | 134 | 97 | 95 | 326 | 1900 |
| audio_01 | now | 92 | 40 | 141 | 273 | 1900 |
| audio_02 | before | 118 | 96 | 75 | 289 | 2089 |
| audio_02 | now | 47 | 71 | 20 | 138 | 2089 |

The numbers above use the cleaned-up scoring (fix 6) for both before and now, so the
comparison is fair. With the app's original scoring rules:

| Recording | Before | Now |
|---|---|---|
| audio_01 | 20.19% | 18.77% |
| audio_02 | 14.46% | 7.28% |

"Before" means Whisper `base` with the original speaker labelling. We ran it with the language
set to English and the repeated chunk words already removed.

## Why audio_01 is still at 14%

Part of the remaining error looks like gaps in the ground truth. Two different models (Whisper
and NVIDIA Parakeet) both hear **114 words that the ground truth does not have**. That is worth
about 6 points of cpWER.

Example at 13:31: the GT has only "No." but both models hear "No, no, I think we should cut the
call now".

The full list with times is in
[`ground_truth_words_to_check.csv`](results/audio_01/ground_truth_words_to_check.csv). Someone
should listen to those spots and correct the GT where needed. We have not changed the GT.

## What is in the results folder

```
results/
  summary.csv                         all scores in one table
  audio_01/  and  audio_02/
    combined_segments.json            final output: text + speaker
    cpwer_report.json                 full cpWER report, word by word
    ground_truth.json                 the GT we scored against
    whisper_segments.json             raw Whisper output
    nemo_turns.json                   raw NeMo speaker turns
    before/                           output and cpWER report from the original code
  audio_01/ground_truth_words_to_check.csv
```

The audio files are not in the repo because they are too big.

## How to run it

**1. Get the code and install (Windows PowerShell)**

```powershell
git clone https://github.com/santhosht5/Speaker_Dirazation.git
cd Speaker_Dirazation
git checkout fix/word-level-speaker-assignment
cd audio_gt_studio
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
```

Already have the project? Run `git pull`, then run `setup_env.ps1` again, because
`faster-whisper` is new.

**2. Run it in the app**

```powershell
powershell -ExecutionPolicy Bypass -File .\run_app.ps1 -Port 8502
```

1. Upload the audio and go through Steps 1 to 4.
2. In Step 5 choose `large-v3-turbo`, set the language to English, and run it. Old projects
   must run Step 5 again, otherwise you will be scoring the old output.
3. In Step 8 upload the ground truth and click **Calculate cpWER**.

**3. Or run it without the app** (from the main `Speaker_Dirazation` folder)

```powershell
$py = ".\audio_gt_studio\.venv\Scripts\python.exe"

# check our scores again: no audio needed, under a minute
& $py cpwer_analysis\score_results.py

# process a recording again
& $py cpwer_analysis\run_pipeline.py path\to\audio_01.wav
```

`run_pipeline.py` saves into `results/<file name>/` and replaces what is there. To score a new
recording, put its GT in that folder as `ground_truth.json` and run `score_results.py`.

The first run downloads the models (about 1.6 GB for Whisper). Transcribing took 5 to 6 minutes
per recording on a 12-core CPU without a GPU.

## Good to know

- We tested only two recordings, and chose the settings using those same two. Expect different
  numbers on other audio.
- The results here came from running the app's code directly. We did not click through the app
  screens.
- The saved speaker turns came from an earlier NeMo run on the same audio.
- An earlier version of this file showed much bigger improvements. Those came from simulated
  data, not real audio. Please use the numbers here instead.
