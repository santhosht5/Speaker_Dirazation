# cpWER investigation: why it was high, and what changed

**Repository:** `santhosht5/Speaker_Dirazation` (Audio GT Studio)
**Branch with the fix:** `fix/word-level-speaker-assignment`
**Date:** December 2026

---

## 1. TL;DR

cpWER was high because of a **speaker-assignment bug, not a transcription problem**.

Whisper cuts segments on silence and punctuation, *not* on speaker turns, so 28–58% of
its segments span a turn change. `align_whisper_and_nemo()` gave each whole segment a
single speaker label, so one speaker's words landed in the other speaker's transcript.
cpWER charges that **twice** - a deletion in the correct stream and an insertion in the
wrong one.

Measured on the repo's verified ground truth with a **perfect transcript and an oracle
diarizer**, so every point below is purely speaker assignment:

| file | cpWER | WER | diagnosis |
|---|---|---|---|
| `audio_01` | 21.61% | 0.22% | 99% of the error was speaker labels |
| `audio_02` | 13.52% | 0.24% | 98% of the error was speaker labels |
| `en_IN_DeliveryService_002` | 39.10% | 2.45% | 94% of the error was speaker labels |

The fix assigns a speaker **per word** and splits the segment wherever the speaker
changes. After the fix, cpWER on the same inputs: **2.96% / 0.67% / 15.22%**.

---

## 2. The original problem statement

> The main blocker is that cpWER is showing a high error rate when comparing the model
> output with the manually verified ground truth. Since cpWER considers both
> transcription accuracy and speaker assignment, errors like missing words, incorrect
> words, or wrong speaker labels can increase the overall error rate. The challenge is
> identifying whether the high error is mainly due to transcription issues or speaker
> misassignment.

That last sentence is exactly the right question. The answer turned out to be: almost
entirely speaker misassignment. The instinct to compute DER and JER separately was
sound - this document provides tooling that does it properly, plus the decomposition
that answers the question directly.

---

## 3. Why cpWER punishes speaker errors so hard

cpWER concatenates all words per speaker, tries every speaker-label permutation, and
takes the lowest total error:

```
cpWER = (Substitutions + Deletions + Insertions) / Reference_words
```

A single misattributed word is counted **twice**: it is missing from the stream it
belongs to (deletion) and present in a stream it does not belong to (insertion).

Smallest possible demonstration - identical words, one turn filed under the wrong
speaker:

```
cpWER  66.67%      <- looks catastrophic
WER     0.00%      <- the transcript is perfect
WDER   33.33%      <- 4 words carry the wrong speaker
```

This is why a near-perfect Whisper transcript produced a 20–40% cpWER. **cpWER alone
cannot tell you which problem you have.** You need the decomposition.

---

## 4. Root causes found

### 4.1 Whole-segment speaker labelling (the main cause)

`src/diarization.py` → `align_whisper_and_nemo()`:

```python
# BEFORE
assigned_speaker = max(totals.items(), key=lambda item: item[1])[0]   # majority overlap
for w in w_seg.get("words") or []:
    raw_words.append({..., "speaker": assigned_speaker})              # all words, one label
```

The function's own docstring claimed it *"splits at word level only when sequential"* -
the code never split. A concrete case:

```
0.0–4.0s  "so anyway that is what happened  yeah exactly right"
          └────── Speaker 1 ──────────────┘ └── Speaker 2 ──┘
```

The old code asked "who spoke most in this chunk?", answered Speaker 1, and labelled all
nine words Speaker 1. The last three words are then missing from Speaker 2 **and** wrongly
added to Speaker 1 - six cpWER errors from three correctly transcribed words.

**How often this happens** (perfect text + oracle diarizer, varying Whisper's silence gap):

| gap (s) | segments | turn-crossing | cpWER | WER |
|---|---|---|---|---|
| 0.20 | 70 | 29 (41%) | 16.25% | 0.22% |
| 0.45 | 57 | 33 (58%) | 21.61% | 0.22% |
| 0.80 | 47 | 30 (64%) | 27.56% | 0.22% |
| 1.50 | 40 | 30 (75%) | 27.56% | 0.22% |

(`audio_01`; the same pattern holds on all three files. WER never moves - the transcript
is perfect throughout. Every point of cpWER is speaker assignment.)

### 4.2 A third speaker stream from the 4-speaker Sortformer

`_normalize_nemo_speaker_map()` relabelled minor Sortformer labels as
`"Unassigned / Needs Review"`. That creates a **third hypothesis stream**, and because
the reference has only two speakers, cpWER pads the comparison and scores **every word of
the extra stream as an insertion**. Those labels are nearly always short blips of one of
the two real speakers, not a third person.

### 4.3 Normalisation counted annotation convention as word error

The old normaliser compared annotator conventions against ASR conventions literally:

| ground truth writes | Whisper writes | old result |
|---|---|---|
| `(uh)`, `(um)`, `(ah)` | nothing | deletion |
| `70,000` | `seventy thousand` | 2 substitutions |
| `95%` | `ninety five percent` | substitutions |
| `Mm-hmm.` | `Mhm` | substitution |
| `[unintelligible]` | nothing | deletion |

`en_IN_DeliveryService_002` contains **47 parenthetical fillers in 1,436 words (3.3%)** -
a pure deletion floor Whisper can never clear, because Whisper structurally does not
write hesitation sounds. Identical speech, differently written, cost **1.76–6.85% cpWER**
across the three files.

### 4.4 DER measured on the wrong timeline

If DER is computed on `combined_segments.json`, it scores **Whisper's silence-based
segment boundaries as if they were diarization output**. DER and JER must be computed on
the **raw NeMo speaker turns**.

---

## 5. Ground truth characteristics (useful context)

| file | segments | words | cross-speaker overlap | notes |
|---|---|---|---|---|
| `audio_01` | 135 | 1,841 | 20.2s = **2.59%** of speech | dual-channel; GT says `Speaker 1 = Channel 1 Speaker` |
| `audio_02` | 127 | 2,050 | 5.0s = **0.72%** of speech | speaker-imbalanced: 346 vs 1,704 words |
| `en_IN_DeliveryService_002` | 128 | 1,436 | 61.7s = **9.33%** of speech | 84 segments flagged `is_overlap`; 47 `(uh)`-type fillers |

The 9.33% overlap in `en_IN` is a hard floor for any **mono** pipeline: two people talking
at once cannot both be transcribed from a single mixed channel. This explains that file's
stubborn ~12% residual after the fix, and it is a genuine transcription limit, not
a speaker-assignment one.

---

## 6. The fix

### 6.1 `src/diarization.py` - speaker per word, split on change

```python
# AFTER
tagged = assign_word_speakers(raw_words, nemo_turns, hysteresis_margin_sec)

runs = []                                    # group consecutive words by speaker
for w in tagged:
    if runs and w["speaker"] == runs[-1][-1]["speaker"]:
        runs[-1].append(w)
    else:
        runs.append([w])
# each run becomes its own TranscriptSegment
```

New helpers:

- **`assign_word_speakers(words, nemo_turns, hysteresis_margin_sec=0.10)`** - speaker per
  word by maximum temporal overlap with NeMo turns. A one-word flip is only kept when the
  winning speaker beats the surrounding speaker by more than the margin, which suppresses
  single-word flicker from diarizer boundary jitter while still keeping genuine one-word
  backchannels ("Yeah.", "Okay.").
- **`_overlap_totals(start, end, turns)`** / **`_nearest_speaker(...)`** - shared overlap
  and fallback logic.

**Backward compatible:** a segment with no word timestamps cannot be split, so it keeps
the old majority-overlap behaviour.

> ⚠️ **This fix does nothing without word timestamps.** Whisper must run with
> `word_timestamps=True` and the `words` array must reach `align_whisper_and_nemo()`.
> If it is absent, every segment silently falls back to the old behaviour.

### 6.2 `src/diarization.py` - absorb stray Sortformer labels

Minor labels are now merged into the temporally nearest primary speaker, so the
hypothesis keeps exactly two streams instead of growing a third.

### 6.3 `src/evaluation.py` - normalisation and decomposition

`normalize_text()` now handles `(uh)` parentheticals, `[unintelligible]`/`[inaudible]`
markers, the hyphen/dash family, `70,000`, `95%`, and spelled-out numbers (collapsed to
digits, the direction Whisper's own `EnglishNumberNormalizer` uses, so either rendering
matches). Backchannel spellings and contractions are canonicalised.

**The original behaviour is preserved verbatim** behind flags:

```python
normalize_text(text, drop_fillers=False, canonicalise=False,
               collapse_numbers=False, keep_unintelligible_marker=True)
```

`compute_cpwer()` additionally returns `wer`, `wer_percent`, `attribution_delta`,
`attribution_delta_percent` and `attribution_share_percent`, so cpWER can be read as
transcription error plus speaker error.

### 6.4 `src/diagnostics.py` (new) - WDER, DER, JER

- **`compute_wder(ref, hyp)`** - Word Diarization Error Rate: of the words the ASR
  actually recognised, the fraction filed under the wrong speaker. Unlike cpWER it does
  not double-charge, so it is the honest size of the speaker problem.
- **`compute_der_jer(ref, raw_turns, collar=0.25)`** - DER and JER with missed detection,
  false alarm and speaker confusion broken out. Requires `pyannote.metrics`. Pass the
  **raw NeMo turns**, not the combined segments.
- **`diagnose(ref, hyp, raw_speaker_turns=None)`** - everything at once, plus a one-line
  verdict naming the dominant error source.

---

## 7. Results

Driving the repo's own `align_whisper_and_nemo()` and scoring with the repo's own
`compute_cpwer()`, original implementation vs patched:

| file | scenario | cpWER before | cpWER after | reduction | errors (S+D+I) |
|---|---|---|---|---|---|
| `audio_01` | clean | 21.61% | **2.96%** | −86% | 407 → 55 |
| `audio_01` | realistic | 24.43% | **4.91%** | −80% | 460 → 91 |
| `audio_02` | clean | 13.52% | **0.67%** | −95% | 284 → 14 |
| `audio_02` | realistic | 16.99% | **2.58%** | −85% | 357 → 54 |
| `en_IN` | clean | 39.10% | **15.22%** | −61% | 565 → 211 |
| `en_IN` | realistic | 43.94% | **19.84%** | −55% | 635 → 275 |

- **clean** = perfect transcript + oracle diarizer → the number is *purely* speaker-assignment cost.
- **realistic** = ASR-style text rendering + 0.3s diarizer boundary jitter + a spurious third Sortformer label.

### Independent cross-check with `meeteval`

Using the CHiME/NOTSOFAR reference implementation, `audio_01`'s 19.97% decomposes as:

| component | value | meaning |
|---|---|---|
| wrong-speaker | **16.19%** | segments filed under the wrong speaker - fixable |
| mixed-segment | 2.48% | segments containing two speakers - needs splitting |
| transcription | 1.30% | actual word errors |

### Route comparison (perfect text throughout)

| route | cpWER | WER | WDER | DER |
|---|---|---|---|---|
| mono + segment-level speaker (old) | 21.61% | 0.22% | 10.91% | 10.08% |
| mono + word-level speaker (the fix) | 5.05% | 0.22% | 1.62% | 1.55% |
| **dual-channel, one Whisper pass per channel** | **0.00%** | 0.00% | 0.00% | 0.05% |

---

## 8. Is a lower cpWER automatically good?

Lower is better - cpWER is an error rate, 0% is perfect, and it has **no upper bound**
(it can exceed 100% when the model inserts more words than the reference contains).

Rough reading for two-speaker conversational audio: under ~10% is good, 10–25% means
something structural is wrong, above ~40% usually means a broken assumption rather than a
weak model.

**But a lower cpWER is only good if you lowered it by fixing the system, not by weakening
the metric.** The guard is the denominator:

| file | N (legacy norm) | N (new norm) | change |
|---|---|---|---|
| `audio_01` | 1,883 | 1,855 | −1.5% |
| `audio_02` | 2,101 | 2,089 | −0.6% |
| `en_IN` | 1,445 | 1,386 | −4.1% |

The two changes differ on exactly this point, and should be reported separately:

- **The speaker fix is a real system improvement** - the denominator never moves, while
  errors fall 407 → 55.
- **The normalisation change is a scoring-policy decision** that shrinks the denominator
  by 0.6–4.1%. It is defensible (scoring `(uh)` measures annotation convention, not model
  quality) but it should be *declared*, not slipped in.

Always report `total_ref_words` next to cpWER. If N changed between two runs, the cpWERs
are not comparable.

cpWER is permutation-invariant over speaker *labels*, so it cannot be gamed by swapping
"Speaker 1" and "Speaker 2" - but it is **not** invariant to the *number* of streams,
which is how the stray Sortformer label inflated the number.

---

## 9. Verification performed

- **Test suite:** 29 passed. 3 new tests, 2 updated to pin the new behaviour.
- **4 pre-existing failures** in `test_hitl_alignment_and_correction.py` are unrelated:
  `align_segment_words` returns *"PyTorch/torchaudio are not installed"*. Confirmed
  failing identically on a clean worktree of the base commit `e67057e`.
- **Fresh-clone check:** the branch was re-cloned from GitHub into a separate directory
  and both the test suite and the full cpWER measurement were re-run against that copy
  only, reproducing the figures above exactly.

New tests:

| test | asserts |
|---|---|
| `test_align_splits_a_whisper_segment_that_spans_a_speaker_change` | a two-speaker segment becomes two segments with the right text and per-word speakers |
| `test_align_without_word_timestamps_falls_back_to_majority_speaker` | backward compatibility is intact |
| `test_align_hysteresis_suppresses_one_word_speaker_flicker` | an 80ms diarizer blip does not split a segment |
| `test_normalize_text_legacy_mode_is_unchanged` | the original normaliser output is byte-identical |
| `test_normalize_text_defaults_fold_annotation_conventions` | `(uh)`, numbers, contractions, backchannels fold correctly |

---

## 10. Limitations - read before quoting these numbers

1. **The hypotheses were simulated, not produced by a real Whisper+NeMo run.** The `.wav`
   files are gitignored, so there was no audio to run the models on. Hypotheses were
   derived from the ground truth by reproducing the mechanism (segments cut on silence,
   majority-speaker attribution, ASR-style text rendering, diarizer jitter). The
   gap-sensitivity sweep shows the effect holds across segmentation settings, but
   **absolute percentages on real audio will differ.**
2. **Ground truth provenance.** The three GT files in the repo are labelled
   `"Manually verified Ground Truth"` with `review_status: verified` and
   `timestamp_source: manual`. No ground truth was generated or modified during this work.
3. **A real-audio test by a collaborator gave 42.01% → 37.6%** - a far smaller gain than
   the tables above. Two likely reasons, in priority order:
   - **The fix may not have engaged.** It requires word timestamps; without them every
     segment silently falls back to the old behaviour. A −4.4 point gain is almost exactly
     what the normaliser change alone is worth, which is consistent with the speaker fix
     never running.
   - **That test used LLM-prepared ground truth.** An LLM transcript is typically a cleaned
     paraphrase - fillers and repetitions dropped, grammar tidied, timestamps invented or
     coarse. Every tidy-up is a substitution or deletion against verbatim audio, and
     invented timestamps make per-word attribution meaningless because there is nothing
     accurate to attribute to. At 37.6% that test may largely be measuring the LLM's
     writing style, not the pipeline.

   **Action:** run `check_run.py` (section 11) on the real artifacts, and re-score one file
   against the manually verified GT as a control.

---

## 11. Diagnosing a real run

```bash
pip install pyannote.metrics rapidfuzz
cd cpwer_analysis
python check_run.py <ground_truth.json|.csv> <data/projects/<id>/model_output/combined_segments.json>
```

Output:

```
1. DID THE PER-WORD SPEAKER FIX ENGAGE?
   hypothesis segments               : 57
   ...carrying word timestamps       : 57
   >> YES, on every segment.
   speakers in hypothesis            : ['Speaker 1', 'Speaker 2', 'Unassigned / Needs Review']
   >> MORE THAN TWO STREAMS. Every word of the extra stream is scored as an
      insertion by cpWER. Check _normalize_nemo_speaker_map.

2. WHERE DOES THE ERROR LIVE?
   reference words (denominator N)   : 1855
   cpWER                             : 22.43%
     of which transcription (WER)    :  1.78%
     of which speaker assignment     : 20.65%  (92% of the total)
   WDER (misattributed words)        : 13.35%  (247 of 1850 recognised words)
   S / D / I                         : 95 / 163 / 158

3. VERDICT
   Speaker assignment dominates: ... Fix diarization and word-level speaker
   assignment before touching the ASR model.
```

**How to read it:** if the error comes back mostly as **WER**, diarization is fine and the
problem is the ground truth or the ASR model - more speaker work would be wasted. If it
comes back mostly as **speaker assignment**, check whether the fix engaged at all.

---

## 12. Recommended next step: use the audio channels

`src/preprocess.py` already detects decorrelated stereo and writes
`channel_1_16k.wav` / `channel_2_16k.wav` - and **nothing downstream uses them**.
`channel_paths` is referenced only by the Step 4 UI to render audio players. Whisper and
NeMo both run on `preprocessed_16k_mono.wav`.

`audio_01`'s ground truth says `"Speaker 1": "Channel 1 Speaker"`, `"Dual-channel
verified"` - the GT was built per channel, while the hypothesis is mono. Overlapped
backchannels are therefore unrecoverable by construction.

Running **one Whisper pass per channel** makes diarization unnecessary for dual-channel
recordings: the speaker *is* the channel. Attribution error drops to 0.00%, and
overlapping speech becomes transcribable because each speaker has a clean track. For
telephony-style two-party recordings this is strictly better than any diarizer.

Not implemented yet.

---

## 13. Files

| path | status | purpose |
|---|---|---|
| `audio_gt_studio/src/diarization.py` | modified (+164/−50) | per-word speaker assignment, segment splitting, stray-label absorption |
| `audio_gt_studio/src/evaluation.py` | modified (+186/−10) | normalisation, WER + attribution decomposition |
| `audio_gt_studio/src/diagnostics.py` | **new** (+210) | WDER, DER, JER, verdict |
| `audio_gt_studio/tests/test_transcription_diarization.py` | modified (+78/−1) | 3 new tests |
| `audio_gt_studio/tests/test_cpwer.py` | modified (+25/−2) | legacy + new normaliser tests |

Commits on `fix/word-level-speaker-assignment`:

```
1c7745e  Update tests for per-word speaker assignment
aba89e7  Add WDER, DER and JER diagnostics
68295e5  Normalise fillers, dashes and number formats before scoring
35577c2  Assign speaker per word instead of per Whisper segment
```

### Reproducing the experiments

The harness lives in [`cpwer_analysis/`](cpwer_analysis/) - see its
[README](cpwer_analysis/README.md). It is measurement tooling, not application code:

| script | purpose |
|---|---|
| `simulate.py` | builds Whisper/NeMo-style hypotheses from the GT; each degradation applied deliberately so one error source can be isolated |
| `diag.py` | standalone WER / cpWER / WDER / DER / JER |
| `run_experiments.py` | the V0–V6 variant table |
| `run_mechanism.py` | gap sensitivity, turn-crossing rates, route comparison |
| `run_decomposition.py` | `meeteval` cpWER / ORC-WER / DI-cpWER cross-check |
| `run_patch_validation.py` | before/after through the repo's own functions |
| `check_run.py` | diagnose a real run's artifacts |

Dependencies for the diagnostics: `pip install pyannote.metrics` (DER/JER),
`pip install meeteval` (independent cpWER cross-check), `rapidfuzz` (fast alignment).
