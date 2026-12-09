# Dataset and preprocessing

Sources: final paper Sections II.A and II.E; `configs/final_v2/split_config.json`; `configs/final_v2/all_matched_utterances_before_filter.csv`; `configs/final_v2/all_matched_utterances_no_bvt_vcv.csv`; `configs/final_v2/all_matched_utterances_qc12_phone_tier.csv`; `configs/final_v2/dropped_low_coverage_speakers.csv`; `configs/final_v2/dropped_no_phone_tier.csv`; `outputs/final_v2/summaries/final_v2_split_summary.csv`; `outputs/final_v2/features/unseen_speech/train/manifest.json`; `src/annot16_contours.py`; `scripts/final_v2/01_extract_features.py`.

## Resource

The paper uses the **75-Speaker Annot-16** dataset (Shi et al., Interspeech 2025): synchronized speech audio, phonetic alignments, and expert-verified midsagittal articulatory contour annotations. The model input is the contour tracks, not raw rtMRI images.

Local files that could be matched on waveform, TextGrid, and contour track before task filtering: **436 utterances from 16 speakers**. That local match is smaller than the named 75-speaker release. The paper’s experimental subset is the filtered 12-speaker set below.

## Filtering, in order

| Stage | Utterances | Speakers | What changed |
|---|---:|---:|---|
| Matched wav + TextGrid + track | 436 | 16 | Starting local match |
| Drop task families `bvt` and `vcv` | 320 | 16 | 84 VCV and 32 BVT utterances removed |
| Require a phone tier, then drop low-coverage speakers | 214 | 12 | 94 utterances lacked a phone tier; 12 utterances from sub061, sub064, sub068, and sub074 were removed as low coverage |

The paper states this directly: after excluding the bvt and vcv families and low-coverage speakers, the subset has **12 speakers and 16 speech tasks**.

Usable speakers: sub009, sub013, sub022, sub023, sub028, sub030, sub034, sub043, sub047, sub070, sub071, sub072.

Speech tasks: grandfather1, grandfather2, northwind1, northwind2, picture1–picture5, rainbow, shibboleth, topic1–topic5.

## Poster split table

Frames below are contour frames whose phone label is in the 39-phone ARPAbet inventory. Derived duration is `n_frames / 83`. It is the duration of retained labeled frames, not the duration of the original recordings.

| Protocol | Split | Speakers | Materials | Utterances | Frames | Derived duration |
|---|---|---|---|---:|---:|---:|
| Unseen speech | Train | all 12 | grandfather1–2, northwind1–2, picture1–5, topic3–5 | 146 | 262,395 | 52.6 min |
| Unseen speech | Dev | all 12 | shibboleth, topic2 | 34 | 54,755 | 11.0 min |
| Unseen speech | Test | all 12 | rainbow, topic1 | 34 | 74,409 | 14.9 min |
| Unseen subjects | Train | sub009, sub013, sub022, sub023, sub028, sub070, sub071, sub072 | all 16 tasks | 126 | 244,878 | 49.2 min |
| Unseen subjects | Dev | sub030, sub034 | all 16 tasks | 44 | 67,754 | 13.6 min |
| Unseen subjects | Test | sub043, sub047 | all 16 tasks | 44 | 78,927 | 15.8 min |

Unseen speech keeps the speakers in common and holds out speech materials. Unseen subjects keeps the materials in common and holds out speakers. The repository directory name is `unseen_speaker`; the paper calls that protocol unseen subjects.

## Contour representation

- Sampling rate: 83 frames/s.
- Each example is a 9-frame window centered on the target frame (radius 4). The first-to-last frame span is 8/83 s = 96.4 ms. This duration is derived; the paper reports the 9-frame window.
- Each frame is a 380-dimensional vector.
- Implementation: three contour segments are arc-length resampled to 70, 60, and 60 points and flattened as (x, y). A fourth segment is excluded because it behaves as a constant bounding box. The code does not name the anatomy of segments 0–2.
- The paper and Figure 2 describe the tracks as vocal-tract contours. Figure 2 labels upper lip, lower lip, tongue, hard palate, velum, pharyngeal wall, epiglottis, and arytenoid. The prose lists tongue, lips, velum, pharyngeal wall, and hard palate.
- Extraction z-scores each contour coordinate within the utterance. Training then standardizes contours again with training-split mean and standard deviation.

## Audio alignment and labels

- Audio is 16 kHz.
- HuBERT-large and WavLM-large final-layer states are at the model stride. For these wav2vec-style encoders that stride is 320 samples, which is 50 frames/s, matching the paper.
- PhonoQ sequences are placed uniformly across the waveform duration and pooled the same way.
- For each contour-center time, audio frames inside a centered 25 ms window are mean-pooled. If the window is empty, the nearest frame is used.
- Audio embeddings are standardized with training-split statistics. The same statistics are applied to development and test.
- Phone labels come from the TextGrid phone tier. Stress digits are stripped. A bare `H` is mapped to `HH`. Frames outside the 39-phone inventory are dropped before the classifiers are trained.
