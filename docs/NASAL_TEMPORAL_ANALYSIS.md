# Timing of bilabial predictions on canonical /n/

Exploratory supplementary analysis. Not a result in the accepted SLT paper. No models were trained. The question is whether the shared bilabial prediction increase for canonical /n/ before a labial consonant is explained by the following consonant falling inside the nine-frame contour window.

Observations are separated from linguistic labels. “Before labial” and “before alveolar” are canonical context groups from the paper’s interval table. They are not verified surface assimilations, and a bilabial classifier output is not a measurement of lip closure.

## Window definition

Each student input is a 9-frame contour window centered on the target frame, radius 4, at 83 frames/s (`outputs/final_v2/features/unseen_speech/test/manifest.json`). The window spans 8/83 s = 96.4 ms from the first frame to the last. A center frame is:

- **Inside the nasal** when that whole span lies inside the canonical /n/ interval.
- **Overlapping the following consonant** when the span extends to or past the start of the next phone. This label takes priority, including when the window also leaves the front of /n/.
- **Other boundary** when the span leaves /n/ but does not reach the following phone. These windows reach the preceding phone.

An /n/ shorter than 96.4 ms cannot contain any fully interior window. On unseen speech, 13 of 65 before-labial tokens have at least one interior frame (61 frames, 7 speakers). On unseen subjects, 12 of 42 do (67 frames, 2 speakers).

Scores are means of frames within a token, then the unweighted mean of those token means within a speaker, then the unweighted mean across speakers. The plotted curves are the mean of the three seeds. Faint lines are the individual seeds.

## Temporal profiles

Four equal bins of the canonical /n/ duration. Both students assign more bilabial probability before a labial than before an alveolar in every bin, and that probability rises toward the end of /n/ only in the labial context.

Unseen speech, WavLM+PhonoQ, speaker-averaged bilabial probability:

| Position in /n/ | Before labial | Before alveolar |
|---|---:|---:|
| 0–25% | 0.450 | 0.063 |
| 25–50% | 0.462 | 0.061 |
| 50–75% | 0.551 | 0.047 |
| 75–100% | 0.556 | 0.043 |

WavLM+HuBERT follows the same curve about 0.02–0.04 lower before labials (0.408, 0.432, 0.528, 0.538) and stays near 0.05 before alveolars. Unseen subjects shows the same rise, from about 0.25 at the start of /n/ to 0.41 at the end for WavLM+PhonoQ, against a flat alveolar-context line near 0.09.

The rise toward the boundary is what anticipatory movement would look like. It is also what a window that increasingly includes the next consonant would look like. The interior-window test separates those descriptions.

Plot: `nasal_temporal_bilabial_probability.pdf`.

## Windows that do not contain the following consonant

The labial-minus-alveolar difference in bilabial prediction rate remains positive on every seed when the window is entirely inside /n/.

| Protocol | Student | Inside /n/ | Overlaps following consonant | Other boundary |
|---|---|---:|---:|---:|
| Unseen speech | WavLM+PhonoQ | +0.337 | +0.570 | +0.340 |
| Unseen speech | WavLM+HuBERT | +0.320 | +0.601 | +0.387 |
| Unseen subjects | WavLM+PhonoQ | +0.246 | +0.378 | +0.122 |
| Unseen subjects | WavLM+HuBERT | +0.166 | +0.301 | +0.127 |

Inside-/n/ counts, the same for both students: unseen speech, 13 before-labial tokens and 61 frames versus 50 before-alveolar tokens and 217 frames; unseen subjects, 12 versus 49 tokens. The overlap group is larger and the difference is larger there, so the following consonant in the window accounts for part of the magnitude. It does not account for the existence of the effect. The other-boundary group, which reaches the preceding phone rather than the following consonant, is also positive on every seed.

Unseen-speech interior frames come from 7 speakers, not all 9. Unseen subjects has only the two held-out speakers. The interior result is seed-consistent and not a single-token accident, and it is still a reduced subset of the original nasal table.

## Audio PhonoQ time course

The frozen 22-d `phonoq_probs.npy` labial-minus-alveolar score, using the class order in `scripts/final_v2/39_train_phonoq_embed_probs_distill.py`, rises through /n/ before a labial and stays near −0.85 before an alveolar. On unseen speech the before-labial audio score moves from −0.531 in the first quarter to −0.229 in the last. It remains negative: even at the end of these /n/ intervals, the audio posterior still puts more mass on alveolar than on labial. The student’s bilabial-minus-alveolar score crosses zero.

Across the four bins, the student contrast and the audio contrast rise together before labials (Spearman 1.00 for WavLM+PhonoQ and 0.93 for WavLM+HuBERT on unseen speech, mean of seeds). Four bins make that rank correlation a description of the shape, not a significance test. The same direction is not evidence that the student obtained the pattern from the PhonoQ teacher. WavLM+HuBERT, which never saw PhonoQ, has the same shape. The shared contour input is sufficient to explain the match.

Plot: `nasal_audio_student_temporal.pdf`. The student panel is WavLM+PhonoQ. WavLM+HuBERT stays within a few hundredths of that curve.

## Lips

No lip aperture was computed. `src/annot16_contours.py` resamples three contour segments to 70, 60, and 60 points and drops a fourth segment that behaves as a constant bounding box. The code does not name which segment is the upper lip, the lower lip, or any other structure. Figure 2 of the paper labels those structures on an illustration. That figure is not an index map for the 380-dimensional vector. Without that map, bilabial predictions cannot be checked against measured lip closure.

## What this supports

The following consonant inside the 96 ms window makes the bilabial prediction difference larger. The difference is still present, on every seed and for both students, on center frames whose window stays inside the canonical /n/. The probability also rises through the nasal, in parallel with the audio PhonoQ contrast and in both teacher configurations. That pattern is consistent with articulatory information that changes during the nasal. It is not evidence that PhonoQ supervision transferred a surface category, and it is not a measurement of lip closure.

## Files

| File | Contents |
|---|---|
| `nasal_temporal_profiles.csv` | Four duration bins, both contexts, both students, both protocols, three seeds |
| `nasal_window_overlap_analysis.csv` | Labial-minus-alveolar difference inside each window group |
| `nasal_audio_student_comparison.csv` | Student and audio contrasts in the same bins |
| `nasal_temporal_bilabial_probability.pdf` | Bilabial probability through /n/ |
| `nasal_audio_student_temporal.pdf` | Student contrast against the audio PhonoQ contrast |

Regenerate with:

```bash
cd <repo root>
python scripts/final_v2/78_nasal_temporal_analysis.py
```
