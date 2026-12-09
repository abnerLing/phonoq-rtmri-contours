# Context-dependent comparison of contour students

This is an exploratory supplementary analysis. It is not a result in the accepted SLT 2026 paper. No new models were trained. The published checkpoints were only re-scored.

The question is whether PhonoQ teacher supervision makes the contour-only student more surface-like than a matched WavLM + HuBERT (75/25) student, in the contexts where the paper’s audio PhonoQ posteriors move away from the canonical label. A higher canonical-label error rate, by itself, is not treated as evidence of that.

## What can be represented

The student inventories are the downstream targets, not the 22-d PhonoQ heads.

| Contrast | Downstream target | Representable? |
|---|---|---|
| Voiced versus voiceless | consonant voicing, 2 classes | Yes. For this target the hypothesized flap class, voiced, is the only alternative to the canonical class, voiceless. A canonical error and a “voiced” prediction are the same event. |
| Stop versus affricate | manner | Yes. Both classes exist. |
| Alveolar versus postalveolar | consonant place | Yes. Both classes exist. /r/ is also coded as alveolar in this inventory. |
| Alveolar versus labial | consonant place | Only in part. PhonoQ place has one labial class. The student splits bilabial (P, B, M) from labiodental (F, V). The hypothesized [m]-like outcome is scored as bilabial. Labiodental predictions are reported separately and are not counted as the surface class. |

Vowel targets are not used. They cannot express these consonant contrasts.

## Contexts

Tokens are the intervals already selected for the paper, then kept only when the utterance is in the teacher-supervision test split and at least one test frame falls inside the interval.

- Flap candidates: canonical /t/ in the paper’s flap-word list (`old/scripts/12_analyze_flapping_native50.py`). These are not manually verified flaps.
- Clear-/t/ control: canonical /t/ before a vowel, with the interval onset within 20 ms of the word start. Same rule as `scripts/analysis/quantify_phonoq_surface_patterns.py`.
- /tr/: canonical /t/ before /r/ inside the paper’s within-word T/D table.
- Nasal: canonical /n/ before a labial consonant, against canonical /n/ before an alveolar consonant. Same context groups as `old/scripts/13_analyze_nasal_assimilation_native50.py`.

Frames inside a token are averaged first. Speaker scores are means of those token scores. Adjacent frames are not treated as independent trials. The process-minus-control difference is the quantity compared across seeds.

| Protocol | Context | Tokens | Frames | Speakers |
|---|---|---:|---:|---:|
| Unseen speech | Flap-list /t/ | 2 | 7 | 2 |
| Unseen speech | Word-initial /t/ control | 85 | 435 | 9 |
| Unseen speech | /t/ before /r/ | 19 | 91 | 9 |
| Unseen speech | /n/ before labial | 65 | 426 | 9 |
| Unseen speech | /n/ before alveolar | 344 | 1,789 | 9 |
| Unseen subjects | Flap-list /t/ | 10 | 36 | 2 |
| Unseen subjects | Word-initial /t/ control | 130 | 612 | 2 |
| Unseen subjects | /t/ before /r/ | 51 | 272 | 2 |
| Unseen subjects | /n/ before labial | 42 | 309 | 2 |
| Unseen subjects | /n/ before alveolar | 357 | 1,872 | 2 |

The paper’s full flap table has 67 tokens and 9 speakers. Almost all of those utterances are outside the unseen-speech test split, which keeps only `better` (sub072) and `pretty` (sub009). The unseen-subject test keeps 10 tokens from sub043 and sub047 (`water`, `little`, `pretty`). That is the main limit on the flapping comparison.

## Students

Both systems are contour-only at inference. Teachers were used only in training, at WavLM 0.75 and the second teacher 0.25.

WavLM+PhonoQ predictions were regenerated from the published `best.pt` files. WavLM+HuBERT predictions were regenerated the same way so that both sides have class probabilities. On unseen-speech voicing, seed 1234, the regenerated labels match the predictions saved at training time on 33,747 of 33,749 frames. The two mismatches are probability ties at 0.500. Original run directories were not modified.

Audio PhonoQ posteriors were not retrained. They are the existing 22-d `phonoq_probs.npy` files, with the class order in `scripts/final_v2/39_train_phonoq_embed_probs_distill.py`. The audio score for a token is the mean, over its frames, of surface-class posterior minus canonical-class posterior on the relevant PhonoQ head.

## Flapping-like /t/, consonant voicing

Unseen speech, 2 tokens. The WavLM+PhonoQ process-minus-control difference in voiced predictions is −0.24, +0.69, and −0.32 across the three seeds. The sign flips. Nothing can be concluded from this split.

Unseen subjects, 10 tokens and 2 speakers. Both students predict voiced more often on the flap-list /t/ than on the word-initial /t/ control, on every seed.

| Student | Voiced rate, flap-list | Voiced rate, control | Difference |
|---|---:|---:|---:|
| WavLM+PhonoQ | 0.853 | 0.500 | +0.354 |
| WavLM+HuBERT | 0.761 | 0.472 | +0.289 |

The PhonoQ student is 0.065 higher on that difference. Because there are only two voicing classes, this is the same fact as a lower canonical accuracy. The audio PhonoQ score on these same tokens is +0.846 for the flap list and −0.331 for the control, so the audio teacher does separate the two context lists. Within the 10 flap-list tokens, the rank correlation between that audio score and the student’s voiced rate changes sign across seeds for both students. A stronger audio “voiced” posterior on a particular token does not reliably produce a more voiced student prediction.

Two speakers also cannot support the speaker-level sign test used in the paper. The direction is consistent with both students reflecting the context, and it is not specific to PhonoQ.

## /tr/ affrication, manner

Canonical class is stop. Hypothesized surface class is affricate.

On unseen speech (19 /tr/ tokens, 9 speakers) neither student predicts affricate more often before /r/ than in the word-initial /t/ control. The WavLM+PhonoQ difference is −0.065 and has the same sign on every seed. The audio affricate-minus-stop score is negative in both contexts (−0.592 before /r/, −0.645 in the control), so this test subset does not reproduce the paper’s affrication contrast in the audio posteriors either.

On unseen subjects the affricate rate is slightly higher before /r/ for both students (+0.052 for WavLM+PhonoQ, +0.082 for WavLM+HuBERT), with the same sign on every seed, but only two speakers. The PhonoQ student is the less affricate of the two.

This does not support transfer of affrication.

## /tr/ retraction, consonant place

Canonical class is alveolar. Hypothesized surface class is postalveolar.

On unseen speech the WavLM+HuBERT postalveolar rate is 0.083 higher before /r/ than in the control, same sign on every seed. The WavLM+PhonoQ difference is +0.006 and changes sign. The audio postalveolar-minus-alveolar score is about −0.88 in both contexts, so the audio teacher still puts more mass on alveolar than postalveolar for these 19 tokens.

On unseen subjects both students raise the postalveolar rate before /r/ (WavLM+PhonoQ +0.215, WavLM+HuBERT +0.199), same sign on every seed. The audio score is less alveolar-dominant before /r/ (−0.161) than in the control (−0.836), but it remains negative. Again only two speakers, and the PhonoQ student is only 0.016 ahead of the HuBERT student on the process-control gap.

## Nasal place

Canonical /n/ is alveolar. The scored surface class is bilabial, not the broader PhonoQ labial class.

This is the only contrast with a large, seed-stable difference on the unseen-speech test, where all 9 speakers have both contexts (65 labial-context tokens, 344 alveolar-context tokens).

| Student | Bilabial rate before labial | Bilabial rate before alveolar | Difference |
|---|---:|---:|---:|
| WavLM+PhonoQ | 0.559 | 0.051 | +0.508 |
| WavLM+HuBERT | 0.573 | 0.045 | +0.528 |

The sign is the same on every seed, and the paired speaker difference is positive for every seed. Labiodental predictions stay near 0.02 in both contexts on this split, so the shift is specifically bilabial rather than a dump into the other lip class.

The PhonoQ student is not more bilabial than the HuBERT student. Its process-control gap is 0.020 smaller. The audio labial-minus-alveolar score is higher before labials (−0.353) than before alveolars (−0.844), so the audio teacher agrees about the direction, but both contour students show the pattern. A following labial closure is also visible in the contour input, which is a competing explanation that does not require the PhonoQ teacher.

Within the before-labial tokens, the rank correlation between the audio labial-alveolar score and the student’s bilabial rate is positive on every seed for both students on unseen speech, but small (mean Spearman 0.17 and 0.12). On the unseen-subject split that correlation is negative or unstable. Token-level audio evidence does not strongly track which of these /n/ tokens the student labels as bilabial.

Unseen subjects repeat the same context gap with 2 speakers (WavLM+PhonoQ +0.297, WavLM+HuBERT +0.247). There, labiodental predictions also rise before labials (about 0.20 versus 0.02). Those are not counted in the bilabial rate.

## Interpretation

- PhonoQ supervision does not uniquely transfer the paper’s surface-sensitive pattern to the student. Where the students differ from the canonical label in the expected direction, WavLM+HuBERT does so by a similar amount.
- A PhonoQ-specific increase in canonical disagreement, confined to process-prone contexts, is not supported. The largest such gap, nasal place, is shared. The flapping gap on unseen subjects is a few points larger for the PhonoQ student and rests on two speakers.
- /tr/ affrication is not present in the student predictions on the unseen-speech test, and the audio posteriors on those particular tokens do not show it either.
- Flapping on the unseen-speech test is inconclusive: two tokens, and the PhonoQ student’s seed differences change sign.
- The nasal result is real as a context effect and is the wrong shape for a PhonoQ-only teacher effect.

## Commands

Regenerate predictions from the existing checkpoints:

```bash
cd <repo root>
python scripts/final_v2/76_export_teacher_control_frame_predictions.py
python scripts/final_v2/77_context_teacher_analysis.py
```

The export writes under `poster_preparation/context_teacher_analysis/predictions/` and does not touch `outputs/final_v2/runs_*`.

## Sources

| Item | Path |
|---|---|
| Flap intervals | `archive/extracted_old_results/old/outputs/native50_phonoq/flapping_native50_native_english/native50_flap_interval_summary.csv` |
| /t/ and /tr/ intervals | `.../tr_dr_affrication_native50_native_english_within_word/native50_td_interval_summary.csv` |
| Nasal intervals | `.../nasal_assimilation_native50_native_english/native50_nasal_interval_summary.csv` |
| Paper statistics | `scripts/analysis/quantify_phonoq_surface_patterns.py` |
| Published checkpoints | `outputs/final_v2/runs_weighted_two_teacher_contrastive/weighted_wavlm_phonoq_sslw0.75_...` |
| Supplementary checkpoints | `outputs/final_v2/runs_hw_teacher_control/weighted_wavlm_hubert_sslw0.75_...` |
| Audio posteriors | `outputs/final_v2/features/{unseen_speech,unseen_speaker}/test/phonoq_probs.npy` |
