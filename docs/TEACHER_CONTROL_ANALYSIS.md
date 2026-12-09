# Target-level teacher control

The five-target averages for WavLM + HuBERT (75/25) and WavLM + PhonoQ (75/25) match. That match does not hide a stable target-specific PhonoQ advantage. On 8 of the 10 protocol–target cells, the sign of WavLM+PhonoQ minus WavLM+HuBERT flips across the three seeds. The two cells with a stable sign still sit inside ordinary seed variation.

WavLM + HuBERT (75/25) is a supplementary post-submission ablation. It is not a result in the accepted SLT 2026 paper. The other six systems are the published Table II configurations. Their seed scores are the ones already checked against the paper. Recomputing the published five-target means from these tables differs from `poster_preparation/results/teacher_table2_verification.csv` by at most `1.1e-16`.

## How the numbers were reduced

Same rule as Table II:

- Each target score is the mean of seeds 1234, 2345, and 3456.
- The standard deviation is the sample standard deviation of those three seeds (divisor `n − 1`).
- A five-target number, when used, is the unweighted mean of the five target means.
- A difference in percentage points is `100 ×` the difference of unrounded macro-F1 values.
- A seed comparison is direction-consistent when every nonzero seed difference has the same sign. Exact ties would count as consistent. None occurred.

Positive `WavLM+PhonoQ − WavLM+HuBERT` means the published PhonoQ pair scored higher.

## Five-target means, for orientation

| System | In the paper | Unseen speech | Unseen subjects |
|---|---|---:|---:|
| CE-only | yes | 0.5743 | 0.5182 |
| HuBERT | yes | 0.5920 | 0.5337 |
| WavLM | yes | 0.5925 | 0.5371 |
| PhonoQ | yes | 0.5921 | 0.5356 |
| HuBERT+PhonoQ (50/50) | yes | 0.5950 | 0.5413 |
| WavLM+PhonoQ (75/25) | yes | 0.5940 | 0.5413 |
| WavLM+HuBERT (75/25) | no, supplementary | 0.5955 | 0.5410 |

Full-precision values are in the CSVs.

## WavLM+PhonoQ minus WavLM+HuBERT

Mean test macro-F1, then the difference in percentage points. The three seed differences are also in percentage points.

### Unseen speech

| Target | WavLM+PhonoQ | WavLM+HuBERT | Difference (pp) | Seeds 1234, 2345, 3456 (pp) | Same sign on every seed |
|---|---:|---:|---:|---|---|
| Manner | 0.4302 | 0.4294 | +0.07 | +1.48, +0.75, −2.01 | no |
| Consonant place | 0.5112 | 0.5115 | −0.02 | +0.32, +0.13, −0.51 | no |
| Consonant voicing | 0.6845 | 0.6849 | −0.04 | −0.25, +0.08, +0.05 | no |
| Vowel height | 0.6592 | 0.6641 | −0.49 | +0.40, −1.13, −0.75 | no |
| Vowel backness | 0.6850 | 0.6873 | −0.23 | −1.23, −1.01, +1.55 | no |

### Unseen subjects

| Target | WavLM+PhonoQ | WavLM+HuBERT | Difference (pp) | Seeds 1234, 2345, 3456 (pp) | Same sign on every seed |
|---|---:|---:|---:|---|---|
| Manner | 0.3640 | 0.3659 | −0.19 | +0.18, −0.91, +0.14 | no |
| Consonant place | 0.4453 | 0.4462 | −0.09 | +0.73, +0.07, −1.08 | no |
| Consonant voicing | 0.6427 | 0.6385 | +0.43 | +0.06, +0.17, +1.05 | yes, PhonoQ pair higher |
| Vowel height | 0.6244 | 0.6330 | −0.86 | −0.46, −1.78, −0.34 | yes, HuBERT pair higher |
| Vowel backness | 0.6301 | 0.6214 | +0.86 | +0.14, −0.76, +3.21 | no |

Unseen-subject vowel height is the only cell where one pair wins on all three seeds by more than a few tenths of a point, and even there one seed is only −0.34 points. The seed standard deviation for that cell is 0.65 points (WavLM+PhonoQ) and 1.39 points (WavLM+HuBERT), so the −0.86 point mean gap is the same size as the seed scatter.

Unseen-subject vowel backness is the clearest case of a mean that overstates a difference. The mean favors WavLM+PhonoQ by 0.86 points, but seed 2345 goes the other way, and seed 3456 alone contributes +3.21 points. The WavLM+PhonoQ seed standard deviation on that cell is 2.12 points, the largest in this comparison.

Unseen-subject voicing favors WavLM+PhonoQ on every seed, but two of the three margins are +0.06 and +0.17 points. The seed standard deviations are 0.91 and 0.63 points.

No target shows a PhonoQ-specific gain that is both consistent across seeds and larger than the seed standard deviation.

## Means and seed standard deviations

Standard deviations below are across the three seeds. WavLM+HuBERT is supplementary. The other columns are the published systems.

### Unseen speech, mean macro-F1

| Target | CE-only | HuBERT | WavLM | PhonoQ | HuBERT+PhonoQ | WavLM+PhonoQ | WavLM+HuBERT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Manner | 0.4038 | 0.4222 | 0.4283 | 0.4287 | 0.4252 | 0.4302 | 0.4294 |
| Consonant place | 0.4906 | 0.5077 | 0.5046 | 0.5028 | 0.5136 | 0.5112 | 0.5115 |
| Consonant voicing | 0.6729 | 0.6853 | 0.6884 | 0.6875 | 0.6901 | 0.6845 | 0.6849 |
| Vowel height | 0.6439 | 0.6623 | 0.6654 | 0.6579 | 0.6597 | 0.6592 | 0.6641 |
| Vowel backness | 0.6603 | 0.6823 | 0.6760 | 0.6838 | 0.6866 | 0.6850 | 0.6873 |

### Unseen speech, seed standard deviation

| Target | CE-only | HuBERT | WavLM | PhonoQ | HuBERT+PhonoQ | WavLM+PhonoQ | WavLM+HuBERT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Manner | 0.0057 | 0.0046 | 0.0043 | 0.0055 | 0.0034 | 0.0138 | 0.0049 |
| Consonant place | 0.0088 | 0.0076 | 0.0085 | 0.0021 | 0.0064 | 0.0045 | 0.0072 |
| Consonant voicing | 0.0050 | 0.0051 | 0.0045 | 0.0075 | 0.0048 | 0.0091 | 0.0073 |
| Vowel height | 0.0023 | 0.0062 | 0.0069 | 0.0018 | 0.0041 | 0.0040 | 0.0042 |
| Vowel backness | 0.0057 | 0.0115 | 0.0022 | 0.0066 | 0.0091 | 0.0097 | 0.0091 |

### Unseen subjects, mean macro-F1

| Target | CE-only | HuBERT | WavLM | PhonoQ | HuBERT+PhonoQ | WavLM+PhonoQ | WavLM+HuBERT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Manner | 0.3396 | 0.3444 | 0.3521 | 0.3558 | 0.3587 | 0.3640 | 0.3659 |
| Consonant place | 0.4116 | 0.4345 | 0.4438 | 0.4413 | 0.4454 | 0.4453 | 0.4462 |
| Consonant voicing | 0.6275 | 0.6371 | 0.6343 | 0.6346 | 0.6445 | 0.6427 | 0.6385 |
| Vowel height | 0.6054 | 0.6234 | 0.6238 | 0.6225 | 0.6271 | 0.6244 | 0.6330 |
| Vowel backness | 0.6069 | 0.6290 | 0.6312 | 0.6236 | 0.6310 | 0.6301 | 0.6214 |

### Unseen subjects, seed standard deviation

| Target | CE-only | HuBERT | WavLM | PhonoQ | HuBERT+PhonoQ | WavLM+PhonoQ | WavLM+HuBERT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Manner | 0.0068 | 0.0051 | 0.0027 | 0.0055 | 0.0116 | 0.0080 | 0.0087 |
| Consonant place | 0.0169 | 0.0070 | 0.0091 | 0.0141 | 0.0083 | 0.0088 | 0.0037 |
| Consonant voicing | 0.0087 | 0.0045 | 0.0035 | 0.0117 | 0.0052 | 0.0091 | 0.0063 |
| Vowel height | 0.0086 | 0.0151 | 0.0153 | 0.0080 | 0.0027 | 0.0065 | 0.0139 |
| Vowel backness | 0.0152 | 0.0134 | 0.0106 | 0.0082 | 0.0109 | 0.0212 | 0.0156 |

Individual seed macro-F1 values are in `teacher_control_by_seed.csv`.

## Difference from the CE-only baseline

Every published teacher and the supplementary WavLM+HuBERT control are above CE-only on the five-target mean. At target level, the gain over CE-only has the same sign on all three seeds for most cells. The exceptions, where at least one seed does not beat CE-only, are:

| Protocol | Target | System | Mean gain over CE-only (pp) |
|---|---|---|---:|
| Unseen speech | Consonant voicing | WavLM+PhonoQ | +1.17 |
| Unseen speech | Consonant voicing | WavLM+HuBERT | +1.21 |
| Unseen subjects | Consonant voicing | HuBERT | +0.97 |
| Unseen subjects | Consonant voicing | WavLM | +0.68 |
| Unseen subjects | Consonant voicing | PhonoQ | +0.72 |
| Unseen subjects | Vowel backness | WavLM+PhonoQ | +2.32 |
| Unseen subjects | Vowel backness | WavLM+HuBERT | +1.46 |

Voicing is where a teacher most often fails to beat the contour baseline on every seed, even when the three-seed mean is still higher. Seed-level differences for every system are in `teacher_control_deltas.csv`.

## Frame-level predictions

Canonical reference labels are available for every test frame, independently of any model:

- `outputs/final_v2/targets/{unseen_speech,unseen_speaker}/test/{target}_y.npy`
- matching `*_keep.npy` and `*_labels.json`
- `outputs/final_v2/features/{protocol}/test/meta.csv.gz`, with `row_id`, `speaker_id`, `utterance_id`, `task_name`, `contour_frame_idx`, `time_sec`, and the canonical `phone`

Those files are enough to define flapping, /tr/ affrication or retraction, and nasal place assimilation from the phone sequence and its timing. They do not say what a model predicted.

Frame-level predictions aligned to those identifiers exist only for the supplementary WavLM+HuBERT runs: 30 files, `test_frame_predictions.csv.gz` under `outputs/final_v2/runs_hw_teacher_control/`. Each row has the frame id, speaker, utterance, time, phone, canonical phonological label, and the contour-only prediction. Checked on unseen-speech manner, seed 1234: 74,409 rows, the same count as the keep-mask, frame indices match, and `y_true` matches `phone_manner_y.npy`.

The published contour-only teachers do not have saved frame predictions.

| Systems | Run directory | Checkpoint | Confusion matrix | Frame predictions |
|---|---|---|---|---|
| CE-only, HuBERT, WavLM, PhonoQ | deleted (`runs_contrastive_arch_sweep/dp0.2`) | no | no | no |
| HuBERT+PhonoQ (50/50), WavLM+PhonoQ (75/25) | present | `best.pt` for all 60 runs | yes | no |
| WavLM+HuBERT (75/25) | present | `best.pt` for all 30 runs | yes | yes |

A context analysis that compares PhonoQ supervision with the generic two-teacher control can be done later by scoring the existing WavLM+PhonoQ checkpoints. That is an evaluation pass, not new training. The single-teacher and CE-only frame errors cannot be recovered without training those models again, because their checkpoints are gone. Only the summary macro-F1 values remain, in `outputs/final_v2/summaries/single_teacher_contrastive_full5_raw.csv`.

## Files

| File | Contents |
|---|---|
| `poster_preparation/teacher_control_by_seed.csv` | 210 rows: 7 systems × 2 protocols × 5 targets × 3 seeds |
| `poster_preparation/teacher_control_by_target.csv` | Mean, sample standard deviation, the three seed scores, and the difference from CE-only |
| `poster_preparation/teacher_control_deltas.csv` | Seed-level differences versus CE-only, and WavLM+PhonoQ minus WavLM+HuBERT, with the consistency flag |

The `source` column is `accepted_paper` or `supplementary`.
