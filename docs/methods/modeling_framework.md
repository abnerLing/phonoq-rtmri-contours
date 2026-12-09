# Modeling framework

Sources: paper Section III and Equations (1)–(5); fusion configs under `outputs/final_v2/runs_lstm_full_final/oldstyle_gated_cwnone_cproj380_aproj512_hid256_lr0.001/`; `scripts/final_v2/03f_train_lstm_oldstyle_full.py`; `scripts/final_v2/62_train_weighted_two_teacher_contrastive.py`; `scripts/final_v2/66_summarize_single_teacher_contrastive_full5.py`; `scripts/analysis/quantify_phonoq_surface_patterns.py`.

The current copy of `03f_train_lstm_oldstyle_full.py` has an indentation error at the single-audio branch and does not compile. The June run configs and `metrics.json` files are the record of what was trained. Do not retrain from the broken file.

## A. Feature fusion

Three families, same training recipe, separate models per target and protocol:

- Contour only.
- One audio stream: PhonoQ, HuBERT, or WavLM, with and without contours.
- Two audio streams: contour+HuBERT+PhonoQ, contour+WavLM+PhonoQ, and contour+WavLM+HuBERT.

Audio is available at inference. The paper treats this as a test of cross-modal complementarity, not as MRI-only deployment.

### Implemented forward pass

Contour branch, every contour-inclusive system:

1. Linear 380 → 380, ReLU, dropout 0.1.
2. Two-layer bidirectional LSTM. Hidden size is 128 per direction, so the bidirectional state is 256. Dropout between layers is 0.1.
3. Take the center frame of the 9-frame sequence.

Audio branch, each stream:

LayerNorm, Linear to 512, ReLU, dropout 0.1, Linear 512, ReLU.

Fusion, from the model code:

- No audio: the 256-d contour state goes to the head.
- One audio stream: concatenate contour state and the 512-d audio projection. There is no gate in this branch. The run directory is still named `oldstyle_gated`.
- Two audio streams: a sigmoid gate of size 512 is computed from the concatenation of the contour state and both audio projections. The gated audio vector is `g * audio_1 + (1 - g) * audio_2`. That vector is concatenated with the contour state.

The paper’s phrase “gated fusion between contour and audio-derived representations” is the high-level description. In the code the gate mixes the two audio streams, and the contour state is concatenated afterward.

Head: dropout 0.1, Linear to 256, ReLU, dropout 0.1, Linear to the number of classes.

Audio-only baselines use the same audio projection, head, optimizer, and epoch budget, and omit the contour branch. Their numbers are the bracketed Table I entries.

### Optimization

Cross-entropy. No class weighting.

AdamW, learning rate 10⁻³, weight decay 10⁻⁴, batch size 256.

Up to 50 epochs. Early stopping after 8 epochs without an improvement in development macro-F1.

Seeds 1234, 2345, 3456.

## B. Teacher supervision

This is a different training configuration from Table I. The paper says so: the λ = 0 contour baseline in Table II is not the contour row in Table I. The paper also says the student uses the same contour encoder. The runs that reproduce Table II do not match the fusion encoder dimension for dimension. Use the Table II configuration below for the poster, and do not draw it as a copy of the fusion LSTM.

Student input at inference: the 9 × 380 contour window only.

Student encoder in the published runs (`cproj256`, `hid256`, `emb128`, `dp0.2`):

1. Linear 380 → 256, LayerNorm, ReLU, dropout 0.2.
2. Two-layer bidirectional LSTM with hidden size 256 per direction, so the center state is 512-d.
3. Classification head: dropout and a linear layer to the classes.
4. A contrastive projection of that state to 128 dimensions, then L2 normalization. This projection is used only in the training loss.

Teacher inputs during training only: the aligned 1024-d HuBERT or WavLM vector, and/or the aligned 512-d PhonoQ Conformer embedding. Each teacher is projected through Linear → 512, LayerNorm, ReLU, dropout 0.2, Linear → 128, LayerNorm, then L2-normalized.

Systems:

| System | Teachers | λ | α (SSL weight) |
|---|---|---:|---:|
| Contour-only | none | 0 | — |
| HuBERT | HuBERT embedding | 0.3 | 1 |
| WavLM | WavLM embedding | 0.3 | 1 |
| PhonoQ | PhonoQ Conformer embedding | 0.3 | 0 |
| HuBERT+PhonoQ | both | 0.3 | 0.50 |
| WavLM+PhonoQ | both | 0.3 | 0.75 |

α is the weight on the generic SSL teacher. PhonoQ receives `1 − α`.

### Objectives, as implemented and as written in the paper

Symmetric InfoNCE at temperature τ = 0.07, for a minibatch of L2-normalized pairs `(z_contour, z_teacher)`:

```
L_NCE = 0.5 * [ CE(z_c z_t^T / τ, I) + CE(z_t z_c^T / τ, I) ]
```

Two-teacher mix:

```
L_teacher = α L_SSL + (1 − α) L_PhonoQ
L = L_CE + λ L_teacher
```

`L_CE` is the class-weighted cross-entropy in Equation (2) of the paper. Weights are square-root inverse frequency on the training split, then divided by their mean. The fusion models do not use these weights.

Inference drops every teacher branch, both projection heads, and the contrastive loss. The input is contours only.

### Optimization for Table II

AdamW, learning rate 10⁻³, weight decay 10⁻⁴, batch size 256, dropout 0.2.

Up to 40 epochs. Early stopping after 6 epochs without a development macro-F1 improvement.

Seeds 1234, 2345, 3456.

Targets: the five phonological tasks only. The 39-way phone task is not in Table II.

## C. Posterior analysis

This analysis does not train or select the classifiers.

1. Canonical phone intervals come from the TextGrid alignments.
2. Frame-level PhonoQ posteriors are averaged inside each interval. That is Equation (5): `p_bar_i = mean of p_t over frames in interval i`.
3. Intervals with no aligned 50 fps posterior frame are dropped.
4. Contrasts are scored at the interval, then averaged within speaker, then compared with an exact paired sign-flip permutation test. A 95% bootstrap confidence interval uses 20,000 resamples of the speaker differences (seed 1234 in the script).
5. Holm correction is applied across the four tested contrasts.

Operational definitions in `scripts/analysis/quantify_phonoq_surface_patterns.py`:

| Test | Target | Control | Score |
|---|---|---|---|
| Flapping-like /t/ | Intervals in the flapping candidate table (67 tokens) | Word-initial /t/ followed by a vowel, onset within 20 ms of the word start (510 tokens) | voiced − voiceless |
| /t/–/r/ affrication | /t/ before /r/ (183 tokens) | Same word-initial /t/ control | affricate − stop |
| /t/–/r/ retraction | /t/ before /r/ | Same control | postalveolar − alveolar |
| Nasal place | Nasal before a labial (151 tokens) | Nasal before an alveolar (1,298 tokens) | labial − alveolar |

Nine speakers contribute to every paired test: sub009, sub013, sub023, sub028, sub043, sub047, sub070, sub071, sub072. These are not the full 12-speaker classification pool. sub022, sub030, and sub034 are absent from the paired table.

Figure 3 is one illustrative token per panel (water vs take, tree vs stars, rainbow vs stain). The speaker-level test is the aggregate evidence. Words named in the prose are examples of the pattern. `still` and `started` are cited as clear-/t/ examples, and both contain a /t/ before a vowel, but their /t/ is not word-initial, so they are outside the 510-token control used for the p-values. `two` and `take` are inside that control. `stain` is the figure’s clear-/n/ example and does not appear as a word in the nasal interval table; the statistical control is the before-alveolar context group.
