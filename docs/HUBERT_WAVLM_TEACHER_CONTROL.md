# HuBERT + WavLM teacher control

Question: was a contour-only student ever trained with HuBERT and WavLM together as generic contrastive teachers, in a setup that can be compared with Table II?

**No comparable HuBERT + WavLM teacher experiment exists.** The accepted paper does not report one. A matched supplementary control still has to be trained. Do not start that training from this note; the commands are only the recipe.

This would be a post-publication ablation. It is not a result in the SLT 2026 paper.

## 1. What was searched

Project root: the original (unpublished) project directory.

Searched scripts, Slurm launchers, summary CSVs, run directories, `old/`, `archive/`, and logs for HuBERT+WavLM, WavLM+HuBERT, balanced teachers, weighted two-teacher runs, and equal-weight SSL pairs.

The name `wavlm+hubert` does occur. Every recovered instance is **inference-time feature fusion**: both audio tensors are inputs to the classifier at test time (`outputs/final_v2/runs_lstm_full_final/oldstyle_gated_cwnone_cproj380_aproj512_hid256_lr0.001/*_oldstyle_gated_wavlmplushubert_seed*`). That is the C+W+H system omitted from Table I for readability. It is not a contour-only teacher.

## 2. Existing results that look related, and why they are not the control

### Feature fusion, contour + WavLM + HuBERT

Source: `outputs/final_v2/summaries/lstm_full_final_mean_std.csv`.

Test macro-F1, mean of three seeds. These numbers are already in the paper for phonemes (64.5 and 67.5). The phonological cells were computed in the same final run and were not printed as a teacher table.

| Protocol | Manner | Place | Voicing | Height | Backness | Five-target mean |
|---|---:|---:|---:|---:|---:|---:|
| Unseen speech | 0.7388 | 0.8035 | 0.9011 | 0.8693 | 0.8945 | 0.8415 |
| Unseen subjects | 0.7186 | 0.8013 | 0.8946 | 0.8967 | 0.8974 | 0.8417 |

Table II contour-only teachers sit near 0.57–0.60 (unseen speech) and 0.52–0.54 (unseen subjects). The fusion scores are higher because HuBERT and WavLM are available at inference. They cannot answer whether two teachers beat one teacher.

### `runs_distill_balanced_teachers`

Script: `scripts/final_v2/32_train_balanced_teacher_distill.py`.
Summary: `outputs/final_v2/summaries/balanced_teacher_distill_raw.csv`.

This is contour-only at inference, but the teachers are **WavLM and PhonoQ**, not HuBERT and WavLM. The auxiliary loss is a weighted cosine distance, not symmetric InfoNCE. The completed grid is four runs, seed 1234 only, manner and place only.

| Setting | Value in these runs | Table II |
|---|---|---|
| Teachers | WavLM 0.50 + PhonoQ 0.50 | HuBERT or WavLM, alone or with PhonoQ |
| Loss | cross-entropy + 0.1 × cosine | cross-entropy + 0.3 × symmetric InfoNCE, τ = 0.07 |
| Class weights | none | square-root inverse frequency |
| Contour projection | 380 | 256 |
| Dropout | 0.1 | 0.2 |
| Epochs / patience | 30 / 5 | 40 / 6 |
| Seeds | 1234 | 1234, 2345, 3456 |
| Targets | manner, place | five phonological targets |

Unseen-speech test macro-F1: manner 0.3768, place 0.4810. Unseen-subject: manner 0.3383, place 0.3949. Those are far below the Table II single-teacher scores for the same targets (about 0.42–0.51). The gap is the training recipe, not evidence about two generic teachers.

### Two-teacher contrastive scripts

`scripts/final_v2/50_train_two_teacher_contrastive.py` accepts only:

```text
wavlm_phonoq
hubert_phonoq
```

`balanced` and `gated` in `slurm/final_v2/train_two_teacher_contrastive_3seed.sh` are ways of mixing one SSL teacher with PhonoQ. The launcher’s target list is manner and place only.

`scripts/final_v2/62_train_weighted_two_teacher_contrastive.py` is the Table II trainer. Its second stream is hard-coded:

```python
SSL_FEATURES = {"wavlm": "wavlm", "hubert": "hubert"}
PHONOQ_FEATURE = "phonoq_embed"
```

`--ssl_teacher` can be HuBERT or WavLM. The other branch always loads `phonoq_embed.npy`. There is no flag for a second generic SSL teacher. The published directories under `outputs/final_v2/runs_weighted_two_teacher_contrastive/` are only `weighted_{hubert,wavlm}_phonoq_sslw{0.25,0.5,0.75}_...`.

### Scripts whose names mention both models

`slurm/final_v2/train_wavlm_hubert_contrastive_bestarch_3seed.sh` and the matching pilot loop over `"wavlm"` and `"hubert"` as **alternative single teachers**. They call `03g_train_contour_audio_contrastive.py --audio_teacher`. They produced the single-teacher half of Table II. They do not load both embeddings in one run.

`old/slurm/70_make_hubert_wavlm_seq9_cache.sh` is a feature-cache job, not a teacher experiment.

No log, CSV, or directory contains a contour-only student supervised by HuBERT and WavLM at the same time.

## 3. Comparability

There is no H+W teacher result to place beside Table II.

The fusion C+W+H numbers use the same dataset, splits, 9-frame contour window, labels, and macro-F1, and the same three seeds. They still fail the comparison because:

- Audio features are model inputs at inference.
- There is no contrastive teacher loss.
- Class weights are off, dropout is 0.1, the contour projection is 380, and training runs for up to 50 epochs with patience 8.
- The contour LSTM hidden size is 128 per direction. The Table II student uses 256 per direction.

The balanced WavLM+PhonoQ distillation fails the comparison for the reasons in the table above, and it never used HuBERT as the second teacher.

## 4. Numerical H+W teacher results

None.

## 5. What is missing

Both controls, matched to the published weighted two-teacher recipe:

| Control | First teacher (`--ssl_teacher`, weight α) | Second teacher (weight 1 − α) | Matches |
|---|---|---|---|
| A | WavLM 0.50 | HuBERT 0.50 | HuBERT+PhonoQ α = 0.50 |
| B | WavLM 0.75 | HuBERT 0.25 | WavLM+PhonoQ α = 0.75 |

Assignment of the 50/50 pair is arbitrary; WavLM on the α branch keeps Control A and Control B on the same flag. Either way the loss is `0.5 L_WavLM + 0.5 L_HuBERT` for Control A.

Everything else stays as in Table II:

- Student input at inference: 9 × 380 contour window only. Teachers enter only the training loss.
- Encoder: contour projection 256, two-layer BiLSTM with hidden size 256 per direction, center frame, embed 128, dropout 0.2.
- Loss: class-weighted cross-entropy plus λ = 0.3 times a weighted sum of two symmetric InfoNCE terms, τ = 0.07.
- Class weights: square-root inverse frequency, computed on the training split and divided by their mean.
- AdamW, learning rate 10⁻³, weight decay 10⁻⁴, batch size 256.
- Up to 40 epochs, patience 6 on development macro-F1.
- Seeds 1234, 2345, 3456.
- Protocols `unseen_speech` and `unseen_speaker`.
- Targets: `phone_manner`, `phone_cons_place`, `phone_cons_voice`, `vowel_height`, `vowel_backness`.

That is 2 controls × 2 protocols × 5 targets × 3 seeds = **60 runs**.

## 6. How to run the missing controls

Do not point the new runs at the published directory. `weighted_wavlm_phonoq_sslw0.5` and `sslw0.75` already exist. Reusing that tag would overwrite them.

### Script change

`scripts/final_v2/62_train_weighted_two_teacher_contrastive.py` compiles (`python3 -m py_compile` succeeds). It cannot run this control until the second stream is selectable. The projection width is already taken from the loaded array (`phonoq_dim = train["phonoq"].shape[-1]`), so a 1024-d HuBERT tensor in the second slot uses the same 1024 → 512 projection as the WavLM slot. No width constant has to change.

Minimal change, default preserved so old commands still mean PhonoQ:

1. Add `SECOND_FEATURES = {"phonoq": "phonoq_embed", "hubert": "hubert", "wavlm": "wavlm"}`.
2. Add `--second_teacher` with default `phonoq`.
3. In `load_split`, load `SECOND_FEATURES[second_teacher]` instead of the constant `phonoq_embed`.
4. Refuse the run if `second_teacher == ssl_teacher`.
5. Put both teacher names in `param_tag`, for example `weighted_wavlm_hubert_sslw0.5_...`, instead of always writing `weighted_{ssl}_phonoq`.

Leave the loss as it is: `L = L_CE + λ (α L_first + (1 − α) L_second)`.

### Features

These files are present for `unseen_speech` and `unseen_speaker`, and for train, dev, and test:

- `outputs/final_v2/features/<protocol>/<split>/contour.npy`
- `wavlm.npy` (1024-d)
- `hubert.npy` (1024-d)
- `phonoq_embed.npy` (512-d, not used by these controls)

Targets and keep-masks are in `outputs/final_v2/targets/`. No feature extraction is required.

### Commands

From `the repository root`, after the flag exists:

```bash
OUT=outputs/final_v2/runs_hw_teacher_control

# Control A: WavLM 0.50, HuBERT 0.50
# Control B: WavLM 0.75, HuBERT 0.25
for WEIGHT in 0.5 0.75; do
  for PROTOCOL in unseen_speech unseen_speaker; do
    for TARGET in phone_manner phone_cons_place phone_cons_voice vowel_height vowel_backness; do
      for SEED in 1234 2345 3456; do
        python scripts/final_v2/62_train_weighted_two_teacher_contrastive.py \
          --protocol "$PROTOCOL" \
          --target "$TARGET" \
          --ssl_teacher wavlm \
          --second_teacher hubert \
          --ssl_weight "$WEIGHT" \
          --seed "$SEED" \
          --out_root "$OUT" \
          --epochs 40 \
          --patience 6 \
          --batch_size 256 \
          --eval_batch_size 512 \
          --num_workers 4 \
          --contour_proj 256 \
          --audio_proj 512 \
          --hidden_dim 256 \
          --embed_dim 128 \
          --num_layers 2 \
          --dropout 0.2 \
          --lr 0.001 \
          --weight_decay 0.0001 \
          --class_weight sqrt_inv \
          --contrast_weight 0.3 \
          --temperature 0.07
      done
    done
  done
done
```

The published Slurm shape for this trainer’s family was one GPU, 4 CPUs, 24 GB, 10 hours, conda env `hf`, partition `main` (`slurm/final_v2/train_two_teacher_contrastive_3seed.sh`). Early stopping in the finished Table II runs was usually well before epoch 40. The 10-hour limit is the old job script, not a new measurement.

Suggested tags, produced by the renamed `param_tag`:

```text
outputs/final_v2/runs_hw_teacher_control/weighted_wavlm_hubert_sslw0.5_cwssqrt_inv_cl0.3_temp0.07_cproj256_aproj512_hid256_emb128_dp0.2_lr0.001/
outputs/final_v2/runs_hw_teacher_control/weighted_wavlm_hubert_sslw0.75_cwssqrt_inv_cl0.3_temp0.07_cproj256_aproj512_hid256_emb128_dp0.2_lr0.001/
```

### Aggregation

After the 60 `metrics.json` files exist, this reproduces the Table II average. It does not rewrite any old summary.

```bash
python - << 'PY'
import json
from pathlib import Path
import pandas as pd

root = Path("outputs/final_v2/runs_hw_teacher_control")
rows = []
for mp in root.glob("*/*_seed*/metrics.json"):
    m = json.loads(mp.read_text())
    tag = mp.parents[1].name
    weight = float(tag.split("_sslw")[1].split("_")[0])
    name = mp.parent.name
    if name.startswith("unseen_speech_"):
        protocol, body = "unseen_speech", name[len("unseen_speech_"):]
    elif name.startswith("unseen_speaker_"):
        protocol, body = "unseen_subject", name[len("unseen_speaker_"):]
    else:
        raise SystemExit(f"unexpected run name: {name}")
    target, seed = body.rsplit("_seed", 1)
    rows.append({
        "control": "A_50_50" if weight == 0.5 else "B_75_25",
        "wavlm_weight": weight,
        "hubert_weight": 1.0 - weight,
        "protocol": protocol,
        "target": target,
        "seed": int(seed),
        "test_macro_f1": m["test_macro_f1"],
        "dev_macro_f1": m.get("dev_macro_f1"),
        "run_dir": str(mp.parent),
    })

df = pd.DataFrame(rows)
df.to_csv(root / "hw_teacher_by_seed.csv", index=False)

by_target = (df.groupby(["control", "protocol", "target"], as_index=False)
             .agg(n=("seed", "count"),
                  test_mean=("test_macro_f1", "mean"),
                  test_std=("test_macro_f1", "std")))
by_target.to_csv(root / "hw_teacher_by_target.csv", index=False)

# Unweighted mean of the five target means, matching Table II.
avg = (by_target.groupby(["control", "protocol"], as_index=False)
       .test_mean.mean()
       .rename(columns={"test_mean": "five_target_mean"}))
print(avg.to_string(index=False))
print(by_target.to_string(index=False))
PY
```

Compare `five_target_mean` with the unrounded Table II averages already stored in `poster_preparation/results/teacher_table2_verification.csv`:

| System | Unseen speech | Unseen subjects |
|---|---:|---:|
| Contour-only | 0.574281 | 0.518182 |
| HuBERT | 0.591952 | 0.533664 |
| WavLM | 0.592542 | 0.537062 |
| PhonoQ | 0.592146 | 0.535564 |
| HuBERT+PhonoQ α = 0.50 | 0.595042 | 0.541329 |
| WavLM+PhonoQ α = 0.75 | 0.594024 | 0.541301 |

If Control A lands on top of HuBERT+PhonoQ, and Control B on top of WavLM+PhonoQ, the two-teacher step is explained by having two teachers. If the PhonoQ mixes stay above the matched H+W mixes, the extra gain is not explained by teacher count alone. Either outcome is supplementary. Neither belongs in the poster as a published result until it has been run and checked.

## 7. Source paths

| Evidence | Path |
|---|---|
| Table II trainer, second stream fixed to PhonoQ | `scripts/final_v2/62_train_weighted_two_teacher_contrastive.py` |
| Published two-teacher runs | `outputs/final_v2/runs_weighted_two_teacher_contrastive/` |
| Table II seed table | `outputs/final_v2/summaries/weighted_two_teacher_full_raw.csv` |
| Single-teacher seed table | `outputs/final_v2/summaries/single_teacher_contrastive_full5_raw.csv` |
| Earlier SSL+PhonoQ contrastive trainer | `scripts/final_v2/50_train_two_teacher_contrastive.py` |
| Its launcher, manner and place only | `slurm/final_v2/train_two_teacher_contrastive_3seed.sh` |
| Single-teacher launcher misnamed as both models | `slurm/final_v2/train_wavlm_hubert_contrastive_bestarch_3seed.sh` |
| WavLM+PhonoQ cosine distillation | `scripts/final_v2/32_train_balanced_teacher_distill.py` |
| Those four runs | `outputs/final_v2/summaries/balanced_teacher_distill_raw.csv` |
| Fusion C+W+H, not a teacher | `outputs/final_v2/summaries/lstm_full_final_mean_std.csv` |
| Precomputed features | `outputs/final_v2/features/{unseen_speech,unseen_speaker}/{train,dev,test}/{wavlm,hubert,contour}.npy` |

## 8. Uncertainties

- Single-teacher run directories for Table II are no longer on disk. The comparison numbers above come from the summary CSV that matches the published table. The two-teacher `metrics.json` files are still present.
- `03g_train_contour_audio_contrastive.py` uses `hidden_size = hidden_dim // 2`. Script 62, which actually produced Table II’s two-teacher systems, uses `hidden_size = hidden_dim`. The new control has to call script 62, not 03g, or the student will not match.
- No HuBERT+WavLM teacher run was found under a different loss (distillation, KL, gated multitask). The search covered those trainers’ teacher lists; they iterate HuBERT, WavLM, and PhonoQ as separate teachers or pair one SSL model with PhonoQ.
- The 60 runs were not launched.
