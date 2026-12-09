# Structured Phonological Representations for Audio–Articulatory rtMRI Speech Classification

**Abner Hernandez**, Tomás Arias-Vergara, Daiqi Liu, Andreas Maier, Paula Andrea Pérez-Toro · IEEE SLT 2026

Code and result tables for the paper. We test whether PhonoQ 2.0 representations (an audio model trained on structured phonological features)
help classify phones and phonological classes from rtMRI vocal-tract contours (75-Speaker Annot-16), via feature fusion (Table I),
training-only teacher supervision (Table II), and posterior analysis (Sec. IV.C).

**No data is included**: no audio, alignments, MRI, contours, features, or checkpoints. Obtain 75-Speaker Annot-16 and PhonoQ 2.0
([repo](https://github.com/abnerLing/PhonoQ-2.0)) from their original sources.

## Contents

| Path | What it is |
|---|---|
| `src/annot16_contours.py` | contour track loading, 9-frame windows |
| `scripts/final_v2/make_manifest.py`, `extract_features.py`, `make_targets.py` | manifest, feature extraction (PhonoQ / WavLM / HuBERT), target labels |
| `scripts/final_v2/train_fusion.py`, `scripts/camera_ready/` | Table I trainers (contour + audio fusion, audio-only, Contour+PhonoQ) |
| `scripts/final_v2/train_teacher_single.py`, `train_teacher_weighted.py` | Table II trainers (single-teacher, weighted two-teacher) |
| `scripts/final_v2/summarize_*.py`, `camera_ready/summarize_audio_only.py` | summarizers |
| `scripts/analysis/quantify_phonoq_surface_patterns.py` | Sec. IV.C posterior statistics |
| `scripts/slurm/` | launchers for the camera-ready runs |
| `configs/` | speaker split (12 speakers) and feature-model config |
| `results/tables/` | seed-level and aggregated results (CSV) |

## Results

Three seeds (1234, 2345, 3456) per cell; unrounded values.

| Paper | Aggregated | Per seed |
|---|---|---|
| Table I, feature fusion | `feature_fusion_full.csv` | `feature_fusion_by_seed.csv` |
| Table II, teacher supervision | `teacher_supervision_full.csv` | `teacher_supervision_by_seed.csv` |
| Sec. IV.C, posterior analysis | `posterior_statistics.csv` | `posterior_speaker_values.csv` |

Scripts were run on a SLURM cluster; paths default to `outputs/...` relative to the repo root.

## Citation

```bibtex
@inproceedings{hernandez2026phonoq,
  title     = {Structured Phonological Representations for Audio--Articulatory rtMRI Speech Classification},
  author    = {Hernandez, Abner and Arias-Vergara, Tom{\'a}s and Liu, Daiqi and Maier, Andreas and P{\'e}rez-Toro, Paula Andrea},
  booktitle = {IEEE Spoken Language Technology Workshop (SLT)},
  year      = {2026}
}
```

MIT license (code).
