# Structured Phonological Representations for Audio–Articulatory rtMRI Speech Classification

**Abner Hernandez**, Tomás Arias-Vergara, Daiqi Liu, Andreas Maier, Paula Andrea Pérez-Toro · IEEE SLT 2026

Code and result tables for the paper. We ask whether an audio model trained to predict structured phonological features
(**PhonoQ 2.0**, Conformer-module representations) carries information useful for articulatory modeling. Articulatory input is a
9-frame window of rtMRI vocal-tract **contours** (380-d per frame) from the 75-Speaker Annot-16 dataset, not raw MRI images.

Three uses of PhonoQ are studied separately:

1. **Inference-time feature fusion**: contour + frozen audio features (PhonoQ, WavLM-large, HuBERT-large); paper Table I.
2. **Training-only teacher supervision**: audio embeddings supervise a contour student; inference is contour-only; Table II.
3. **Posterior analysis**: PhonoQ posteriors on canonical phone intervals (flapping-like /t/, /t/–/r/ retraction or affrication, nasal place assimilation).

Targets: 39-way ARPAbet phones plus manner, consonant place, consonant voicing, vowel height, vowel backness
(definitions in [`docs/methods/prediction_targets.md`](docs/methods/prediction_targets.md)). Protocols: unseen speech and unseen subject (`unseen_speaker` in code).

## Data is not included

No audio, alignments, MRI, contours, features, checkpoints, or run outputs are in this repository.

- **75-Speaker Annot-16** (audio, TextGrids, contour tracks) and the 75-Speaker rtMRI database: obtain them from their original distributors under their own agreements.
  Expected layout: `data/75SpeakerAnnot16/<subXXX>/{alignment,track}/` and `data/75speaker_raw_downloads/` (override with `ANNOT16_ROOT`, `USC75_RAW_ROOT`, or `--data_root`).
- **PhonoQ 2.0**: obtain the model and checkpoint from [PhonoQ 2.0](https://github.com/abnerLing/PhonoQ-2.0) and set `PHONOQ_CKPT` (or pass `--phonoq_ckpt` to `01_extract_features.py`).

## Repository structure

```
src/annot16_contours.py        Track (.mat) loading and 9-frame window construction
scripts/
  final_v2/                    Numbered pipeline (run in order)
    00-02  source manifest, feature extraction, target labels
    03*    contour LSTM trainers (gated fusion, ablations, contrastive, distillation)
    11/31/48  combined / WavLM+PhonoQ feature builders
    29     audio-only baselines
    50/62  two-teacher contrastive training (62 = weighted, used for Table II)
    16/64/66/73/75  summarizers that produce the tables
    76-78  teacher-control, context-teacher and nasal-temporal analyses
  camera_ready/                Final trainers/summarizer for audio-only and Contour+PhonoQ rows
  analysis/                    Posterior analysis (Sec. IV.C)
  visualization/               Contour-window plotting
  slurm/                       SLURM launchers for the camera-ready runs
configs/                       Speaker split (12 usable speakers) and feature-model config
results/tables/                Unrounded paper results (CSV)
docs/                          Paper-to-results mapping and method notes
```

## Reproducing

```bash
pip install -e .
# 1. build manifest, features and targets (needs the data above)
python scripts/final_v2/00_make_source_manifest.py --data_root data/75SpeakerAnnot16 --wav_root <wav dir>
python scripts/final_v2/01_extract_features.py --help
python scripts/final_v2/02_make_target_labels.py --help
# 2. camera-ready runs, 3 seeds each
sbatch scripts/slurm/train_audio_only.sh
sbatch scripts/slurm/train_contour_phonoq.sh
```

[`docs/PAPER_RESULTS_MAPPING.md`](docs/PAPER_RESULTS_MAPPING.md) maps every published number to its CSV in
[`results/tables/`](results/tables) and to the script that produced it.

## Notes and known limitations

- Scripts were developed on a SLURM cluster; paths default to `outputs/...` relative to the repo root.
- Seed-level run directories for the Table II single-teacher rows were lost; only the summary CSV
  (`single_teacher_contrastive_full5_raw`, reflected in `results/tables/teacher_supervision_*.csv`) survives.
- Documents in `docs/` were written against the original project layout and may mention `camera_ready/` or `outputs/final_v2/` paths that exist only after you run the pipeline.
- `scripts/final_v2/03f_train_lstm_oldstyle_full.py` had two syntax-damaged blocks in the working copy; they were reconstructed
  from the surrounding logic (the original run `config.json` files were the reference) and the file has not been re-run end to end.

## Citation

```bibtex
@inproceedings{hernandez2026phonoq,
  title     = {Structured Phonological Representations for Audio--Articulatory rtMRI Speech Classification},
  author    = {Hernandez, Abner and Arias-Vergara, Tom{\'a}s and Liu, Daiqi and Maier, Andreas and P{\'e}rez-Toro, Paula Andrea},
  booktitle = {IEEE Spoken Language Technology Workshop (SLT)},
  year      = {2026}
}
```

## License

MIT (code). The datasets and PhonoQ models have their own licenses.
