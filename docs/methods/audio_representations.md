# Audio-derived representations

Sources: paper Section II.C; `configs/final_v2/feature_models.json`; `scripts/final_v2/phonoq_extract_utils.py`; `scripts/final_v2/01_extract_features.py`; a feature-fusion `config.json` (`audio_names: ["wavlm", "phonoq_embed"]`, dimensions 1024 and 512); feature manifest shapes; PhonoQ 2.0 class list in `PhonoQ-2.0/phonoq_finetune/en/wav2vec_phonoq_finetune_conf.py`.

All three encoders are run offline. Their weights stay fixed. Downstream models never fine-tune them.

| Model | Checkpoint named in the project | What is extracted for classification | Dimension | Frame handling |
|---|---|---|---|---|
| HuBERT-large | `facebook/hubert-large-ll60k`, final hidden state | Final-layer contextual states | 1024 | 50 Hz stride, then 25 ms mean pool onto contour times |
| WavLM-large | `microsoft/wavlm-large`, final hidden state | Final-layer contextual states | 1024 | Same alignment |
| PhonoQ 2.0 | Local loader `Wav2VecPhonoQFineTuner.load_from_checkpoint`. Config name `abnerh/phonoq-2.0-multilingual`. Extractor default path `PhonoQ-2.0/phonoq_finetune/en/output_en_512d_conf_e40_a25_new/checkpoints/best.ckpt` | **Conformer hidden state before the structured heads** (`phonoq_embed`) | 512 | Same 25 ms alignment |

The saved feature manifest does not record the exact PhonoQ checkpoint path that produced `phonoq_embed.npy`. Both the Hugging Face id and the local English checkpoint are present in the extraction code. Do not invent which file was loaded.

## What each experiment uses

| Experiment | PhonoQ object |
|---|---|
| Feature fusion and audio-only PhonoQ | 512-d Conformer embedding |
| Teacher supervision, including the PhonoQ teacher and both two-teacher mixes | 512-d Conformer embedding. The contrastive loss aligns projected embeddings. It does not regress 22-d posteriors |
| Posterior analysis in Section IV.C | Raw frame-level phonological posteriors, averaged inside canonical phone intervals |

`phonoq_logits` and `phonoq_probs` are 22-dimensional and were extracted. They are the posterior-analysis representation, not the fusion or teacher input. `phonoq_embed_p50` is a 50 ms pooling variant and is not the representation in the published runs. A separate `xlsr` 1024-d feature was extracted and is not a system in the final tables.

## PhonoQ structure

PhonoQ 2.0, which the paper calls PhonoQ unless it says otherwise, is:

1. An XLSR backbone fine-tuned for cross-lingual phoneme recognition. The project config names `facebook/wav2vec2-xlsr-53-espeak-cv-ft` as that family.
2. A lightweight Conformer with relative-position bias.
3. Separate structured heads. Their 22 output dimensions, from the PhonoQ code, are:

| Indices | Group | Classes |
|---|---|---|
| 0 | silence | silence |
| 1–8 | manner | stop, nasal, rhotic, fricative, affricate, approximant, lateral, vowel |
| 9–11 | vowel height | high, mid, low |
| 12–14 | vowel backness | front, central, back |
| 15–19 | place | labial, alveolar, velar, palatal, postalveolar |
| 20–21 | voice | voiceless, voiced |

This 22-d inventory is coarser and organized differently from the downstream targets. Downstream consonant place has nine classes, including dental, labiodental, labiovelar, and glottal, and it keeps R in the alveolar class. PhonoQ place has five classes and a separate rhotic manner unit. Downstream manner has a glide class; PhonoQ manner has approximant. The posterior plots read the PhonoQ dimensions (stop, rhotic, affricate, alveolar, postalveolar, voiced, voiceless, nasal, labial), not the classifier outputs.
