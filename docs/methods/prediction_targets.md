# Prediction targets

Source: paper Section II.B; `scripts/final_v2/02_make_target_labels.py`; `outputs/final_v2/targets/target_counts.csv` (copied to `results/class_distributions.csv`).

The metric for every target is **macro-averaged F1**. Each class has equal weight. Models are trained separately for each target and each protocol, with seeds 1234, 2345, and 3456.

Stress markers are removed before mapping. These six targets are the downstream classification inventory. They are not the PhonoQ 2.0 22-dimensional feature inventory. PhonoQ’s own heads use a different class set (silence, manner, vowel height, vowel backness, a five-way place head, and voicing). See `methods/audio_representations.md`.

Frames kept for the 39-way task already lie in the ARPAbet inventory below, so that task has no extra silence class. Manner is defined for every retained phone, including vowels. Consonant place and voicing drop vowels. Vowel height and backness drop consonants.

Unseen-speech test frames: phonemes and manner 74,409; consonant place and voicing 33,749; vowel height and backness 40,660. Full split counts are in `results/class_distributions.csv`. The unseen-speech test phone distribution is heavily skewed (AH 8,710 frames; JH 179; ZH 182).

## 39-way phonemes (39 classes)

ARPAbet, in model order:

AA, AE, AH, AO, AW, AY, B, CH, D, DH, EH, ER, EY, F, G, HH, IH, IY, JH, K, L, M, N, NG, OW, OY, P, R, S, SH, T, TH, UH, UW, V, W, Y, Z, ZH.

## Manner (8 classes)

| Class | Phones |
|---|---|
| stop | P, B, T, D, K, G |
| affricate | CH, JH |
| fricative | F, V, TH, DH, S, Z, SH, ZH, HH |
| nasal | M, N, NG |
| lateral | L |
| rhotic | R |
| glide | W, Y |
| vowel | AA, AE, AH, AO, AW, AY, EH, ER, EY, IH, IY, OW, OY, UH, UW |

## Consonant place (9 classes)

Vowels are excluded.

| Class | Phones |
|---|---|
| bilabial | P, B, M |
| labiodental | F, V |
| dental | TH, DH |
| alveolar | T, D, S, Z, N, L, R |
| postalveolar | CH, JH, SH, ZH |
| palatal | Y |
| velar | K, G, NG |
| labiovelar | W |
| glottal | HH |

## Consonant voicing (2 classes)

Vowels are excluded.

| Class | Phones |
|---|---|
| voiceless | P, T, K, CH, F, TH, S, SH, HH |
| voiced | B, D, G, JH, V, DH, Z, ZH, M, N, NG, L, R, W, Y |

## Vowel height (3 classes)

Consonants are excluded.

| Class | Phones |
|---|---|
| high | IY, IH, UH, UW |
| mid | EY, EH, ER, AH, AO, OW, OY |
| low | AE, AA, AW, AY |

## Vowel backness (3 classes)

Consonants are excluded.

| Class | Phones |
|---|---|
| front | IY, IH, EY, EH, AE, AY |
| central | ER, AH |
| back | AA, AO, AW, OW, OY, UH, UW |
