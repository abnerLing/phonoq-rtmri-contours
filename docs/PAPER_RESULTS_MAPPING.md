# Paper-to-results mapping

Authoritative publication: `paper/final_paper.pdf` (IEEE SLT 2026 camera-ready, 16 September 2026).
Verification uses the paper's one-decimal percentage rounding: `round(mean × 100, 1)` and, where a standard deviation is printed, `round(sample_std × 100, 1)` with pandas/NumPy sample standard deviation (ddof=1) across three seeds.
Published values remain authoritative. No published number was replaced.

## Table I — feature fusion (test macro-F1)

Protocol names: repository `unseen_speaker` is the paper's unseen-subject protocol.
Bracketed audio-only baselines have no printed standard deviation.
Contour + WavLM + HuBERT phonological cells are recovered from the same final run family but were omitted from Table I; the paper states the phoneme results and the qualitative phonological comparison only.

| Section | Table/figure | Protocol | Target | System | Published | Recovered mean | Recovered SD (pp) | Dev macro-F1 | Seeds | Source | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IV.A Feature fusion | Table I | unseen_speech | Consonant place | C | 47.7 ± 1.0 | 0.476716 | 0.010272 | 0.457834 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant place | C+H | 72.4 ± 1.0 | 0.723899 | 0.010149 | 0.734589 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant place | C+H+PQ | 77.7 ± 0.7 | 0.776893 | 0.007066 | 0.764181 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant place | C+PQ | 75.7 ± 0.2 | 0.756511 | 0.001892 | 0.742951 | 3 | `camera_ready/outputs/runs_contour_phonoq/.../metrics.json` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant place | C+W | 79.8 ± 0.4 | 0.798270 | 0.003937 | 0.783246 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant place | C+W+H | omitted from table | 0.803519 | 0.000833 | 0.786957 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | RECOVERED, NOT PRINTED |
| IV.A Feature fusion | Table I | unseen_speech | Consonant place | C+W+PQ | 82.4 ± 0.1 | 0.824045 | 0.001175 | 0.792998 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant place | H | 70.3 | 0.702567 | 0.004326 | 0.714062 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant place | PQ | 76.7 | 0.766915 | 0.015228 | 0.732566 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant place | W | 79.6 | 0.795837 | 0.001250 | 0.778509 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant voicing | C | 67.9 ± 1.1 | 0.679337 | 0.011408 | 0.700152 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant voicing | C+H | 85.5 ± 0.2 | 0.855170 | 0.002367 | 0.874323 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant voicing | C+H+PQ | 89.8 ± 0.2 | 0.897996 | 0.002149 | 0.890018 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant voicing | C+PQ | 89.9 ± 0.4 | 0.898757 | 0.003580 | 0.872616 | 3 | `camera_ready/outputs/runs_contour_phonoq/.../metrics.json` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant voicing | C+W | 89.3 ± 0.1 | 0.893220 | 0.001347 | 0.899753 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant voicing | C+W+H | omitted from table | 0.901068 | 0.002956 | 0.901233 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | RECOVERED, NOT PRINTED |
| IV.A Feature fusion | Table I | unseen_speech | Consonant voicing | C+W+PQ | 92.1 ± 0.3 | 0.920856 | 0.002765 | 0.908195 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant voicing | H | 85.3 | 0.853185 | 0.002979 | 0.866957 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant voicing | PQ | 89.7 | 0.897124 | 0.004530 | 0.875177 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Consonant voicing | W | 89.6 | 0.896029 | 0.001817 | 0.899388 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Manner | C | 38.1 ± 0.6 | 0.380636 | 0.005732 | 0.389113 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Manner | C+H | 69.2 ± 0.9 | 0.692063 | 0.009009 | 0.657185 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Manner | C+H+PQ | 73.8 ± 0.4 | 0.737947 | 0.004387 | 0.707887 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Manner | C+PQ | 71.5 ± 0.4 | 0.714515 | 0.003821 | 0.683633 | 3 | `camera_ready/outputs/runs_contour_phonoq/.../metrics.json` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Manner | C+W | 73.4 ± 0.5 | 0.733697 | 0.005451 | 0.702846 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Manner | C+W+H | omitted from table | 0.738831 | 0.003355 | 0.707746 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | RECOVERED, NOT PRINTED |
| IV.A Feature fusion | Table I | unseen_speech | Manner | C+W+PQ | 75.7 ± 0.2 | 0.757497 | 0.002386 | 0.727870 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Manner | H | 68.2 | 0.681665 | 0.004197 | 0.657042 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Manner | PQ | 71.8 | 0.718274 | 0.003252 | 0.688111 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Manner | W | 73.7 | 0.736601 | 0.007777 | 0.700589 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | 39-way phonemes | C | 24.4 ± 0.3 | 0.244377 | 0.003163 | 0.254501 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | 39-way phonemes | C+H | 56.0 ± 0.7 | 0.560455 | 0.006736 | 0.551162 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | 39-way phonemes | C+H+PQ | 65.0 ± 0.2 | 0.650013 | 0.001875 | 0.605534 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | 39-way phonemes | C+PQ | 61.7 ± 0.6 | 0.617280 | 0.006199 | 0.552366 | 3 | `camera_ready/outputs/runs_contour_phonoq/.../metrics.json` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | 39-way phonemes | C+W | 64.0 ± 1.1 | 0.640500 | 0.011190 | 0.615011 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | 39-way phonemes | C+W+H | 64.5 | 0.644670 | 0.005593 | 0.617671 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | 39-way phonemes | C+W+PQ | 69.0 ± 0.2 | 0.689831 | 0.002253 | 0.643971 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | 39-way phonemes | H | 55.6 | 0.555986 | 0.001089 | 0.541589 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | 39-way phonemes | PQ | 62.4 | 0.624369 | 0.004758 | 0.561510 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | 39-way phonemes | W | 64.2 | 0.642281 | 0.007311 | 0.618594 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel backness | C | 65.8 ± 1.3 | 0.658432 | 0.012925 | 0.660618 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel backness | C+H | 84.6 ± 0.2 | 0.845962 | 0.001542 | 0.822234 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel backness | C+H+PQ | 88.2 ± 0.5 | 0.882439 | 0.004539 | 0.845920 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel backness | C+PQ | 87.2 ± 0.2 | 0.872467 | 0.002089 | 0.821397 | 3 | `camera_ready/outputs/runs_contour_phonoq/.../metrics.json` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel backness | C+W | 89.0 ± 0.2 | 0.890050 | 0.001564 | 0.854512 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel backness | C+W+H | omitted from table | 0.894504 | 0.002830 | 0.856327 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | RECOVERED, NOT PRINTED |
| IV.A Feature fusion | Table I | unseen_speech | Vowel backness | C+W+PQ | 90.9 ± 0.2 | 0.908813 | 0.002239 | 0.868671 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel backness | H | 84.7 | 0.847101 | 0.001810 | 0.828777 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel backness | PQ | 88.1 | 0.881101 | 0.003246 | 0.825826 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel backness | W | 89.6 | 0.895995 | 0.003496 | 0.860126 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel height | C | 64.5 ± 0.2 | 0.644733 | 0.002140 | 0.678725 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel height | C+H | 82.4 ± 0.1 | 0.823601 | 0.001248 | 0.840166 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel height | C+H+PQ | 86.2 ± 0.1 | 0.861886 | 0.001114 | 0.856168 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel height | C+PQ | 84.5 ± 0.4 | 0.845471 | 0.004184 | 0.820543 | 3 | `camera_ready/outputs/runs_contour_phonoq/.../metrics.json` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel height | C+W | 86.3 ± 0.6 | 0.863037 | 0.006038 | 0.877087 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel height | C+W+H | omitted from table | 0.869334 | 0.002978 | 0.878247 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | RECOVERED, NOT PRINTED |
| IV.A Feature fusion | Table I | unseen_speech | Vowel height | C+W+PQ | 88.5 ± 0.4 | 0.884651 | 0.003673 | 0.885922 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel height | H | 82.7 | 0.827062 | 0.004408 | 0.848007 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel height | PQ | 86.1 | 0.860820 | 0.006348 | 0.829022 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_speech | Vowel height | W | 86.8 | 0.868076 | 0.005249 | 0.880564 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant place | C | 41.1 ± 1.0 | 0.411308 | 0.009795 | 0.363031 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant place | C+H | 72.6 ± 0.9 | 0.725975 | 0.008562 | 0.729739 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant place | C+H+PQ | 75.2 ± 0.8 | 0.752175 | 0.007917 | 0.770645 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant place | C+PQ | 71.7 ± 0.4 | 0.717166 | 0.003728 | 0.741554 | 3 | `camera_ready/outputs/runs_contour_phonoq/.../metrics.json` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant place | C+W | 79.5 ± 0.1 | 0.794891 | 0.001425 | 0.779911 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant place | C+W+H | omitted from table | 0.801263 | 0.004975 | 0.782485 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | RECOVERED, NOT PRINTED |
| IV.A Feature fusion | Table I | unseen_subject | Consonant place | C+W+PQ | 79.9 ± 0.6 | 0.799312 | 0.006210 | 0.795411 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant place | H | 70.7 | 0.706691 | 0.003286 | 0.722407 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant place | PQ | 72.0 | 0.719630 | 0.002912 | 0.750038 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant place | W | 79.5 | 0.795386 | 0.005084 | 0.778151 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant voicing | C | 61.2 ± 1.0 | 0.611617 | 0.009532 | 0.602159 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant voicing | C+H | 84.9 ± 0.8 | 0.848597 | 0.008497 | 0.845685 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant voicing | C+H+PQ | 86.7 ± 0.3 | 0.866912 | 0.002739 | 0.869248 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant voicing | C+PQ | 85.6 ± 0.4 | 0.856176 | 0.003598 | 0.847993 | 3 | `camera_ready/outputs/runs_contour_phonoq/.../metrics.json` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant voicing | C+W | 89.6 ± 0.4 | 0.895844 | 0.003720 | 0.877947 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant voicing | C+W+H | omitted from table | 0.894601 | 0.005521 | 0.880616 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | RECOVERED, NOT PRINTED |
| IV.A Feature fusion | Table I | unseen_subject | Consonant voicing | C+W+PQ | 90.1 ± 0.0 | 0.900599 | 0.000236 | 0.887090 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant voicing | H | 85.6 | 0.855550 | 0.001555 | 0.853163 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant voicing | PQ | 85.9 | 0.859128 | 0.003111 | 0.863775 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Consonant voicing | W | 89.7 | 0.896757 | 0.004992 | 0.880172 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Manner | C | 32.1 ± 0.3 | 0.320908 | 0.002745 | 0.287135 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Manner | C+H | 66.6 ± 0.8 | 0.666178 | 0.007500 | 0.658387 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Manner | C+H+PQ | 70.1 ± 0.2 | 0.700976 | 0.002221 | 0.696576 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Manner | C+PQ | 64.7 ± 0.3 | 0.647227 | 0.003108 | 0.666431 | 3 | `camera_ready/outputs/runs_contour_phonoq/.../metrics.json` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Manner | C+W | 71.9 ± 0.9 | 0.718543 | 0.008535 | 0.698996 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Manner | C+W+H | omitted from table | 0.718579 | 0.006385 | 0.701883 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | RECOVERED, NOT PRINTED |
| IV.A Feature fusion | Table I | unseen_subject | Manner | C+W+PQ | 72.6 ± 0.2 | 0.725590 | 0.002073 | 0.712102 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Manner | H | 67.8 | 0.677591 | 0.003023 | 0.670969 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Manner | PQ | 67.3 | 0.673111 | 0.006617 | 0.684264 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Manner | W | 71.8 | 0.718049 | 0.001228 | 0.699939 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | 39-way phonemes | C | 19.3 ± 0.6 | 0.192636 | 0.005510 | 0.188722 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | 39-way phonemes | C+H | 60.0 ± 0.4 | 0.600045 | 0.004110 | 0.606181 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | 39-way phonemes | C+H+PQ | 64.1 ± 0.1 | 0.640634 | 0.001282 | 0.641110 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | 39-way phonemes | C+PQ | 58.9 ± 0.6 | 0.589128 | 0.006021 | 0.595493 | 3 | `camera_ready/outputs/runs_contour_phonoq/.../metrics.json` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | 39-way phonemes | C+W | 67.0 ± 0.3 | 0.670474 | 0.003328 | 0.642789 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | 39-way phonemes | C+W+H | 67.5 | 0.674628 | 0.004878 | 0.647597 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | 39-way phonemes | C+W+PQ | 67.8 ± 0.1 | 0.677823 | 0.000809 | 0.665207 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | 39-way phonemes | H | 59.8 | 0.597898 | 0.001778 | 0.607310 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | 39-way phonemes | PQ | 60.0 | 0.599875 | 0.003632 | 0.611850 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | 39-way phonemes | W | 66.5 | 0.665071 | 0.003835 | 0.646112 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel backness | C | 60.9 ± 0.7 | 0.609058 | 0.006564 | 0.641113 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel backness | C+H | 85.2 ± 0.2 | 0.851598 | 0.002208 | 0.864013 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel backness | C+H+PQ | 87.0 ± 0.4 | 0.869873 | 0.003749 | 0.880480 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel backness | C+PQ | 83.6 ± 0.4 | 0.835666 | 0.004099 | 0.847010 | 3 | `camera_ready/outputs/runs_contour_phonoq/.../metrics.json` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel backness | C+W | 89.4 ± 0.3 | 0.894490 | 0.002954 | 0.890629 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel backness | C+W+H | omitted from table | 0.897433 | 0.001780 | 0.893782 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | RECOVERED, NOT PRINTED |
| IV.A Feature fusion | Table I | unseen_subject | Vowel backness | C+W+PQ | 89.6 ± 0.4 | 0.895920 | 0.004231 | 0.893990 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel backness | H | 85.8 | 0.858364 | 0.002882 | 0.867399 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel backness | PQ | 85.2 | 0.852110 | 0.002252 | 0.859748 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel backness | W | 89.6 | 0.895616 | 0.002446 | 0.889715 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel height | C | 58.7 ± 2.0 | 0.586967 | 0.019818 | 0.613265 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel height | C+H | 84.4 ± 0.5 | 0.843715 | 0.005138 | 0.859224 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel height | C+H+PQ | 86.4 ± 0.4 | 0.864074 | 0.003516 | 0.874861 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel height | C+PQ | 82.1 ± 0.6 | 0.821470 | 0.006315 | 0.834595 | 3 | `camera_ready/outputs/runs_contour_phonoq/.../metrics.json` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel height | C+W | 89.3 ± 0.3 | 0.893357 | 0.002518 | 0.890858 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel height | C+W+H | omitted from table | 0.896704 | 0.003791 | 0.894485 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | RECOVERED, NOT PRINTED |
| IV.A Feature fusion | Table I | unseen_subject | Vowel height | C+W+PQ | 89.2 ± 0.1 | 0.891550 | 0.000920 | 0.895730 | 3 | `outputs/final_v2/summaries/lstm_full_final_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel height | H | 85.7 | 0.856574 | 0.001789 | 0.867266 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel height | PQ | 84.3 | 0.842629 | 0.001083 | 0.852762 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |
| IV.A Feature fusion | Table I | unseen_subject | Vowel height | W | 89.5 | 0.894805 | 0.000702 | 0.890762 | 3 | `camera_ready/outputs/summaries/audio_only_raw.csv` | ROUNDING MATCH |

Interpretation stated in the paper: most performance is already in the audio representations; contour gains are selective (clearest for consonant place with HuBERT, and manner under unseen speech with HuBERT); WavLM changes little when contours are added; contour+PhonoQ is generally comparable to or below PhonoQ alone; PhonoQ adds complementary information to HuBERT and WavLM, with the largest phoneme gains on HuBERT and the best displayed phonological results for contour+WavLM+PhonoQ under unseen speech.

## Text results tied to Table I

| Claim | Published | Recovered | Status |
|---|---|---|---|
| Unseen-speech phonological mean, contour+WavLM+PhonoQ | 85.9 | 85.917 (rounds to 85.9) | ROUNDING MATCH |
| Unseen-speech phonological mean, contour+WavLM | 83.6 | 83.565 (rounds to 83.6) | ROUNDING MATCH |
| Unseen-subject phonological mean, contour+WavLM+PhonoQ | 84.3 | 84.259 (rounds to 84.3) | ROUNDING MATCH |
| Unseen-subject phonological mean, contour+WavLM | 83.9 | 83.942 (rounds to 83.9) | ROUNDING MATCH |
| Phoneme contour+WavLM+HuBERT, unseen speech / unseen subject | 64.5 / 67.5 | 64.467 / 67.463 | ROUNDING MATCH |

The unrounded phonological-average differences are +2.35 percentage points (unseen speech) and +0.32 percentage points (unseen subject). Subtracting the already-rounded published averages gives 2.3 and 0.4. Use the unrounded differences for any new chart.

## Table II — contour-only teacher supervision

Values are the unweighted mean of the five phonological-target means, then rounded. Deltas are computed from those unrounded protocol means, as the paper states. The λ=0 baseline is not the Table I contour baseline.

| Section | Protocol | System | Published F1 | Published Δ | Recovered F1 | Recovered Δ | Status |
|---|---|---|---|---|---|---|---|
| IV.B Teacher supervision | unseen_speech | ce_only | 57.4 |  | 0.574281 | 0.0000 pp | ROUNDING MATCH |
| IV.B Teacher supervision | unseen_speech | hubert+phonoq_a0.5 | 59.5 | +2.1 | 0.595042 | 2.0761 pp | ROUNDING MATCH |
| IV.B Teacher supervision | unseen_speech | hubert_teacher | 59.2 | +1.8 | 0.591952 | 1.7670 pp | ROUNDING MATCH |
| IV.B Teacher supervision | unseen_speech | phonoq_teacher | 59.2 | +1.8 | 0.592146 | 1.7865 pp | ROUNDING MATCH |
| IV.B Teacher supervision | unseen_speech | wavlm+phonoq_a0.75 | 59.4 | +2.0 | 0.594024 | 1.9742 pp | ROUNDING MATCH |
| IV.B Teacher supervision | unseen_speech | wavlm_teacher | 59.3 | +1.8 | 0.592542 | 1.8260 pp | ROUNDING MATCH |
| IV.B Teacher supervision | unseen_subject | ce_only | 51.8 |  | 0.518182 | 0.0000 pp | ROUNDING MATCH |
| IV.B Teacher supervision | unseen_subject | hubert+phonoq_a0.5 | 54.1 | +2.3 | 0.541329 | 2.3147 pp | ROUNDING MATCH |
| IV.B Teacher supervision | unseen_subject | hubert_teacher | 53.4 | +1.5 | 0.533664 | 1.5482 pp | ROUNDING MATCH |
| IV.B Teacher supervision | unseen_subject | phonoq_teacher | 53.6 | +1.7 | 0.535564 | 1.7381 pp | ROUNDING MATCH |
| IV.B Teacher supervision | unseen_subject | wavlm+phonoq_a0.75 | 54.1 | +2.3 | 0.541301 | 2.3119 pp | ROUNDING MATCH |
| IV.B Teacher supervision | unseen_subject | wavlm_teacher | 53.7 | +1.9 | 0.537062 | 1.8880 pp | ROUNDING MATCH |

Per-target source files: `outputs/final_v2/summaries/single_teacher_contrastive_full5_raw.csv` and `weighted_two_teacher_full_raw.csv`. Seeds 1234, 2345, 3456. Mixing weights: HuBERT+PhonoQ α=0.5; WavLM+PhonoQ α=0.75.

In-text target examples, all ROUNDING MATCH: unseen-speech manner, PhonoQ teacher 40.4 → 42.9; unseen-subject manner 34.0 → 35.6; unseen-subject consonant place, baseline 41.2, WavLM 44.4, HuBERT+PhonoQ 44.5.

Paper interpretation: all teacher systems improve on the matched contour-only baseline; gains are modest; they are largest on targets that are weak from midsagittal contours alone. No significance test was reported for these classifier differences.

## Section IV.C — PhonoQ posterior analysis

| Section | Figure | Contrast | Published Δ | Published Holm p | Recovered Δ | Recovered Holm p | Speakers | Tokens (target/control) | Status |
|---|---|---|---|---|---|---|---|---|---|
| IV.C Posterior analysis | Figure 3 (examples); text for the test | Flapping-like /t/: voiced minus voiceless | 0.90 | 0.023 | 0.896777 | 0.023438 | 9 | 67/510 | ROUNDING MATCH |
| IV.C Posterior analysis | Figure 3 (examples); text for the test | /t/ before /r/: affricate minus stop | 0.27 | 0.023 | 0.268041 | 0.023438 | 9 | 183/510 | ROUNDING MATCH |
| IV.C Posterior analysis | Figure 3 (examples); text for the test | /t/ before /r/: postalveolar minus alveolar | 0.29 | 0.023 | 0.293002 | 0.023438 | 9 | 183/510 | ROUNDING MATCH |
| IV.C Posterior analysis | Figure 3 (examples); text for the test | Nasal place assimilation: labial minus alveolar | 0.59 | 0.016 | 0.590243 | 0.015625 | 9 | 151/1298 | ROUNDING MATCH |

Source: `outputs/final_v2/phonological_analysis/statistical/surface_pattern_statistics.csv`, produced by `scripts/analysis/quantify_phonoq_surface_patterns.py` from the native-English 50 fps PhonoQ interval summaries. Figure 3 time series: `outputs/figures/phonoq_true_examples/textgrid_vs_phonoq_true_frame_posteriors.pdf`.

These tests are separate from classifier training. They are posterior summaries on canonical alignments, not manually verified allophonic labels.

