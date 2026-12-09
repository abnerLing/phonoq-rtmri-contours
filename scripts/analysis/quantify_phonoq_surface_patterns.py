#!/usr/bin/env python3

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(
    "archive/extracted_old_results/old/outputs/native50_phonoq"
)

FLAP_CSV = (
    ROOT
    / "flapping_native50_native_english"
    / "native50_flap_interval_summary.csv"
)

NASAL_CSV = (
    ROOT
    / "nasal_assimilation_native50_native_english"
    / "native50_nasal_interval_summary.csv"
)

TR_CSV = (
    ROOT
    / "tr_dr_affrication_native50_native_english_within_word"
    / "native50_td_interval_summary.csv"
)

OUT = Path("outputs/final_v2/phonological_analysis/statistical")
OUT.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(1234)


def matched(df):
    return df[df["n_native50_frames"] > 0].copy()


def exact_signflip_pvalue(diffs):
    """
    Exact two-sided paired sign-flip permutation test.
    H0: speaker-level condition difference is centered at zero.
    """
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]

    n = len(diffs)
    observed = abs(diffs.mean())

    perm_stats = []
    for signs in product([-1.0, 1.0], repeat=n):
        signs = np.asarray(signs)
        perm_stats.append(abs((diffs * signs).mean()))

    perm_stats = np.asarray(perm_stats)

    p = np.mean(perm_stats >= observed - 1e-12)
    return float(p)


def bootstrap_ci(diffs, n_boot=20000):
    """
    Paired-speaker bootstrap CI for mean target-control difference.
    """
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]

    n = len(diffs)
    vals = np.empty(n_boot)

    for i in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        vals[i] = diffs[idx].mean()

    return tuple(np.percentile(vals, [2.5, 97.5]))


def run_test(
    name,
    target,
    control,
    score_col,
):
    """
    Aggregate tokens within speaker first, then perform paired comparison.
    """

    target_spk = (
        target.groupby("speaker_id")[score_col]
        .mean()
        .rename("target")
    )

    control_spk = (
        control.groupby("speaker_id")[score_col]
        .mean()
        .rename("control")
    )

    paired = pd.concat([target_spk, control_spk], axis=1).dropna()
    paired["diff"] = paired["target"] - paired["control"]

    diffs = paired["diff"].to_numpy()

    ci_low, ci_high = bootstrap_ci(diffs)
    p = exact_signflip_pvalue(diffs)

    # Counts restricted to speakers contributing to both conditions.
    speakers = set(paired.index)

    n_target = len(target[target["speaker_id"].isin(speakers)])
    n_control = len(control[control["speaker_id"].isin(speakers)])

    result = {
        "test": name,
        "score": score_col,
        "n_speakers": len(paired),
        "n_target_tokens": n_target,
        "n_control_tokens": n_control,
        "target_mean": paired["target"].mean(),
        "control_mean": paired["control"].mean(),
        "delta": paired["diff"].mean(),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "p_raw": p,
        "n_speakers_positive": int((paired["diff"] > 0).sum()),
    }

    paired = paired.reset_index()
    paired.insert(0, "test", name)

    return result, paired


def holm_adjust(pvalues):
    """
    Holm-Bonferroni correction.
    """
    pvalues = np.asarray(pvalues, dtype=float)
    m = len(pvalues)

    order = np.argsort(pvalues)
    adjusted = np.empty(m)

    running_max = 0.0

    for rank, idx in enumerate(order):
        val = (m - rank) * pvalues[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(running_max, 1.0)

    return adjusted


# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------

flap = matched(pd.read_csv(FLAP_CSV))
nasal = matched(pd.read_csv(NASAL_CSV))
tr = matched(pd.read_csv(TR_CSV))

for df in [flap, nasal, tr]:
    df["speaker_id"] = df["speaker_id"].astype(str)


# ---------------------------------------------------------------------
# Build systematic clear-/t/ control
# ---------------------------------------------------------------------
#
# T followed by a vowel, occurring at the beginning of the word.
# This systematically captures controls analogous to "take" / "two".
#

clear_t = tr[
    (tr["phone_base"] == "T")
    & (tr["context_group"] == "before_vowel")
    & tr["word_start"].notna()
    & tr["td_start"].notna()
    & ((tr["td_start"] - tr["word_start"]).abs() <= 0.020)
].copy()

print("=" * 80)
print("CLEAR /T/ CONTROL")
print("=" * 80)
print("tokens:", len(clear_t))
print("speakers:", clear_t["speaker_id"].nunique())
print("\nTop words:")
print(clear_t["word"].value_counts().head(30).to_string())


# ---------------------------------------------------------------------
# 1. Flapping
# ---------------------------------------------------------------------

flap["score_flap_voicing"] = (
    flap["mean_voice_p_voiced"]
    - flap["mean_voice_p_voiceless"]
)

clear_t["score_flap_voicing"] = (
    clear_t["mean_voice_p_voiced"]
    - clear_t["mean_voice_p_voiceless"]
)


# ---------------------------------------------------------------------
# 2/3. /tr/ affrication + retraction
# ---------------------------------------------------------------------

tr_t = tr[
    (tr["phone_base"] == "T")
    & (tr["context_group"] == "before_R")
].copy()

tr_t["score_tr_affrication"] = (
    tr_t["mean_manner_p_affricate"]
    - tr_t["mean_manner_p_stop"]
)

clear_t["score_tr_affrication"] = (
    clear_t["mean_manner_p_affricate"]
    - clear_t["mean_manner_p_stop"]
)

tr_t["score_tr_retraction"] = (
    tr_t["mean_place_p_postalveolar"]
    - tr_t["mean_place_p_alveolar"]
)

clear_t["score_tr_retraction"] = (
    clear_t["mean_place_p_postalveolar"]
    - clear_t["mean_place_p_alveolar"]
)


# ---------------------------------------------------------------------
# 4. Nasal place assimilation
# ---------------------------------------------------------------------

nasal["score_nasal_labial"] = (
    nasal["mean_place_p_labial"]
    - nasal["mean_place_p_alveolar"]
)

nasal_labial = nasal[
    nasal["context_group"] == "before_labial"
].copy()

nasal_alveolar = nasal[
    nasal["context_group"] == "before_alveolar"
].copy()


# ---------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------

tests = [
    (
        "flapping_voicing",
        flap,
        clear_t,
        "score_flap_voicing",
    ),
    (
        "tr_affrication",
        tr_t,
        clear_t,
        "score_tr_affrication",
    ),
    (
        "tr_retraction",
        tr_t,
        clear_t,
        "score_tr_retraction",
    ),
    (
        "nasal_labial_assimilation",
        nasal_labial,
        nasal_alveolar,
        "score_nasal_labial",
    ),
]

results = []
speaker_tables = []

for name, target, control, score in tests:
    result, paired = run_test(name, target, control, score)

    results.append(result)
    speaker_tables.append(paired)

summary = pd.DataFrame(results)
summary["p_holm"] = holm_adjust(summary["p_raw"].to_numpy())

speaker_df = pd.concat(speaker_tables, ignore_index=True)

summary.to_csv(OUT / "surface_pattern_statistics.csv", index=False)
speaker_df.to_csv(OUT / "surface_pattern_speaker_values.csv", index=False)


# ---------------------------------------------------------------------
# Print
# ---------------------------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\n" + "=" * 120)
print("SURFACE-PATTERN STATISTICAL ANALYSIS")
print("=" * 120)

show = summary.copy()

for c in [
    "target_mean",
    "control_mean",
    "delta",
    "ci95_low",
    "ci95_high",
    "p_raw",
    "p_holm",
]:
    show[c] = show[c].map(lambda x: f"{x:.4f}")

print(show.to_string(index=False))

print("\nSaved:")
print(OUT / "surface_pattern_statistics.csv")
print(OUT / "surface_pattern_speaker_values.csv")

print("\nSpeaker-level differences:")
for name in summary["test"]:
    x = speaker_df[speaker_df["test"] == name]
    print("\n", name)
    print(x.to_string(index=False))
