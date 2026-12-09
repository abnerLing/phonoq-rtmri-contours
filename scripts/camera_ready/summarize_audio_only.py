#!/usr/bin/env python3

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path("camera_ready/outputs/runs_audio_only")
OUT = Path("camera_ready/outputs/summaries")
OUT.mkdir(parents=True, exist_ok=True)

PARAM_TAG = "modality_baseline_cwnone_cproj380_aproj512_hid256_lr0.001"

PROTOCOLS = ["unseen_speech", "unseen_speaker"]

TARGETS = [
    "phonemes",
    "phone_manner",
    "phone_cons_place",
    "phone_cons_voice",
    "vowel_height",
    "vowel_backness",
]

SYSTEMS = [
    "audio_hubert",
    "audio_phonoq",
    "audio_wavlm",
]

SEEDS = [1234, 2345, 3456]


def display_protocol(p: str) -> str:
    return "unseen_subject" if p == "unseen_speaker" else p


def group_for_target(t: str) -> str:
    return "phonetic" if t == "phonemes" else "phonological"


rows = []
missing = []

for protocol in PROTOCOLS:
    for target in TARGETS:
        for system in SYSTEMS:
            for seed in SEEDS:
                run = (
                    ROOT
                    / PARAM_TAG
                    / f"{protocol}_{target}_{system}_seed{seed}"
                )
                mp = run / "metrics.json"

                if not mp.exists():
                    missing.append(
                        {
                            "protocol": protocol,
                            "target": target,
                            "system": system,
                            "seed": seed,
                            "run_dir": str(run),
                        }
                    )
                    continue

                m = json.loads(mp.read_text())

                rows.append(
                    {
                        "group": group_for_target(target),
                        "protocol": display_protocol(protocol),
                        "protocol_raw": protocol,
                        "target": target,
                        "system": system,
                        "seed": seed,
                        "best_epoch": m.get("best_epoch"),
                        "dev_macro_f1": m.get("dev_macro_f1"),
                        "test_macro_f1": m.get("test_macro_f1"),
                        "test_acc": m.get("test_acc"),
                        "test_weighted_f1": m.get("test_weighted_f1"),
                        "run_dir": str(run),
                    }
                )


df = pd.DataFrame(rows)
missing_df = pd.DataFrame(missing)

raw_path = OUT / "audio_only_raw.csv"
missing_path = OUT / "audio_only_missing.csv"
mean_path = OUT / "audio_only_mean.csv"
pivot_path = OUT / "audio_only_pivot.csv"
group_path = OUT / "audio_only_by_protocol_group.csv"

df.to_csv(raw_path, index=False)
missing_df.to_csv(missing_path, index=False)

print(f"Completed: {len(df)} / 108")
print(f"Missing:   {len(missing_df)}")

if len(missing_df):
    print("\nMissing runs:")
    print(missing_df.to_string(index=False))

if len(df) == 0:
    raise SystemExit(0)


# Mean ± SD over the three seeds for every target.
mean = (
    df.groupby(
        ["group", "protocol", "target", "system"],
        observed=False,
    )
    .agg(
        n_seeds=("seed", "nunique"),
        test_macro_f1_mean=("test_macro_f1", "mean"),
        test_macro_f1_std=("test_macro_f1", "std"),
        dev_macro_f1_mean=("dev_macro_f1", "mean"),
        test_acc_mean=("test_acc", "mean"),
        best_epoch_mean=("best_epoch", "mean"),
    )
    .reset_index()
    .sort_values(["protocol", "group", "target", "system"])
)

mean.to_csv(mean_path, index=False)

print("\n=== Per-target mean ± SD ===")
print(
    mean[
        [
            "group",
            "protocol",
            "target",
            "system",
            "n_seeds",
            "test_macro_f1_mean",
            "test_macro_f1_std",
        ]
    ].to_string(index=False)
)


# Convenient target-level pivot.
pivot = mean.pivot_table(
    index=["group", "protocol", "target"],
    columns="system",
    values="test_macro_f1_mean",
    aggfunc="first",
    observed=False,
).reset_index()

pivot.to_csv(pivot_path, index=False)


# Camera-ready summary:
# phonetic = phoneme score;
# phonological = average of the five target means.
by_protocol_group = (
    mean.groupby(
        ["protocol", "group", "system"],
        observed=False,
    )
    .agg(
        n_targets=("target", "count"),
        test_macro_f1_mean=("test_macro_f1_mean", "mean"),
    )
    .reset_index()
    .sort_values(["protocol", "group", "system"])
)

by_protocol_group.to_csv(group_path, index=False)

print("\n=== Camera-ready protocol/group summary ===")
print(by_protocol_group.to_string(index=False))

print("\nSaved:")
for p in [
    raw_path,
    missing_path,
    mean_path,
    pivot_path,
    group_path,
]:
    print(" ", p)
