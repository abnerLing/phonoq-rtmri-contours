#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path("outputs/final_v2/runs_lstm_full_final/oldstyle_gated_cwnone_cproj380_aproj512_hid256_lr0.001")
OUT = Path("outputs/final_v2/summaries")
OUT.mkdir(parents=True, exist_ok=True)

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
    "contour",
    "wavlm",
    "hubert",
    "wavlm+hubert",
    "wavlm+phonoq",
    "hubert+phonoq",
]
SEEDS = [1234, 2345, 3456]


def safe_system(s: str) -> str:
    return s.replace("+", "plus")


def fmt(m, s):
    if pd.isna(s):
        s = 0.0
    return f"{m:.4f} ± {s:.4f}"


rows = []
missing = []

for protocol in PROTOCOLS:
    for target in TARGETS:
        for system in SYSTEMS:
            for seed in SEEDS:
                run = ROOT / f"{protocol}_{target}_oldstyle_gated_{safe_system(system)}_seed{seed}"
                mp = run / "metrics.json"
                cp = run / "config.json"

                if not mp.exists() or not cp.exists():
                    missing.append({
                        "protocol": protocol,
                        "target": target,
                        "system": system,
                        "seed": seed,
                        "run_dir": str(run),
                    })
                    continue

                m = json.loads(mp.read_text())
                c = json.loads(cp.read_text())

                rows.append({
                    "protocol": "unseen_subject" if protocol == "unseen_speaker" else protocol,
                    "protocol_raw": protocol,
                    "target": target,
                    "group": "phonetic" if target == "phonemes" else "phonological",
                    "system": system,
                    "seed": seed,
                    "best_epoch": m["best_epoch"],
                    "dev_macro_f1": m["dev_macro_f1"],
                    "dev_acc": m["dev_acc"],
                    "dev_top3_acc": m.get("dev_top3_acc"),
                    "test_macro_f1": m["test_macro_f1"],
                    "test_acc": m["test_acc"],
                    "test_top3_acc": m.get("test_top3_acc"),
                    "test_weighted_f1": m["test_weighted_f1"],
                    "run_dir": str(run),
                })

df = pd.DataFrame(rows)
missing_df = pd.DataFrame(missing)

raw_path = OUT / "lstm_full_final_raw.csv"
missing_path = OUT / "lstm_full_final_missing.csv"

df.to_csv(raw_path, index=False)
missing_df.to_csv(missing_path, index=False)

print("Completed:", len(df))
print("Missing:  ", len(missing_df))
print("Saved raw:", raw_path)
print("Saved missing:", missing_path)

if len(df) == 0:
    raise SystemExit(0)

agg = (
    df.groupby(["group", "protocol", "target", "system"], observed=False)
      .agg(
          n=("seed", "count"),
          best_epoch_mean=("best_epoch", "mean"),
          dev_macro_f1_mean=("dev_macro_f1", "mean"),
          dev_macro_f1_std=("dev_macro_f1", "std"),
          test_macro_f1_mean=("test_macro_f1", "mean"),
          test_macro_f1_std=("test_macro_f1", "std"),
          test_acc_mean=("test_acc", "mean"),
          test_acc_std=("test_acc", "std"),
          test_top3_acc_mean=("test_top3_acc", "mean"),
          test_top3_acc_std=("test_top3_acc", "std"),
          test_weighted_f1_mean=("test_weighted_f1", "mean"),
          test_weighted_f1_std=("test_weighted_f1", "std"),
      )
      .reset_index()
)

agg["dev_macro_f1"] = [fmt(m, s) for m, s in zip(agg.dev_macro_f1_mean, agg.dev_macro_f1_std)]
agg["test_macro_f1"] = [fmt(m, s) for m, s in zip(agg.test_macro_f1_mean, agg.test_macro_f1_std)]
agg["test_acc"] = [fmt(m, s) for m, s in zip(agg.test_acc_mean, agg.test_acc_std)]
agg["test_top3_acc"] = [fmt(m, s) for m, s in zip(agg.test_top3_acc_mean, agg.test_top3_acc_std)]

agg = agg.sort_values(["group", "protocol", "target", "test_macro_f1_mean"], ascending=[True, True, True, False])

agg_path = OUT / "lstm_full_final_mean_std.csv"
agg.to_csv(agg_path, index=False)

print("\nMean ± std:")
print(
    agg[
        [
            "group",
            "protocol",
            "target",
            "system",
            "n",
            "dev_macro_f1",
            "test_macro_f1",
            "test_acc",
            "test_top3_acc",
        ]
    ].to_string(index=False)
)

pivot = agg.pivot_table(
    index=["group", "protocol", "target"],
    columns="system",
    values="test_macro_f1_mean",
    aggfunc="first",
    observed=False,
).reset_index()

pivot_path = OUT / "lstm_full_final_test_macro_f1_pivot.csv"
pivot.to_csv(pivot_path, index=False)

print("\nTest macro-F1 pivot:")
print(pivot.to_string(index=False))

wide = agg.pivot_table(
    index=["group", "protocol", "target"],
    columns="system",
    values=["dev_macro_f1_mean", "test_macro_f1_mean", "test_acc_mean"],
    aggfunc="first",
    observed=False,
).reset_index()

wide.columns = [
    "_".join([str(x) for x in col if x != ""]).strip("_")
    for col in wide.columns
]

if "test_macro_f1_mean_wavlm+phonoq" in wide.columns:
    wide["wavlm_phonoq_minus_wavlm_test_macro_f1"] = (
        wide["test_macro_f1_mean_wavlm+phonoq"]
        - wide["test_macro_f1_mean_wavlm"]
    )
    wide["wavlm_phonoq_minus_wavlm_hubert_test_macro_f1"] = (
        wide["test_macro_f1_mean_wavlm+phonoq"]
        - wide["test_macro_f1_mean_wavlm+hubert"]
    )

if "test_macro_f1_mean_hubert+phonoq" in wide.columns:
    wide["hubert_phonoq_minus_hubert_test_macro_f1"] = (
        wide["test_macro_f1_mean_hubert+phonoq"]
        - wide["test_macro_f1_mean_hubert"]
    )

delta_path = OUT / "lstm_full_final_deltas.csv"
wide.to_csv(delta_path, index=False)

print("\nKey deltas:")
delta_cols = [c for c in wide.columns if "minus" in c]
print(wide[["group", "protocol", "target"] + delta_cols].to_string(index=False))

overall = (
    agg.groupby(["group", "system"], observed=False)
       .agg(
           n_cells=("target", "count"),
           avg_test_macro_f1=("test_macro_f1_mean", "mean"),
           avg_dev_macro_f1=("dev_macro_f1_mean", "mean"),
           avg_test_acc=("test_acc_mean", "mean"),
       )
       .reset_index()
       .sort_values(["group", "avg_test_macro_f1"], ascending=[True, False])
)

overall_path = OUT / "lstm_full_final_overall_by_group.csv"
overall.to_csv(overall_path, index=False)

print("\nOverall by group:")
print(overall.to_string(index=False))

print("\nSaved:")
print(" ", agg_path)
print(" ", pivot_path)
print(" ", delta_path)
print(" ", overall_path)
