#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path("outputs/final_v2/runs_weighted_two_teacher_contrastive")
OUT = Path("outputs/final_v2/summaries")
OUT.mkdir(parents=True, exist_ok=True)

PROTOCOLS = ["unseen_speech", "unseen_speaker"]

TARGETS = [
    "phone_manner",
    "phone_cons_place",
    "phone_cons_voice",
    "vowel_height",
    "vowel_backness",
]

SYSTEMS = [
    ("wavlm+phonoq_a0.75", "wavlm", "0.75"),
    ("hubert+phonoq_a0.5", "hubert", "0.5"),
]

SEEDS = [1234, 2345, 3456]

PARAM_TEMPLATE = (
    "weighted_{ssl_teacher}_phonoq"
    "_sslw{ssl_weight}"
    "_cwssqrt_inv"
    "_cl0.3"
    "_temp0.07"
    "_cproj256"
    "_aproj512"
    "_hid256"
    "_emb128"
    "_dp0.2"
    "_lr0.001"
)


def display_protocol(p: str) -> str:
    return "unseen_subject" if p == "unseen_speaker" else p


rows = []
missing = []

for system_name, ssl_teacher, ssl_weight in SYSTEMS:
    param_tag = PARAM_TEMPLATE.format(
        ssl_teacher=ssl_teacher,
        ssl_weight=ssl_weight,
    )

    for protocol in PROTOCOLS:
        for target in TARGETS:
            for seed in SEEDS:
                run = ROOT / param_tag / f"{protocol}_{target}_seed{seed}"
                mp = run / "metrics.json"

                if not mp.exists():
                    missing.append(
                        {
                            "system": system_name,
                            "ssl_teacher": ssl_teacher,
                            "ssl_weight": float(ssl_weight),
                            "protocol": display_protocol(protocol),
                            "target": target,
                            "seed": seed,
                            "run_dir": str(run),
                        }
                    )
                    continue

                m = json.loads(mp.read_text())

                rows.append(
                    {
                        "system": system_name,
                        "ssl_teacher": ssl_teacher,
                        "ssl_weight": float(ssl_weight),
                        "phonoq_weight": 1.0 - float(ssl_weight),
                        "protocol": display_protocol(protocol),
                        "protocol_raw": protocol,
                        "target": target,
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

raw_path = OUT / "weighted_two_teacher_full_raw.csv"
missing_path = OUT / "weighted_two_teacher_full_missing.csv"
overall_path = OUT / "weighted_two_teacher_full_overall.csv"
by_target_path = OUT / "weighted_two_teacher_full_by_target.csv"
pivot_path = OUT / "weighted_two_teacher_full_pivot.csv"
seed_path = OUT / "weighted_two_teacher_full_seed_table.csv"

df.to_csv(raw_path, index=False)
missing_df.to_csv(missing_path, index=False)

print("Completed:", len(df))
print("Missing:  ", len(missing_df))

if len(missing_df):
    print("\nMissing:")
    print(missing_df.to_string(index=False))

if len(df) == 0:
    raise SystemExit(0)

overall = (
    df.groupby(["system", "ssl_teacher", "ssl_weight", "phonoq_weight"], observed=False)
    .agg(
        n_cells=("test_macro_f1", "count"),
        n_seeds=("seed", "nunique"),
        avg_test_macro_f1=("test_macro_f1", "mean"),
        std_test_macro_f1=("test_macro_f1", "std"),
        avg_dev_macro_f1=("dev_macro_f1", "mean"),
        avg_test_acc=("test_acc", "mean"),
        avg_test_weighted_f1=("test_weighted_f1", "mean"),
        best_epoch_mean=("best_epoch", "mean"),
    )
    .reset_index()
    .sort_values("avg_test_macro_f1", ascending=False)
)

overall.to_csv(overall_path, index=False)

print("\nOverall:")
print(overall.to_string(index=False))

by_target = (
    df.groupby(["system", "protocol", "target"], observed=False)
    .agg(
        n_seeds=("seed", "nunique"),
        test_macro_f1_mean=("test_macro_f1", "mean"),
        test_macro_f1_std=("test_macro_f1", "std"),
        dev_macro_f1_mean=("dev_macro_f1", "mean"),
        test_acc_mean=("test_acc", "mean"),
        test_weighted_f1_mean=("test_weighted_f1", "mean"),
        best_epoch_mean=("best_epoch", "mean"),
    )
    .reset_index()
    .sort_values(["protocol", "target", "test_macro_f1_mean"], ascending=[True, True, False])
)

by_target.to_csv(by_target_path, index=False)

print("\nBy protocol/target:")
print(by_target.to_string(index=False))

pivot = by_target.pivot_table(
    index=["protocol", "target"],
    columns="system",
    values="test_macro_f1_mean",
    aggfunc="first",
    observed=False,
).reset_index()

if "wavlm+phonoq_a0.75" in pivot.columns and "hubert+phonoq_a0.5" in pivot.columns:
    pivot["wavlm075_minus_hubert05"] = (
        pivot["wavlm+phonoq_a0.75"] - pivot["hubert+phonoq_a0.5"]
    )

pivot.to_csv(pivot_path, index=False)

print("\nPivot:")
with pd.option_context("display.max_columns", None, "display.width", 220):
    print(pivot.to_string(index=False))

seed_table = df.pivot_table(
    index=["protocol", "target", "seed"],
    columns="system",
    values="test_macro_f1",
    aggfunc="first",
    observed=False,
).reset_index()

seed_table.to_csv(seed_path, index=False)

print("\nSeed table:")
with pd.option_context("display.max_columns", None, "display.width", 220):
    print(seed_table.to_string(index=False))

print("\nSaved:")
print(" ", raw_path)
print(" ", overall_path)
print(" ", by_target_path)
print(" ", pivot_path)
print(" ", seed_path)
print(" ", missing_path)
