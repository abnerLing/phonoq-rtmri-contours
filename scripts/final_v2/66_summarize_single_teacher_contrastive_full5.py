#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


OUT = Path("outputs/final_v2/summaries")
OUT.mkdir(parents=True, exist_ok=True)

SINGLE_ROOT = Path("outputs/final_v2/runs_contrastive_arch_sweep/dp0.2")
WEIGHTED_ROOT = Path("outputs/final_v2/runs_weighted_two_teacher_contrastive")

PROTOCOLS = ["unseen_speech", "unseen_speaker"]
TARGETS = [
    "phone_manner",
    "phone_cons_place",
    "phone_cons_voice",
    "vowel_height",
    "vowel_backness",
]
TEACHERS = ["none", "phonoq", "wavlm", "hubert"]
SEEDS = [1234, 2345, 3456]


def disp_protocol(p: str) -> str:
    return "unseen_subject" if p == "unseen_speaker" else p


def param_tag_single(teacher: str) -> str:
    cw = "0.0" if teacher == "none" else "0.3"
    return (
        "contour_only_contrast"
        "_cwsqrt_inv"
        f"_cl{cw}"
        "_temp0.07"
        "_modeinstance"
        "_cproj256"
        "_aproj512"
        "_hid256"
        "_emb128"
        "_lr0.001"
    )


def read_metrics(path: Path):
    if not path.exists():
        return None
    m = json.loads(path.read_text())
    return {
        "best_epoch": m.get("best_epoch"),
        "dev_macro_f1": m.get("dev_macro_f1"),
        "test_macro_f1": m.get("test_macro_f1"),
        "test_acc": m.get("test_acc"),
        "test_weighted_f1": m.get("test_weighted_f1"),
        "test_top3_acc": m.get("test_top3_acc"),
    }


rows = []
missing = []

for protocol in PROTOCOLS:
    for target in TARGETS:
        for teacher in TEACHERS:
            tag = param_tag_single(teacher)
            system = "ce_only" if teacher == "none" else f"{teacher}_teacher"

            for seed in SEEDS:
                run_dir = SINGLE_ROOT / tag / f"{protocol}_{target}_teacher_{teacher}_seed{seed}"
                metrics = read_metrics(run_dir / "metrics.json")

                if metrics is None:
                    missing.append({
                        "system": system,
                        "teacher": teacher,
                        "protocol": disp_protocol(protocol),
                        "protocol_raw": protocol,
                        "target": target,
                        "seed": seed,
                        "run_dir": str(run_dir),
                    })
                    continue

                rows.append({
                    "system": system,
                    "teacher": teacher,
                    "protocol": disp_protocol(protocol),
                    "protocol_raw": protocol,
                    "target": target,
                    "seed": seed,
                    "run_dir": str(run_dir),
                    **metrics,
                })


df = pd.DataFrame(rows)
missing_df = pd.DataFrame(missing)

raw_path = OUT / "single_teacher_contrastive_full5_raw.csv"
missing_path = OUT / "single_teacher_contrastive_full5_missing.csv"
overall_path = OUT / "single_teacher_contrastive_full5_overall.csv"
by_target_path = OUT / "single_teacher_contrastive_full5_by_target.csv"
pivot_path = OUT / "single_teacher_contrastive_full5_pivot.csv"
deltas_path = OUT / "single_teacher_contrastive_full5_deltas.csv"
weighted_compare_path = OUT / "single_teacher_vs_weighted_full5.csv"

df.to_csv(raw_path, index=False)
missing_df.to_csv(missing_path, index=False)

print(f"Completed: {len(df)}")
print(f"Missing:   {len(missing_df)}")
if len(missing_df):
    print("\nMissing:")
    print(missing_df.to_string(index=False))

if len(df) == 0:
    raise SystemExit(0)

overall = (
    df.groupby(["system", "teacher"], observed=False)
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

by_target = (
    df.groupby(["system", "teacher", "protocol", "target"], observed=False)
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

pivot = by_target.pivot_table(
    index=["protocol", "target"],
    columns="system",
    values="test_macro_f1_mean",
    aggfunc="first",
    observed=False,
).reset_index()
pivot.to_csv(pivot_path, index=False)

# Deltas vs CE-only
wide = df.pivot_table(
    index=["protocol", "target", "seed"],
    columns="system",
    values="test_macro_f1",
    aggfunc="first",
    observed=False,
).reset_index()

delta_rows = []
for system in ["phonoq_teacher", "wavlm_teacher", "hubert_teacher"]:
    if system not in wide.columns or "ce_only" not in wide.columns:
        continue
    tmp = wide[["protocol", "target", "seed", "ce_only", system]].copy()
    tmp["system"] = system
    tmp["delta_vs_ce"] = tmp[system] - tmp["ce_only"]
    delta_rows.append(tmp)

deltas = pd.concat(delta_rows, ignore_index=True) if delta_rows else pd.DataFrame()
deltas.to_csv(deltas_path, index=False)

# Compare weighted systems to matched single teachers if weighted runs exist.
WEIGHTED = [
    {
        "weighted_system": "wavlm+phonoq_a0.75",
        "base_system": "wavlm_teacher",
        "ssl_teacher": "wavlm",
        "ssl_weight": "0.75",
        "tag": "weighted_wavlm_phonoq_sslw0.75_cwssqrt_inv_cl0.3_temp0.07_cproj256_aproj512_hid256_emb128_dp0.2_lr0.001",
    },
    {
        "weighted_system": "hubert+phonoq_a0.5",
        "base_system": "hubert_teacher",
        "ssl_teacher": "hubert",
        "ssl_weight": "0.5",
        "tag": "weighted_hubert_phonoq_sslw0.5_cwssqrt_inv_cl0.3_temp0.07_cproj256_aproj512_hid256_emb128_dp0.2_lr0.001",
    },
]

weighted_rows = []
weighted_missing = []

single_lookup = df.set_index(["protocol_raw", "target", "seed", "system"])

for item in WEIGHTED:
    for protocol in PROTOCOLS:
        for target in TARGETS:
            for seed in SEEDS:
                run_dir = WEIGHTED_ROOT / item["tag"] / f"{protocol}_{target}_seed{seed}"
                wm = read_metrics(run_dir / "metrics.json")
                if wm is None:
                    weighted_missing.append({
                        "weighted_system": item["weighted_system"],
                        "protocol": disp_protocol(protocol),
                        "target": target,
                        "seed": seed,
                        "run_dir": str(run_dir),
                    })
                    continue

                key = (protocol, target, seed, item["base_system"])
                if key not in single_lookup.index:
                    continue

                sm = single_lookup.loc[key]

                weighted_rows.append({
                    "weighted_system": item["weighted_system"],
                    "base_system": item["base_system"],
                    "protocol": disp_protocol(protocol),
                    "target": target,
                    "seed": seed,
                    "single_test_macro_f1": float(sm["test_macro_f1"]),
                    "weighted_test_macro_f1": wm["test_macro_f1"],
                    "delta_weighted_minus_single": wm["test_macro_f1"] - float(sm["test_macro_f1"]),
                    "single_dev_macro_f1": float(sm["dev_macro_f1"]),
                    "weighted_dev_macro_f1": wm["dev_macro_f1"],
                    "single_test_acc": float(sm["test_acc"]),
                    "weighted_test_acc": wm["test_acc"],
                })

weighted_compare = pd.DataFrame(weighted_rows)
weighted_compare.to_csv(weighted_compare_path, index=False)

print("\nOverall:")
print(overall.to_string(index=False))

print("\nBy protocol/target:")
print(by_target.to_string(index=False))

print("\nPivot:")
with pd.option_context("display.max_columns", None, "display.width", 240):
    print(pivot.to_string(index=False))

if len(deltas):
    delta_summary = (
        deltas.groupby("system", observed=False)
        .agg(
            n=("delta_vs_ce", "count"),
            mean_delta_vs_ce=("delta_vs_ce", "mean"),
            std_delta_vs_ce=("delta_vs_ce", "std"),
            win_rate_vs_ce=("delta_vs_ce", lambda x: (x > 0).mean()),
        )
        .reset_index()
        .sort_values("mean_delta_vs_ce", ascending=False)
    )
    print("\nDeltas vs CE-only:")
    print(delta_summary.to_string(index=False))

if len(weighted_compare):
    wc_summary = (
        weighted_compare.groupby(["weighted_system", "base_system"], observed=False)
        .agg(
            n=("delta_weighted_minus_single", "count"),
            mean_single=("single_test_macro_f1", "mean"),
            mean_weighted=("weighted_test_macro_f1", "mean"),
            mean_delta=("delta_weighted_minus_single", "mean"),
            std_delta=("delta_weighted_minus_single", "std"),
            win_rate=("delta_weighted_minus_single", lambda x: (x > 0).mean()),
        )
        .reset_index()
        .sort_values("mean_delta", ascending=False)
    )
    print("\nWeighted vs matched single teacher:")
    print(wc_summary.to_string(index=False))

print("\nSaved:")
for p in [
    raw_path,
    missing_path,
    overall_path,
    by_target_path,
    pivot_path,
    deltas_path,
    weighted_compare_path,
]:
    print(" ", p)
