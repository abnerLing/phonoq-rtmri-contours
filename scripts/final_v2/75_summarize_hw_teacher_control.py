#!/usr/bin/env python3
"""Table II-compatible summary for the WavLM 0.75 + HuBERT 0.25 control.

Aggregation matches scripts/final_v2/64_summarize_weighted_two_teacher_full.py
and the Table II caption:

- Each target score is the mean of seeds 1234, 2345, and 3456.
- The sample standard deviation uses divisor n - 1 (pandas default).
- The protocol score is the unweighted mean of the five phonological target means.
  With three seeds on every target, that equals the mean of the 15 seed scores.
- Deltas are differences of those unrounded protocol means, reported in
  percentage points (difference x 100).

Reference rows are recomputed from the same raw CSVs that match the published
table. This script does not rewrite those CSVs.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path("outputs/final_v2/runs_hw_teacher_control")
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
SEEDS = [1234, 2345, 3456]

NEW_SYSTEM = "wavlm+hubert_a0.75"
PARAM_TAG = (
    "weighted_wavlm_hubert"
    "_sslw0.75"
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

REFERENCES = [
    ("ce_only", Path("outputs/final_v2/summaries/single_teacher_contrastive_full5_raw.csv"), "ce_only"),
    ("hubert_teacher", Path("outputs/final_v2/summaries/single_teacher_contrastive_full5_raw.csv"), "hubert_teacher"),
    ("wavlm_teacher", Path("outputs/final_v2/summaries/single_teacher_contrastive_full5_raw.csv"), "wavlm_teacher"),
    ("phonoq_teacher", Path("outputs/final_v2/summaries/single_teacher_contrastive_full5_raw.csv"), "phonoq_teacher"),
    ("wavlm+phonoq_a0.75", Path("outputs/final_v2/summaries/weighted_two_teacher_full_raw.csv"), "wavlm+phonoq_a0.75"),
]

VERIFY = Path("poster_preparation/results/teacher_table2_verification.csv")


def display_protocol(protocol: str) -> str:
    return "unseen_subject" if protocol == "unseen_speaker" else protocol


def five_target_means(frame: pd.DataFrame) -> pd.DataFrame:
    """Same reduction as Table II: mean of seeds, then mean of the five targets."""
    by_target = (
        frame.groupby(["system", "protocol", "target"], observed=False)
        .agg(
            n_seeds=("seed", "nunique"),
            test_macro_f1_mean=("test_macro_f1", "mean"),
            test_macro_f1_std=("test_macro_f1", "std"),
            dev_macro_f1_mean=("dev_macro_f1", "mean"),
            test_acc_mean=("test_acc", "mean"),
            test_weighted_f1_mean=("test_weighted_f1", "mean"),
        )
        .reset_index()
    )
    protocol = (
        by_target.groupby(["system", "protocol"], observed=False)
        .agg(
            n_targets=("target", "nunique"),
            n_seed_rows=("n_seeds", "sum"),
            test_macro_f1=("test_macro_f1_mean", "mean"),
        )
        .reset_index()
    )
    return by_target, protocol


rows = []
missing = []

for protocol in PROTOCOLS:
    for target in TARGETS:
        for seed in SEEDS:
            run = ROOT / PARAM_TAG / f"{protocol}_{target}_seed{seed}"
            mp = run / "metrics.json"
            if not mp.exists():
                missing.append(
                    {
                        "system": NEW_SYSTEM,
                        "protocol": display_protocol(protocol),
                        "protocol_raw": protocol,
                        "target": target,
                        "seed": seed,
                        "run_dir": str(run),
                    }
                )
                continue
            m = json.loads(mp.read_text())
            if m.get("second_teacher") != "hubert" or float(m.get("ssl_weight")) != 0.75:
                raise SystemExit(f"Unexpected teacher setup in {mp}")
            if abs(float(m.get("second_weight")) - 0.25) > 1e-8:
                raise SystemExit(f"Unexpected second weight in {mp}")
            rows.append(
                {
                    "system": NEW_SYSTEM,
                    "ssl_teacher": m.get("ssl_teacher"),
                    "ssl_weight": float(m["ssl_weight"]),
                    "second_teacher": m.get("second_teacher"),
                    "second_weight": float(m["second_weight"]),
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
                    "predictions": str(run / "test_frame_predictions.csv.gz"),
                }
            )

new_df = pd.DataFrame(rows)
missing_df = pd.DataFrame(missing)

ref_frames = []
for system, path, key in REFERENCES:
    src = pd.read_csv(path)
    part = src.loc[src["system"] == key, ["system", "protocol", "target", "seed", "test_macro_f1", "dev_macro_f1", "test_acc", "test_weighted_f1"]].copy()
    if part.empty:
        raise SystemExit(f"No rows for {key} in {path}")
    ref_frames.append(part)
ref_df = pd.concat(ref_frames, ignore_index=True)

pieces = [ref_df]
if len(new_df):
    pieces.append(new_df[["system", "protocol", "target", "seed", "test_macro_f1", "dev_macro_f1", "test_acc", "test_weighted_f1"]])
combined = pd.concat(pieces, ignore_index=True)

by_target, protocol_means = five_target_means(combined)

if VERIFY.exists() and len(ref_df):
    published = pd.read_csv(VERIFY)
    check = protocol_means.merge(
        published[["protocol", "system_raw", "avg"]],
        left_on=["protocol", "system"],
        right_on=["protocol", "system_raw"],
        how="inner",
    )
    check["abs_diff"] = (check["test_macro_f1"] - check["avg"]).abs()
    worst = float(check["abs_diff"].max()) if len(check) else float("nan")
    print(f"Published Table II recomputation max abs diff: {worst:.3e} over {len(check)} cells")
    if worst > 1e-10:
        print(check.loc[check["abs_diff"] > 1e-10].to_string(index=False))
        raise SystemExit("Aggregation does not reproduce the published Table II means.")

wide = protocol_means.pivot(index="protocol", columns="system", values="test_macro_f1")
compare_rows = []
order = ["unseen_speech", "unseen_subject"]
baselines = ["ce_only", "hubert_teacher", "wavlm_teacher", "phonoq_teacher", "wavlm+phonoq_a0.75"]
for protocol in order:
    if protocol not in wide.index or NEW_SYSTEM not in wide.columns:
        continue
    new_score = float(wide.loc[protocol, NEW_SYSTEM])
    for baseline in baselines:
        if baseline not in wide.columns:
            continue
        base = float(wide.loc[protocol, baseline])
        compare_rows.append(
            {
                "protocol": protocol,
                "system": NEW_SYSTEM,
                "baseline": baseline,
                "system_macro_f1": new_score,
                "baseline_macro_f1": base,
                "delta_macro_f1": new_score - base,
                "delta_percentage_points": 100.0 * (new_score - base),
            }
        )
compare = pd.DataFrame(compare_rows)

raw_path = OUT / "hw_teacher_control_raw.csv"
missing_path = OUT / "hw_teacher_control_missing.csv"
by_target_path = OUT / "hw_teacher_control_by_target.csv"
protocol_path = OUT / "hw_teacher_control_protocol_means.csv"
compare_path = OUT / "hw_teacher_control_vs_table2.csv"

new_df.to_csv(raw_path, index=False)
missing_df.to_csv(missing_path, index=False)
by_target.to_csv(by_target_path, index=False)
protocol_means.to_csv(protocol_path, index=False)
compare.to_csv(compare_path, index=False)

print(f"Completed: {len(new_df)}")
print(f"Missing:   {len(missing_df)}")
if len(missing_df):
    print(missing_df.to_string(index=False))
print("\nProtocol means (unweighted mean of five target means):")
print(protocol_means.to_string(index=False))
if len(compare):
    print("\nWavLM+HuBERT 75/25 minus Table II systems, percentage points:")
    print(compare.to_string(index=False))
print("\nSaved:")
for path in (raw_path, missing_path, by_target_path, protocol_path, compare_path):
    print(" ", path)
