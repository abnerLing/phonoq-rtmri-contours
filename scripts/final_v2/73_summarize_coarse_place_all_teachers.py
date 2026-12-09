#!/usr/bin/env python3
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


ROOTS = [
    Path("outputs/final_v2/runs_weighted_two_teacher_contrastive_coarse_place"),
    Path("outputs/final_v2/runs_weighted_two_teacher_contrastive_coarse_place_extra"),
]

OUT = Path("outputs/final_v2/summaries")
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "phone_cons_place_phonoq_coarse"
PROTOCOLS = ["unseen_speech", "unseen_speaker"]
SEEDS = [1234, 2345, 3456]

SYSTEM_ORDER = {
    "ce_only": 0,
    "phonoq_only": 1,
    "hubert_only": 2,
    "hubert+phonoq_a0.5": 3,
    "wavlm_only": 4,
    "wavlm+phonoq_a0.75": 5,
}

KEEP_SYSTEMS = set(SYSTEM_ORDER)


def disp_protocol(p: str) -> str:
    return "unseen_subject" if p == "unseen_speaker" else p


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
    }


def parse_run_name(name: str):
    seed_match = re.search(r"_seed(\d+)$", name)
    if not seed_match:
        return None

    seed = int(seed_match.group(1))
    stem = name[: seed_match.start()]

    for protocol in PROTOCOLS:
        prefix = protocol + "_"
        if stem.startswith(prefix):
            target = stem[len(prefix):]
            return protocol, target, seed

    return None


def parse_tag(tag: str):
    if tag.startswith("weighted_hubert_phonoq"):
        ssl_teacher = "hubert"
    elif tag.startswith("weighted_wavlm_phonoq"):
        ssl_teacher = "wavlm"
    else:
        return None

    w_match = re.search(r"_sslw([0-9.]+)_cws", tag)
    cl_match = re.search(r"_cl([0-9.]+)_temp", tag)

    if not w_match or not cl_match:
        return None

    ssl_weight = float(w_match.group(1))
    contrast_weight = float(cl_match.group(1))

    return ssl_teacher, ssl_weight, contrast_weight


def system_name(ssl_teacher: str, ssl_weight: float, contrast_weight: float):
    if abs(contrast_weight) < 1e-12:
        return "ce_only"

    if ssl_teacher == "hubert":
        if abs(ssl_weight - 0.0) < 1e-8:
            return "phonoq_only"
        if abs(ssl_weight - 1.0) < 1e-8:
            return "hubert_only"
        if abs(ssl_weight - 0.5) < 1e-8:
            return "hubert+phonoq_a0.5"

    if ssl_teacher == "wavlm":
        if abs(ssl_weight - 1.0) < 1e-8:
            return "wavlm_only"
        if abs(ssl_weight - 0.75) < 1e-8:
            return "wavlm+phonoq_a0.75"

    return None


rows = []
ignored = []

for root in ROOTS:
    for metrics_path in sorted(root.glob("*/*/metrics.json")):
        tag = metrics_path.parent.parent.name
        run_name = metrics_path.parent.name

        parsed_run = parse_run_name(run_name)
        parsed_tag = parse_tag(tag)

        if parsed_run is None or parsed_tag is None:
            ignored.append(str(metrics_path))
            continue

        protocol_raw, target, seed = parsed_run
        ssl_teacher, ssl_weight, contrast_weight = parsed_tag

        if target != TARGET:
            continue

        sys_name = system_name(ssl_teacher, ssl_weight, contrast_weight)
        if sys_name not in KEEP_SYSTEMS:
            continue

        metrics = read_metrics(metrics_path)
        if metrics is None:
            continue

        rows.append({
            "system": sys_name,
            "system_order": SYSTEM_ORDER[sys_name],
            "ssl_teacher": ssl_teacher,
            "ssl_weight": ssl_weight,
            "phonoq_weight": 0.0 if abs(contrast_weight) < 1e-12 else 1.0 - ssl_weight,
            "contrast_weight": contrast_weight,
            "protocol": disp_protocol(protocol_raw),
            "protocol_raw": protocol_raw,
            "target": target,
            "seed": seed,
            "run_dir": str(metrics_path.parent),
            **metrics,
        })


df = pd.DataFrame(rows)

raw_path = OUT / "coarse_place_all_teachers_raw.csv"
missing_path = OUT / "coarse_place_all_teachers_missing.csv"
overall_path = OUT / "coarse_place_all_teachers_overall.csv"
by_protocol_path = OUT / "coarse_place_all_teachers_by_protocol.csv"
pivot_path = OUT / "coarse_place_all_teachers_pivot.csv"
deltas_path = OUT / "coarse_place_all_teachers_deltas.csv"

df.to_csv(raw_path, index=False)

expected = []
for system in SYSTEM_ORDER:
    for protocol in PROTOCOLS:
        for seed in SEEDS:
            expected.append({
                "system": system,
                "protocol": disp_protocol(protocol),
                "protocol_raw": protocol,
                "target": TARGET,
                "seed": seed,
            })

expected_df = pd.DataFrame(expected)

if len(df):
    found = df[["system", "protocol_raw", "target", "seed"]].drop_duplicates()
    missing = expected_df.merge(
        found,
        on=["system", "protocol_raw", "target", "seed"],
        how="left",
        indicator=True,
    )
    missing = missing[missing["_merge"] == "left_only"].drop(columns=["_merge"])
else:
    missing = expected_df

missing.to_csv(missing_path, index=False)

print(f"Completed: {len(df)}")
print(f"Missing:   {len(missing)}")

if len(missing):
    print("\nMissing:")
    print(missing.to_string(index=False))

if len(df) == 0:
    raise SystemExit(0)


overall = (
    df.groupby(["system", "system_order"], observed=False)
    .agg(
        n=("test_macro_f1", "count"),
        n_seeds=("seed", "nunique"),
        avg_test_macro_f1=("test_macro_f1", "mean"),
        std_test_macro_f1=("test_macro_f1", "std"),
        avg_dev_macro_f1=("dev_macro_f1", "mean"),
        avg_test_acc=("test_acc", "mean"),
        avg_test_weighted_f1=("test_weighted_f1", "mean"),
        best_epoch_mean=("best_epoch", "mean"),
    )
    .reset_index()
    .sort_values("system_order")
)
overall.drop(columns=["system_order"]).to_csv(overall_path, index=False)


by_protocol = (
    df.groupby(["system", "system_order", "protocol"], observed=False)
    .agg(
        n=("test_macro_f1", "count"),
        test_macro_f1_mean=("test_macro_f1", "mean"),
        test_macro_f1_std=("test_macro_f1", "std"),
        dev_macro_f1_mean=("dev_macro_f1", "mean"),
        test_acc_mean=("test_acc", "mean"),
        test_weighted_f1_mean=("test_weighted_f1", "mean"),
        best_epoch_mean=("best_epoch", "mean"),
    )
    .reset_index()
    .sort_values(["protocol", "system_order"])
)
by_protocol.drop(columns=["system_order"]).to_csv(by_protocol_path, index=False)


pivot = by_protocol.pivot_table(
    index=["protocol"],
    columns="system",
    values="test_macro_f1_mean",
    aggfunc="first",
    observed=False,
).reset_index()

ordered_cols = ["protocol"] + [s for s in SYSTEM_ORDER if s in pivot.columns]
pivot = pivot[ordered_cols]
pivot.to_csv(pivot_path, index=False)


# Pairwise deltas.
pairs = [
    ("phonoq_only", "ce_only"),
    ("hubert_only", "ce_only"),
    ("hubert+phonoq_a0.5", "hubert_only"),
    ("hubert+phonoq_a0.5", "ce_only"),
    ("wavlm_only", "ce_only"),
    ("wavlm+phonoq_a0.75", "wavlm_only"),
    ("wavlm+phonoq_a0.75", "ce_only"),
]

wide = df.pivot_table(
    index=["protocol", "protocol_raw", "seed"],
    columns="system",
    values="test_macro_f1",
    aggfunc="first",
    observed=False,
).reset_index()

delta_rows = []
for system, baseline in pairs:
    if system not in wide.columns or baseline not in wide.columns:
        continue

    tmp = wide[["protocol", "protocol_raw", "seed", baseline, system]].dropna()
    tmp["delta"] = tmp[system] - tmp[baseline]

    for protocol, g in tmp.groupby("protocol", observed=False):
        delta_rows.append({
            "comparison": f"{system} - {baseline}",
            "system": system,
            "baseline": baseline,
            "protocol": protocol,
            "n": len(g),
            "baseline_mean": g[baseline].mean(),
            "system_mean": g[system].mean(),
            "mean_delta": g["delta"].mean(),
            "std_delta": g["delta"].std(),
            "win_rate": (g["delta"] > 0).mean(),
        })

    delta_rows.append({
        "comparison": f"{system} - {baseline}",
        "system": system,
        "baseline": baseline,
        "protocol": "ALL",
        "n": len(tmp),
        "baseline_mean": tmp[baseline].mean(),
        "system_mean": tmp[system].mean(),
        "mean_delta": tmp["delta"].mean(),
        "std_delta": tmp["delta"].std(),
        "win_rate": (tmp["delta"] > 0).mean(),
    })

deltas = pd.DataFrame(delta_rows)
if len(deltas):
    deltas["comparison_order"] = deltas["comparison"].map(
        {f"{a} - {b}": i for i, (a, b) in enumerate(pairs)}
    )
    deltas["protocol_order"] = deltas["protocol"].map(
        {"unseen_speech": 0, "unseen_subject": 1, "ALL": 2}
    ).fillna(99)
    deltas = deltas.sort_values(["comparison_order", "protocol_order"])
    deltas.drop(columns=["comparison_order", "protocol_order"]).to_csv(deltas_path, index=False)
else:
    deltas.to_csv(deltas_path, index=False)


print("\nOverall:")
print(overall.drop(columns=["system_order"]).to_string(index=False))

print("\nBy protocol:")
print(by_protocol.drop(columns=["system_order"]).to_string(index=False))

print("\nPivot:")
with pd.option_context("display.max_columns", None, "display.width", 220):
    print(pivot.to_string(index=False))

print("\nDeltas:")
if len(deltas):
    print(deltas.drop(columns=["comparison_order", "protocol_order"]).to_string(index=False))
else:
    print("No deltas available yet.")

print("\nSaved:")
for p in [raw_path, missing_path, overall_path, by_protocol_path, pivot_path, deltas_path]:
    print(" ", p)
