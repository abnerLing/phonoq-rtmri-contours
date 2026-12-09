#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path("outputs/final_v2/summaries")
OUT.mkdir(parents=True, exist_ok=True)

SINGLE_ROOT = Path("outputs/final_v2/runs_contrastive_arch_sweep/dp0.2")
TWO_ROOT = Path("outputs/final_v2/runs_two_teacher_contrastive")

PROTOCOLS = ["unseen_speech", "unseen_speaker"]
TARGETS = ["phone_manner", "phone_cons_place"]
SEEDS = [1234, 2345, 3456]

# Display name -> internal system/path info
SYSTEMS = {
    "contour_only": {
        "kind": "single",
        "teacher": "none",
    },
    "wavlm": {
        "kind": "single",
        "teacher": "wavlm",
    },
    "hubert": {
        "kind": "single",
        "teacher": "hubert",
    },
    "wavlm+phonoq": {
        "kind": "two_teacher",
        "method": "balanced_wavlm_phonoq",
    },
    "hubert+phonoq": {
        "kind": "two_teacher",
        "method": "balanced_hubert_phonoq",
    },
}

SINGLE_PARAM_TAG = (
    "contour_only_contrast"
    "_cwsqrt_inv"
    "_cl0.3"
    "_temp0.07"
    "_modeinstance"
    "_cproj256"
    "_aproj512"
    "_hid256"
    "_emb128"
    "_lr0.001"
)

CONTOUR_ONLY_PARAM_TAG = (
    "contour_only_contrast"
    "_cwsqrt_inv"
    "_cl0.0"
    "_temp0.07"
    "_modeinstance"
    "_cproj256"
    "_aproj512"
    "_hid256"
    "_emb128"
    "_lr0.001"
)

TWO_PARAM_TEMPLATE = (
    "two_teacher_{method}"
    "_cwsqrt_inv"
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


def load_labels_json(path: Path):
    if not path.exists():
        return None

    obj = json.loads(path.read_text())

    if isinstance(obj, list):
        return obj

    if isinstance(obj, dict):
        if "labels" in obj and isinstance(obj["labels"], list):
            return obj["labels"]

        if all(str(k).isdigit() for k in obj.keys()):
            return [obj[str(i)] for i in range(len(obj))]

        inv = {v: k for k, v in obj.items() if isinstance(v, int)}
        if inv:
            return [inv[i] for i in range(len(inv))]

    return None


def labels_for(protocol: str, target: str, n_classes: int):
    p = Path("outputs/final_v2/targets") / protocol / "train" / f"{target}_labels.json"
    labels = load_labels_json(p)

    if labels is None or len(labels) != n_classes:
        return [f"class_{i}" for i in range(n_classes)]

    return labels


def read_confusion_matrix(cm_path: Path) -> np.ndarray:
    df = pd.read_csv(cm_path)

    # Drop unnamed index columns.
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)

    # Convert cells to numeric; class-label columns become NaN.
    numeric = df.apply(pd.to_numeric, errors="coerce")

    # Drop all-NaN columns, e.g. class-label index column.
    all_nan_cols = [c for c in numeric.columns if numeric[c].isna().all()]
    if all_nan_cols:
        numeric = numeric.drop(columns=all_nan_cols)

    numeric = numeric.dropna(axis=0, how="all")
    cm = numeric.fillna(0).to_numpy(dtype=float)

    # If an index-like numeric column survived, remove it.
    if cm.shape[1] == cm.shape[0] + 1:
        cm = cm[:, 1:]

    if cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Non-square confusion matrix: {cm_path}, shape={cm.shape}")

    return cm.astype(int)


def cm_to_rows(cm: np.ndarray, labels: list[str]):
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    pred_total = cm.sum(axis=0).astype(float)

    fp = pred_total - tp
    fn = support - tp

    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )

    rows = []
    for i, label in enumerate(labels):
        rows.append(
            {
                "class_id": i,
                "class_label": label,
                "support": int(support[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "tp": int(tp[i]),
                "fp": int(fp[i]),
                "fn": int(fn[i]),
            }
        )

    return rows


def run_dir_for(system_name: str, info: dict, protocol: str, target: str, seed: int) -> Path:
    if info["kind"] == "single":
        teacher = info["teacher"]

        if system_name == "contour_only" or teacher == "none":
            param_tag = CONTOUR_ONLY_PARAM_TAG
        else:
            param_tag = SINGLE_PARAM_TAG

        return (
            SINGLE_ROOT
            / param_tag
            / f"{protocol}_{target}_teacher_{teacher}_seed{seed}"
        )

    method = info["method"]
    param_tag = TWO_PARAM_TEMPLATE.format(method=method)
    return TWO_ROOT / param_tag / f"{protocol}_{target}_seed{seed}"


def add_run(rows, missing, system_name, info, protocol, target, seed):
    run_dir = run_dir_for(system_name, info, protocol, target, seed)
    cm_path = run_dir / "test_confusion_matrix.csv"

    if not cm_path.exists():
        missing.append(
            {
                "system": system_name,
                "protocol": display_protocol(protocol),
                "target": target,
                "seed": seed,
                "missing": str(cm_path),
            }
        )
        return

    cm = read_confusion_matrix(cm_path)
    labels = labels_for(protocol, target, cm.shape[0])

    mp = run_dir / "metrics.json"
    metrics = json.loads(mp.read_text()) if mp.exists() else {}

    for r in cm_to_rows(cm, labels):
        rows.append(
            {
                "system": system_name,
                "protocol": display_protocol(protocol),
                "protocol_raw": protocol,
                "target": target,
                "seed": seed,
                "run_test_macro_f1": metrics.get("test_macro_f1"),
                "run_dev_macro_f1": metrics.get("dev_macro_f1"),
                "best_epoch": metrics.get("best_epoch"),
                "run_dir": str(run_dir),
                **r,
            }
        )


def main():
    rows = []
    missing = []

    for system_name, info in SYSTEMS.items():
        for protocol in PROTOCOLS:
            for target in TARGETS:
                for seed in SEEDS:
                    add_run(rows, missing, system_name, info, protocol, target, seed)

    df = pd.DataFrame(rows)
    missing_df = pd.DataFrame(missing)

    raw_path = OUT / "selected_contrastive_per_class_raw.csv"
    summary_path = OUT / "selected_contrastive_per_class_summary.csv"
    pivot_path = OUT / "selected_contrastive_per_class_f1_pivot.csv"
    missing_path = OUT / "selected_contrastive_per_class_missing.csv"
    winners_path = OUT / "selected_contrastive_per_class_winners.csv"

    df.to_csv(raw_path, index=False)
    missing_df.to_csv(missing_path, index=False)

    print("Rows:", len(df))
    print("Missing:", len(missing_df))

    if len(missing_df):
        print("\nMissing:")
        print(missing_df.to_string(index=False))

    if len(df) == 0:
        raise SystemExit(0)

    summary = (
        df.groupby(
            ["protocol", "target", "system", "class_id", "class_label"],
            observed=False,
        )
        .agg(
            n_seeds=("seed", "nunique"),
            support_mean=("support", "mean"),
            precision_mean=("precision", "mean"),
            precision_std=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            tp_mean=("tp", "mean"),
            fp_mean=("fp", "mean"),
            fn_mean=("fn", "mean"),
        )
        .reset_index()
        .sort_values(
            ["protocol", "target", "class_id", "f1_mean"],
            ascending=[True, True, True, False],
        )
    )

    summary.to_csv(summary_path, index=False)

    pivot = summary.pivot_table(
        index=["protocol", "target", "class_id", "class_label", "support_mean"],
        columns="system",
        values="f1_mean",
        aggfunc="first",
        observed=False,
    ).reset_index()

    # Force friendly column order.
    ordered = [
        "protocol",
        "target",
        "class_id",
        "class_label",
        "support_mean",
        "contour_only",
        "wavlm",
        "hubert",
        "wavlm+phonoq",
        "hubert+phonoq",
    ]
    existing = [c for c in ordered if c in pivot.columns]
    other = [c for c in pivot.columns if c not in existing]
    pivot = pivot[existing + other]

    # Useful deltas.
    if "wavlm+phonoq" in pivot.columns and "wavlm" in pivot.columns:
        pivot["wavlm+phonoq_minus_wavlm"] = pivot["wavlm+phonoq"] - pivot["wavlm"]
    if "hubert+phonoq" in pivot.columns and "hubert" in pivot.columns:
        pivot["hubert+phonoq_minus_hubert"] = pivot["hubert+phonoq"] - pivot["hubert"]
    if "wavlm+phonoq" in pivot.columns and "contour_only" in pivot.columns:
        pivot["wavlm+phonoq_minus_contour"] = pivot["wavlm+phonoq"] - pivot["contour_only"]
    if "hubert+phonoq" in pivot.columns and "contour_only" in pivot.columns:
        pivot["hubert+phonoq_minus_contour"] = pivot["hubert+phonoq"] - pivot["contour_only"]

    pivot.to_csv(pivot_path, index=False)

    system_cols = [s for s in SYSTEMS if s in pivot.columns]

    winners = []
    for _, row in pivot.iterrows():
        vals = {s: row[s] for s in system_cols if pd.notna(row[s])}
        if not vals:
            continue
        best = max(vals, key=vals.get)
        winners.append(
            {
                "protocol": row["protocol"],
                "target": row["target"],
                "class_id": row["class_id"],
                "class_label": row["class_label"],
                "support_mean": row["support_mean"],
                "best_system": best,
                "best_f1": vals[best],
            }
        )

    winners_df = pd.DataFrame(winners)
    winners_df.to_csv(winners_path, index=False)

    print("\nPer-class F1 pivot:")
    with pd.option_context("display.max_columns", None, "display.width", 240):
        print(pivot.to_string(index=False))

    print("\nBest system per class:")
    print(winners_df.to_string(index=False))

    print("\nLargest gains: wavlm+phonoq over wavlm")
    if "wavlm+phonoq_minus_wavlm" in pivot.columns:
        cols = [
            "protocol",
            "target",
            "class_label",
            "support_mean",
            "wavlm+phonoq_minus_wavlm",
            "wavlm+phonoq",
            "wavlm",
        ]
        print(
            pivot.sort_values("wavlm+phonoq_minus_wavlm", ascending=False)[cols]
            .head(20)
            .to_string(index=False)
        )

    print("\nLargest gains: hubert+phonoq over hubert")
    if "hubert+phonoq_minus_hubert" in pivot.columns:
        cols = [
            "protocol",
            "target",
            "class_label",
            "support_mean",
            "hubert+phonoq_minus_hubert",
            "hubert+phonoq",
            "hubert",
        ]
        print(
            pivot.sort_values("hubert+phonoq_minus_hubert", ascending=False)[cols]
            .head(20)
            .to_string(index=False)
        )

    print("\nSaved:")
    print(" ", raw_path)
    print(" ", summary_path)
    print(" ", pivot_path)
    print(" ", winners_path)
    print(" ", missing_path)


if __name__ == "__main__":
    main()
