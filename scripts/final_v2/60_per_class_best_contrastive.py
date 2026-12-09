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
TARGETS = [
    "phone_manner",
    "phone_cons_place",
]
SEEDS = [1234, 2345, 3456]

SINGLE_SYSTEMS = ["phonoq", "wavlm", "hubert"]

TWO_SYSTEMS = [
    "balanced_hubert_phonoq",
    "balanced_wavlm_phonoq",
    "gated_hubert_phonoq",
    "gated_wavlm_phonoq",
]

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


def cm_to_rows(cm: np.ndarray, labels: list[str]):
    # sklearn confusion_matrix convention:
    # rows = gold / true labels
    # cols = predicted labels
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


def read_metrics(run_dir: Path):
    mp = run_dir / "metrics.json"
    if not mp.exists():
        return {}
    try:
        return json.loads(mp.read_text())
    except Exception:
        return {}


def read_confusion_matrix(cm_path: Path) -> np.ndarray:
    """
    Robustly read confusion matrices saved either as:
      - pure numeric CSV
      - CSV with numeric column headers
      - CSV with class-label index/columns, e.g. stop, vowel, etc.
    """
    df = pd.read_csv(cm_path)

    # Drop common unnamed index column if present.
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)

    # Convert all cells to numeric where possible.
    numeric = df.apply(pd.to_numeric, errors="coerce")

    # If the first column is a string class-label column, it becomes all NaN; drop it.
    all_nan_cols = [c for c in numeric.columns if numeric[c].isna().all()]
    if all_nan_cols:
        numeric = numeric.drop(columns=all_nan_cols)

    # Drop all-NaN rows if any.
    numeric = numeric.dropna(axis=0, how="all")

    # Fill any remaining NaNs with 0, then convert.
    cm = numeric.fillna(0).to_numpy(dtype=float)

    if cm.ndim != 2 or cm.shape[0] == 0 or cm.shape[1] == 0:
        raise ValueError(f"Could not parse confusion matrix: {cm_path}")

    # If an extra index-like numeric column survived, remove it.
    # This handles CSVs like: class,0,1,2,... where class labels were numeric.
    if cm.shape[1] == cm.shape[0] + 1:
        cm = cm[:, 1:]

    if cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Confusion matrix is not square after parsing: {cm_path}, shape={cm.shape}")

    return cm.astype(int)


def add_run(rows, missing, system, kind, protocol, target, seed, run_dir):
    cm_path = run_dir / "test_confusion_matrix.csv"

    if not cm_path.exists():
        missing.append(
            {
                "system": system,
                "kind": kind,
                "protocol": display_protocol(protocol),
                "target": target,
                "seed": seed,
                "missing": str(cm_path),
            }
        )
        return

    cm = read_confusion_matrix(cm_path)
    n_classes = cm.shape[0]
    labels = labels_for(protocol, target, n_classes)

    metrics = read_metrics(run_dir)

    for r in cm_to_rows(cm, labels):
        rows.append(
            {
                "system": system,
                "kind": kind,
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

    # Single-teacher systems
    for system in SINGLE_SYSTEMS:
        for protocol in PROTOCOLS:
            for target in TARGETS:
                for seed in SEEDS:
                    run_dir = (
                        SINGLE_ROOT
                        / SINGLE_PARAM_TAG
                        / f"{protocol}_{target}_teacher_{system}_seed{seed}"
                    )
                    add_run(rows, missing, system, "single", protocol, target, seed, run_dir)

    # Two-teacher systems
    for system in TWO_SYSTEMS:
        param_tag = TWO_PARAM_TEMPLATE.format(method=system)

        for protocol in PROTOCOLS:
            for target in TARGETS:
                for seed in SEEDS:
                    run_dir = TWO_ROOT / param_tag / f"{protocol}_{target}_seed{seed}"
                    add_run(rows, missing, system, "two_teacher", protocol, target, seed, run_dir)

    df = pd.DataFrame(rows)
    missing_df = pd.DataFrame(missing)

    raw_path = OUT / "best_contrastive_per_class_raw.csv"
    missing_path = OUT / "best_contrastive_per_class_missing.csv"
    summary_path = OUT / "best_contrastive_per_class_summary.csv"
    pivot_path = OUT / "best_contrastive_per_class_f1_pivot.csv"
    winners_path = OUT / "best_contrastive_per_class_winners.csv"
    deltas_path = OUT / "best_contrastive_per_class_deltas.csv"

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
            [
                "protocol",
                "target",
                "system",
                "kind",
                "class_id",
                "class_label",
            ],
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

    # Useful deltas
    if "balanced_hubert_phonoq" in pivot.columns:
        if "phonoq" in pivot.columns:
            pivot["balanced_hubert_phonoq_minus_phonoq"] = (
                pivot["balanced_hubert_phonoq"] - pivot["phonoq"]
            )
        if "hubert" in pivot.columns:
            pivot["balanced_hubert_phonoq_minus_hubert"] = (
                pivot["balanced_hubert_phonoq"] - pivot["hubert"]
            )

    if "balanced_wavlm_phonoq" in pivot.columns:
        if "phonoq" in pivot.columns:
            pivot["balanced_wavlm_phonoq_minus_phonoq"] = (
                pivot["balanced_wavlm_phonoq"] - pivot["phonoq"]
            )
        if "wavlm" in pivot.columns:
            pivot["balanced_wavlm_phonoq_minus_wavlm"] = (
                pivot["balanced_wavlm_phonoq"] - pivot["wavlm"]
            )

    pivot.to_csv(pivot_path, index=False)

    system_cols = [c for c in pivot.columns if c in SINGLE_SYSTEMS + TWO_SYSTEMS]

    winner_rows = []
    for _, row in pivot.iterrows():
        vals = {s: row[s] for s in system_cols if pd.notna(row[s])}
        if not vals:
            continue
        best_system = max(vals, key=vals.get)
        winner_rows.append(
            {
                "protocol": row["protocol"],
                "target": row["target"],
                "class_id": row["class_id"],
                "class_label": row["class_label"],
                "support_mean": row["support_mean"],
                "best_system": best_system,
                "best_f1": vals[best_system],
            }
        )

    winners = pd.DataFrame(winner_rows)
    winners.to_csv(winners_path, index=False)

    delta_cols = [
        c
        for c in pivot.columns
        if "_minus_" in c
    ]
    deltas = pivot[
        ["protocol", "target", "class_id", "class_label", "support_mean"] + delta_cols
    ].copy()
    deltas.to_csv(deltas_path, index=False)

    print("\nTop systems per class:")
    print(winners.to_string(index=False))

    print("\nF1 pivot:")
    with pd.option_context("display.max_columns", None, "display.width", 240):
        print(pivot.to_string(index=False))

    print("\nLargest gains for balanced_hubert_phonoq over PhonoQ:")
    if "balanced_hubert_phonoq_minus_phonoq" in pivot.columns:
        cols = [
            "protocol",
            "target",
            "class_label",
            "support_mean",
            "balanced_hubert_phonoq_minus_phonoq",
            "balanced_hubert_phonoq",
            "phonoq",
        ]
        print(
            pivot.sort_values(
                "balanced_hubert_phonoq_minus_phonoq",
                ascending=False,
            )[cols].head(20).to_string(index=False)
        )

    print("\nLargest drops for balanced_hubert_phonoq vs PhonoQ:")
    if "balanced_hubert_phonoq_minus_phonoq" in pivot.columns:
        cols = [
            "protocol",
            "target",
            "class_label",
            "support_mean",
            "balanced_hubert_phonoq_minus_phonoq",
            "balanced_hubert_phonoq",
            "phonoq",
        ]
        print(
            pivot.sort_values(
                "balanced_hubert_phonoq_minus_phonoq",
                ascending=True,
            )[cols].head(20).to_string(index=False)
        )

    print("\nSaved:")
    print(" ", raw_path)
    print(" ", summary_path)
    print(" ", pivot_path)
    print(" ", winners_path)
    print(" ", deltas_path)
    print(" ", missing_path)


if __name__ == "__main__":
    main()
