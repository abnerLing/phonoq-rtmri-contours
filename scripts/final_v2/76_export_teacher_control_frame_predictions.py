#!/usr/bin/env python3
"""Evaluation-only export of contour-student logits.

Loads existing Table II checkpoints. Does not train and does not write into
the original run directories.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "final_v2"))

import importlib

mod = importlib.import_module("62_train_weighted_two_teacher_contrastive")

OUT = ROOT / "poster_preparation" / "context_teacher_analysis" / "predictions"
TAG_TAIL = "_cwssqrt_inv_cl0.3_temp0.07_cproj256_aproj512_hid256_emb128_dp0.2_lr0.001"

SYSTEMS = {
    "wavlm+phonoq_a0.75": {
        "root": ROOT / "outputs/final_v2/runs_weighted_two_teacher_contrastive",
        "tag": "weighted_wavlm_phonoq_sslw0.75" + TAG_TAIL,
        "second_teacher": "phonoq",
    },
    "wavlm+hubert_a0.75": {
        "root": ROOT / "outputs/final_v2/runs_hw_teacher_control",
        "tag": "weighted_wavlm_hubert_sslw0.75" + TAG_TAIL,
        "second_teacher": "hubert",
    },
}

PROTOCOLS = ["unseen_speech", "unseen_speaker"]
TARGETS = ["phone_cons_voice", "phone_cons_place", "phone_manner"]
SEEDS = [1234, 2345, 3456]


def export_one(protocol: str, target: str, system: str, seed: int, bundle: dict, device: torch.device):
    spec = SYSTEMS[system]
    run_dir = spec["root"] / spec["tag"] / f"{protocol}_{target}_seed{seed}"
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)

    labels_path = ROOT / "outputs/final_v2/targets" / protocol / "test" / f"{target}_labels.json"
    labels = json.loads(labels_path.read_text())
    n_classes = len(labels)

    test = bundle["test"]
    loader = DataLoader(
        bundle["dataset"],
        batch_size=512,
        shuffle=False,
        num_workers=4,
        pin_memory=device.type == "cuda",
    )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = mod.WeightedTwoTeacherModel(
        contour_dim=bundle["contour_dim"],
        ssl_dim=bundle["ssl_dim"],
        phonoq_dim=bundle["phonoq_dim"],
        n_classes=n_classes,
        contour_proj=256,
        audio_proj=512,
        hidden_dim=256,
        embed_dim=128,
        num_layers=2,
        dropout=0.2,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    pred_chunks = []
    logit_chunks = []
    with torch.no_grad():
        for contour, ssl, phonoq, y in loader:
            contour = contour.to(device, non_blocking=True)
            ssl = ssl.to(device, non_blocking=True)
            phonoq = phonoq.to(device, non_blocking=True)
            logits, _, _, _ = model(contour, ssl, phonoq)
            pred_chunks.append(logits.argmax(dim=-1).cpu().numpy())
            logit_chunks.append(logits.float().cpu().numpy())

    y_pred = np.concatenate(pred_chunks)
    logits = np.concatenate(logit_chunks)
    idx = np.asarray(test["idx"])
    if len(y_pred) != len(idx):
        raise RuntimeError(f"{run_dir}: predicted {len(y_pred)} rows, kept {len(idx)}")
    y_true = np.asarray(test["y"])[idx]
    if not np.array_equal(y_true, bundle["y_true"]):
        raise RuntimeError("Label alignment changed while reloading the split.")

    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    meta = bundle["meta"].iloc[idx].reset_index(drop=True)
    out = pd.DataFrame(
        {
            "system": system,
            "source": "supplementary" if system.startswith("wavlm+hubert") else "accepted_paper",
            "protocol": protocol,
            "target": target,
            "seed": seed,
            "frame_index": idx.astype(np.int64),
            "row_id": meta["row_id"].astype(str).to_numpy(),
            "speaker_id": meta["speaker_id"].astype(str).to_numpy(),
            "utterance_id": meta["utterance_id"].astype(str).to_numpy(),
            "task_name": meta["task_name"].astype(str).to_numpy(),
            "contour_frame_idx": meta["contour_frame_idx"].to_numpy(),
            "time_sec": meta["time_sec"].to_numpy(),
            "phone": meta["phone"].astype(str).to_numpy(),
            "y_true": y_true.astype(np.int64),
            "y_pred": y_pred.astype(np.int64),
            "label_true": [labels[int(i)] for i in y_true],
            "label_pred": [labels[int(i)] for i in y_pred],
        }
    )
    for i, name in enumerate(labels):
        out[f"logit_{name}"] = logits[:, i]
        out[f"prob_{name}"] = probs[:, i]

    dest = OUT / system / protocol / target / f"seed{seed}.csv.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False, compression="gzip")
    print(f"wrote {dest} rows={len(out)} best_epoch={ckpt.get('best_epoch')}", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def load_bundle(protocol: str, target: str, second_teacher: str):
    train = mod.load_split(protocol, "train", target, "wavlm", second_teacher)
    test = mod.load_split(protocol, "test", target, "wavlm", second_teacher)
    c_mean, c_std = mod.compute_mean_std(train["contour"], train["idx"], True)
    s_mean, s_std = mod.compute_mean_std(train["ssl"], train["idx"], False)
    p_mean, p_std = mod.compute_mean_std(train["phonoq"], train["idx"], False)
    dataset = mod.WeightedTwoTeacherDataset(
        test, c_mean, c_std, s_mean, s_std, p_mean, p_std
    )
    meta = pd.read_csv(
        ROOT / "outputs/final_v2/features" / protocol / "test" / "meta.csv.gz",
        low_memory=False,
    )
    if len(meta) != int(test["contour"].shape[0]):
        raise RuntimeError("meta rows do not match feature rows")
    y_true = np.asarray(test["y"])[np.asarray(test["idx"])]
    return {
        "test": test,
        "dataset": dataset,
        "meta": meta,
        "y_true": y_true,
        "contour_dim": int(train["contour"].shape[-1]),
        "ssl_dim": int(train["ssl"].shape[-1]),
        "phonoq_dim": int(train["phonoq"].shape[-1]),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    for protocol in PROTOCOLS:
        for target in TARGETS:
            for system, spec in SYSTEMS.items():
                print(f"load {protocol} {target} {system}", flush=True)
                bundle = load_bundle(protocol, target, spec["second_teacher"])
                for seed in SEEDS:
                    export_one(protocol, target, system, seed, bundle, device)
                del bundle


if __name__ == "__main__":
    main()
