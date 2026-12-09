#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


PAIR_MAP = {
    "wavlm_phonoq": ("wavlm", "phonoq_embed"),
    "hubert_phonoq": ("hubert", "phonoq_embed"),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def display_protocol(p: str) -> str:
    return "unseen_subject" if p == "unseen_speaker" else p


def load_split(protocol: str, split: str, target: str, teacher_pair: str):
    feat_dir = Path("outputs/final_v2/features") / protocol / split
    targ_dir = Path("outputs/final_v2/targets") / protocol / split

    ssl_name, phonoq_name = PAIR_MAP[teacher_pair]

    contour = np.load(feat_dir / "contour.npy", mmap_mode="r")
    ssl = np.load(feat_dir / f"{ssl_name}.npy", mmap_mode="r")
    phonoq = np.load(feat_dir / f"{phonoq_name}.npy", mmap_mode="r")

    y = np.load(targ_dir / f"{target}_y.npy")
    keep = np.load(targ_dir / f"{target}_keep.npy").astype(bool)

    idx = np.where(keep)[0]

    return {
        "contour": contour,
        "ssl": ssl,
        "phonoq": phonoq,
        "y": y,
        "idx": idx,
    }


def compute_mean_std(arr, idx, is_contour: bool):
    # Contour shape usually [N, T, D]; audio teacher shape [N, D]
    x = np.asarray(arr[idx], dtype=np.float32)
    if is_contour:
        mean = x.reshape(-1, x.shape[-1]).mean(axis=0)
        std = x.reshape(-1, x.shape[-1]).std(axis=0)
    else:
        mean = x.mean(axis=0)
        std = x.std(axis=0)
    std = np.maximum(std, 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)


class TwoTeacherDataset(Dataset):
    def __init__(
        self,
        split_data,
        contour_mean,
        contour_std,
        ssl_mean,
        ssl_std,
        phonoq_mean,
        phonoq_std,
    ):
        self.contour = split_data["contour"]
        self.ssl = split_data["ssl"]
        self.phonoq = split_data["phonoq"]
        self.y = split_data["y"]
        self.idx = split_data["idx"]

        self.contour_mean = contour_mean
        self.contour_std = contour_std
        self.ssl_mean = ssl_mean
        self.ssl_std = ssl_std
        self.phonoq_mean = phonoq_mean
        self.phonoq_std = phonoq_std

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]

        contour = np.asarray(self.contour[j], dtype=np.float32)
        ssl = np.asarray(self.ssl[j], dtype=np.float32)
        phonoq = np.asarray(self.phonoq[j], dtype=np.float32)

        contour = (contour - self.contour_mean) / self.contour_std
        ssl = (ssl - self.ssl_mean) / self.ssl_std
        phonoq = (phonoq - self.phonoq_mean) / self.phonoq_std

        return (
            torch.from_numpy(contour.astype(np.float32)),
            torch.from_numpy(ssl.astype(np.float32)),
            torch.from_numpy(phonoq.astype(np.float32)),
            torch.tensor(int(self.y[j]), dtype=torch.long),
        )


class TwoTeacherContrastiveModel(nn.Module):
    def __init__(
        self,
        contour_dim: int,
        ssl_dim: int,
        phonoq_dim: int,
        n_classes: int,
        contour_proj: int,
        audio_proj: int,
        hidden_dim: int,
        embed_dim: int,
        num_layers: int,
        dropout: float,
        fusion_mode: str,
    ):
        super().__init__()
        self.fusion_mode = fusion_mode

        self.contour_in = nn.Sequential(
            nn.Linear(contour_dim, contour_proj),
            nn.LayerNorm(contour_proj),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.lstm = nn.LSTM(
            input_size=contour_proj,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        enc_dim = hidden_dim * 2

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(enc_dim, n_classes),
        )

        self.contour_head = nn.Sequential(
            nn.Linear(enc_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        self.ssl_head = nn.Sequential(
            nn.Linear(ssl_dim, audio_proj),
            nn.LayerNorm(audio_proj),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(audio_proj, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        self.phonoq_head = nn.Sequential(
            nn.Linear(phonoq_dim, audio_proj),
            nn.LayerNorm(audio_proj),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(audio_proj, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        if fusion_mode == "gated":
            self.gate = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, embed_dim),
                nn.Sigmoid(),
            )
        else:
            self.gate = None

    def encode_contour(self, contour):
        x = self.contour_in(contour)
        h, _ = self.lstm(x)
        center = h[:, h.shape[1] // 2, :]
        logits = self.classifier(center)
        zc = F.normalize(self.contour_head(center), dim=-1)
        return logits, zc

    def encode_teachers(self, ssl, phonoq):
        z_ssl = F.normalize(self.ssl_head(ssl), dim=-1)
        z_phonoq = F.normalize(self.phonoq_head(phonoq), dim=-1)

        gate_mean = None
        if self.fusion_mode == "gated":
            gate = self.gate(torch.cat([z_ssl, z_phonoq], dim=-1))
            z_fused = F.normalize(gate * z_ssl + (1.0 - gate) * z_phonoq, dim=-1)
            gate_mean = float(gate.detach().mean().cpu())
            return z_ssl, z_phonoq, z_fused, gate_mean

        return z_ssl, z_phonoq, None, gate_mean

    def forward(self, contour, ssl, phonoq):
        logits, zc = self.encode_contour(contour)
        z_ssl, z_phonoq, z_fused, gate_mean = self.encode_teachers(ssl, phonoq)
        return logits, zc, z_ssl, z_phonoq, z_fused, gate_mean


def info_nce(z1, z2, temperature: float):
    logits = z1 @ z2.T / temperature
    labels = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def make_class_weights(y_train, idx, n_classes: int, mode: str):
    if mode == "none":
        return None

    y = y_train[idx]
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)

    if mode == "sqrt_inv":
        w = 1.0 / np.sqrt(counts)
    elif mode == "inverse_freq":
        w = 1.0 / counts
    else:
        raise ValueError(f"Unsupported class_weight: {mode}")

    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, device, ce_loss_fn, contrast_weight, temperature, fusion_mode):
    model.eval()
    all_y = []
    all_pred = []
    total_loss = 0.0
    total_ce = 0.0
    total_contrast = 0.0
    gate_vals = []
    n_batches = 0

    for contour, ssl, phonoq, y in loader:
        contour = contour.to(device)
        ssl = ssl.to(device)
        phonoq = phonoq.to(device)
        y = y.to(device)

        logits, zc, z_ssl, z_phonoq, z_fused, gate_mean = model(contour, ssl, phonoq)

        ce = ce_loss_fn(logits, y)

        if fusion_mode == "balanced":
            contrast = 0.5 * info_nce(zc, z_ssl, temperature) + 0.5 * info_nce(zc, z_phonoq, temperature)
        elif fusion_mode == "gated":
            contrast = info_nce(zc, z_fused, temperature)
            if gate_mean is not None:
                gate_vals.append(gate_mean)
        else:
            raise ValueError(f"Bad fusion_mode: {fusion_mode}")

        loss = ce + contrast_weight * contrast

        total_loss += float(loss.detach().cpu())
        total_ce += float(ce.detach().cpu())
        total_contrast += float(contrast.detach().cpu())
        n_batches += 1

        pred = logits.argmax(dim=-1)
        all_y.extend(y.detach().cpu().numpy().tolist())
        all_pred.extend(pred.detach().cpu().numpy().tolist())

    macro_f1 = f1_score(all_y, all_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_y, all_pred, average="weighted", zero_division=0)
    acc = accuracy_score(all_y, all_pred)

    return {
        "loss": total_loss / max(n_batches, 1),
        "ce": total_ce / max(n_batches, 1),
        "contrast": total_contrast / max(n_batches, 1),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "acc": acc,
        "y_true": np.array(all_y),
        "y_pred": np.array(all_pred),
        "gate_mean": float(np.mean(gate_vals)) if gate_vals else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True, choices=["unseen_speech", "unseen_speaker"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--teacher_pair", required=True, choices=sorted(PAIR_MAP))
    ap.add_argument("--fusion_mode", required=True, choices=["balanced", "gated"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out_root", default="outputs/final_v2/runs_two_teacher_contrastive")

    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--num_workers", type=int, default=4)

    ap.add_argument("--contour_proj", type=int, default=256)
    ap.add_argument("--audio_proj", type=int, default=512)
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--embed_dim", type=int, default=128)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)

    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--class_weight", default="sqrt_inv", choices=["none", "sqrt_inv", "inverse_freq"])
    ap.add_argument("--contrast_weight", type=float, default=0.3)
    ap.add_argument("--temperature", type=float, default=0.07)

    args = ap.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    method = f"{args.fusion_mode}_{args.teacher_pair}"
    param_tag = (
        f"two_teacher_{method}"
        f"_cw{args.class_weight}"
        f"_cl{args.contrast_weight}"
        f"_temp{args.temperature}"
        f"_cproj{args.contour_proj}"
        f"_aproj{args.audio_proj}"
        f"_hid{args.hidden_dim}"
        f"_emb{args.embed_dim}"
        f"_dp{args.dropout}"
        f"_lr{args.lr}"
    )

    run_dir = (
        Path(args.out_root)
        / param_tag
        / f"{args.protocol}_{args.target}_seed{args.seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Two-teacher contour contrastive training")
    print(f"Protocol:       {args.protocol}")
    print(f"Target:         {args.target}")
    print(f"Teacher pair:   {args.teacher_pair}")
    print(f"Fusion mode:    {args.fusion_mode}")
    print(f"Seed:           {args.seed}")
    print(f"Run dir:        {run_dir}")
    print(f"Device:         {device}")
    print("=" * 80)

    train = load_split(args.protocol, "train", args.target, args.teacher_pair)
    dev = load_split(args.protocol, "dev", args.target, args.teacher_pair)
    test = load_split(args.protocol, "test", args.target, args.teacher_pair)

    n_classes = int(max(train["y"][train["idx"]].max(), dev["y"][dev["idx"]].max(), test["y"][test["idx"]].max()) + 1)

    contour_mean, contour_std = compute_mean_std(train["contour"], train["idx"], is_contour=True)
    ssl_mean, ssl_std = compute_mean_std(train["ssl"], train["idx"], is_contour=False)
    phonoq_mean, phonoq_std = compute_mean_std(train["phonoq"], train["idx"], is_contour=False)

    train_ds = TwoTeacherDataset(train, contour_mean, contour_std, ssl_mean, ssl_std, phonoq_mean, phonoq_std)
    dev_ds = TwoTeacherDataset(dev, contour_mean, contour_std, ssl_mean, ssl_std, phonoq_mean, phonoq_std)
    test_ds = TwoTeacherDataset(test, contour_mean, contour_std, ssl_mean, ssl_std, phonoq_mean, phonoq_std)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    contour_dim = int(train["contour"].shape[-1])
    ssl_dim = int(train["ssl"].shape[-1])
    phonoq_dim = int(train["phonoq"].shape[-1])

    print(f"Train/dev/test sizes: {len(train_ds)} / {len(dev_ds)} / {len(test_ds)}")
    print(f"Dims: contour={contour_dim}, ssl={ssl_dim}, phonoq={phonoq_dim}, classes={n_classes}")

    model = TwoTeacherContrastiveModel(
        contour_dim=contour_dim,
        ssl_dim=ssl_dim,
        phonoq_dim=phonoq_dim,
        n_classes=n_classes,
        contour_proj=args.contour_proj,
        audio_proj=args.audio_proj,
        hidden_dim=args.hidden_dim,
        embed_dim=args.embed_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        fusion_mode=args.fusion_mode,
    ).to(device)

    class_weights = make_class_weights(train["y"], train["idx"], n_classes, args.class_weight)
    if class_weights is not None:
        class_weights = class_weights.to(device)
        print("Class weights:", class_weights.detach().cpu().numpy().round(4).tolist())

    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_dev = -1.0
    best_epoch = -1
    bad_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_ce = 0.0
        total_contrast = 0.0
        gate_vals = []
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d} train", dynamic_ncols=True)

        for contour, ssl, phonoq, y in pbar:
            contour = contour.to(device)
            ssl = ssl.to(device)
            phonoq = phonoq.to(device)
            y = y.to(device)

            opt.zero_grad(set_to_none=True)

            logits, zc, z_ssl, z_phonoq, z_fused, gate_mean = model(contour, ssl, phonoq)

            ce = ce_loss_fn(logits, y)

            if args.fusion_mode == "balanced":
                contrast = 0.5 * info_nce(zc, z_ssl, args.temperature) + 0.5 * info_nce(zc, z_phonoq, args.temperature)
            else:
                contrast = info_nce(zc, z_fused, args.temperature)
                if gate_mean is not None:
                    gate_vals.append(gate_mean)

            loss = ce + args.contrast_weight * contrast

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            total_loss += float(loss.detach().cpu())
            total_ce += float(ce.detach().cpu())
            total_contrast += float(contrast.detach().cpu())
            n_batches += 1

            pbar.set_postfix(
                loss=total_loss / n_batches,
                ce=total_ce / n_batches,
                con=total_contrast / n_batches,
            )

        dev_metrics = evaluate(
            model,
            dev_loader,
            device,
            ce_loss_fn,
            args.contrast_weight,
            args.temperature,
            args.fusion_mode,
        )

        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(n_batches, 1),
            "train_ce": total_ce / max(n_batches, 1),
            "train_contrast": total_contrast / max(n_batches, 1),
            "train_gate_mean": float(np.mean(gate_vals)) if gate_vals else None,
            "dev_loss": dev_metrics["loss"],
            "dev_ce": dev_metrics["ce"],
            "dev_contrast": dev_metrics["contrast"],
            "dev_macro_f1": dev_metrics["macro_f1"],
            "dev_weighted_f1": dev_metrics["weighted_f1"],
            "dev_acc": dev_metrics["acc"],
            "dev_gate_mean": dev_metrics["gate_mean"],
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d} "
            f"train_loss={row['train_loss']:.4f} "
            f"dev_macro_f1={row['dev_macro_f1']:.4f} "
            f"dev_acc={row['dev_acc']:.4f} "
            f"gate={row['dev_gate_mean']}"
        )

        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        if dev_metrics["macro_f1"] > best_dev:
            best_dev = dev_metrics["macro_f1"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "best_dev_macro_f1": best_dev,
                    "best_epoch": best_epoch,
                    "contour_mean": contour_mean,
                    "contour_std": contour_std,
                    "ssl_mean": ssl_mean,
                    "ssl_std": ssl_std,
                    "phonoq_mean": phonoq_mean,
                    "phonoq_std": phonoq_std,
                    "n_classes": n_classes,
                },
                run_dir / "best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])

    dev_metrics = evaluate(model, dev_loader, device, ce_loss_fn, args.contrast_weight, args.temperature, args.fusion_mode)
    test_metrics = evaluate(model, test_loader, device, ce_loss_fn, args.contrast_weight, args.temperature, args.fusion_mode)

    metrics = {
        "protocol": args.protocol,
        "protocol_display": display_protocol(args.protocol),
        "target": args.target,
        "teacher_pair": args.teacher_pair,
        "fusion_mode": args.fusion_mode,
        "method": method,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "dev_macro_f1": dev_metrics["macro_f1"],
        "dev_weighted_f1": dev_metrics["weighted_f1"],
        "dev_acc": dev_metrics["acc"],
        "dev_gate_mean": dev_metrics["gate_mean"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_weighted_f1": test_metrics["weighted_f1"],
        "test_acc": test_metrics["acc"],
        "test_gate_mean": test_metrics["gate_mean"],
        "args": vars(args),
    }

    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    cm = confusion_matrix(test_metrics["y_true"], test_metrics["y_pred"], labels=list(range(n_classes)))
    pd.DataFrame(cm).to_csv(run_dir / "test_confusion_matrix.csv", index=False)

    report = classification_report(
        test_metrics["y_true"],
        test_metrics["y_pred"],
        labels=list(range(n_classes)),
        zero_division=0,
    )
    (run_dir / "test_classification_report.txt").write_text(report)

    print("\nFinal metrics:")
    print(json.dumps({k: v for k, v in metrics.items() if k != "args"}, indent=2))


if __name__ == "__main__":
    main()
