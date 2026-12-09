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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_labels(targets_root: Path, protocol: str, split: str, target: str):
    target_dir = targets_root / protocol / split
    y = np.load(target_dir / f"{target}_y.npy")
    keep = np.load(target_dir / f"{target}_keep.npy").astype(bool)
    labels_path = target_dir / f"{target}_labels.json"
    labels = json.loads(labels_path.read_text())
    return y, keep, labels


def topk_acc(logits: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    if logits.shape[1] < k:
        k = logits.shape[1]
    topk = np.argsort(logits, axis=1)[:, -k:]
    return float(np.mean([yy in row for yy, row in zip(y, topk)]))


def fit_contour_stats(features_root: Path, targets_root: Path, protocol: str, target: str):
    features_dir = features_root / protocol / "train"
    y, keep, _ = load_labels(targets_root, protocol, "train", target)

    x = np.load(features_dir / "contour.npy", mmap_mode="r")[keep].astype(np.float32)

    mean = x.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    std = x.std(axis=(0, 1), keepdims=True).astype(np.float32)
    std = np.maximum(std, 1e-6)

    return mean, std


class ContourDataset(Dataset):
    def __init__(
        self,
        features_root: Path,
        targets_root: Path,
        protocol: str,
        split: str,
        target: str,
        contour_mean: np.ndarray,
        contour_std: np.ndarray,
    ):
        features_dir = features_root / protocol / split
        y_raw, keep, labels = load_labels(targets_root, protocol, split, target)

        contour = np.load(features_dir / "contour.npy", mmap_mode="r")[keep].astype(np.float32)
        y = y_raw[keep].astype(np.int64)

        contour = (contour - contour_mean) / contour_std

        self.contour = torch.from_numpy(contour).float()
        self.y = torch.from_numpy(y).long()
        self.labels = labels

        if len(self.contour) != len(self.y):
            raise ValueError(f"Length mismatch: contour={len(self.contour)} y={len(self.y)}")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.contour[i], self.y[i]


class ContourOnlyLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        contour_proj: int = 380,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, contour_proj),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.lstm = nn.LSTM(
            input_size=contour_proj,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, contour):
        x = self.input_proj(contour)
        h, _ = self.lstm(x)
        center = h[:, h.shape[1] // 2, :]
        return self.classifier(center)


@torch.no_grad()
def evaluate(model, loader, device, class_names=None):
    model.eval()

    logits_all = []
    y_all = []

    for contour, y in loader:
        contour = contour.to(device, non_blocking=True)
        logits = model(contour)

        logits_all.append(logits.detach().cpu().numpy())
        y_all.append(y.numpy())

    logits = np.concatenate(logits_all, axis=0)
    y_true = np.concatenate(y_all, axis=0)
    y_pred = logits.argmax(axis=1)

    out = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "top3_acc": topk_acc(logits, y_true, k=3),
        "y_true": y_true,
        "y_pred": y_pred,
        "logits": logits,
    }

    labels = list(range(logits.shape[1]))
    target_names = None
    if class_names is not None and len(class_names) == logits.shape[1]:
        target_names = class_names

    out["report"] = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        zero_division=0,
    )
    out["confusion"] = confusion_matrix(y_true, y_pred, labels=labels)

    return out


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--features_root", default="outputs/final_v2/features")
    ap.add_argument("--targets_root", default="outputs/final_v2/targets")
    ap.add_argument("--out_root", default="outputs/final_v2/runs_lstm_full_final")

    ap.add_argument("--protocol", choices=["unseen_speech", "unseen_speaker"], required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--num_workers", type=int, default=4)

    ap.add_argument("--contour_proj", type=int, default=380)
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)

    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)

    args = ap.parse_args()

    set_seed(args.seed)

    features_root = Path(args.features_root)
    targets_root = Path(args.targets_root)
    out_root = Path(args.out_root)

    safe_system = "contour"
    param_tag = f"oldstyle_gated_cwnone_cproj{args.contour_proj}_aproj512_hid{args.hidden_dim}_lr{args.lr}"
    out_dir = out_root / param_tag / f"{args.protocol}_{args.target}_oldstyle_gated_{safe_system}_seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    contour_mean, contour_std = fit_contour_stats(
        features_root=features_root,
        targets_root=targets_root,
        protocol=args.protocol,
        target=args.target,
    )

    train_ds = ContourDataset(
        features_root, targets_root, args.protocol, "train", args.target, contour_mean, contour_std
    )
    dev_ds = ContourDataset(
        features_root, targets_root, args.protocol, "dev", args.target, contour_mean, contour_std
    )
    test_ds = ContourDataset(
        features_root, targets_root, args.protocol, "test", args.target, contour_mean, contour_std
    )

    class_names = train_ds.labels
    num_classes = int(max(train_ds.y.max().item(), dev_ds.y.max().item(), test_ds.y.max().item()) + 1)
    input_dim = train_ds.contour.shape[-1]

    print("=" * 80)
    print("Final-v2 contour-only LSTM")
    print(f"Protocol:       {args.protocol}")
    print(f"Target:         {args.target}")
    print(f"Seed:           {args.seed}")
    print(f"Train/dev/test: {len(train_ds)} / {len(dev_ds)} / {len(test_ds)}")
    print(f"Input shape:    {tuple(train_ds.contour.shape)}")
    print(f"Input dim:      {input_dim}")
    print(f"Classes:        {num_classes}")
    print(f"Device:         {device}")
    print(f"Out:            {out_dir}")
    print("=" * 80)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )

    model = ContourOnlyLSTM(
        input_dim=input_dim,
        num_classes=num_classes,
        contour_proj=args.contour_proj,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_dev = -1.0
    best_epoch = -1
    bad_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_seen = 0

        pbar = tqdm(train_loader, desc=f"epoch {epoch:02d} train", dynamic_ncols=True)
        for contour, y in pbar:
            contour = contour.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(contour)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            bs = y.numel()
            total_loss += float(loss.item()) * bs
            n_seen += bs
            pbar.set_postfix(loss=total_loss / max(n_seen, 1))

        train_loss = total_loss / max(n_seen, 1)
        dev = evaluate(model, dev_loader, device, class_names=class_names)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_macro_f1": dev["macro_f1"],
            "dev_acc": dev["acc"],
            "dev_weighted_f1": dev["weighted_f1"],
            "dev_top3_acc": dev["top3_acc"],
        }
        history.append(row)

        print(
            f"epoch={epoch:02d} "
            f"train_loss={train_loss:.4f} "
            f"dev_macro_f1={dev['macro_f1']:.4f} "
            f"dev_acc={dev['acc']:.4f}"
        )

        if dev["macro_f1"] > best_dev:
            best_dev = dev["macro_f1"]
            best_epoch = epoch
            bad_epochs = 0

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "args": vars(args),
                    "class_names": class_names,
                    "num_classes": num_classes,
                    "input_dim": input_dim,
                    "contour_mean": contour_mean,
                    "contour_std": contour_std,
                    "best_epoch": best_epoch,
                    "best_dev_macro_f1": best_dev,
                },
                out_dir / "best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    dev = evaluate(model, dev_loader, device, class_names=class_names)
    test = evaluate(model, test_loader, device, class_names=class_names)

    metrics = {
        "architecture": "contour_only_lstm_full_final",
        "system": "contour",
        "protocol": args.protocol,
        "target": args.target,
        "seed": args.seed,
        "best_epoch": int(best_epoch),
        "dev_macro_f1": dev["macro_f1"],
        "dev_weighted_f1": dev["weighted_f1"],
        "dev_acc": dev["acc"],
        "dev_top3_acc": dev["top3_acc"],
        "test_macro_f1": test["macro_f1"],
        "test_weighted_f1": test["weighted_f1"],
        "test_acc": test["acc"],
        "test_top3_acc": test["top3_acc"],
        "num_classes": num_classes,
        "class_names": class_names,
        "n_train": len(train_ds),
        "n_dev": len(dev_ds),
        "n_test": len(test_ds),
        "input_dim": input_dim,
        "contour_proj": args.contour_proj,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    (out_dir / "dev_classification_report.txt").write_text(dev["report"])
    (out_dir / "test_classification_report.txt").write_text(test["report"])

    pd.DataFrame(dev["confusion"]).to_csv(out_dir / "dev_confusion_matrix.csv", index=False)
    pd.DataFrame(test["confusion"]).to_csv(out_dir / "test_confusion_matrix.csv", index=False)

    np.save(out_dir / "dev_y_true.npy", dev["y_true"])
    np.save(out_dir / "dev_y_pred.npy", dev["y_pred"])
    np.save(out_dir / "test_y_true.npy", test["y_true"])
    np.save(out_dir / "test_y_pred.npy", test["y_pred"])

    print("\nFinal dev:")
    print(f"  macro_f1={dev['macro_f1']:.6f} acc={dev['acc']:.6f} top3={dev['top3_acc']:.6f}")
    print("Final test:")
    print(f"  macro_f1={test['macro_f1']:.6f} acc={test['acc']:.6f} top3={test['top3_acc']:.6f}")
    print(f"Saved to: {out_dir}")


if __name__ == "__main__":
    main()
