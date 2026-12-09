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
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


SYSTEM_FEATURES = {
    # Single-modality / single-source baselines
    "contour_only": ["contour"],
    "wavlm_only": ["wavlm"],
    "phonoq_embed_only": ["phonoq_embed"],

    # Fusion systems
    "contour+wavlm": ["contour", "wavlm"],
    "contour+hubert": ["contour", "hubert"],
    "contour+wavlm+xlsr": ["contour", "wavlm", "xlsr"],
    "contour+hubert+xlsr": ["contour", "hubert", "xlsr"],
    "contour+wavlm+phonoq_embed": ["contour", "wavlm", "phonoq_embed"],
    "contour+hubert+phonoq_embed": ["contour", "hubert", "phonoq_embed"],

    # Extra aliases kept for compatibility with earlier commands
    "wavlm": ["contour", "wavlm"],
    "hubert": ["contour", "hubert"],
    "phonoq_embed": ["contour", "phonoq_embed"],
    "hubert+xlsr": ["contour", "hubert", "xlsr"],
    "wavlm+xlsr": ["contour", "wavlm", "xlsr"],
    "wavlm+phonoq_embed": ["contour", "wavlm", "phonoq_embed"],
    "hubert+phonoq_embed": ["contour", "hubert", "phonoq_embed"],
}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_feature_array(split_dir: Path, name: str):
    if name == "contour":
        path = split_dir / "contour.npy"
    else:
        path = split_dir / f"{name}.npy"
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path, mmap_mode="r")


def feature_dim(arr, name: str) -> int:
    if name == "contour":
        return int(np.prod(arr.shape[1:]))
    return int(arr.shape[1])


class FinalV2Dataset(Dataset):
    def __init__(
        self,
        split_dir: Path,
        targets_dir: Path,
        target: str,
        feature_names: list[str],
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
    ):
        self.split_dir = split_dir
        self.targets_dir = targets_dir
        self.target = target
        self.feature_names = feature_names
        self.arrays = [load_feature_array(split_dir, n) for n in feature_names]

        y = np.load(targets_dir / f"{target}_y.npy")
        keep = np.load(targets_dir / f"{target}_keep.npy")
        self.indices = np.flatnonzero(keep).astype(np.int64)
        self.y = y.astype(np.int64)

        self.dims = [feature_dim(a, n) for a, n in zip(self.arrays, feature_names)]
        self.input_dim = int(sum(self.dims))

        self.mean = mean
        self.std = std

        n_rows = len(self.arrays[0])
        for a, n in zip(self.arrays, feature_names):
            if len(a) != n_rows:
                raise ValueError(f"Feature length mismatch for {n}: {len(a)} vs {n_rows}")
        if len(y) != n_rows:
            raise ValueError(f"Target length mismatch: {len(y)} vs {n_rows}")

    def __len__(self):
        return len(self.indices)

    def get_x_np(self, raw_idx: int) -> np.ndarray:
        parts = []
        for arr, name in zip(self.arrays, self.feature_names):
            x = arr[raw_idx]
            if name == "contour":
                x = x.reshape(-1)
            parts.append(np.asarray(x, dtype=np.float32))
        x = np.concatenate(parts, axis=0).astype(np.float32)
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return x

    def __getitem__(self, i: int):
        raw_idx = int(self.indices[i])
        x = self.get_x_np(raw_idx)
        y = int(self.y[raw_idx])
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def compute_mean_std(ds: FinalV2Dataset, batch_size: int = 4096):
    n = len(ds)
    dim = ds.input_dim
    total = np.zeros(dim, dtype=np.float64)
    total_sq = np.zeros(dim, dtype=np.float64)
    count = 0

    for start in tqdm(range(0, n, batch_size), desc="compute train mean/std"):
        end = min(start + batch_size, n)
        xs = np.stack([ds.get_x_np(int(ds.indices[i])) for i in range(start, end)], axis=0)
        total += xs.sum(axis=0)
        total_sq += (xs.astype(np.float64) ** 2).sum(axis=0)
        count += xs.shape[0]

    mean = total / count
    var = total_sq / count - mean ** 2
    std = np.sqrt(np.maximum(var, 1e-8))

    return mean.astype(np.float32), std.astype(np.float32)


class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def make_class_weights(y_train: np.ndarray, num_classes: int, mode: str):
    if mode == "none":
        return None

    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)

    if mode == "balanced":
        w = counts.sum() / (num_classes * counts)
    elif mode == "sqrt_balanced":
        w = np.sqrt(counts.sum() / (num_classes * counts))
    else:
        raise ValueError(mode)

    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, device, labels):
    model.eval()
    ys = []
    ps = []
    losses = []
    top3_hits = []

    ce = nn.CrossEntropyLoss(reduction="none")

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = ce(logits, y)
        pred = logits.argmax(dim=-1)

        k = min(3, logits.shape[-1])
        topk = torch.topk(logits, k=k, dim=-1).indices
        top3 = (topk == y.unsqueeze(1)).any(dim=1)

        ys.append(y.cpu().numpy())
        ps.append(pred.cpu().numpy())
        losses.append(loss.cpu().numpy())
        top3_hits.append(top3.cpu().numpy())

    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    loss = float(np.concatenate(losses).mean())
    acc_top3 = float(np.concatenate(top3_hits).mean())

    return {
        "loss": loss,
        "acc": float(accuracy_score(y_true, y_pred)),
        "acc_top3": acc_top3,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "y_true": y_true,
        "y_pred": y_pred,
        "report": classification_report(
            y_true,
            y_pred,
            labels=list(range(len(labels))),
            target_names=labels,
            digits=4,
            zero_division=0,
        ),
        "confusion": confusion_matrix(y_true, y_pred, labels=list(range(len(labels)))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_root", default="outputs/final_v2/features")
    ap.add_argument("--targets_root", default="outputs/final_v2/targets")
    ap.add_argument("--out_root", default="outputs/final_v2/runs")
    ap.add_argument("--protocol", required=True, choices=["unseen_speech", "unseen_speaker"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--system", required=True, choices=sorted(SYSTEM_FEATURES))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--eval_batch_size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--hidden_dim", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--class_weight", choices=["none", "balanced", "sqrt_balanced"], default="sqrt_balanced")
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_names = SYSTEM_FEATURES[args.system]

    run_name = f"{args.protocol}_{args.target}_{args.system.replace('+','plus')}_seed{args.seed}"
    out_dir = Path(args.out_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = json.loads((Path(args.targets_root) / args.protocol / "train" / f"{args.target}_labels.json").read_text())
    num_classes = len(labels)

    train_ds_raw = FinalV2Dataset(
        split_dir=Path(args.features_root) / args.protocol / "train",
        targets_dir=Path(args.targets_root) / args.protocol / "train",
        target=args.target,
        feature_names=feature_names,
    )

    mean, std = compute_mean_std(train_ds_raw)

    np.save(out_dir / "input_mean.npy", mean)
    np.save(out_dir / "input_std.npy", std)

    train_ds = FinalV2Dataset(
        split_dir=Path(args.features_root) / args.protocol / "train",
        targets_dir=Path(args.targets_root) / args.protocol / "train",
        target=args.target,
        feature_names=feature_names,
        mean=mean,
        std=std,
    )
    dev_ds = FinalV2Dataset(
        split_dir=Path(args.features_root) / args.protocol / "dev",
        targets_dir=Path(args.targets_root) / args.protocol / "dev",
        target=args.target,
        feature_names=feature_names,
        mean=mean,
        std=std,
    )
    test_ds = FinalV2Dataset(
        split_dir=Path(args.features_root) / args.protocol / "test",
        targets_dir=Path(args.targets_root) / args.protocol / "test",
        target=args.target,
        feature_names=feature_names,
        mean=mean,
        std=std,
    )

    y_train = train_ds.y[train_ds.indices]
    class_weights = make_class_weights(y_train, num_classes, args.class_weight)
    if class_weights is not None:
        class_weights = class_weights.to(device)

    model = MLPClassifier(
        input_dim=train_ds.input_dim,
        num_classes=num_classes,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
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

    config = vars(args).copy()
    config.update({
        "feature_names": feature_names,
        "input_dim": train_ds.input_dim,
        "num_classes": num_classes,
        "labels": labels,
        "train_examples": len(train_ds),
        "dev_examples": len(dev_ds),
        "test_examples": len(test_ds),
        "device": str(device),
    })
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    print(json.dumps(config, indent=2), flush=True)

    best_dev = -1.0
    best_epoch = -1
    bad = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0

        pbar = tqdm(train_loader, desc=f"epoch {epoch:02d} train", dynamic_ncols=True)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            bs = y.numel()
            total_loss += float(loss.item()) * bs
            total_n += bs
            pbar.set_postfix(loss=total_loss / max(total_n, 1))

        dev = evaluate(model, dev_loader, device, labels)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total_n, 1),
            "dev_loss": dev["loss"],
            "dev_acc": dev["acc"],
            "dev_macro_f1": dev["macro_f1"],
            "dev_weighted_f1": dev["weighted_f1"],
        }
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

        print(
            f"epoch={epoch:02d} "
            f"train_loss={row['train_loss']:.4f} "
            f"dev_loss={row['dev_loss']:.4f} "
            f"dev_macro_f1={row['dev_macro_f1']:.4f} "
            f"dev_acc={row['dev_acc']:.4f}",
            flush=True,
        )

        if dev["macro_f1"] > best_dev:
            best_dev = dev["macro_f1"]
            best_epoch = epoch
            bad = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "dev_macro_f1": best_dev,
                },
                out_dir / "best.pt",
            )
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stopping at epoch {epoch}. Best epoch {best_epoch}.", flush=True)
                break

    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])

    dev = evaluate(model, dev_loader, device, labels)
    test = evaluate(model, test_loader, device, labels)

    metrics = {
        "best_epoch": int(best_epoch),
        "dev_acc": dev["acc"],
        "dev_acc_top3": dev["acc_top3"],
        "dev_macro_f1": dev["macro_f1"],
        "dev_weighted_f1": dev["weighted_f1"],
        "dev_loss": dev["loss"],
        "test_acc": test["acc"],
        "test_acc_top3": test["acc_top3"],
        "test_macro_f1": test["macro_f1"],
        "test_weighted_f1": test["weighted_f1"],
        "test_loss": test["loss"],
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "dev_classification_report.txt").write_text(dev["report"])
    (out_dir / "test_classification_report.txt").write_text(test["report"])

    pd.DataFrame(dev["confusion"], index=labels, columns=labels).to_csv(out_dir / "dev_confusion_matrix.csv")
    pd.DataFrame(test["confusion"], index=labels, columns=labels).to_csv(out_dir / "test_confusion_matrix.csv")

    pd.DataFrame({
        "y_true": test["y_true"],
        "y_pred": test["y_pred"],
    }).to_csv(out_dir / "test_predictions.csv", index=False)

    print("\nFinal metrics:")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
