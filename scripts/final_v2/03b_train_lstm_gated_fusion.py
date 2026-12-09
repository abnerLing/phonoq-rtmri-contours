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


SYSTEM_AUDIO = {
    # These all include contour. "wavlm" here means contour + wavlm.
    "wavlm": ["wavlm"],
    "wavlm+hubert": ["wavlm", "hubert"],
    "wavlm+xlsr": ["wavlm", "xlsr"],
    "wavlm+phonoq_embed": ["wavlm", "phonoq_embed"],
    "wavlm+phonoq_embed_p50": ["wavlm", "phonoq_embed_p50"],
    "wavlm+phonoq_embed_probs": ["wavlm", "phonoq_embed_probs"],
    "wavlm+phonoq_embed_logits": ["wavlm", "phonoq_embed_logits"],
}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_system_name(system: str) -> str:
    return system.replace("+", "plus")


def make_class_weights(y: np.ndarray, num_classes: int, mode: str):
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)

    if mode == "none":
        return None

    if mode == "inv":
        w = 1.0 / np.maximum(counts, 1.0)
    elif mode == "sqrt_inv":
        w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    else:
        raise ValueError(mode)

    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def topk_acc(logits: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    k = min(k, logits.shape[1])
    top = np.argsort(-logits, axis=1)[:, :k]
    return float(np.mean([yy in row for yy, row in zip(y, top)]))


def update_sum_stats(total, total_sq, count, x: np.ndarray):
    x64 = x.astype(np.float64)
    total += x64.sum(axis=0)
    total_sq += (x64 ** 2).sum(axis=0)
    count += x64.shape[0]
    return total, total_sq, count


def finalize_stats(total, total_sq, count):
    mean = total / max(count, 1)
    var = total_sq / max(count, 1) - mean ** 2
    std = np.sqrt(np.maximum(var, 1e-8))
    return mean.astype(np.float32), std.astype(np.float32)


def compute_feature_stats(
    split_dir: Path,
    targets_dir: Path,
    target: str,
    audio_names: list[str],
    batch_size: int = 4096,
):
    y = np.load(targets_dir / f"{target}_y.npy")
    keep = np.load(targets_dir / f"{target}_keep.npy")
    idxs = np.flatnonzero(keep).astype(np.int64)

    contour = np.load(split_dir / "contour.npy", mmap_mode="r")
    audio = {name: np.load(split_dir / f"{name}.npy", mmap_mode="r") for name in audio_names}

    contour_dim = int(np.prod(contour.shape[1:]))
    totals = {"contour": np.zeros(contour_dim, dtype=np.float64)}
    totals_sq = {"contour": np.zeros(contour_dim, dtype=np.float64)}
    counts = {"contour": 0}

    for name, arr in audio.items():
        d = arr.shape[1]
        totals[name] = np.zeros(d, dtype=np.float64)
        totals_sq[name] = np.zeros(d, dtype=np.float64)
        counts[name] = 0

    for start in tqdm(range(0, len(idxs), batch_size), desc="compute stats", dynamic_ncols=True):
        batch_idx = idxs[start:start + batch_size]

        c = np.asarray(contour[batch_idx], dtype=np.float32).reshape(len(batch_idx), -1)
        totals["contour"], totals_sq["contour"], counts["contour"] = update_sum_stats(
            totals["contour"], totals_sq["contour"], counts["contour"], c
        )

        for name, arr in audio.items():
            x = np.asarray(arr[batch_idx], dtype=np.float32)
            totals[name], totals_sq[name], counts[name] = update_sum_stats(
                totals[name], totals_sq[name], counts[name], x
            )

    stats = {}
    c_mean, c_std = finalize_stats(totals["contour"], totals_sq["contour"], counts["contour"])
    stats["contour_mean"] = c_mean.reshape(contour.shape[1:])
    stats["contour_std"] = c_std.reshape(contour.shape[1:])

    for name in audio_names:
        mean, std = finalize_stats(totals[name], totals_sq[name], counts[name])
        stats[f"{name}_mean"] = mean
        stats[f"{name}_std"] = std

    return stats, y[idxs]


class FinalV2LSTMGatedDataset(Dataset):
    def __init__(
        self,
        split_dir: Path,
        targets_dir: Path,
        target: str,
        audio_names: list[str],
        stats: dict[str, np.ndarray],
    ):
        self.split_dir = split_dir
        self.targets_dir = targets_dir
        self.target = target
        self.audio_names = audio_names
        self.stats = stats

        self.contour = np.load(split_dir / "contour.npy", mmap_mode="r")
        self.audio = {name: np.load(split_dir / f"{name}.npy", mmap_mode="r") for name in audio_names}

        self.y = np.load(targets_dir / f"{target}_y.npy").astype(np.int64)
        self.keep = np.load(targets_dir / f"{target}_keep.npy")
        self.indices = np.flatnonzero(self.keep).astype(np.int64)

        n_rows = len(self.contour)
        if len(self.y) != n_rows:
            raise ValueError(f"Target length mismatch: y={len(self.y)} rows={n_rows}")

        for name, arr in self.audio.items():
            if len(arr) != n_rows:
                raise ValueError(f"Audio length mismatch for {name}: {len(arr)} rows={n_rows}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        raw_idx = int(self.indices[i])

        contour = np.asarray(self.contour[raw_idx], dtype=np.float32)
        contour = (contour - self.stats["contour_mean"]) / self.stats["contour_std"]

        a1_name = self.audio_names[0]
        a1 = np.asarray(self.audio[a1_name][raw_idx], dtype=np.float32)
        a1 = (a1 - self.stats[f"{a1_name}_mean"]) / self.stats[f"{a1_name}_std"]

        if len(self.audio_names) > 1:
            a2_name = self.audio_names[1]
            a2 = np.asarray(self.audio[a2_name][raw_idx], dtype=np.float32)
            a2 = (a2 - self.stats[f"{a2_name}_mean"]) / self.stats[f"{a2_name}_std"]
        else:
            a2 = np.zeros(1, dtype=np.float32)

        y = int(self.y[raw_idx])

        return (
            torch.from_numpy(contour),
            torch.from_numpy(a1),
            torch.from_numpy(a2),
            torch.tensor(y, dtype=torch.long),
        )


class ContourLSTMEncoder(nn.Module):
    def __init__(
        self,
        contour_dim: int = 380,
        proj_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input = nn.Sequential(
            nn.Linear(contour_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.lstm = nn.LSTM(
            input_size=proj_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.out = nn.Sequential(
            nn.Linear(hidden_dim * 2, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        z = self.input(x)
        h, _ = self.lstm(z)
        center = h[:, h.shape[1] // 2, :]
        return self.out(center)


class AudioProjector(nn.Module):
    def __init__(self, input_dim: int, proj_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class LSTMGatedFusionClassifier(nn.Module):
    def __init__(
        self,
        audio1_dim: int,
        audio2_dim: int | None,
        num_classes: int,
        contour_dim: int = 380,
        proj_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.has_aux = audio2_dim is not None

        self.contour_encoder = ContourLSTMEncoder(
            contour_dim=contour_dim,
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

        self.audio1 = AudioProjector(audio1_dim, proj_dim=proj_dim, dropout=dropout)

        if self.has_aux:
            self.audio2 = AudioProjector(audio2_dim, proj_dim=proj_dim, dropout=dropout)
            self.audio_gate = nn.Sequential(
                nn.Linear(proj_dim * 3, proj_dim),
                nn.Sigmoid(),
            )
        else:
            self.audio2 = None
            self.audio_gate = None

        self.classifier = nn.Sequential(
            nn.LayerNorm(proj_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, contour, audio1, audio2):
        c = self.contour_encoder(contour)
        a1 = self.audio1(audio1)

        if self.has_aux:
            a2 = self.audio2(audio2)
            gate = self.audio_gate(torch.cat([c, a1, a2], dim=-1))
            audio = gate * a1 + (1.0 - gate) * a2
        else:
            audio = a1

        z = torch.cat([c, audio], dim=-1)
        return self.classifier(z)


@torch.no_grad()
def evaluate(model, loader, device, labels):
    model.eval()
    logits_all = []
    y_all = []

    for contour, a1, a2, y in loader:
        contour = contour.to(device, non_blocking=True)
        a1 = a1.to(device, non_blocking=True)
        a2 = a2.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(contour, a1, a2)

        logits_all.append(logits.detach().cpu().numpy())
        y_all.append(y.detach().cpu().numpy())

    logits = np.concatenate(logits_all, axis=0)
    y = np.concatenate(y_all, axis=0)
    pred = logits.argmax(axis=1)

    return {
        "acc": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "top3_acc": topk_acc(logits, y, k=3),
        "y_true": y,
        "y_pred": pred,
        "report": classification_report(
            y,
            pred,
            labels=list(range(len(labels))),
            target_names=labels,
            digits=4,
            zero_division=0,
        ),
        "confusion": confusion_matrix(y, pred, labels=list(range(len(labels)))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_root", default="outputs/final_v2/features")
    ap.add_argument("--targets_root", default="outputs/final_v2/targets")
    ap.add_argument("--out_root", default="outputs/final_v2/runs_lstm_gated")
    ap.add_argument("--protocol", required=True, choices=["unseen_speech", "unseen_speaker"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--system", required=True, choices=sorted(SYSTEM_AUDIO))
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--proj_dim", type=int, default=256)
    ap.add_argument("--hidden_dim", type=int, default=512)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--class_weight", choices=["none", "inv", "sqrt_inv"], default="sqrt_inv")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")

    args = ap.parse_args()
    seed_everything(args.seed)

    feature_root = Path(args.features_root)
    target_root = Path(args.targets_root)

    run_name = f"{args.protocol}_{args.target}_lstm_gated_{safe_system_name(args.system)}_seed{args.seed}"
    out_dir = Path(args.out_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "metrics.json").exists() and not args.force:
        print(f"Already complete, skipping: {out_dir}")
        return

    labels = json.loads(
        (target_root / args.protocol / "train" / f"{args.target}_labels.json").read_text()
    )
    num_classes = len(labels)

    audio_names = SYSTEM_AUDIO[args.system]
    train_split = feature_root / args.protocol / "train"
    train_targets = target_root / args.protocol / "train"

    stats, y_train_kept = compute_feature_stats(
        split_dir=train_split,
        targets_dir=train_targets,
        target=args.target,
        audio_names=audio_names,
    )

    np.savez(
        out_dir / "feature_stats.npz",
        **stats,
    )

    train_ds = FinalV2LSTMGatedDataset(
        split_dir=feature_root / args.protocol / "train",
        targets_dir=target_root / args.protocol / "train",
        target=args.target,
        audio_names=audio_names,
        stats=stats,
    )
    dev_ds = FinalV2LSTMGatedDataset(
        split_dir=feature_root / args.protocol / "dev",
        targets_dir=target_root / args.protocol / "dev",
        target=args.target,
        audio_names=audio_names,
        stats=stats,
    )
    test_ds = FinalV2LSTMGatedDataset(
        split_dir=feature_root / args.protocol / "test",
        targets_dir=target_root / args.protocol / "test",
        target=args.target,
        audio_names=audio_names,
        stats=stats,
    )

    audio1_dim = train_ds.audio[audio_names[0]].shape[1]
    audio2_dim = train_ds.audio[audio_names[1]].shape[1] if len(audio_names) > 1 else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LSTMGatedFusionClassifier(
        audio1_dim=audio1_dim,
        audio2_dim=audio2_dim,
        num_classes=num_classes,
        contour_dim=train_ds.contour.shape[-1],
        proj_dim=args.proj_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    class_weights = make_class_weights(y_train_kept, num_classes, args.class_weight)
    if class_weights is not None:
        class_weights = class_weights.to(device)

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
        "architecture": "contour_bilstm_gated_audio_fusion",
        "audio_names": audio_names,
        "num_classes": num_classes,
        "labels": labels,
        "audio1_dim": audio1_dim,
        "audio2_dim": audio2_dim,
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
        for contour, a1, a2, y in pbar:
            contour = contour.to(device, non_blocking=True)
            a1 = a1.to(device, non_blocking=True)
            a2 = a2.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            logits = model(contour, a1, a2)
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
            "dev_acc": dev["acc"],
            "dev_top3_acc": dev["top3_acc"],
            "dev_macro_f1": dev["macro_f1"],
            "dev_weighted_f1": dev["weighted_f1"],
        }
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

        print(
            f"epoch={epoch:02d} "
            f"train_loss={row['train_loss']:.4f} "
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
        "dev_top3_acc": dev["top3_acc"],
        "dev_macro_f1": dev["macro_f1"],
        "dev_weighted_f1": dev["weighted_f1"],
        "test_acc": test["acc"],
        "test_top3_acc": test["top3_acc"],
        "test_macro_f1": test["macro_f1"],
        "test_weighted_f1": test["weighted_f1"],
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "dev_classification_report.txt").write_text(dev["report"])
    (out_dir / "test_classification_report.txt").write_text(test["report"])

    pd.DataFrame(dev["confusion"], index=labels, columns=labels).to_csv(out_dir / "dev_confusion_matrix.csv")
    pd.DataFrame(test["confusion"], index=labels, columns=labels).to_csv(out_dir / "test_confusion_matrix.csv")

    print("\nFinal metrics:")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
