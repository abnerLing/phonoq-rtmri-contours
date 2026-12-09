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


SYSTEM_AUDIO = {
    "contour": [],
    "wavlm": ["wavlm"],
    "hubert": ["hubert"],
    "phonoq": ["phonoq_embed"],
    "wavlm+hubert": ["wavlm", "hubert"],
    "wavlm+phonoq": ["wavlm", "phonoq_embed"],
    "hubert+phonoq": ["hubert", "phonoq_embed"],
}


def safe_name(s: str) -> str:
    return s.replace("+", "plus").replace("/", "_")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_target(target_dir: Path, target: str):
    y_raw = np.load(target_dir / f"{target}_y.npy")
    keep = np.load(target_dir / f"{target}_keep.npy").astype(bool)

    if len(y_raw) == len(keep):
        y = y_raw[keep]
    elif len(y_raw) == int(keep.sum()):
        y = y_raw
    else:
        raise ValueError(
            f"Target/keep mismatch for {target_dir}/{target}: "
            f"len(y)={len(y_raw)}, len(keep)={len(keep)}, keep.sum={keep.sum()}"
        )

    return keep, y.astype(np.int64)


def make_class_weights(y: np.ndarray, n_classes: int, mode: str):
    if mode == "none":
        return None

    counts = np.bincount(y, minlength=n_classes).astype(np.float64)

    if mode == "inv":
        w = 1.0 / np.maximum(counts, 1.0)
    elif mode == "sqrt_inv":
        w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    else:
        raise ValueError(mode)

    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def fit_stats(features_dir: Path, targets_dir: Path, target: str, audio_names: list[str]):
    keep, y = load_target(targets_dir, target)

    contour = np.load(features_dir / "contour.npy", mmap_mode="r")[keep].astype(np.float32)

    stats = {
        "contour_mean": contour.mean(axis=(0, 1)).astype(np.float32),
        "contour_std": np.maximum(contour.std(axis=(0, 1)), 1e-6).astype(np.float32),
    }

    for name in audio_names:
        x = np.load(features_dir / f"{name}.npy", mmap_mode="r")[keep].astype(np.float32)
        stats[f"{name}_mean"] = x.mean(axis=0).astype(np.float32)
        stats[f"{name}_std"] = np.maximum(x.std(axis=0), 1e-6).astype(np.float32)

    return stats, y


class FinalV2FullDataset(Dataset):
    def __init__(
        self,
        features_dir: Path,
        targets_dir: Path,
        target: str,
        audio_names: list[str],
        stats: dict[str, np.ndarray],
    ):
        keep, y = load_target(targets_dir, target)

        contour = np.load(features_dir / "contour.npy", mmap_mode="r")[keep].astype(np.float32)
        contour = (contour - stats["contour_mean"][None, None, :]) / stats["contour_std"][None, None, :]

        audios = []
        for name in audio_names:
            x = np.load(features_dir / f"{name}.npy", mmap_mode="r")[keep].astype(np.float32)
            x = (x - stats[f"{name}_mean"][None, :]) / stats[f"{name}_std"][None, :]
            audios.append(torch.from_numpy(x).float())

        self.contour = torch.from_numpy(contour).float()
        self.audios = audios
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (self.contour[i], *[a[i] for a in self.audios], self.y[i])


class OldStyleFullFusionModel(nn.Module):
    def __init__(
        self,
        audio_dims: list[int],
        n_classes: int,
        contour_dim: int = 380,
        contour_proj: int = 380,
        audio_proj: int = 512,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
        fusion: str = "gated",
    ):
        super().__init__()

        if hidden_dim % 2 != 0:
            raise ValueError("hidden_dim must be even for bidirectional LSTM.")
        if len(audio_dims) not in {0, 1, 2}:
            raise ValueError(f"This script supports zero, one, or two audio streams, got {len(audio_dims)}.")
        if fusion not in {"gated", "concat"}:
            raise ValueError(f"Unknown fusion: {fusion}")

        self.n_audio = len(audio_dims)
        self.fusion = fusion

        self.contour_in = nn.Sequential(
            nn.Linear(contour_dim, contour_proj),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.contour_rnn = nn.LSTM(
            input_size=contour_proj,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        def audio_net(in_dim: int):
            return nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, audio_proj),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(audio_proj, audio_proj),
                nn.ReLU(),
            )

        self.audio_nets = nn.ModuleList([audio_net(d) for d in audio_dims])

        if self.n_audio == 0:
            self.audio_gate = None
            head_in = hidden_dim
        elif self.n_audio == 1:
            self.audio_gate = None
            head_in = hidden_dim + audio_proj
        elif fusion == "gated":
            self.audio_gate = nn.Sequential(
                nn.Linear(hidden_dim + audio_proj + audio_proj, audio_proj),
                nn.Sigmoid(),
            )
            head_in = hidden_dim + audio_proj
        else:
            self.audio_gate = None
            head_in = hidden_dim + audio_proj + audio_proj

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, contour, *audios):
        hc = self.contour_in(contour)
        hc, _ = self.contour_rnn(hc)
        hc = hc[:, hc.shape[1] // 2, :]

        hs = [net(x) for net, x in zip(self.audio_nets, audios)]

        if self.n_audio == 0:
            h = hc
        elif self.n_audio == 1:
            h = torch.cat([hc, hs[0]], dim=-1)
        elif self.fusion == "gated":
            gate = self.audio_gate(torch.cat([hc, hs[0], hs[1]], dim=-1))
            ha = gate * hs[0] + (1.0 - gate) * hs[1]
            h = torch.cat([hc, ha], dim=-1)
        else:
            h = torch.cat([hc, hs[0], hs[1]], dim=-1)

        return self.head(h)


def topk_acc_from_logits(logits: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    k = min(k, logits.shape[1])
    top = np.argsort(-logits, axis=1)[:, :k]
    return float(np.mean([yy in row for yy, row in zip(y, top)]))


@torch.no_grad()
def evaluate(model, loader, device, labels):
    model.eval()
    logits_all = []
    y_all = []

    for batch in loader:
        contour = batch[0].to(device, non_blocking=True)
        audios = [x.to(device, non_blocking=True) for x in batch[1:-1]]
        y = batch[-1]

        logits = model(contour, *audios)
        logits_all.append(logits.detach().cpu().numpy())
        y_all.append(y.numpy())

    logits = np.concatenate(logits_all, axis=0)
    y_true = np.concatenate(y_all, axis=0)
    y_pred = logits.argmax(axis=1)

    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "top3_acc": topk_acc_from_logits(logits, y_true, k=3),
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
    ap.add_argument("--out_root", default="outputs/final_v2/runs_lstm_full_final")
    ap.add_argument("--protocol", required=True, choices=["unseen_speech", "unseen_speaker"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--system", required=True, choices=sorted(SYSTEM_AUDIO.keys()))
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument("--fusion", choices=["gated", "concat"], default="gated")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--contour_proj", type=int, default=380)
    ap.add_argument("--audio_proj", type=int, default=512)
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--class_weight", choices=["none", "sqrt_inv", "inv"], default="none")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)

    audio_names = SYSTEM_AUDIO[args.system]

    param_tag = (
        f"oldstyle_{args.fusion}"
        f"_cw{args.class_weight}"
        f"_cproj{args.contour_proj}"
        f"_aproj{args.audio_proj}"
        f"_hid{args.hidden_dim}"
        f"_lr{str(args.lr)}"
    )

    run_name = (
        f"{args.protocol}_{args.target}_oldstyle_{args.fusion}_"
        f"{safe_name(args.system)}_seed{args.seed}"
    )

    out_dir = Path(args.out_root) / param_tag / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "metrics.json").exists() and not args.force:
        print(f"Already complete, skipping: {out_dir}")
        return

    features_root = Path(args.features_root)
    targets_root = Path(args.targets_root)

    labels = json.loads(
        (targets_root / args.protocol / "train" / f"{args.target}_labels.json").read_text()
    )
    n_classes = len(labels)

    stats, y_train = fit_stats(
        features_root / args.protocol / "train",
        targets_root / args.protocol / "train",
        args.target,
        audio_names,
    )
    np.savez(out_dir / "feature_stats.npz", **stats)

    train_ds = FinalV2FullDataset(
        features_root / args.protocol / "train",
        targets_root / args.protocol / "train",
        args.target,
        audio_names,
        stats,
    )
    dev_ds = FinalV2FullDataset(
        features_root / args.protocol / "dev",
        targets_root / args.protocol / "dev",
        args.target,
        audio_names,
        stats,
    )
    test_ds = FinalV2FullDataset(
        features_root / args.protocol / "test",
        targets_root / args.protocol / "test",
        args.target,
        audio_names,
        stats,
    )

    audio_dims = [train_ds.audios[i].shape[1] for i in range(len(audio_names))]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = OldStyleFullFusionModel(
        audio_dims=audio_dims,
        n_classes=n_classes,
        contour_dim=train_ds.contour.shape[-1],
        contour_proj=args.contour_proj,
        audio_proj=args.audio_proj,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        fusion=args.fusion,
    ).to(device)

    w = make_class_weights(y_train, n_classes, args.class_weight)
    if w is not None:
        w = w.to(device)

    criterion = nn.CrossEntropyLoss(weight=w)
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
        "architecture": "oldstyle_full_one_or_two_audio",
        "audio_names": audio_names,
        "audio_dims": audio_dims,
        "param_tag": param_tag,
        "labels": labels,
        "num_classes": n_classes,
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

        pbar = tqdm(train_loader, desc=f"epoch {epoch:02d}", dynamic_ncols=True)
        for batch in pbar:
            contour = batch[0].to(device, non_blocking=True)
            audios = [x.to(device, non_blocking=True) for x in batch[1:-1]]
            y = batch[-1].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            logits = model(contour, *audios)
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
                print(f"Early stopping. Best epoch {best_epoch}.", flush=True)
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
