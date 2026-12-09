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


SYSTEMS = {
    "contour": {
        "use_contour": True,
        "audio_features": [],
    },
    "audio_hubert": {
        "use_contour": False,
        "audio_features": ["hubert"],
    },
    "audio_wavlm": {
        "use_contour": False,
        "audio_features": ["wavlm"],
    },
    "audio_phonoq": {
        "use_contour": False,
        "audio_features": ["phonoq_embed"],
    },
    "audio_wavlm_phonoq": {
        "use_contour": False,
        "audio_features": ["wavlm", "phonoq_embed"],
    },
}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_name(s: str) -> str:
    return s.replace("+", "plus").replace("/", "_")


def read_labels(path: Path):
    obj = json.loads(path.read_text())
    if isinstance(obj, list):
        return [str(x) for x in obj]
    if isinstance(obj, dict):
        if "labels" in obj:
            return [str(x) for x in obj["labels"]]
        keys = sorted(obj.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
        return [str(obj[k]) for k in keys]
    raise ValueError(f"Unsupported labels file: {path}")


def load_target(target_dir: Path, target: str):
    y_raw = np.load(target_dir / f"{target}_y.npy")
    keep = np.load(target_dir / f"{target}_keep.npy").astype(bool)

    if len(y_raw) == len(keep):
        y = y_raw[keep]
    elif len(y_raw) == int(keep.sum()):
        y = y_raw
    else:
        raise ValueError(
            f"Target/keep mismatch: {target_dir} {target}: "
            f"len(y)={len(y_raw)}, len(keep)={len(keep)}, keep.sum={keep.sum()}"
        )

    return keep, y.astype(np.int64)


def load_audio_matrix(features_dir: Path, audio_features: list[str], keep: np.ndarray):
    if not audio_features:
        return None

    xs = []
    for feat in audio_features:
        p = features_dir / f"{feat}.npy"
        if not p.exists():
            raise FileNotFoundError(p)
        x = np.load(p, mmap_mode="r")[keep].astype(np.float32)
        xs.append(x)

    if len(xs) == 1:
        return xs[0]
    return np.concatenate(xs, axis=1).astype(np.float32)


def fit_stats(features_dir: Path, targets_dir: Path, target: str, system: str):
    spec = SYSTEMS[system]
    keep, y = load_target(targets_dir, target)

    stats = {}

    if spec["use_contour"]:
        contour = np.load(features_dir / "contour.npy", mmap_mode="r")[keep].astype(np.float32)
        stats["contour_mean"] = contour.mean(axis=(0, 1)).astype(np.float32)
        stats["contour_std"] = np.maximum(contour.std(axis=(0, 1)), 1e-6).astype(np.float32)

    if spec["audio_features"]:
        audio = load_audio_matrix(features_dir, spec["audio_features"], keep)
        stats["audio_mean"] = audio.mean(axis=0).astype(np.float32)
        stats["audio_std"] = np.maximum(audio.std(axis=0), 1e-6).astype(np.float32)

    return stats, y


class ModalityDataset(Dataset):
    def __init__(
        self,
        features_dir: Path,
        targets_dir: Path,
        target: str,
        system: str,
        stats: dict[str, np.ndarray],
    ):
        spec = SYSTEMS[system]
        keep, y = load_target(targets_dir, target)

        self.y = torch.from_numpy(y).long()

        if spec["use_contour"]:
            contour = np.load(features_dir / "contour.npy", mmap_mode="r")[keep].astype(np.float32)
            contour = (contour - stats["contour_mean"][None, None, :]) / stats["contour_std"][None, None, :]
            self.contour = torch.from_numpy(contour).float()
        else:
            self.contour = None

        if spec["audio_features"]:
            audio = load_audio_matrix(features_dir, spec["audio_features"], keep)
            audio = (audio - stats["audio_mean"][None, :]) / stats["audio_std"][None, :]
            self.audio = torch.from_numpy(audio).float()
        else:
            self.audio = None

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        item = {"y": self.y[i]}
        if self.contour is not None:
            item["contour"] = self.contour[i]
        if self.audio is not None:
            item["audio"] = self.audio[i]
        return item


class ModalityModel(nn.Module):
    def __init__(
        self,
        n_classes: int,
        use_contour: bool,
        audio_dim: int | None,
        contour_dim: int = 380,
        contour_proj: int = 380,
        hidden_dim: int = 256,
        audio_proj: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.use_contour = use_contour
        self.use_audio = audio_dim is not None

        reps = []

        if self.use_contour:
            if hidden_dim % 2 != 0:
                raise ValueError("hidden_dim must be even for BiLSTM.")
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
            reps.append(hidden_dim)
        else:
            self.contour_in = None
            self.contour_rnn = None

        if self.use_audio:
            self.audio_net = nn.Sequential(
                nn.LayerNorm(audio_dim),
                nn.Linear(audio_dim, audio_proj),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(audio_proj, audio_proj),
                nn.ReLU(),
            )
            reps.append(audio_proj)
        else:
            self.audio_net = None

        if not reps:
            raise ValueError("Model must use at least one modality.")

        in_dim = sum(reps)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def encode_contour(self, contour):
        h = self.contour_in(contour)
        h, _ = self.contour_rnn(h)
        return h[:, h.shape[1] // 2, :]

    def forward(self, contour=None, audio=None):
        reps = []

        if self.use_contour:
            reps.append(self.encode_contour(contour))

        if self.use_audio:
            reps.append(self.audio_net(audio))

        h = reps[0] if len(reps) == 1 else torch.cat(reps, dim=1)
        return self.head(h)


def make_class_weights(y: np.ndarray, n_classes: int, mode: str):
    if mode == "none":
        return None

    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)

    if mode == "sqrt_inv":
        w = np.sqrt(counts.sum() / (n_classes * counts))
    elif mode == "inv":
        w = counts.sum() / (n_classes * counts)
    else:
        raise ValueError(mode)

    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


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
        y = batch["y"].to(device, non_blocking=True)
        contour = batch.get("contour")
        audio = batch.get("audio")

        if contour is not None:
            contour = contour.to(device, non_blocking=True)
        if audio is not None:
            audio = audio.to(device, non_blocking=True)

        logits = model(contour=contour, audio=audio)

        logits_all.append(logits.detach().cpu().numpy())
        y_all.append(y.detach().cpu().numpy())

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
    ap.add_argument("--out_root", default="outputs/final_v2/runs_modality_baselines")

    ap.add_argument("--protocol", required=True, choices=["unseen_speech", "unseen_speaker"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--system", required=True, choices=sorted(SYSTEMS.keys()))
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)

    ap.add_argument("--contour_proj", type=int, default=380)
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--audio_proj", type=int, default=512)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--class_weight", choices=["none", "sqrt_inv", "inv"], default="none")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)

    features_root = Path(args.features_root)
    targets_root = Path(args.targets_root)

    param_tag = (
        f"modality_baseline"
        f"_cw{args.class_weight}"
        f"_cproj{args.contour_proj}"
        f"_aproj{args.audio_proj}"
        f"_hid{args.hidden_dim}"
        f"_lr{args.lr}"
    )
    run_name = f"{args.protocol}_{args.target}_{safe_name(args.system)}_seed{args.seed}"
    out_dir = Path(args.out_root) / param_tag / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "metrics.json").exists() and not args.force:
        print(f"Already complete, skipping: {out_dir}")
        return

    labels = read_labels(targets_root / args.protocol / "train" / f"{args.target}_labels.json")
    n_classes = len(labels)

    stats, y_train = fit_stats(
        features_root / args.protocol / "train",
        targets_root / args.protocol / "train",
        args.target,
        args.system,
    )
    np.savez(out_dir / "feature_stats.npz", **stats)

    train_ds = ModalityDataset(
        features_root / args.protocol / "train",
        targets_root / args.protocol / "train",
        args.target,
        args.system,
        stats,
    )
    dev_ds = ModalityDataset(
        features_root / args.protocol / "dev",
        targets_root / args.protocol / "dev",
        args.target,
        args.system,
        stats,
    )
    test_ds = ModalityDataset(
        features_root / args.protocol / "test",
        targets_root / args.protocol / "test",
        args.target,
        args.system,
        stats,
    )

    spec = SYSTEMS[args.system]
    use_contour = spec["use_contour"]
    audio_dim = None
    if spec["audio_features"]:
        audio_dim = train_ds.audio.shape[1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ModalityModel(
        n_classes=n_classes,
        use_contour=use_contour,
        audio_dim=audio_dim,
        contour_dim=train_ds.contour.shape[-1] if use_contour else 380,
        contour_proj=args.contour_proj,
        hidden_dim=args.hidden_dim,
        audio_proj=args.audio_proj,
        num_layers=args.num_layers,
        dropout=args.dropout,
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
    config.update(
        {
            "architecture": "modality_baseline_contour_or_audio_only",
            "system_spec": spec,
            "num_classes": n_classes,
            "labels": labels,
            "train_examples": len(train_ds),
            "dev_examples": len(dev_ds),
            "test_examples": len(test_ds),
            "audio_dim": audio_dim,
            "use_contour": use_contour,
            "device": str(device),
        }
    )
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
            y = batch["y"].to(device, non_blocking=True)

            contour = batch.get("contour")
            audio = batch.get("audio")

            if contour is not None:
                contour = contour.to(device, non_blocking=True)
            if audio is not None:
                audio = audio.to(device, non_blocking=True)

            logits = model(contour=contour, audio=audio)
            loss = criterion(logits, y)

            opt.zero_grad(set_to_none=True)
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
            f"loss={row['train_loss']:.4f} "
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
