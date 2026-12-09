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


AUDIO_FEATURE = {
    "none": None,
    "wavlm": "wavlm",
    "hubert": "hubert",
    "phonoq": "phonoq_embed",
    "wavlm_phonoq": "wavlm_phonoq",
    "hubert_phonoq": "hubert_phonoq",
    "phonoq_probs": "phonoq_probs",
    "phonoq_logits": "phonoq_logits",
    "wavlm_ctx4": "wavlm_ctx4",
    "hubert_ctx4": "hubert_ctx4",
    "phonoq_ctx4": "phonoq_embed_ctx4",
    "phonoq_probs_ctx4": "phonoq_probs_ctx4",
    "wavlm_phonoq_ctx4": "wavlm_phonoq_ctx4",
}


def safe_name(s: str) -> str:
    return s.replace("+", "plus").replace("/", "_")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_labels(path: Path):
    obj = json.loads(path.read_text())
    if isinstance(obj, list):
        return [str(x) for x in obj]
    if isinstance(obj, dict):
        if "labels" in obj:
            return [str(x) for x in obj["labels"]]
        keys = sorted(obj.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
        return [str(obj[k]) for k in keys]
    raise ValueError(f"Unsupported labels format: {path}")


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


def fit_stats(features_dir: Path, targets_dir: Path, target: str, audio_name: str | None):
    keep, y = load_target(targets_dir, target)

    contour = np.load(features_dir / "contour.npy", mmap_mode="r")[keep].astype(np.float32)

    stats = {
        "contour_mean": contour.mean(axis=(0, 1)).astype(np.float32),
        "contour_std": np.maximum(contour.std(axis=(0, 1)), 1e-6).astype(np.float32),
    }

    if audio_name is not None:
        audio = np.load(features_dir / f"{audio_name}.npy", mmap_mode="r")[keep].astype(np.float32)
        stats["audio_mean"] = audio.mean(axis=0).astype(np.float32)
        stats["audio_std"] = np.maximum(audio.std(axis=0), 1e-6).astype(np.float32)

    return stats, y


class ContrastiveTrainDataset(Dataset):
    def __init__(
        self,
        features_dir: Path,
        targets_dir: Path,
        target: str,
        audio_name: str | None,
        stats: dict[str, np.ndarray],
    ):
        keep, y = load_target(targets_dir, target)

        contour = np.load(features_dir / "contour.npy", mmap_mode="r")[keep].astype(np.float32)
        contour = (contour - stats["contour_mean"][None, None, :]) / stats["contour_std"][None, None, :]

        self.contour = torch.from_numpy(contour).float()
        self.y = torch.from_numpy(y).long()
        self.audio_name = audio_name

        if audio_name is None:
            self.audio = None
        else:
            audio = np.load(features_dir / f"{audio_name}.npy", mmap_mode="r")[keep].astype(np.float32)
            audio = (audio - stats["audio_mean"][None, :]) / stats["audio_std"][None, :]
            self.audio = torch.from_numpy(audio).float()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        if self.audio is None:
            return self.contour[i], self.y[i]
        return self.contour[i], self.audio[i], self.y[i]


class ContourEvalDataset(Dataset):
    def __init__(
        self,
        features_dir: Path,
        targets_dir: Path,
        target: str,
        stats: dict[str, np.ndarray],
    ):
        keep, y = load_target(targets_dir, target)

        contour = np.load(features_dir / "contour.npy", mmap_mode="r")[keep].astype(np.float32)
        contour = (contour - stats["contour_mean"][None, None, :]) / stats["contour_std"][None, None, :]

        self.contour = torch.from_numpy(contour).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.contour[i], self.y[i]


class ContourAudioContrastiveModel(nn.Module):
    def __init__(
        self,
        n_classes: int,
        audio_dim: int | None,
        contour_dim: int = 380,
        contour_proj: int = 380,
        hidden_dim: int = 256,
        num_layers: int = 2,
        audio_proj: int = 512,
        embed_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        if hidden_dim % 2 != 0:
            raise ValueError("hidden_dim must be even for bidirectional LSTM.")

        self.has_audio = audio_dim is not None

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

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

        self.contour_to_embed = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, embed_dim),
        )

        if self.has_audio:
            self.audio_to_embed = nn.Sequential(
                nn.LayerNorm(audio_dim),
                nn.Linear(audio_dim, audio_proj),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(audio_proj, embed_dim),
            )
        else:
            self.audio_to_embed = None

    def encode_contour(self, contour):
        h = self.contour_in(contour)
        h, _ = self.contour_rnn(h)
        h = h[:, h.shape[1] // 2, :]
        return h

    def forward_contour(self, contour):
        h = self.encode_contour(contour)
        return self.classifier(h)

    def forward_train(self, contour, audio=None):
        h = self.encode_contour(contour)
        logits = self.classifier(h)

        if self.has_audio:
            if audio is None:
                raise ValueError("audio is required when audio branch exists.")
            zc = self.contour_to_embed(h)
            za = self.audio_to_embed(audio)
            zc = nn.functional.normalize(zc, dim=-1)
            za = nn.functional.normalize(za, dim=-1)
            return logits, zc, za

        return logits, None, None


def supervised_xmodal_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Multi-positive cross-modal contrastive loss.

    logits[i, j] = similarity between contour_i and audio_j.
    Positives for row i are all columns j where y_j == y_i.
    """
    same = y[:, None].eq(y[None, :])

    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)

    pos_count = same.sum(dim=1).clamp_min(1)
    loss_per_row = -(log_probs * same.float()).sum(dim=1) / pos_count.float()

    return loss_per_row.mean()


def contrastive_loss(zc, za, y, temperature: float, mode: str):
    logits = zc @ za.T
    logits = logits / temperature

    if mode == "instance":
        labels = torch.arange(logits.shape[0], device=logits.device)
        loss_ca = nn.functional.cross_entropy(logits, labels)
        loss_ac = nn.functional.cross_entropy(logits.T, labels)
        return 0.5 * (loss_ca + loss_ac)

    if mode == "supervised_xmodal":
        loss_ca = supervised_xmodal_loss(logits, y)
        loss_ac = supervised_xmodal_loss(logits.T, y)
        return 0.5 * (loss_ca + loss_ac)

    if mode == "paired_cosine":
        # zc and za are already L2-normalized by the model.
        # This is the closest final-v2 analogue of the older paired CosineEmbeddingLoss setup.
        target = torch.ones(zc.shape[0], device=zc.device)
        return nn.functional.cosine_embedding_loss(zc, za, target)

    raise ValueError(f"Unknown contrastive mode: {mode}")


def topk_acc_from_logits(logits: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    k = min(k, logits.shape[1])
    top = np.argsort(-logits, axis=1)[:, :k]
    return float(np.mean([yy in row for yy, row in zip(y, top)]))


@torch.no_grad()
def evaluate(model, loader, device, labels):
    model.eval()
    logits_all = []
    y_all = []

    for contour, y in loader:
        contour = contour.to(device, non_blocking=True)
        logits = model.forward_contour(contour)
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
    ap.add_argument("--out_root", default="outputs/final_v2/runs_contrastive_contour_only")

    ap.add_argument("--protocol", required=True, choices=["unseen_speech", "unseen_speaker"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--audio_teacher", required=True, choices=sorted(AUDIO_FEATURE.keys()))
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)

    ap.add_argument("--contour_proj", type=int, default=380)
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--audio_proj", type=int, default=512)
    ap.add_argument("--embed_dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)

    ap.add_argument("--class_weight", choices=["none", "sqrt_inv", "inv"], default="none")
    ap.add_argument("--contrast_weight", type=float, default=0.1)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--contrastive_mode", choices=["instance", "supervised_xmodal", "paired_cosine"], default="instance")

    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)

    audio_name = AUDIO_FEATURE[args.audio_teacher]
    effective_contrast_weight = 0.0 if audio_name is None else float(args.contrast_weight)

    param_tag = (
        f"contour_only_contrast"
        f"_cw{args.class_weight}"
        f"_cl{effective_contrast_weight}"
        f"_temp{args.temperature}"
        f"_mode{args.contrastive_mode}"
        f"_cproj{args.contour_proj}"
        f"_aproj{args.audio_proj}"
        f"_hid{args.hidden_dim}"
        f"_emb{args.embed_dim}"
        f"_lr{args.lr}"
    )

    run_name = (
        f"{args.protocol}_{args.target}_teacher_{safe_name(args.audio_teacher)}"
        f"_seed{args.seed}"
    )

    out_dir = Path(args.out_root) / param_tag / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "metrics.json").exists() and not args.force:
        print(f"Already complete, skipping: {out_dir}")
        return

    features_root = Path(args.features_root)
    targets_root = Path(args.targets_root)

    labels = read_labels(targets_root / args.protocol / "train" / f"{args.target}_labels.json")
    n_classes = len(labels)

    stats, y_train = fit_stats(
        features_root / args.protocol / "train",
        targets_root / args.protocol / "train",
        args.target,
        audio_name,
    )
    np.savez(out_dir / "feature_stats.npz", **stats)

    train_ds = ContrastiveTrainDataset(
        features_root / args.protocol / "train",
        targets_root / args.protocol / "train",
        args.target,
        audio_name,
        stats,
    )
    dev_ds = ContourEvalDataset(
        features_root / args.protocol / "dev",
        targets_root / args.protocol / "dev",
        args.target,
        stats,
    )
    test_ds = ContourEvalDataset(
        features_root / args.protocol / "test",
        targets_root / args.protocol / "test",
        args.target,
        stats,
    )

    if audio_name is None:
        audio_dim = None
    else:
        audio_dim = train_ds.audio.shape[1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ContourAudioContrastiveModel(
        n_classes=n_classes,
        audio_dim=audio_dim,
        contour_dim=train_ds.contour.shape[-1],
        contour_proj=args.contour_proj,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        audio_proj=args.audio_proj,
        embed_dim=args.embed_dim,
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
        drop_last=(audio_name is not None and effective_contrast_weight > 0.0),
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
        "architecture": "contour_encoder_ce_plus_audio_contrastive",
        "audio_name": audio_name,
        "effective_contrast_weight": effective_contrast_weight,
        "audio_dim": audio_dim,
        "labels": labels,
        "num_classes": n_classes,
        "train_examples": len(train_ds),
        "dev_examples": len(dev_ds),
        "test_examples": len(test_ds),
        "device": str(device),
        "inference_inputs": "contour_only",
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
        total_ce = 0.0
        total_cl = 0.0
        total_n = 0

        pbar = tqdm(train_loader, desc=f"epoch {epoch:02d}", dynamic_ncols=True)
        for batch in pbar:
            if audio_name is None:
                contour, y = batch
                contour = contour.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                logits, zc, za = model.forward_train(contour, None)
                ce = criterion(logits, y)
                cl = torch.zeros((), device=device)
                loss = ce
            else:
                contour, audio, y = batch
                contour = contour.to(device, non_blocking=True)
                audio = audio.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                logits, zc, za = model.forward_train(contour, audio)
                ce = criterion(logits, y)
                cl = contrastive_loss(
                    zc,
                    za,
                    y=y,
                    temperature=args.temperature,
                    mode=args.contrastive_mode,
                )
                loss = ce + effective_contrast_weight * cl

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            bs = y.numel()
            total_loss += float(loss.item()) * bs
            total_ce += float(ce.item()) * bs
            total_cl += float(cl.item()) * bs
            total_n += bs

            pbar.set_postfix(
                loss=total_loss / max(total_n, 1),
                ce=total_ce / max(total_n, 1),
                cl=total_cl / max(total_n, 1),
            )

        dev = evaluate(model, dev_loader, device, labels)

        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total_n, 1),
            "train_ce": total_ce / max(total_n, 1),
            "train_contrastive": total_cl / max(total_n, 1),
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
            f"ce={row['train_ce']:.4f} "
            f"cl={row['train_contrastive']:.4f} "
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
