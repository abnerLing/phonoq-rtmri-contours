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


SSL_FEATURES = {
    "wavlm": "wavlm",
    "hubert": "hubert",
}

# Default second stream stays the published PhonoQ embedding.
# hubert/wavlm are only used when --second_teacher selects them.
SECOND_FEATURES = {
    "phonoq": "phonoq_embed",
    "wavlm": "wavlm",
    "hubert": "hubert",
}

PUBLISHED_OUT_ROOT = Path("outputs/final_v2/runs_weighted_two_teacher_contrastive")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def load_split(protocol: str, split: str, target: str, ssl_teacher: str, second_teacher: str):
    feat_dir = Path("outputs/final_v2/features") / protocol / split
    targ_dir = Path("outputs/final_v2/targets") / protocol / split

    contour = np.load(feat_dir / "contour.npy", mmap_mode="r")
    ssl = np.load(feat_dir / f"{SSL_FEATURES[ssl_teacher]}.npy", mmap_mode="r")
    phonoq = np.load(feat_dir / f"{SECOND_FEATURES[second_teacher]}.npy", mmap_mode="r")

    y = np.load(targ_dir / f"{target}_y.npy")
    keep = np.load(targ_dir / f"{target}_keep.npy").astype(bool)
    idx = np.where(keep)[0]

    labels = load_labels_json(targ_dir / f"{target}_labels.json")

    return {
        "contour": contour,
        "ssl": ssl,
        "phonoq": phonoq,
        "y": y,
        "keep": keep,
        "idx": idx,
        "labels": labels,
    }


def infer_n_classes(protocol: str, target: str, split_data: dict) -> int:
    label_path = Path("outputs/final_v2/targets") / protocol / "train" / f"{target}_labels.json"
    labels = load_labels_json(label_path)
    if labels is not None:
        return len(labels)

    max_y = -1
    for split in ["train", "dev", "test"]:
        y = split_data[split]["y"]
        keep = split_data[split]["keep"]
        if keep.any():
            max_y = max(max_y, int(y[keep].max()))
    return max_y + 1


def compute_mean_std(arr, idx, is_contour: bool):
    x = np.asarray(arr[idx], dtype=np.float32)
    if is_contour:
        x2 = x.reshape(-1, x.shape[-1])
        mean = x2.mean(axis=0)
        std = x2.std(axis=0)
    else:
        mean = x.mean(axis=0)
        std = x.std(axis=0)

    std = np.maximum(std, 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)


class WeightedTwoTeacherDataset(Dataset):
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
        contour = (contour - self.contour_mean) / self.contour_std

        ssl = np.asarray(self.ssl[j], dtype=np.float32)
        ssl = (ssl - self.ssl_mean) / self.ssl_std

        phonoq = np.asarray(self.phonoq[j], dtype=np.float32)
        phonoq = (phonoq - self.phonoq_mean) / self.phonoq_std

        y = int(self.y[j])

        return (
            torch.from_numpy(contour.astype(np.float32)),
            torch.from_numpy(ssl.astype(np.float32)),
            torch.from_numpy(phonoq.astype(np.float32)),
            torch.tensor(y, dtype=torch.long),
        )


class WeightedTwoTeacherModel(nn.Module):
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
    ):
        super().__init__()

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

        self.contour_embed = nn.Sequential(
            nn.Linear(enc_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        self.ssl_embed = nn.Sequential(
            nn.Linear(ssl_dim, audio_proj),
            nn.LayerNorm(audio_proj),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(audio_proj, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        self.phonoq_embed = nn.Sequential(
            nn.Linear(phonoq_dim, audio_proj),
            nn.LayerNorm(audio_proj),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(audio_proj, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, contour, ssl, phonoq):
        x = self.contour_in(contour)
        hseq, _ = self.lstm(x)
        h = hseq[:, hseq.shape[1] // 2, :]

        logits = self.classifier(h)

        z_contour = F.normalize(self.contour_embed(h), dim=-1)
        z_ssl = F.normalize(self.ssl_embed(ssl), dim=-1)
        z_phonoq = F.normalize(self.phonoq_embed(phonoq), dim=-1)

        return logits, z_contour, z_ssl, z_phonoq


def info_nce(z1, z2, temperature: float):
    logits = z1 @ z2.T / temperature
    labels = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (
        F.cross_entropy(logits, labels)
        + F.cross_entropy(logits.T, labels)
    )


def make_class_weights(train_data, n_classes: int, mode: str):
    if mode == "none":
        return None

    y = train_data["y"]
    keep = train_data["keep"]
    counts = np.bincount(y[keep], minlength=n_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)

    if mode == "sqrt_inv":
        w = 1.0 / np.sqrt(counts)
    elif mode == "inverse_freq":
        w = 1.0 / counts
    else:
        raise ValueError(f"Unsupported class_weight={mode}")

    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, device, ce_loss_fn, contrast_weight, ssl_weight, temperature, max_batches: int = 0):
    model.eval()

    y_true = []
    y_pred = []

    total_loss = 0.0
    total_ce = 0.0
    total_ssl = 0.0
    total_phonoq = 0.0
    total_contrast = 0.0
    n_batches = 0

    for contour, ssl, phonoq, y in loader:
        contour = contour.to(device)
        ssl = ssl.to(device)
        phonoq = phonoq.to(device)
        y = y.to(device)

        logits, z_contour, z_ssl, z_phonoq = model(contour, ssl, phonoq)

        ce = ce_loss_fn(logits, y)
        loss_ssl = info_nce(z_contour, z_ssl, temperature)
        loss_phonoq = info_nce(z_contour, z_phonoq, temperature)
        contrast = ssl_weight * loss_ssl + (1.0 - ssl_weight) * loss_phonoq
        loss = ce + contrast_weight * contrast

        pred = logits.argmax(dim=-1)

        y_true.extend(y.detach().cpu().numpy().tolist())
        y_pred.extend(pred.detach().cpu().numpy().tolist())

        total_loss += float(loss.detach().cpu())
        total_ce += float(ce.detach().cpu())
        total_ssl += float(loss_ssl.detach().cpu())
        total_phonoq += float(loss_phonoq.detach().cpu())
        total_contrast += float(contrast.detach().cpu())
        n_batches += 1
        if max_batches and n_batches >= max_batches:
            break

    return {
        "loss": total_loss / max(n_batches, 1),
        "ce": total_ce / max(n_batches, 1),
        "ssl_contrast": total_ssl / max(n_batches, 1),
        "phonoq_contrast": total_phonoq / max(n_batches, 1),
        "weighted_contrast": total_contrast / max(n_batches, 1),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "acc": accuracy_score(y_true, y_pred),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def strip_arrays(metrics):
    return {k: v for k, v in metrics.items() if k not in {"y_true", "y_pred"}}


def save_frame_predictions(run_dir: Path, args, test_split: dict, y_true: np.ndarray, y_pred: np.ndarray, n_classes: int):
    """Write kept test frames in dataset order, joined to meta.csv.gz.

    The published PhonoQ path does not call this. Predictions are the contour
    classifier only; teacher tensors are not model inputs at inference.
    """
    idx = np.asarray(test_split["idx"])
    if args.limit_batches:
        idx = idx[: len(y_true)]
    if len(idx) != len(y_true) or len(y_true) != len(y_pred):
        raise RuntimeError(
            f"Prediction length {len(y_true)} does not match kept test frames {len(idx)}."
        )

    meta_path = Path("outputs/final_v2/features") / args.protocol / "test" / "meta.csv.gz"
    meta = pd.read_csv(meta_path)
    feat_rows = int(test_split["contour"].shape[0])
    if len(meta) != feat_rows:
        raise RuntimeError(f"{meta_path} has {len(meta)} rows, features have {feat_rows}.")

    labels = test_split["labels"] or [str(i) for i in range(n_classes)]
    taken = meta.iloc[idx].reset_index(drop=True)
    out = pd.DataFrame(
        {
            "protocol": args.protocol,
            "target": args.target,
            "seed": args.seed,
            "ssl_teacher": args.ssl_teacher,
            "second_teacher": args.second_teacher,
            "ssl_weight": args.ssl_weight,
            "second_weight": 1.0 - args.ssl_weight,
            "frame_index": idx.astype(np.int64),
            "row_id": taken["row_id"].astype(str).to_numpy(),
            "speaker_id": taken["speaker_id"].astype(str).to_numpy(),
            "utterance_id": taken["utterance_id"].astype(str).to_numpy(),
            "task_name": taken["task_name"].astype(str).to_numpy(),
            "contour_frame_idx": taken["contour_frame_idx"].to_numpy(),
            "time_sec": taken["time_sec"].to_numpy(),
            "phone": taken["phone"].astype(str).to_numpy(),
            "y_true": y_true.astype(np.int64),
            "y_pred": y_pred.astype(np.int64),
            "label_true": [labels[int(i)] for i in y_true],
            "label_pred": [labels[int(i)] for i in y_pred],
        }
    )
    path = run_dir / "test_frame_predictions.csv.gz"
    out.to_csv(path, index=False, compression="gzip")
    print(f"Saved frame predictions: {path} ({len(out)} rows)")


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--protocol", required=True, choices=["unseen_speech", "unseen_speaker"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--ssl_teacher", required=True, choices=sorted(SSL_FEATURES.keys()))
    ap.add_argument("--ssl_weight", type=float, required=True)
    ap.add_argument(
        "--second_teacher",
        default="phonoq",
        choices=sorted(SECOND_FEATURES.keys()),
        help="Second contrastive teacher. Default phonoq keeps the published Table II setup.",
    )
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument(
        "--limit_batches",
        type=int,
        default=0,
        help="Stop train and eval after this many batches. 0 runs the full split. For smoke tests only.",
    )

    ap.add_argument("--out_root", default="outputs/final_v2/runs_weighted_two_teacher_contrastive")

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

    assert 0.0 <= args.ssl_weight <= 1.0
    if args.second_teacher == args.ssl_teacher:
        raise SystemExit(
            f"second_teacher={args.second_teacher} is the same model as ssl_teacher. "
            "Pick two different teachers."
        )
    if args.second_teacher != "phonoq" and Path(args.out_root).resolve() == PUBLISHED_OUT_ROOT.resolve():
        raise SystemExit(
            "Refusing to write a non-PhonoQ second teacher into "
            f"{PUBLISHED_OUT_ROOT}. Pass a separate --out_root."
        )

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    second_weight = 1.0 - args.ssl_weight
    # Published tags and system names stay exactly weighted_{ssl}_phonoq.
    if args.second_teacher == "phonoq":
        system_name = f"weighted_{args.ssl_teacher}_phonoq"
    else:
        system_name = f"weighted_{args.ssl_teacher}_{args.second_teacher}"

    param_tag = (
        f"{system_name}"
        f"_sslw{args.ssl_weight}"
        f"_cws{args.class_weight}"
        f"_cl{args.contrast_weight}"
        f"_temp{args.temperature}"
        f"_cproj{args.contour_proj}"
        f"_aproj{args.audio_proj}"
        f"_hid{args.hidden_dim}"
        f"_emb{args.embed_dim}"
        f"_dp{args.dropout}"
        f"_lr{args.lr}"
    )

    run_dir = Path(args.out_root) / param_tag / f"{args.protocol}_{args.target}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Weighted two-teacher contrastive learning")
    print(f"Protocol:      {args.protocol}")
    print(f"Target:        {args.target}")
    print(f"SSL teacher:   {args.ssl_teacher}")
    print(f"SSL weight α:  {args.ssl_weight}")
    if args.second_teacher == "phonoq":
        print(f"PhonoQ weight: {second_weight}")
    else:
        print(f"Second teacher: {args.second_teacher}")
        print(f"Second weight:  {second_weight}")
    print(f"Seed:          {args.seed}")
    print(f"Run dir:       {run_dir}")
    print(f"Device:        {device}")
    print("=" * 80)

    split_data = {
        split: load_split(args.protocol, split, args.target, args.ssl_teacher, args.second_teacher)
        for split in ["train", "dev", "test"]
    }

    n_classes = infer_n_classes(args.protocol, args.target, split_data)

    train = split_data["train"]

    contour_mean, contour_std = compute_mean_std(train["contour"], train["idx"], is_contour=True)
    ssl_mean, ssl_std = compute_mean_std(train["ssl"], train["idx"], is_contour=False)
    phonoq_mean, phonoq_std = compute_mean_std(train["phonoq"], train["idx"], is_contour=False)

    datasets = {
        split: WeightedTwoTeacherDataset(
            split_data[split],
            contour_mean,
            contour_std,
            ssl_mean,
            ssl_std,
            phonoq_mean,
            phonoq_std,
        )
        for split in ["train", "dev", "test"]
    }

    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
        ),
        "dev": DataLoader(
            datasets["dev"],
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        ),
    }

    contour_dim = int(train["contour"].shape[-1])
    ssl_dim = int(train["ssl"].shape[-1])
    phonoq_dim = int(train["phonoq"].shape[-1])

    print(f"Classes: {n_classes}")
    print(f"Train/dev/test: {len(datasets['train'])} / {len(datasets['dev'])} / {len(datasets['test'])}")
    if args.second_teacher == "phonoq":
        print(f"Dims: contour={contour_dim}, ssl={ssl_dim}, phonoq={phonoq_dim}")
    else:
        print(
            f"Dims: contour={contour_dim}, ssl={ssl_dim}, "
            f"{args.second_teacher}={phonoq_dim}"
        )

    model = WeightedTwoTeacherModel(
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
    ).to(device)

    second_in = int(model.phonoq_embed[0].in_features)
    if second_in != phonoq_dim:
        raise RuntimeError(
            f"Second-teacher projection expects {second_in} dims, "
            f"but {args.second_teacher} features have {phonoq_dim}."
        )

    class_weights = make_class_weights(train, n_classes, args.class_weight)
    if class_weights is not None:
        class_weights = class_weights.to(device)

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
        total_ssl = 0.0
        total_phonoq = 0.0
        total_contrast = 0.0
        n_batches = 0

        pbar = tqdm(loaders["train"], desc=f"Epoch {epoch:02d} train", dynamic_ncols=True)

        for contour, ssl, phonoq, y in pbar:
            contour = contour.to(device)
            ssl = ssl.to(device)
            phonoq = phonoq.to(device)
            y = y.to(device)

            opt.zero_grad(set_to_none=True)

            logits, z_contour, z_ssl, z_phonoq = model(contour, ssl, phonoq)

            ce = ce_loss_fn(logits, y)
            loss_ssl = info_nce(z_contour, z_ssl, args.temperature)
            loss_phonoq = info_nce(z_contour, z_phonoq, args.temperature)

            contrast = args.ssl_weight * loss_ssl + (1.0 - args.ssl_weight) * loss_phonoq
            loss = ce + args.contrast_weight * contrast

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            total_loss += float(loss.detach().cpu())
            total_ce += float(ce.detach().cpu())
            total_ssl += float(loss_ssl.detach().cpu())
            total_phonoq += float(loss_phonoq.detach().cpu())
            total_contrast += float(contrast.detach().cpu())
            n_batches += 1

            pbar.set_postfix(
                loss=total_loss / n_batches,
                ce=total_ce / n_batches,
                ssl=total_ssl / n_batches,
                pq=total_phonoq / n_batches,
            )
            if args.limit_batches and n_batches >= args.limit_batches:
                break

        dev_metrics = evaluate(
            model,
            loaders["dev"],
            device,
            ce_loss_fn,
            args.contrast_weight,
            args.ssl_weight,
            args.temperature,
            args.limit_batches,
        )

        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(n_batches, 1),
            "train_ce": total_ce / max(n_batches, 1),
            "train_ssl_contrast": total_ssl / max(n_batches, 1),
            "train_phonoq_contrast": total_phonoq / max(n_batches, 1),
            "train_weighted_contrast": total_contrast / max(n_batches, 1),
            **{f"dev_{k}": v for k, v in strip_arrays(dev_metrics).items()},
        }
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        print(
            f"Epoch {epoch:02d} "
            f"train_loss={row['train_loss']:.4f} "
            f"dev_macro_f1={dev_metrics['macro_f1']:.4f}"
        )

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

    dev_metrics = evaluate(
        model,
        loaders["dev"],
        device,
        ce_loss_fn,
        args.contrast_weight,
        args.ssl_weight,
        args.temperature,
        args.limit_batches,
    )
    test_metrics = evaluate(
        model,
        loaders["test"],
        device,
        ce_loss_fn,
        args.contrast_weight,
        args.ssl_weight,
        args.temperature,
        args.limit_batches,
    )

    metrics = {
        "protocol": args.protocol,
        "protocol_display": display_protocol(args.protocol),
        "target": args.target,
        "system": system_name,
        "ssl_teacher": args.ssl_teacher,
        "ssl_weight": args.ssl_weight,
        "phonoq_weight": second_weight if args.second_teacher == "phonoq" else None,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "dev": strip_arrays(dev_metrics),
        "test": strip_arrays(test_metrics),
        "args": vars(args),
        "dev_macro_f1": dev_metrics["macro_f1"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_acc": test_metrics["acc"],
        "test_weighted_f1": test_metrics["weighted_f1"],
        "test_ssl_contrast": test_metrics["ssl_contrast"],
        "test_phonoq_contrast": test_metrics["phonoq_contrast"],
        "test_weighted_contrast": test_metrics["weighted_contrast"],
    }
    if args.second_teacher != "phonoq":
        metrics["second_teacher"] = args.second_teacher
        metrics["second_weight"] = second_weight

    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    y_true = np.asarray(test_metrics["y_true"])
    y_pred = np.asarray(test_metrics["y_pred"])

    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    pd.DataFrame(cm).to_csv(run_dir / "test_confusion_matrix.csv", index=False)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(n_classes)),
        zero_division=0,
    )
    (run_dir / "test_classification_report.txt").write_text(report)

    if args.second_teacher != "phonoq":
        save_frame_predictions(
            run_dir,
            args,
            split_data["test"],
            y_true,
            y_pred,
            n_classes,
        )

    print("\nFinal metrics:")
    print(json.dumps({k: v for k, v in metrics.items() if k not in {"args", "dev", "test"}}, indent=2))


if __name__ == "__main__":
    main()
