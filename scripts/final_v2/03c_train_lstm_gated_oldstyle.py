#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm


def load_base():
    path = Path("scripts/final_v2/03b_train_lstm_gated_fusion.py")
    spec = importlib.util.spec_from_file_location("final_v2_03b", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class OldStyleGatedFusionModel(nn.Module):
    def __init__(
        self,
        audio1_dim: int,
        audio2_dim: int,
        n_classes: int,
        contour_dim: int = 380,
        contour_proj: int = 256,
        audio_proj: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        if hidden_dim % 2 != 0:
            raise ValueError("hidden_dim must be even because BiLSTM uses hidden_dim//2 per direction.")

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

        def audio_net(in_dim):
            return nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, audio_proj),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(audio_proj, audio_proj),
                nn.ReLU(),
            )

        self.audio1_net = audio_net(audio1_dim)
        self.audio2_net = audio_net(audio2_dim)

        self.audio_gate = nn.Sequential(
            nn.Linear(hidden_dim + audio_proj + audio_proj, audio_proj),
            nn.Sigmoid(),
        )

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim + audio_proj, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, contour, audio1, audio2):
        hc = self.contour_in(contour)
        hc, _ = self.contour_rnn(hc)
        hc = hc[:, hc.shape[1] // 2, :]

        h1 = self.audio1_net(audio1)
        h2 = self.audio2_net(audio2)

        gate = self.audio_gate(torch.cat([hc, h1, h2], dim=-1))
        ha = gate * h1 + (1.0 - gate) * h2

        h = torch.cat([hc, ha], dim=-1)
        return self.head(h)


def topk_acc(logits: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    k = min(k, logits.shape[1])
    top = np.argsort(-logits, axis=1)[:, :k]
    return float(np.mean([yy in row for yy, row in zip(y, top)]))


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
    base = load_base()

    ap = argparse.ArgumentParser()
    ap.add_argument("--features_root", default="outputs/final_v2/features")
    ap.add_argument("--targets_root", default="outputs/final_v2/targets")
    ap.add_argument("--out_root", default="outputs/final_v2/runs_lstm_gated_oldstyle_grid")
    ap.add_argument("--protocol", default="unseen_speaker", choices=["unseen_speech", "unseen_speaker"])
    ap.add_argument("--target", required=True)
    ap.add_argument(
        "--system",
        required=True,
        choices=[
            "wavlm+hubert",
            "wavlm+phonoq_embed",
            "wavlm+phonoq_embed_p50",
            "wavlm+phonoq_embed_logits",
            "wavlm+phonoq_embed_probs",
        ],
    )
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--contour_proj", type=int, default=256)
    ap.add_argument("--audio_proj", type=int, default=256)
    ap.add_argument("--hidden_dim", type=int, default=512)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--class_weight", choices=["none", "sqrt_inv"], default="none")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    base.seed_everything(args.seed)

    audio_names = base.SYSTEM_AUDIO[args.system]
    if len(audio_names) != 2:
        raise ValueError("This oldstyle grid script is intended for two-audio systems only.")

    param_tag = (
        f"oldstyle_cw{args.class_weight}"
        f"_cproj{args.contour_proj}"
        f"_aproj{args.audio_proj}"
        f"_hid{args.hidden_dim}"
        f"_lr{str(args.lr).replace('-', '_')}"
    )

    run_name = (
        f"{args.protocol}_{args.target}_oldstyle_gated_"
        f"{base.safe_system_name(args.system)}_seed{args.seed}"
    )

    out_dir = Path(args.out_root) / param_tag / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "metrics.json").exists() and not args.force:
        print(f"Already complete, skipping: {out_dir}")
        return

    feature_root = Path(args.features_root)
    target_root = Path(args.targets_root)

    labels = json.loads(
        (target_root / args.protocol / "train" / f"{args.target}_labels.json").read_text()
    )
    n_classes = len(labels)

    stats, y_train_kept = base.compute_feature_stats(
        split_dir=feature_root / args.protocol / "train",
        targets_dir=target_root / args.protocol / "train",
        target=args.target,
        audio_names=audio_names,
    )

    np.savez(out_dir / "feature_stats.npz", **stats)

    train_ds = base.FinalV2LSTMGatedDataset(
        split_dir=feature_root / args.protocol / "train",
        targets_dir=target_root / args.protocol / "train",
        target=args.target,
        audio_names=audio_names,
        stats=stats,
    )
    dev_ds = base.FinalV2LSTMGatedDataset(
        split_dir=feature_root / args.protocol / "dev",
        targets_dir=target_root / args.protocol / "dev",
        target=args.target,
        audio_names=audio_names,
        stats=stats,
    )
    test_ds = base.FinalV2LSTMGatedDataset(
        split_dir=feature_root / args.protocol / "test",
        targets_dir=target_root / args.protocol / "test",
        target=args.target,
        audio_names=audio_names,
        stats=stats,
    )

    audio1_dim = train_ds.audio[audio_names[0]].shape[1]
    audio2_dim = train_ds.audio[audio_names[1]].shape[1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = OldStyleGatedFusionModel(
        audio1_dim=audio1_dim,
        audio2_dim=audio2_dim,
        n_classes=n_classes,
        contour_dim=train_ds.contour.shape[-1],
        contour_proj=args.contour_proj,
        audio_proj=args.audio_proj,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    class_weights = base.make_class_weights(y_train_kept, n_classes, args.class_weight)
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
        "architecture": "oldstyle_projected_contour_bilstm_gated_audio",
        "audio_names": audio_names,
        "param_tag": param_tag,
        "labels": labels,
        "num_classes": n_classes,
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

        pbar = tqdm(train_loader, desc=f"epoch {epoch:02d}", dynamic_ncols=True)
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
