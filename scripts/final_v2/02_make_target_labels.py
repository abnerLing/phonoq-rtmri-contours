#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


PHONEMES = [
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH",
    "EH", "ER", "EY",
    "F", "G", "HH",
    "IH", "IY",
    "JH", "K", "L", "M", "N", "NG",
    "OW", "OY",
    "P", "R", "S", "SH", "T", "TH",
    "UH", "UW",
    "V", "W", "Y", "Z", "ZH",
]

PHONE_MANNER = {
    "P": "stop", "B": "stop", "T": "stop", "D": "stop", "K": "stop", "G": "stop",
    "CH": "affricate", "JH": "affricate",
    "F": "fricative", "V": "fricative", "TH": "fricative", "DH": "fricative",
    "S": "fricative", "Z": "fricative", "SH": "fricative", "ZH": "fricative", "HH": "fricative",
    "M": "nasal", "N": "nasal", "NG": "nasal",
    "L": "lateral",
    "R": "rhotic",
    "W": "glide", "Y": "glide",
    "AA": "vowel", "AE": "vowel", "AH": "vowel", "AO": "vowel",
    "AW": "vowel", "AY": "vowel", "EH": "vowel", "ER": "vowel",
    "EY": "vowel", "IH": "vowel", "IY": "vowel", "OW": "vowel",
    "OY": "vowel", "UH": "vowel", "UW": "vowel",
}

PHONE_CONS_PLACE = {
    "P": "bilabial", "B": "bilabial", "M": "bilabial",
    "F": "labiodental", "V": "labiodental",
    "TH": "dental", "DH": "dental",
    "T": "alveolar", "D": "alveolar", "S": "alveolar", "Z": "alveolar",
    "N": "alveolar", "L": "alveolar", "R": "alveolar",
    "CH": "postalveolar", "JH": "postalveolar", "SH": "postalveolar", "ZH": "postalveolar",
    "Y": "palatal",
    "K": "velar", "G": "velar", "NG": "velar",
    "W": "labiovelar",
    "HH": "glottal",
}

PHONE_CONS_VOICE = {
    "P": "voiceless", "T": "voiceless", "K": "voiceless",
    "CH": "voiceless",
    "F": "voiceless", "TH": "voiceless", "S": "voiceless", "SH": "voiceless", "HH": "voiceless",

    "B": "voiced", "D": "voiced", "G": "voiced",
    "JH": "voiced",
    "V": "voiced", "DH": "voiced", "Z": "voiced", "ZH": "voiced",
    "M": "voiced", "N": "voiced", "NG": "voiced",
    "L": "voiced", "R": "voiced", "W": "voiced", "Y": "voiced",
}

VOWEL_HEIGHT = {
    "IY": "high", "IH": "high", "UH": "high", "UW": "high",
    "EY": "mid", "EH": "mid", "ER": "mid", "AH": "mid", "AO": "mid", "OW": "mid", "OY": "mid",
    "AE": "low", "AA": "low", "AW": "low", "AY": "low",
}

VOWEL_BACKNESS = {
    "IY": "front", "IH": "front", "EY": "front", "EH": "front", "AE": "front", "AY": "front",
    "ER": "central", "AH": "central",
    "AA": "back", "AO": "back", "AW": "back", "OW": "back", "OY": "back", "UH": "back", "UW": "back",
}

TARGETS = {
    "phonemes": (dict((p, p) for p in PHONEMES), PHONEMES),
    "phone_manner": (
        PHONE_MANNER,
        ["stop", "affricate", "fricative", "nasal", "lateral", "rhotic", "glide", "vowel"],
    ),
    "phone_cons_place": (
        PHONE_CONS_PLACE,
        ["bilabial", "labiodental", "dental", "alveolar", "postalveolar", "palatal", "velar", "labiovelar", "glottal"],
    ),
    "phone_cons_voice": (
        PHONE_CONS_VOICE,
        ["voiceless", "voiced"],
    ),
    "vowel_height": (
        VOWEL_HEIGHT,
        ["high", "mid", "low"],
    ),
    "vowel_backness": (
        VOWEL_BACKNESS,
        ["front", "central", "back"],
    ),
}


PHONE_COL_CANDIDATES = [
    "phone", "phoneme", "arpabet", "label", "phone_label", "textgrid_phone", "interval_label"
]


def normalize_phone(x) -> str:
    s = str(x).strip().upper()
    s = re.sub(r"[012]$", "", s)
    s = s.replace(" ", "")
    if s == "H":
        s = "HH"
    return s


def find_phone_col(df: pd.DataFrame) -> str:
    for c in PHONE_COL_CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError(
        "Could not find phone column. Available columns:\n"
        + "\n".join(map(str, df.columns))
    )


def make_target(meta: pd.DataFrame, target: str, phone_col: str):
    mapping, labels = TARGETS[target]
    label_to_idx = {lab: i for i, lab in enumerate(labels)}

    phones = meta[phone_col].map(normalize_phone).astype(str)
    y = np.full(len(meta), -1, dtype=np.int64)
    keep = np.zeros(len(meta), dtype=bool)

    mapped_labels = []
    for i, ph in enumerate(phones):
        lab = mapping.get(ph)
        if lab is None:
            continue
        y[i] = label_to_idx[lab]
        keep[i] = True
        mapped_labels.append(lab)

    return y, keep, labels, phones


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_root", default="outputs/final_v2/features")
    ap.add_argument("--out_root", default="outputs/final_v2/targets")
    ap.add_argument("--protocols", nargs="+", default=["unseen_speech", "unseen_speaker"])
    ap.add_argument("--targets", nargs="+", default=list(TARGETS.keys()))
    args = ap.parse_args()

    features_root = Path(args.features_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for protocol in args.protocols:
        for split in ["train", "dev", "test"]:
            meta_path = features_root / protocol / split / "meta.csv.gz"
            meta = pd.read_csv(meta_path, low_memory=False)
            phone_col = find_phone_col(meta)

            print("\n" + "=" * 80)
            print(f"{protocol} / {split}")
            print(f"meta: {meta.shape}")
            print(f"phone_col: {phone_col}")

            for target in args.targets:
                y, keep, labels, phones = make_target(meta, target, phone_col)

                out_dir = out_root / protocol / split
                out_dir.mkdir(parents=True, exist_ok=True)

                np.save(out_dir / f"{target}_y.npy", y)
                np.save(out_dir / f"{target}_keep.npy", keep)
                (out_dir / f"{target}_labels.json").write_text(json.dumps(labels, indent=2))

                counts = np.bincount(y[keep], minlength=len(labels)) if keep.any() else np.zeros(len(labels), dtype=int)

                print(f"\n{target}: kept {int(keep.sum()):,}/{len(meta):,}")
                for lab, c in zip(labels, counts):
                    print(f"  {lab:14s} {int(c):8d}")

                unknown = phones[~keep].value_counts().head(20)
                if len(unknown):
                    print("  dropped top:", dict(unknown))

                for lab, c in zip(labels, counts):
                    summary_rows.append({
                        "protocol": protocol,
                        "split": split,
                        "target": target,
                        "label": lab,
                        "count": int(c),
                        "kept_total": int(keep.sum()),
                        "n_rows": int(len(meta)),
                    })

    summary = pd.DataFrame(summary_rows)
    summary_path = out_root / "target_counts.csv"
    summary.to_csv(summary_path, index=False)
    print("\nSaved:", summary_path)


if __name__ == "__main__":
    main()
