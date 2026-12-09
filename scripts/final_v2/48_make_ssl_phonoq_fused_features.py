#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np
from tqdm import tqdm


ROOT = Path("outputs/final_v2/features")

PROTOCOLS = ["unseen_speech", "unseen_speaker"]
SPLITS = ["train", "dev", "test"]

FUSIONS = [
    ("wavlm", "phonoq_embed", "wavlm_phonoq"),
    ("hubert", "phonoq_embed", "hubert_phonoq"),
]


def main() -> None:
    for protocol in PROTOCOLS:
        for split in SPLITS:
            d = ROOT / protocol / split
            if not d.exists():
                print(f"Missing directory, skipping: {d}")
                continue

            print(f"\n=== {protocol}/{split} ===")

            for a_name, b_name, out_name in FUSIONS:
                a_path = d / f"{a_name}.npy"
                b_path = d / f"{b_name}.npy"
                out_path = d / f"{out_name}.npy"

                if not a_path.exists():
                    print(f"Missing {a_path}, skipping")
                    continue
                if not b_path.exists():
                    print(f"Missing {b_path}, skipping")
                    continue

                if out_path.exists():
                    arr = np.load(out_path, mmap_mode="r")
                    print(f"Already exists: {out_path} shape={arr.shape}")
                    continue

                a = np.load(a_path, mmap_mode="r")
                b = np.load(b_path, mmap_mode="r")

                if len(a) != len(b):
                    raise ValueError(
                        f"Length mismatch for {protocol}/{split}: "
                        f"{a_name}={a.shape}, {b_name}={b.shape}"
                    )

                print(
                    f"Creating {out_path.name}: "
                    f"{a_name}{a.shape} + {b_name}{b.shape}"
                )

                fused = np.concatenate(
                    [
                        np.asarray(a, dtype=np.float32),
                        np.asarray(b, dtype=np.float32),
                    ],
                    axis=1,
                )

                np.save(out_path, fused)
                print(f"Saved {out_path} shape={fused.shape}")


if __name__ == "__main__":
    main()
