#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import json
import numpy as np


ROOT = Path("outputs/final_v2/features")
PROTOCOLS = ["unseen_speech", "unseen_speaker"]
SPLITS = ["train", "dev", "test"]

A_NAME = "wavlm"
B_NAME = "phonoq_embed"
OUT_NAME = "wavlm_phonoq"


def main():
    for protocol in PROTOCOLS:
        for split in SPLITS:
            d = ROOT / protocol / split
            a_path = d / f"{A_NAME}.npy"
            b_path = d / f"{B_NAME}.npy"
            out_path = d / f"{OUT_NAME}.npy"

            if not a_path.exists():
                raise FileNotFoundError(a_path)
            if not b_path.exists():
                raise FileNotFoundError(b_path)

            a = np.load(a_path, mmap_mode="r")
            b = np.load(b_path, mmap_mode="r")

            if a.shape[0] != b.shape[0]:
                raise ValueError(f"Row mismatch: {a_path} {a.shape}, {b_path} {b.shape}")

            expected_shape = (a.shape[0], a.shape[1] + b.shape[1])

            if out_path.exists():
                y = np.load(out_path, mmap_mode="r")
                if y.shape == expected_shape:
                    print(f"[skip] {out_path} already exists shape={y.shape}")
                    continue
                print(f"[replace] {out_path} wrong shape {y.shape} != {expected_shape}")
                out_path.unlink()

            print(f"[make] {out_path}")
            print(f"       {A_NAME}: {a.shape}")
            print(f"       {B_NAME}: {b.shape}")
            print(f"       out:     {expected_shape}")

            y = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=expected_shape)

            chunk = 50000
            for start in range(0, a.shape[0], chunk):
                end = min(start + chunk, a.shape[0])
                y[start:end] = np.concatenate(
                    [
                        np.asarray(a[start:end], dtype=np.float32),
                        np.asarray(b[start:end], dtype=np.float32),
                    ],
                    axis=1,
                )
            y.flush()

            manifest = {
                "output": str(out_path),
                "source_a": str(a_path),
                "source_b": str(b_path),
                "source_a_shape": list(a.shape),
                "source_b_shape": list(b.shape),
                "output_shape": list(expected_shape),
                "method": "feature concatenation along last dimension",
            }
            out_path.with_suffix(out_path.suffix + ".json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
