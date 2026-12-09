#!/usr/bin/env python3
from pathlib import Path
import numpy as np

ROOT = Path("outputs/final_v2/features")
PROTOCOLS = ["unseen_speech", "unseen_speaker"]
SPLITS = ["train", "dev", "test"]

COMBOS = {
    "phonoq_embed_logits": ["phonoq_embed", "phonoq_logits"],
    "phonoq_embed_probs": ["phonoq_embed", "phonoq_probs"],
}

for protocol in PROTOCOLS:
    for split in SPLITS:
        d = ROOT / protocol / split
        print(f"\n{protocol} / {split}")

        for out_name, parts in COMBOS.items():
            arrays = []
            missing = []

            for part in parts:
                p = d / f"{part}.npy"
                if not p.exists():
                    missing.append(str(p))
                else:
                    arrays.append(np.load(p))

            if missing:
                print(f"  skip {out_name}: missing {missing}")
                continue

            n = arrays[0].shape[0]
            for part, arr in zip(parts, arrays):
                if arr.shape[0] != n:
                    raise ValueError(
                        f"row mismatch {protocol}/{split}/{out_name}: "
                        f"{part} has {arr.shape[0]}, expected {n}"
                    )

            x = np.concatenate([a.astype(np.float32) for a in arrays], axis=1)
            out = d / f"{out_name}.npy"
            np.save(out, x)
            print(f"  wrote {out.name}: {x.shape} {x.dtype}")
