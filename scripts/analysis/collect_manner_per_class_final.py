from pathlib import Path
import re
import pandas as pd

ARCH_BASE = Path("outputs/final_v2/runs_contrastive_arch_sweep/dp0.2")
WEIGHTED_BASE = Path("outputs/final_v2/runs_weighted_two_teacher_contrastive")

PARAM_NONE = "contour_only_contrast_cwsqrt_inv_cl0.0_temp0.07_modeinstance_cproj256_aproj512_hid256_emb128_lr0.001"
PARAM_SINGLE = "contour_only_contrast_cwsqrt_inv_cl0.3_temp0.07_modeinstance_cproj256_aproj512_hid256_emb128_lr0.001"

PARAM_WAVLM_PHONOQ = "weighted_wavlm_phonoq_sslw0.75_cwssqrt_inv_cl0.3_temp0.07_cproj256_aproj512_hid256_emb128_dp0.2_lr0.001"
PARAM_HUBERT_PHONOQ = "weighted_hubert_phonoq_sslw0.5_cwssqrt_inv_cl0.3_temp0.07_cproj256_aproj512_hid256_emb128_dp0.2_lr0.001"

protocols = ["unseen_speech", "unseen_speaker"]
seeds = [1234, 2345, 3456]

systems = {
    "CE-only": {
        "base": ARCH_BASE,
        "param": PARAM_NONE,
        "run_name": lambda protocol, seed: f"{protocol}_phone_manner_teacher_none_seed{seed}",
    },
    "HuBERT": {
        "base": ARCH_BASE,
        "param": PARAM_SINGLE,
        "run_name": lambda protocol, seed: f"{protocol}_phone_manner_teacher_hubert_seed{seed}",
    },
    "PhonoQ": {
        "base": ARCH_BASE,
        "param": PARAM_SINGLE,
        "run_name": lambda protocol, seed: f"{protocol}_phone_manner_teacher_phonoq_seed{seed}",
    },
    "WavLM": {
        "base": ARCH_BASE,
        "param": PARAM_SINGLE,
        "run_name": lambda protocol, seed: f"{protocol}_phone_manner_teacher_wavlm_seed{seed}",
    },
    "HuBERT+PhonoQ": {
        "base": WEIGHTED_BASE,
        "param": PARAM_HUBERT_PHONOQ,
        "run_name": lambda protocol, seed: f"{protocol}_phone_manner_seed{seed}",
    },
    "WavLM+PhonoQ": {
        "base": WEIGHTED_BASE,
        "param": PARAM_WAVLM_PHONOQ,
        "run_name": lambda protocol, seed: f"{protocol}_phone_manner_seed{seed}",
    },
}

def parse_classification_report(path: Path):
    rows = []
    txt = path.read_text()

    for line in txt.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(("precision", "accuracy", "macro avg", "weighted avg")):
            continue

        parts = re.split(r"\s+", line)
        if len(parts) < 5:
            continue

        try:
            label = " ".join(parts[:-4])
            precision = float(parts[-4])
            recall = float(parts[-3])
            f1 = float(parts[-2])
            support = int(float(parts[-1]))
        except ValueError:
            continue

        rows.append({
            "class": label,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        })

    return rows

all_rows = []
missing = []

for protocol in protocols:
    for system, cfg in systems.items():
        for seed in seeds:
            path = (
                cfg["base"]
                / cfg["param"]
                / cfg["run_name"](protocol, seed)
                / "test_classification_report.txt"
            )

            if not path.exists():
                missing.append(str(path))
                continue

            for r in parse_classification_report(path):
                r.update({
                    "protocol": protocol,
                    "system": system,
                    "seed": seed,
                    "path": str(path),
                })
                all_rows.append(r)

if missing:
    print("\nMISSING FILES:")
    for p in missing:
        print(p)
    raise SystemExit("\nSome files are missing. Fix paths before using the results.")

df = pd.DataFrame(all_rows)

out_dir = Path("outputs/final_v2/analysis")
out_dir.mkdir(parents=True, exist_ok=True)

raw_path = out_dir / "manner_per_class_final_raw.csv"
df.to_csv(raw_path, index=False)

summary = (
    df.groupby(["protocol", "system", "class"], as_index=False)
      .agg(
          f1_mean=("f1", "mean"),
          f1_std=("f1", "std"),
          precision_mean=("precision", "mean"),
          recall_mean=("recall", "mean"),
          support_mean=("support", "mean"),
          n_seeds=("seed", "nunique"),
      )
)

# Also save percentage-scale values for paper tables.
summary["f1_mean_pct"] = summary["f1_mean"] * 100.0
summary["f1_std_pct"] = summary["f1_std"] * 100.0

summary_path = out_dir / "manner_per_class_final_mean_std.csv"
summary.to_csv(summary_path, index=False)

pivot = summary.copy()
pivot["value"] = pivot.apply(
    lambda r: f"{r['f1_mean_pct']:.1f} ± {r['f1_std_pct']:.1f}",
    axis=1,
)

pivot = pivot.pivot_table(
    index=["protocol", "class"],
    columns="system",
    values="value",
    aggfunc="first",
).reset_index()

ordered_cols = [
    "protocol", "class",
    "CE-only", "HuBERT", "PhonoQ", "WavLM",
    "HuBERT+PhonoQ", "WavLM+PhonoQ",
]
pivot = pivot[[c for c in ordered_cols if c in pivot.columns]]

pivot_path = out_dir / "manner_per_class_final_pivot.csv"
pivot.to_csv(pivot_path, index=False)

print("Saved:", raw_path)
print("Saved:", summary_path)
print("Saved:", pivot_path)
print()
print(pivot.to_string(index=False))
