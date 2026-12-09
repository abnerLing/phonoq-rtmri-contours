#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_TO_COL = {
    "stop": "manner_p_stop",
    "rhotic": "manner_p_rhotic",
    "voiced": "voice_p_voiced",
    "voiceless": "voice_p_voiceless",
    "affricate": "manner_p_affricate",
    "alveolar": "place_p_alveolar",
    "postalveolar": "place_p_postalveolar",
    "nasal": "manner_p_nasal",
    "labial": "place_p_labial",
}

EXAMPLES = {
    "water": {
        "selected_csv": "outputs/figures/phonoq_true_examples/textgrid_vs_phonoq_true_three_pairs_selected.csv",
        "features": ["stop", "rhotic", "voiced", "voiceless"],
    },
    "take": {
        "selected_csv": "outputs/figures/phonoq_true_examples/textgrid_vs_phonoq_true_three_pairs_selected.csv",
        "features": ["stop", "rhotic", "voiced", "voiceless"],
    },
    "tree": {
        "selected_csv": "outputs/figures/phonoq_true_examples/textgrid_vs_phonoq_true_three_pairs_selected.csv",
        "features": ["stop", "affricate", "alveolar", "postalveolar"],
    },
    "stars": {
        "selected_csv": "outputs/figures/phonoq_true_examples/textgrid_vs_phonoq_true_three_pairs_selected.csv",
        "features": ["stop", "affricate", "alveolar", "postalveolar"],
    },
    "rainbow": {
        "selected_csv": "outputs/figures/phonoq_true_examples/nasal_assimilation_selected.csv",
        "features": ["nasal", "alveolar", "labial"],
    },
    "stain": {
        "selected_csv": "outputs/figures/phonoq_true_examples/nasal_assimilation_selected.csv",
        "features": ["nasal", "alveolar", "labial"],
    },
}


def unquote_praat(s: str) -> str:
    s = s.strip()
    if s.startswith('"') and s.endswith('"'):
        s = s[1:-1]
    return s.replace('""', '"')


def parse_long_textgrid(path: Path):
    txt = path.read_text(errors="replace")
    items = re.split(r"\n\s*item \[\d+\]:", txt)
    tiers = []

    for item in items[1:]:
        m_name = re.search(r'name\s*=\s*"([^"]*)"', item)
        if not m_name:
            continue

        tier_name = m_name.group(1)
        intervals = []

        chunks = re.split(r"\n\s*intervals \[\d+\]:", item)
        for ch in chunks[1:]:
            m_xmin = re.search(r"xmin\s*=\s*([0-9.eE+-]+)", ch)
            m_xmax = re.search(r"xmax\s*=\s*([0-9.eE+-]+)", ch)
            m_text = re.search(r'text\s*=\s*("(?:[^"]|"")*")', ch)

            if m_xmin and m_xmax and m_text:
                intervals.append(
                    (
                        float(m_xmin.group(1)),
                        float(m_xmax.group(1)),
                        unquote_praat(m_text.group(1)),
                    )
                )

        tiers.append({"tier_name": tier_name, "intervals": intervals})

    return tiers


def norm_phone(x: str) -> str:
    x = str(x).strip().upper()
    x = re.sub(r"[0123456789]+$", "", x)
    return x


def choose_phone_tier(tiers):
    preferred = [r"^phone$", r"^phones$", r"phoneme", r"phone", r"segment", r"seg"]
    avoid = [r"word", r"orth", r"trans", r"sentence", r"prompt", r"text"]

    candidates = []

    for tier in tiers:
        name = tier["tier_name"].lower()
        if any(re.search(p, name) for p in avoid):
            continue

        labels = [norm_phone(t) for _, _, t in tier["intervals"] if str(t).strip()]
        nonempty = len(labels)
        shortish = sum(1 for t in labels if 1 <= len(t) <= 4)

        if any(re.search(p, name) for p in preferred):
            candidates.append((2, nonempty, shortish, tier))
        elif nonempty > 0 and shortish / max(nonempty, 1) > 0.7:
            candidates.append((1, nonempty, shortish, tier))

    if not candidates:
        raise RuntimeError("Could not find phone tier.")

    candidates.sort(key=lambda x: (x[0], x[2], x[1]), reverse=True)
    return candidates[0][3]


def frames_in_interval(utt_post, start, end):
    sub = utt_post[(utt_post["time_sec"] >= start) & (utt_post["time_sec"] < end)].copy()

    if sub.empty:
        sub = utt_post[
            (utt_post["time_sec"] >= start - 0.010)
            & (utt_post["time_sec"] <= end + 0.010)
        ].copy()

    return sub


def get_selected_row(example_key):
    cfg = EXAMPLES[example_key]
    df = pd.read_csv(cfg["selected_csv"])

    if "example" in df.columns:
        sub = df[df["example"] == example_key].copy()
    else:
        sub = df[df["word_norm"].str.lower() == example_key].copy()

    if sub.empty:
        raise RuntimeError(f"No selected row found for {example_key} in {cfg['selected_csv']}")

    return sub.iloc[0].to_dict()


def export_example(example_key, post_by_utt):
    cfg = EXAMPLES[example_key]
    row = get_selected_row(example_key)

    utt = row["utterance_id"]
    tg_path = Path(row["textgrid_path"])
    word_start = float(row["word_start"])
    word_end = float(row["word_end"])
    target_start = float(row["target_start"])
    target_end = float(row["target_end"])

    utt_post = post_by_utt[utt]

    tiers = parse_long_textgrid(tg_path)
    phone_tier = choose_phone_tier(tiers)

    phone_intervals = []
    for start, end, phone in phone_tier["intervals"]:
        if not str(phone).strip():
            continue
        if start >= word_start - 1e-4 and end <= word_end + 1e-4:
            phone_intervals.append((start, end, norm_phone(phone)))

    out = []

    for start, end, phone in phone_intervals:
        sub = frames_in_interval(utt_post, start, end)

        vals = {}
        for feat in cfg["features"]:
            col = FEATURE_TO_COL[feat]
            vals[feat] = float(sub[col].mean()) if len(sub) else np.nan

        out.append(
            {
                "example": example_key,
                "phone": phone,
                "start_abs": start,
                "end_abs": end,
                "start_rel": start - word_start,
                "end_rel": end - word_start,
                "is_target": abs(start - target_start) < 1e-4 and abs(end - target_end) < 1e-4,
                "n_frames": len(sub),
                **vals,
            }
        )

    return row, out


def print_python_block(example_key, intervals):
    print()
    print("#" + "-" * 79)
    print(f"# {example_key}")
    print("#" + "-" * 79)
    print(f"{example_key}_phone_values = [")

    for r in intervals:
        feat_vals = {
            k: r[k]
            for k in EXAMPLES[example_key]["features"]
            if k in r and not pd.isna(r[k])
        }

        feat_str = ", ".join(f'"{k}": {v:.6f}' for k, v in feat_vals.items())

        print(
            f'    ("{r["phone"]}", {r["start_rel"]:.4f}, {r["end_rel"]:.4f}, '
            f'{{{feat_str}}}),  # frames={r["n_frames"]}, target={r["is_target"]}'
        )

    print("]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posterior_csv", default="outputs/native50_phonoq_true/native50_phonoq_posteriors.csv")
    ap.add_argument("--out_csv", default="outputs/figures/phonoq_true_examples/selected_phone_posterior_values.csv")
    args = ap.parse_args()

    post = pd.read_csv(args.posterior_csv)
    post_by_utt = {
        utt: sub.sort_values("time_sec").copy()
        for utt, sub in post.groupby("utterance_id")
    }

    all_rows = []

    for example_key in EXAMPLES:
        selected_row, intervals = export_example(example_key, post_by_utt)
        all_rows.extend(intervals)
        print_python_block(example_key, intervals)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)

    print()
    print("Saved:", out_csv)


if __name__ == "__main__":
    main()
