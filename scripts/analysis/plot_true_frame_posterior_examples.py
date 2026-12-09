#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D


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

COLORS = {
    "stop": "#1f77b4",
    "rhotic": "#9467bd",
    "voiced": "#2ca02c",
    "voiceless": "#d62728",
    "affricate": "#f28e2b",
    "postalveolar": "#111111",
    "alveolar": "#17becf",
    "labial": "#8c564b",
    "nasal": "#e377c2",
}

VOWEL_PHONES = {
    "AA", "AE", "AH", "AO", "AW", "AY",
    "EH", "ER", "EY",
    "IH", "IY",
    "OW", "OY",
    "UH", "UW",
    "AX", "IX", "UX", "AXR",
}

PLACE_FEATURES = {"alveolar", "postalveolar", "labial"}

EXAMPLES = [
    {
        "key": "water",
        "row_title": "A. Flapping",
        "panel_title": "water /ˈwɔtɚ/ → [ɾ]-like /t/",
        "selected_csv": "outputs/figures/phonoq_true_examples/textgrid_vs_phonoq_true_three_pairs_selected.csv",
        "features": ["stop", "rhotic", "voiced", "voiceless"],
        "other_scale": 0.34,
        "max_other_duration": 0.060,
        "min_target_duration": 0.050,
        "min_other_duration": 0.035,
    },
    {
        "key": "take",
        "row_title": "A. Flapping",
        "panel_title": "take /teɪk/ → clear [t]",
        "selected_csv": "outputs/figures/phonoq_true_examples/textgrid_vs_phonoq_true_three_pairs_selected.csv",
        "features": ["stop", "rhotic", "voiced", "voiceless"],
        "other_scale": 0.34,
        "max_other_duration": 0.060,
        "min_target_duration": 0.050,
        "min_other_duration": 0.035,
    },
    {
        "key": "tree",
        "row_title": "B. /tr/-affrication",
        "panel_title": "tree /tɹi/ → [tʃɹ]-like /t/",
        "selected_csv": "outputs/figures/phonoq_true_examples/textgrid_vs_phonoq_true_three_pairs_selected.csv",
        "features": ["stop", "affricate", "alveolar", "postalveolar"],
        "other_scale": 0.34,
        "max_other_duration": 0.060,
        "min_target_duration": 0.060,
        "min_other_duration": 0.040,
    },
    {
        "key": "stars",
        "row_title": "B. /tr/-affrication",
        "panel_title": "stars /stɑɹz/ → clear [t]",
        "selected_csv": "outputs/figures/phonoq_true_examples/textgrid_vs_phonoq_true_three_pairs_selected.csv",
        "features": ["stop", "affricate", "alveolar", "postalveolar"],
        "other_scale": 0.34,
        "max_other_duration": 0.060,
        "min_target_duration": 0.050,
        "min_other_duration": 0.035,
    },
    {
        "key": "rainbow",
        "row_title": "C. Nasal place assimilation",
        "panel_title": "rainbow /ˈreɪnboʊ/ → [m]-like /n/",
        "selected_csv": "outputs/figures/phonoq_true_examples/nasal_assimilation_selected.csv",
        "features": ["nasal", "alveolar", "labial"],
        "other_scale": 0.30,
        "max_other_duration": 0.055,
        "min_target_duration": 0.060,
        "min_other_duration": 0.035,
    },
    {
        "key": "stain",
        "row_title": "C. Nasal place assimilation",
        "panel_title": "stain /steɪn/ → clear [n]",
        "selected_csv": "outputs/figures/phonoq_true_examples/nasal_assimilation_selected.csv",
        "features": ["nasal", "alveolar", "labial"],
        "other_scale": 0.30,
        "max_other_duration": 0.055,
        "min_target_duration": 0.060,
        "min_other_duration": 0.035,
    },
]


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
        raise RuntimeError("Could not identify phone tier.")

    candidates.sort(key=lambda x: (x[0], x[2], x[1]), reverse=True)
    return candidates[0][3]


def get_selected_row(cfg):
    df = pd.read_csv(cfg["selected_csv"])
    key = cfg["key"]

    if "example" in df.columns:
        sub = df[df["example"].astype(str).str.lower() == key.lower()].copy()
    else:
        sub = df[df["word_norm"].astype(str).str.lower() == key.lower()].copy()

    if sub.empty:
        raise RuntimeError(f"No row found for {key} in {cfg['selected_csv']}")

    return sub.iloc[0].to_dict()


def extract_phone_intervals(row):
    tg_path = Path(row["textgrid_path"])
    word_start = float(row["word_start"])
    word_end = float(row["word_end"])

    tiers = parse_long_textgrid(tg_path)
    phone_tier = choose_phone_tier(tiers)

    intervals = []
    for start, end, phone in phone_tier["intervals"]:
        if not str(phone).strip():
            continue
        if start >= word_start - 1e-4 and end <= word_end + 1e-4:
            intervals.append(
                {
                    "phone": norm_phone(phone),
                    "start_abs": float(start),
                    "end_abs": float(end),
                    "start_rel": float(start - word_start),
                    "end_rel": float(end - word_start),
                }
            )

    if not intervals:
        raise RuntimeError(f"No phone intervals found inside word for {row['word_text']}")

    return intervals


def find_target_idx(intervals, row):
    target_start = float(row["target_start"])
    target_end = float(row["target_end"])
    target_phone = norm_phone(row["target_phone"])

    best_idx = None
    best_overlap = -1.0

    for i, itv in enumerate(intervals):
        overlap = max(
            0.0,
            min(itv["end_abs"], target_end) - max(itv["start_abs"], target_start),
        )

        phone_bonus = 1.0 if itv["phone"] == target_phone else 0.0
        score = overlap + phone_bonus * 1e-3

        if score > best_overlap:
            best_overlap = score
            best_idx = i

    if best_idx is None:
        raise RuntimeError("Could not identify target interval.")

    return best_idx


def compress_intervals(intervals, target_idx, cfg):
    display = []
    cursor = 0.0

    for idx, itv in enumerate(intervals):
        dur = itv["end_abs"] - itv["start_abs"]
        is_target = idx == target_idx

        if is_target:
            new_dur = max(dur, cfg["min_target_duration"])
        else:
            new_dur = max(
                min(dur * cfg["other_scale"], cfg["max_other_duration"]),
                cfg["min_other_duration"],
            )

        out = dict(itv)
        out["start"] = cursor
        out["end"] = cursor + new_dur
        out["is_target"] = is_target
        display.append(out)

        cursor += new_dur

    return display


def map_time_to_display(t_abs, display_intervals):
    for itv in display_intervals:
        if itv["start_abs"] <= t_abs < itv["end_abs"]:
            denom = max(itv["end_abs"] - itv["start_abs"], 1e-8)
            u = (t_abs - itv["start_abs"]) / denom
            return itv["start"] + u * (itv["end"] - itv["start"]), itv["phone"]

    last = display_intervals[-1]
    if abs(t_abs - last["end_abs"]) < 1e-6:
        return last["end"], last["phone"]

    return np.nan, None


def build_example_data(cfg, post_by_utt):
    row = get_selected_row(cfg)
    intervals = extract_phone_intervals(row)
    target_idx = find_target_idx(intervals, row)
    display_intervals = compress_intervals(intervals, target_idx, cfg)

    utt = row["utterance_id"]
    utt_post = post_by_utt[utt].sort_values("time_sec").copy()

    word_start = float(row["word_start"])
    word_end = float(row["word_end"])

    frames = utt_post[
        (utt_post["time_sec"] >= word_start)
        & (utt_post["time_sec"] <= word_end)
    ].copy()

    x_disp = []
    phones = []

    for t in frames["time_sec"].to_numpy():
        xd, ph = map_time_to_display(float(t), display_intervals)
        x_disp.append(xd)
        phones.append(ph)

    frames["x_disp"] = x_disp
    frames["phone"] = phones
    frames = frames[np.isfinite(frames["x_disp"])].copy()

    curves = {}
    for feat in cfg["features"]:
        col = FEATURE_TO_COL[feat]
        y = frames[col].astype(float).to_numpy().copy()

        if feat in PLACE_FEATURES:
            phone_arr = frames["phone"].astype(str).to_numpy()
            vowel_mask = np.array([ph in VOWEL_PHONES for ph in phone_arr])
            y[vowel_mask] = np.nan

        curves[feat] = {
            "x": frames["x_disp"].to_numpy(dtype=float),
            "y": y,
        }

    return {
        "cfg": cfg,
        "row": row,
        "display_intervals": display_intervals,
        "curves": curves,
    }


def draw_textgrid_tier(ax, display_intervals):
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_ylabel("")

    total_width = display_intervals[-1]["end"] - display_intervals[0]["start"]

    for itv in display_intervals:
        phone = itv["phone"]
        start = itv["start"]
        end = itv["end"]
        width = end - start
        width_frac = width / max(total_width, 1e-8)

        facecolor = "#ecd39b" if itv["is_target"] else "#eaeaea"

        ax.add_patch(
            Rectangle(
                (start, 0.22),
                width,
                0.56,
                facecolor=facecolor,
                edgecolor="#666666",
                linewidth=0.75,
            )
        )

        if width_frac < 0.060:
            fs = 6
        elif width_frac < 0.085:
            fs = 7
        elif width_frac < 0.115:
            fs = 8
        else:
            fs = 9

        ax.text(
            start + width / 2,
            0.50,
            phone,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight="bold" if itv["is_target"] else "normal",
            clip_on=True,
        )

    ax.set_xlim(display_intervals[0]["start"], display_intervals[-1]["end"])
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)


def draw_phone_background(ax, display_intervals):
    for i, itv in enumerate(display_intervals):
        if itv["is_target"]:
            color = "#d9ecff"
            alpha = 0.62
        else:
            color = "#f4f4f4" if i % 2 == 0 else "#ececec"
            alpha = 0.55

        ax.axvspan(itv["start"], itv["end"], color=color, alpha=alpha, zorder=0)


def plot_with_nan_breaks(ax, x, y, **kwargs):
    finite = np.isfinite(x) & np.isfinite(y)
    if not finite.any():
        return

    idx = np.where(finite)[0]
    groups = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)

    for g in groups:
        if len(g) == 1:
            ax.plot(x[g], y[g], marker="o", markersize=2.2, linestyle="none", **kwargs)
        else:
            ax.plot(x[g], y[g], **kwargs)


def draw_posterior_panel(ax, example):
    cfg = example["cfg"]
    display_intervals = example["display_intervals"]

    draw_phone_background(ax, display_intervals)

    draw_order = [
        "stop",
        "rhotic",
        "voiced",
        "voiceless",
        "alveolar",
        "labial",
        "affricate",
        "postalveolar",
        "nasal",
    ]

    linewidths = {
        "affricate": 2.8,
        "postalveolar": 2.4,
        "labial": 2.4,
        "alveolar": 2.4,
        "nasal": 2.4,
    }

    zorders = {
        "affricate": 3,
        "postalveolar": 4,
    }

    for feat in draw_order:
        if feat not in example["curves"]:
            continue

        x = example["curves"][feat]["x"]
        y = example["curves"][feat]["y"]

        plot_with_nan_breaks(
            ax,
            x,
            y,
            color=COLORS[feat],
            linewidth=linewidths.get(feat, 2.1),
            alpha=0.98,
            solid_capstyle="round",
            zorder=zorders.get(feat, 3),
        )

    for yline in [0.25, 0.50, 0.75]:
        ax.axhline(yline, color="#cfcfcf", linewidth=0.7, zorder=1)

    ax.set_ylim(0, 1.02)
    ax.set_ylabel("PhonoQ", fontsize=11, labelpad=1)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=9, pad=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(cfg["panel_title"], fontsize=11.0, fontweight="bold", pad=1)


def make_legend_handles(features):
    handles = [
        Line2D([0], [0], color=COLORS[f], lw=2.3, label=f)
        for f in features
    ]

    handles.append(
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor="#d9ecff",
            edgecolor="none",
            alpha=0.85,
            label="target",
        )
    )

    return handles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--posterior_csv",
        default="outputs/native50_phonoq_true/native50_phonoq_posteriors.csv",
    )
    ap.add_argument(
        "--out_dir",
        default="outputs/figures/phonoq_true_examples",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    post = pd.read_csv(args.posterior_csv)
    post_by_utt = {
        utt: sub.copy()
        for utt, sub in post.groupby("utterance_id")
    }

    examples = [build_example_data(cfg, post_by_utt) for cfg in EXAMPLES]

    rows = [
        {
            "title": "A. Flapping",
            "left": examples[0],
            "right": examples[1],
            "legend_features": ["stop", "rhotic", "voiced", "voiceless"],
        },
        {
            "title": "B. /tr/-affrication",
            "left": examples[2],
            "right": examples[3],
            "legend_features": ["stop", "affricate", "alveolar", "postalveolar"],
        },
        {
            "title": "C. Nasal place assimilation",
            "left": examples[4],
            "right": examples[5],
            "legend_features": ["nasal", "alveolar", "labial"],
        },
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.dpi": 130,
        "savefig.dpi": 300,
    })

    fig = plt.figure(figsize=(7.2, 9.2))
    outer_gs = fig.add_gridspec(len(rows), 1, hspace=0.24)

    for row_idx, row in enumerate(rows):
        row_gs = outer_gs[row_idx, 0].subgridspec(
            4,
            2,
            height_ratios=[0.28, 0.42, 2.65, 0.34],
            hspace=0.08,
            wspace=0.08,
        )

        ax_title = fig.add_subplot(row_gs[0, :])
        ax_title.axis("off")
        ax_title.text(
            0.5,
            0.45,
            row["title"],
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            transform=ax_title.transAxes,
        )

        ax_tg_left = fig.add_subplot(row_gs[1, 0])
        ax_post_left = fig.add_subplot(row_gs[2, 0], sharex=ax_tg_left)
        draw_textgrid_tier(ax_tg_left, row["left"]["display_intervals"])
        draw_posterior_panel(ax_post_left, row["left"])

        ax_tg_right = fig.add_subplot(row_gs[1, 1])
        ax_post_right = fig.add_subplot(row_gs[2, 1], sharex=ax_tg_right)
        draw_textgrid_tier(ax_tg_right, row["right"]["display_intervals"])
        draw_posterior_panel(ax_post_right, row["right"])

        ax_leg = fig.add_subplot(row_gs[3, :])
        ax_leg.axis("off")
        handles = make_legend_handles(row["legend_features"])
        ax_leg.legend(
            handles=handles,
            loc="center",
            ncol=len(handles),
            frameon=False,
            fontsize=9.2,
            handlelength=1.9,
            columnspacing=0.8,
            handletextpad=0.35,
            borderaxespad=0.0,
        )

    fig.subplots_adjust(
        left=0.065,
        right=0.997,
        top=0.992,
        bottom=0.020,
    )

    png_path = out_dir / "textgrid_vs_phonoq_true_frame_posteriors.png"
    pdf_path = out_dir / "textgrid_vs_phonoq_true_frame_posteriors.pdf"

    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.008)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.008)

    print("Saved PNG:", png_path)
    print("Saved PDF:", pdf_path)


if __name__ == "__main__":
    main()
