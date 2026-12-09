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
    "affricate": "manner_p_affricate",
    "vowel": "manner_p_vowel",
    "nasal": "manner_p_nasal",
    "alveolar": "place_p_alveolar",
    "postalveolar": "place_p_postalveolar",
    "voiced": "voice_p_voiced",
    "voiceless": "voice_p_voiceless",
}

COLORS = {
    "stop": "#1f77b4",
    "rhotic": "#9467bd",
    "voiced": "#2ca02c",
    "voiceless": "#d62728",
    "affricate": "#ff7f0e",
    "alveolar": "#17becf",
    "postalveolar": "#264653",
    "vowel": "#bcbd22",
    "nasal": "#e377c2",
}

ROWS = [
    ("water", "take"),
    ("tree", "stars"),
    ("mountains", "buttons"),
]

EXAMPLES = {
    "water": {
        "aliases": ["water"],
        "title": "A. water [ˈwɔtɚ]: canonical /t/ interval",
        "target_phone": "T",
        "panels": [
            {"label": "Manner", "features": ["stop", "rhotic"]},
            {"label": "Voicing", "features": ["voiced", "voiceless"]},
        ],
        "score_type": "flap_like",
    },
    "take": {
        "aliases": ["take"],
        "title": "A. take [teɪk]: clear /t/ control",
        "target_phone": "T",
        "panels": [
            {"label": "Manner", "features": ["stop", "rhotic"]},
            {"label": "Voicing", "features": ["voiced", "voiceless"]},
        ],
        "score_type": "clear_t_flap_control",
    },
    "tree": {
        "aliases": ["tree"],
        "title": "B. tree [tɹi]: /t/ before /r/",
        "target_phone": "T",
        "require_next_phone": "R",
        "panels": [
            {"label": "Manner", "features": ["stop", "affricate"]},
            {"label": "Place", "features": ["alveolar", "postalveolar"]},
        ],
        "score_type": "tr_like",
    },
    "stars": {
        "aliases": ["stars"],
        "title": "B. stars [stɑɹz]: clear /t/ control",
        "target_phone": "T",
        "panels": [
            {"label": "Manner", "features": ["stop", "affricate"]},
            {"label": "Place", "features": ["alveolar", "postalveolar"]},
        ],
        "score_type": "clear_t_tr_control",
    },
    "mountains": {
        "aliases": ["mountains", "mountain"],
        "title": "C. mountains [ˈmaʊntənz]: weakening-prone /t/",
        "target_phone": "T",
        "panels": [
            {"label": "Stop/vowel", "features": ["stop", "vowel"]},
            {"label": "Stop/nasal", "features": ["stop", "nasal"]},
        ],
        "score_type": "weakening_like",
    },
    "buttons": {
        "aliases": ["buttons", "button"],
        "title": "C. buttons [ˈbʌtənz]: weakening-prone /t/",
        "target_phone": "T",
        "panels": [
            {"label": "Stop/vowel", "features": ["stop", "vowel"]},
            {"label": "Stop/nasal", "features": ["stop", "nasal"]},
        ],
        "score_type": "weakening_like",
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
        m_class = re.search(r'class\s*=\s*"([^"]+)"', item)
        m_name = re.search(r'name\s*=\s*"([^"]*)"', item)
        if not m_name:
            continue

        tier_class = m_class.group(1) if m_class else ""
        tier_name = m_name.group(1)

        intervals = []
        chunks = re.split(r"\n\s*intervals \[\d+\]:", item)
        for ch in chunks[1:]:
            m_xmin = re.search(r"xmin\s*=\s*([0-9.eE+-]+)", ch)
            m_xmax = re.search(r"xmax\s*=\s*([0-9.eE+-]+)", ch)
            m_text = re.search(r'text\s*=\s*("(?:[^"]|"")*")', ch)

            if m_xmin and m_xmax and m_text:
                xmin = float(m_xmin.group(1))
                xmax = float(m_xmax.group(1))
                text = unquote_praat(m_text.group(1))
                intervals.append((xmin, xmax, text))

        tiers.append({
            "tier_name": tier_name,
            "class": tier_class,
            "intervals": intervals,
        })

    return tiers


def norm_word(x) -> str:
    if pd.isna(x):
        return ""
    x = str(x).strip().lower()
    x = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", x)
    return x


def norm_phone(x) -> str:
    if x is None:
        return ""
    x = str(x).strip().upper()
    x = re.sub(r"[0123456789]+$", "", x)
    return x


def clean_phone_label(x) -> str:
    p = norm_phone(x)
    return p if p else ""


def choose_word_tier(tiers):
    preferred = [
        r"^word$",
        r"^words$",
        r"word",
        r"orth",
        r"trans",
        r"sentence",
        r"prompt",
        r"text",
    ]
    avoid = [
        r"phone",
        r"phoneme",
        r"segment",
        r"seg",
        r"phones",
    ]

    candidates = []
    for tier in tiers:
        name = tier["tier_name"].lower()
        if any(re.search(p, name) for p in avoid):
            continue
        if any(re.search(p, name) for p in preferred):
            nonempty = sum(1 for _, _, t in tier["intervals"] if t.strip())
            candidates.append((nonempty, tier))

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]

    fallback = []
    for tier in tiers:
        name = tier["tier_name"].lower()
        if any(re.search(p, name) for p in avoid):
            continue
        nonempty = sum(1 for _, _, t in tier["intervals"] if t.strip())
        if nonempty > 0:
            fallback.append((nonempty, tier))

    if fallback:
        fallback.sort(key=lambda x: x[0], reverse=True)
        return fallback[0][1]

    return None


def choose_phone_tier(tiers):
    preferred = [
        r"^phone$",
        r"^phones$",
        r"phoneme",
        r"phone",
        r"segment",
        r"seg",
    ]
    avoid = [
        r"word",
        r"orth",
        r"trans",
        r"sentence",
        r"prompt",
        r"text",
    ]

    candidates = []
    for tier in tiers:
        name = tier["tier_name"].lower()
        if any(re.search(p, name) for p in avoid):
            continue

        labels = [norm_phone(t) for _, _, t in tier["intervals"] if t.strip()]
        nonempty = len(labels)
        shortish = sum(1 for t in labels if 1 <= len(t) <= 4)

        if any(re.search(p, name) for p in preferred):
            candidates.append((2, nonempty, shortish, tier))
        elif nonempty > 0 and shortish / max(nonempty, 1) > 0.7:
            candidates.append((1, nonempty, shortish, tier))

    if not candidates:
        return None

    candidates.sort(key=lambda x: (x[0], x[2], x[1]), reverse=True)
    return candidates[0][3]


def target_frames(utt_post: pd.DataFrame, start: float, end: float):
    # First try strict frame centers inside the interval.
    sub = utt_post[(utt_post["time_sec"] >= start) & (utt_post["time_sec"] < end)].copy()

    # If the phone is very short and no 50 fps center falls inside,
    # allow half-frame tolerance.
    if sub.empty:
        sub = utt_post[
            (utt_post["time_sec"] >= start - 0.010)
            & (utt_post["time_sec"] <= end + 0.010)
        ].copy()

    return sub


def word_frames(utt_post: pd.DataFrame, start: float, end: float):
    return utt_post[
        (utt_post["time_sec"] >= start - 0.010)
        & (utt_post["time_sec"] <= end + 0.010)
    ].copy()


def summarize_features(df: pd.DataFrame, features):
    out = {}
    for feat in features:
        col = FEATURE_TO_COL[feat]
        out[feat] = float(df[col].mean()) if len(df) else np.nan
    return out


def score_candidate(example_key: str, summary: dict):
    def v(k):
        x = summary.get(k, np.nan)
        return 0.0 if pd.isna(x) else float(x)

    score_type = EXAMPLES[example_key]["score_type"]

    if score_type == "flap_like":
        return v("voiced") + v("rhotic") + (1 - v("stop")) + (1 - v("voiceless"))

    if score_type == "clear_t_flap_control":
        return v("stop") + v("voiceless") + (1 - v("rhotic")) + (1 - v("voiced"))

    if score_type == "tr_like":
        return v("affricate") + v("postalveolar") + (1 - v("stop")) + (1 - v("alveolar"))

    if score_type == "clear_t_tr_control":
        return v("stop") + v("alveolar") + (1 - v("affricate")) + (1 - v("postalveolar"))

    if score_type == "weakening_like":
        return v("vowel") + v("nasal") + (1 - v("stop"))

    return 0.0


def collect_candidates(post_df: pd.DataFrame, index_df: pd.DataFrame):
    post_by_utt = {u: sub.sort_values("time_sec").copy() for u, sub in post_df.groupby("utterance_id")}
    all_candidates = []

    usable_index = index_df[index_df["has_wav"].astype(bool)].copy()

    for row in usable_index.itertuples(index=False):
        tg_path = Path(row.textgrid_path)
        utt = str(row.utterance_id)

        if utt not in post_by_utt:
            continue
        if not tg_path.exists():
            continue

        try:
            tiers = parse_long_textgrid(tg_path)
        except Exception as e:
            print(f"[WARN] Could not parse {tg_path}: {e}")
            continue

        word_tier = choose_word_tier(tiers)
        phone_tier = choose_phone_tier(tiers)

        if word_tier is None or phone_tier is None:
            continue

        word_intervals = [
            (float(s), float(e), str(t))
            for s, e, t in word_tier["intervals"]
            if str(t).strip()
        ]

        phone_intervals = [
            (float(s), float(e), str(t))
            for s, e, t in phone_tier["intervals"]
            if str(t).strip()
        ]

        phone_intervals = sorted(phone_intervals, key=lambda x: (x[0], x[1]))
        utt_post = post_by_utt[utt]

        for example_key, ex in EXAMPLES.items():
            aliases = set(norm_word(a) for a in ex["aliases"])
            target_phone = norm_phone(ex["target_phone"])
            require_next_phone = ex.get("require_next_phone")

            for w_start, w_end, word_text in word_intervals:
                w_norm = norm_word(word_text)
                if w_norm not in aliases:
                    continue

                phone_idxs = []
                for i, (p_start, p_end, phone_text) in enumerate(phone_intervals):
                    p_norm = norm_phone(phone_text)
                    if p_norm != target_phone:
                        continue
                    if p_start >= w_start - 1e-4 and p_end <= w_end + 1e-4:
                        phone_idxs.append(i)

                for i in phone_idxs:
                    p_start, p_end, phone_text = phone_intervals[i]
                    prev_phone = norm_phone(phone_intervals[i - 1][2]) if i > 0 else ""
                    next_phone = norm_phone(phone_intervals[i + 1][2]) if i + 1 < len(phone_intervals) else ""

                    if require_next_phone is not None and next_phone != norm_phone(require_next_phone):
                        continue

                    used_features = []
                    for panel in ex["panels"]:
                        used_features.extend(panel["features"])
                    used_features = sorted(set(used_features))

                    tdf = target_frames(utt_post, p_start, p_end)
                    if tdf.empty:
                        continue

                    summary = summarize_features(tdf, used_features)
                    score = score_candidate(example_key, summary)

                    wdf = word_frames(utt_post, w_start, w_end)
                    if wdf.empty:
                        continue

                    cand = {
                        "example": example_key,
                        "speaker_id": row.speaker_id,
                        "utterance_id": utt,
                        "word_text": word_text,
                        "word_norm": w_norm,
                        "word_start": float(w_start),
                        "word_end": float(w_end),
                        "target_phone": clean_phone_label(phone_text),
                        "target_start": float(p_start),
                        "target_end": float(p_end),
                        "target_duration": float(p_end - p_start),
                        "prev_phone": prev_phone,
                        "next_phone": next_phone,
                        "n_target_frames": int(len(tdf)),
                        "n_word_frames": int(len(wdf)),
                        "score": float(score),
                        "textgrid_path": str(tg_path),
                        "word_tier": word_tier["tier_name"],
                        "phone_tier": phone_tier["tier_name"],
                    }

                    for feat, val in summary.items():
                        cand[feat] = val

                    all_candidates.append(cand)

    return pd.DataFrame(all_candidates), post_by_utt


def select_candidates(candidates: pd.DataFrame):
    selected = {}

    for example_key in EXAMPLES:
        sub = candidates[candidates["example"] == example_key].copy()

        if sub.empty:
            raise RuntimeError(
                f"No candidates found for {example_key}. "
                f"Check word aliases, target phone, and TextGrid tiers."
            )

        sub = sub.sort_values(
            ["score", "n_target_frames", "target_duration"],
            ascending=False,
        )

        selected[example_key] = sub.iloc[0].to_dict()

    return selected


def get_plot_pack(selected_row: dict, post_by_utt: dict):
    utt = selected_row["utterance_id"]
    utt_post = post_by_utt[utt].copy()

    w_start = float(selected_row["word_start"])
    w_end = float(selected_row["word_end"])
    t_start = float(selected_row["target_start"])
    t_end = float(selected_row["target_end"])
    tg_path = Path(selected_row["textgrid_path"])

    tiers = parse_long_textgrid(tg_path)
    phone_tier = choose_phone_tier(tiers)

    phone_intervals_abs = [
        (float(s), float(e), clean_phone_label(t))
        for s, e, t in phone_tier["intervals"]
        if str(t).strip()
        and float(s) >= w_start - 1e-4
        and float(e) <= w_end + 1e-4
    ]

    word_df = word_frames(utt_post, w_start, w_end).copy()
    word_df["time_rel"] = word_df["time_sec"] - w_start

    phone_intervals_rel = [
        (s - w_start, e - w_start, p)
        for s, e, p in phone_intervals_abs
    ]

    return {
        "word_df": word_df,
        "phone_intervals": phone_intervals_rel,
        "target_start": t_start - w_start,
        "target_end": t_end - w_start,
        "word_duration": w_end - w_start,
    }


def draw_textgrid_tier(ax, intervals, target_start, target_end, word_duration):
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_ylabel("TextGrid", fontsize=8)

    for start, end, phone in intervals:
        width = end - start
        is_target = abs(start - target_start) < 1e-4 and abs(end - target_end) < 1e-4

        facecolor = "#f2d6a2" if is_target else "#e8e8e8"
        edgecolor = "#555555"

        ax.add_patch(
            Rectangle(
                (start, 0.18),
                width,
                0.64,
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=0.8,
            )
        )

        ax.text(
            start + width / 2,
            0.50,
            phone,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold" if is_target else "normal",
        )

    ax.set_xlim(0, word_duration)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)


def draw_feature_panel(ax, pack, features, ylabel, show_xlabel=False):
    word_df = pack["word_df"]
    target_start = pack["target_start"]
    target_end = pack["target_end"]

    ax.axvspan(target_start, target_end, color="#f2d6a2", alpha=0.35, zorder=0)

    for feat in features:
        col = FEATURE_TO_COL[feat]
        ax.plot(
            word_df["time_rel"].to_numpy(),
            word_df[col].to_numpy(),
            label=feat,
            color=COLORS[feat],
            linestyle="-",
            linewidth=1.35,
            alpha=0.95,
            zorder=3,
        )

    ax.set_ylim(0, 1.02)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=8)

    if show_xlabel:
        ax.set_xlabel("Time from word onset (s)", fontsize=8)
    else:
        ax.set_xticklabels([])


def plot_word_panel(fig, outer_gs, row, col, example_key, pack, show_xlabel=False):
    ex = EXAMPLES[example_key]

    sub_gs = outer_gs[row, col].subgridspec(
        3,
        1,
        height_ratios=[0.70, 1.45, 1.45],
        hspace=0.20,
    )

    ax_tg = fig.add_subplot(sub_gs[0, 0])
    ax_top = fig.add_subplot(sub_gs[1, 0], sharex=ax_tg)
    ax_bottom = fig.add_subplot(sub_gs[2, 0], sharex=ax_tg)

    draw_textgrid_tier(
        ax_tg,
        pack["phone_intervals"],
        pack["target_start"],
        pack["target_end"],
        pack["word_duration"],
    )

    ax_top.set_title(
        ex["title"],
        fontsize=10,
        fontweight="bold",
        pad=6,
    )

    panel_1 = ex["panels"][0]
    panel_2 = ex["panels"][1]

    draw_feature_panel(
        ax_top,
        pack,
        features=panel_1["features"],
        ylabel=panel_1["label"],
        show_xlabel=False,
    )

    draw_feature_panel(
        ax_bottom,
        pack,
        features=panel_2["features"],
        ylabel=panel_2["label"],
        show_xlabel=show_xlabel,
    )

    return ax_tg, ax_bottom


def add_pair_legend(fig, ax_left, ax_right, left_key, right_key):
    used_feats = []
    for key in [left_key, right_key]:
        for panel in EXAMPLES[key]["panels"]:
            used_feats.extend(panel["features"])

    feat_order = [
        "stop", "rhotic", "voiced", "voiceless",
        "affricate", "alveolar", "postalveolar",
        "vowel", "nasal",
    ]

    ordered_feats = [f for f in feat_order if f in set(used_feats)]

    handles = [
        Line2D([0], [0], color=COLORS[f], linestyle="-", lw=1.5, label=f)
        for f in ordered_feats
    ]

    handles.append(
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor="#f2d6a2",
            alpha=0.5,
            label="Canonical target interval",
        )
    )

    pos_left = ax_left.get_position()
    pos_right = ax_right.get_position()

    x_center = (pos_left.x0 + pos_right.x1) / 2
    y_bottom = min(pos_left.y0, pos_right.y0) - 0.040

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(x_center, y_bottom),
        ncol=min(len(handles), 5),
        frameon=False,
        fontsize=8,
        handlelength=2.2,
        columnspacing=1.0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posterior_csv", default="outputs/native50_phonoq_true/native50_phonoq_posteriors.csv")
    ap.add_argument("--index_csv", default="outputs/native50_phonoq_true/native50_phonoq_wav_index.csv")
    ap.add_argument("--out_dir", default="outputs/figures/phonoq_true_examples")
    ap.add_argument("--prefix", default="textgrid_vs_phonoq_true_three_pairs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    post_df = pd.read_csv(args.posterior_csv)
    index_df = pd.read_csv(args.index_csv)

    missing_cols = [c for c in FEATURE_TO_COL.values() if c not in post_df.columns]
    if missing_cols:
        raise ValueError(f"Missing posterior columns: {missing_cols}")

    if "textgrid_path" not in index_df.columns:
        raise ValueError("index_csv must contain textgrid_path.")

    candidates, post_by_utt = collect_candidates(post_df, index_df)

    cand_path = out_dir / f"{args.prefix}_all_candidates.csv"
    candidates.to_csv(cand_path, index=False)

    selected = select_candidates(candidates)

    selected_rows = []
    packs = {}

    print("\nSelected true examples")
    print("=" * 80)

    for key, row in selected.items():
        packs[key] = get_plot_pack(row, post_by_utt)
        selected_rows.append(row)

        print(f"\n{key}")
        print(f"  speaker_id:   {row['speaker_id']}")
        print(f"  utterance_id: {row['utterance_id']}")
        print(f"  word:         {row['word_text']}  {row['word_start']:.4f}--{row['word_end']:.4f}")
        print(f"  target:       {row['target_phone']}  {row['target_start']:.4f}--{row['target_end']:.4f}")
        print(f"  prev/next:    {row['prev_phone']} / {row['next_phone']}")
        print(f"  frames:       target={row['n_target_frames']} word={row['n_word_frames']}")
        print(f"  score:        {row['score']:.4f}")

        for feat in [
            "stop", "rhotic", "voiced", "voiceless",
            "affricate", "alveolar", "postalveolar",
            "vowel", "nasal",
        ]:
            if feat in row and not pd.isna(row[feat]):
                print(f"  {feat:14s}: {row[feat]:.4f}")

    selected_path = out_dir / f"{args.prefix}_selected.csv"
    pd.DataFrame(selected_rows).to_csv(selected_path, index=False)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.dpi": 130,
        "savefig.dpi": 300,
    })

    fig = plt.figure(figsize=(13.5, 11.2))

    outer_gs = fig.add_gridspec(
        len(ROWS),
        2,
        hspace=1.05,
        wspace=0.20,
    )

    pair_axes = []

    for row_idx, (left_key, right_key) in enumerate(ROWS):
        show_xlabel = row_idx == len(ROWS) - 1

        _, ax_left = plot_word_panel(
            fig,
            outer_gs,
            row_idx,
            0,
            left_key,
            packs[left_key],
            show_xlabel=show_xlabel,
        )

        _, ax_right = plot_word_panel(
            fig,
            outer_gs,
            row_idx,
            1,
            right_key,
            packs[right_key],
            show_xlabel=show_xlabel,
        )

        pair_axes.append((ax_left, ax_right, left_key, right_key))

    fig.suptitle(
        "Canonical TextGrid labels vs. PhonoQ frame-level posterior evidence",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )

    fig.tight_layout(rect=[0, 0.02, 1, 0.98])
    fig.canvas.draw()

    for ax_left, ax_right, left_key, right_key in pair_axes:
        add_pair_legend(fig, ax_left, ax_right, left_key, right_key)

    png_path = out_dir / f"{args.prefix}.png"
    pdf_path = out_dir / f"{args.prefix}.pdf"

    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

    print("\nSaved:")
    print(f"  {png_path}")
    print(f"  {pdf_path}")
    print(f"  {cand_path}")
    print(f"  {selected_path}")


if __name__ == "__main__":
    main()
