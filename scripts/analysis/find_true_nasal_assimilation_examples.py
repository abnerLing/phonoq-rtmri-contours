#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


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
                intervals.append(
                    (
                        float(m_xmin.group(1)),
                        float(m_xmax.group(1)),
                        unquote_praat(m_text.group(1)),
                    )
                )

        tiers.append(
            {
                "tier_name": tier_name,
                "class": tier_class,
                "intervals": intervals,
            }
        )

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


def choose_word_tier(tiers):
    preferred = [r"^word$", r"^words$", r"word", r"orth", r"trans", r"sentence", r"prompt", r"text"]
    avoid = [r"phone", r"phoneme", r"segment", r"seg", r"phones"]

    candidates = []
    for tier in tiers:
        name = tier["tier_name"].lower()
        if any(re.search(p, name) for p in avoid):
            continue
        if any(re.search(p, name) for p in preferred):
            nonempty = sum(1 for _, _, t in tier["intervals"] if str(t).strip())
            candidates.append((nonempty, tier))

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]

    return None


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
        return None

    candidates.sort(key=lambda x: (x[0], x[2], x[1]), reverse=True)
    return candidates[0][3]


def target_frames(utt_post, start, end):
    sub = utt_post[(utt_post["time_sec"] >= start) & (utt_post["time_sec"] < end)].copy()

    if sub.empty:
        sub = utt_post[
            (utt_post["time_sec"] >= start - 0.010)
            & (utt_post["time_sec"] <= end + 0.010)
        ].copy()

    return sub


def containing_word(phone_start, phone_end, word_intervals):
    center = 0.5 * (phone_start + phone_end)

    for w_start, w_end, word in word_intervals:
        if center >= w_start - 1e-4 and center <= w_end + 1e-4:
            return w_start, w_end, word

    return np.nan, np.nan, ""


def classify_context(prev_phone, next_phone):
    labials = {"B", "P", "M"}
    velars = {"K", "G", "NG"}
    alveolar_controls = {"T", "D", "S", "Z", "L", "R", "AA", "AE", "AH", "AO", "EH", "ER", "EY", "IH", "IY", "OW", "UW"}

    if next_phone in velars:
        return "velar_assimilation_candidate"
    if next_phone in labials:
        return "labial_assimilation_candidate"
    if next_phone in alveolar_controls:
        return "alveolar_control_candidate"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posterior_csv", default="outputs/native50_phonoq_true/native50_phonoq_posteriors.csv")
    ap.add_argument("--index_csv", default="outputs/native50_phonoq_true/native50_phonoq_wav_index.csv")
    ap.add_argument("--out_dir", default="outputs/figures/phonoq_true_examples")
    ap.add_argument("--min_frames", type=int, default=2)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    post = pd.read_csv(args.posterior_csv)
    index = pd.read_csv(args.index_csv)

    needed = [
        "manner_p_nasal",
        "place_p_alveolar",
        "place_p_labial",
        "place_p_velar",
    ]
    missing = [c for c in needed if c not in post.columns]
    if missing:
        raise ValueError(f"Missing posterior columns: {missing}")

    post_by_utt = {
        utt: sub.sort_values("time_sec").copy()
        for utt, sub in post.groupby("utterance_id")
    }

    rows = []

    usable_index = index[index["has_wav"].astype(bool)].copy()

    for row in usable_index.itertuples(index=False):
        utt = str(row.utterance_id)
        tg_path = Path(row.textgrid_path)

        if utt not in post_by_utt:
            continue
        if not tg_path.exists():
            continue

        try:
            tiers = parse_long_textgrid(tg_path)
        except Exception as e:
            print(f"[WARN] parse failed: {tg_path}: {e}")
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

        for i, (p_start, p_end, phone_text) in enumerate(phone_intervals):
            phone = norm_phone(phone_text)

            # Focus on canonical /n/ only.
            if phone != "N":
                continue

            prev_phone = norm_phone(phone_intervals[i - 1][2]) if i > 0 else ""
            next_phone = norm_phone(phone_intervals[i + 1][2]) if i + 1 < len(phone_intervals) else ""

            context = classify_context(prev_phone, next_phone)
            if context == "other":
                continue

            tdf = target_frames(utt_post, p_start, p_end)
            if len(tdf) < args.min_frames:
                continue

            w_start, w_end, word = containing_word(p_start, p_end, word_intervals)

            nasal = float(tdf["manner_p_nasal"].mean())
            alveolar = float(tdf["place_p_alveolar"].mean())
            labial = float(tdf["place_p_labial"].mean())
            velar = float(tdf["place_p_velar"].mean())

            if context == "velar_assimilation_candidate":
                score = nasal + velar - alveolar
            elif context == "labial_assimilation_candidate":
                score = nasal + labial - alveolar
            else:
                score = nasal + alveolar - max(labial, velar)

            rows.append(
                {
                    "context": context,
                    "speaker_id": row.speaker_id,
                    "utterance_id": utt,
                    "word_text": word,
                    "word_norm": norm_word(word),
                    "word_start": w_start,
                    "word_end": w_end,
                    "target_phone": phone,
                    "target_start": p_start,
                    "target_end": p_end,
                    "target_duration": p_end - p_start,
                    "prev_phone": prev_phone,
                    "next_phone": next_phone,
                    "n_target_frames": len(tdf),
                    "score": score,
                    "nasal": nasal,
                    "alveolar": alveolar,
                    "labial": labial,
                    "velar": velar,
                    "textgrid_path": str(tg_path),
                    "word_tier": word_tier["tier_name"],
                    "phone_tier": phone_tier["tier_name"],
                }
            )

    cand = pd.DataFrame(rows)

    cand_path = out_dir / "nasal_assimilation_candidates.csv"
    cand.to_csv(cand_path, index=False)

    print("=" * 80)
    print("Nasal assimilation candidates")
    print("=" * 80)
    print("rows:", len(cand))
    print("saved:", cand_path)

    if cand.empty:
        print("No candidates found.")
        return

    print()
    print("Counts by context:")
    print(cand["context"].value_counts().to_string())

    selected = []

    for context in [
        "velar_assimilation_candidate",
        "labial_assimilation_candidate",
        "alveolar_control_candidate",
    ]:
        sub = cand[cand["context"] == context].copy()
        if sub.empty:
            print(f"\nNo examples for {context}")
            continue

        sub = sub.sort_values(
            ["score", "n_target_frames", "target_duration"],
            ascending=False,
        )

        print()
        print("-" * 80)
        print(context)
        print("-" * 80)
        print(
            sub[
                [
                    "score",
                    "speaker_id",
                    "utterance_id",
                    "word_text",
                    "target_phone",
                    "prev_phone",
                    "next_phone",
                    "n_target_frames",
                    "nasal",
                    "alveolar",
                    "labial",
                    "velar",
                    "target_start",
                    "target_end",
                ]
            ]
            .head(20)
            .to_string(index=False)
        )

        selected.append(sub.iloc[0])

    if selected:
        selected_df = pd.DataFrame(selected)
        selected_path = out_dir / "nasal_assimilation_selected.csv"
        selected_df.to_csv(selected_path, index=False)

        print()
        print("=" * 80)
        print("Selected best examples")
        print("=" * 80)
        print(selected_df.to_string(index=False))
        print("saved:", selected_path)


if __name__ == "__main__":
    main()
