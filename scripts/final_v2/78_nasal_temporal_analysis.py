#!/usr/bin/env python3
"""Temporal and input-window analysis of canonical /n/ place predictions.

Uses saved frame predictions. Does not train and does not modify run outputs.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARCH = ROOT / "archive/extracted_old_results/old/outputs/native50_phonoq"
OUT = ROOT / "poster_preparation" / "context_teacher_analysis"
PRED = OUT / "predictions"

FPS = 83.0
RADIUS = 4
HALF_WIDTH = RADIUS / FPS
BIN_EDGES = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
SYSTEMS = ["wavlm+phonoq_a0.75", "wavlm+hubert_a0.75"]
PROTOCOLS = ["unseen_speech", "unseen_speaker"]
SEEDS = [1234, 2345, 3456]
# PhonoQ 22-d order from scripts/final_v2/39_train_phonoq_embed_probs_distill.py
AUDIO_LABIAL = 15
AUDIO_ALVEOLAR = 16


def load_nasal_intervals() -> pd.DataFrame:
    nasal = pd.read_csv(
        ARCH / "nasal_assimilation_native50_native_english" / "native50_nasal_interval_summary.csv"
    )
    nasal = nasal[nasal.n_native50_frames > 0].copy()
    nasal = nasal[nasal.context_group.isin(["before_labial", "before_alveolar"])].copy()
    nasal["utterance_id"] = nasal.utterance_id.astype(str)
    nasal["speaker_id"] = nasal.speaker_id.astype(str)
    return nasal


def frames_for_intervals(meta: pd.DataFrame, intervals: pd.DataFrame) -> pd.DataFrame:
    grouped = {str(u): g.sort_values("time_sec") for u, g in meta.groupby("utterance_id", sort=False)}
    rows = []
    for n, r in enumerate(intervals.itertuples(index=False)):
        g = grouped.get(str(r.utterance_id))
        if g is None:
            continue
        sl = g[(g.time_sec >= r.n_start) & (g.time_sec <= r.n_end)].copy()
        if sl.empty:
            continue
        after = g[g.time_sec > r.n_end + 1e-4]
        if len(after):
            nxt = after.iloc[0]
            next_start = float(nxt.phone_start)
            next_end = float(nxt.phone_end)
            next_phone = str(nxt.phone)
        else:
            next_start = np.nan
            next_end = np.nan
            next_phone = ""
        duration = float(r.n_end - r.n_start)
        if duration <= 1e-6:
            continue
        sl["token_id"] = f"{r.utterance_id}|{r.n_start:.5f}|{n}"
        sl["context"] = r.context_group
        sl["word"] = r.word
        sl["speaker_id"] = sl.speaker_id.astype(str)
        sl["interval_start"] = float(r.n_start)
        sl["interval_end"] = float(r.n_end)
        sl["duration"] = duration
        sl["next_phone"] = next_phone
        sl["next_start"] = next_start
        sl["next_end"] = next_end
        sl["norm_pos"] = ((sl.time_sec - r.n_start) / duration).clip(0, 1)
        lo = sl.time_sec - HALF_WIDTH
        hi = sl.time_sec + HALF_WIDTH
        inside = (lo >= r.n_start - 1e-4) & (hi <= r.n_end + 1e-4)
        follows = hi > (next_start - 1e-4) if np.isfinite(next_start) else False
        group = np.full(len(sl), "other_boundary", dtype=object)
        group[inside.to_numpy()] = "inside_nasal"
        # Following-consonant overlap takes priority over the interior label.
        if isinstance(follows, pd.Series):
            group[follows.to_numpy()] = "overlaps_following"
        sl["window_group"] = group
        rows.append(sl)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def load_pred(system: str, protocol: str, seed: int) -> pd.DataFrame:
    path = PRED / system / protocol / "phone_cons_place" / f"seed{seed}.csv.gz"
    cols = ["frame_index", "label_pred", "prob_bilabial", "prob_alveolar", "prob_labiodental"]
    return pd.read_csv(path, usecols=cols)


def speaker_mean(token_values: pd.DataFrame, value_col: str) -> pd.Series:
    """Mean of token means within speaker, then the unweighted speaker mean."""
    if token_values.empty:
        return pd.Series({"speaker_mean": np.nan, "n_tokens": 0, "n_speakers": 0})
    sp = token_values.groupby("speaker_id")[value_col].mean()
    return pd.Series({
        "speaker_mean": float(sp.mean()),
        "n_tokens": int(token_values.token_id.nunique()),
        "n_speakers": int(sp.shape[0]),
    })


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    intervals = load_nasal_intervals()
    profile_rows = []
    window_rows = []
    audio_rows = []

    for protocol in PROTOCOLS:
        meta = pd.read_csv(
            ROOT / "outputs/final_v2/features" / protocol / "test" / "meta.csv.gz",
            low_memory=False,
        )
        meta["utterance_id"] = meta.utterance_id.astype(str)
        meta["frame_index"] = np.arange(len(meta), dtype=np.int64)
        probs = np.load(
            ROOT / "outputs/final_v2/features" / protocol / "test" / "phonoq_probs.npy",
            mmap_mode="r",
        )
        frames = frames_for_intervals(meta, intervals)
        frames["audio_labial"] = probs[frames.frame_index.to_numpy(), AUDIO_LABIAL]
        frames["audio_alveolar"] = probs[frames.frame_index.to_numpy(), AUDIO_ALVEOLAR]
        frames["audio_labial_minus_alveolar"] = frames.audio_labial - frames.audio_alveolar
        frames["bin"] = np.digitize(frames.norm_pos, BIN_EDGES[1:-1], right=False)
        # digitize with interior edges gives 0..3; values at 1.0 fall in the last bin.
        frames.loc[frames.norm_pos >= 1.0, "bin"] = 3

        for system in SYSTEMS:
            for seed in SEEDS:
                pred = load_pred(system, protocol, seed)
                joined = frames.merge(pred, on="frame_index", how="inner")
                joined["bilabial_hit"] = (joined.label_pred == "bilabial").astype(float)
                source = "supplementary" if "hubert" in system else "accepted_paper"

                for context, gctx in joined.groupby("context"):
                    for b in range(4):
                        gb = gctx[gctx["bin"] == b]
                        if gb.empty:
                            tok = gb
                        else:
                            tok = gb.groupby(["token_id", "speaker_id"], as_index=False).agg(
                                prob_bilabial=("prob_bilabial", "mean"),
                                prob_alveolar=("prob_alveolar", "mean"),
                                bilabial_rate=("bilabial_hit", "mean"),
                                audio_labial_minus_alveolar=("audio_labial_minus_alveolar", "mean"),
                                n_frames=("frame_index", "size"),
                            )
                        sm_b = speaker_mean(tok, "prob_bilabial") if len(tok) else speaker_mean(tok, "prob_bilabial")
                        sm_a = speaker_mean(tok, "prob_alveolar") if len(tok) else sm_b
                        sm_r = speaker_mean(tok, "bilabial_rate") if len(tok) else sm_b
                        sm_q = speaker_mean(tok, "audio_labial_minus_alveolar") if len(tok) else sm_b
                        profile_rows.append({
                            "protocol": protocol,
                            "system": system,
                            "source": source,
                            "seed": seed,
                            "context": context,
                            "bin": b,
                            "bin_lo": float(BIN_EDGES[b]),
                            "bin_hi": float(BIN_EDGES[b + 1]),
                            "n_tokens": int(sm_b.n_tokens),
                            "n_speakers": int(sm_b.n_speakers),
                            "n_frames": int(gb.frame_index.size) if len(gb) else 0,
                            "prob_bilabial": sm_b.speaker_mean,
                            "prob_alveolar": sm_a.speaker_mean,
                            "bilabial_rate": sm_r.speaker_mean,
                            "audio_labial_minus_alveolar": sm_q.speaker_mean,
                        })

                    for group, gg in gctx.groupby("window_group"):
                        tok = gg.groupby(["token_id", "speaker_id"], as_index=False).agg(
                            prob_bilabial=("prob_bilabial", "mean"),
                            prob_alveolar=("prob_alveolar", "mean"),
                            bilabial_rate=("bilabial_hit", "mean"),
                            n_frames=("frame_index", "size"),
                        )
                        sm_r = speaker_mean(tok, "bilabial_rate")
                        sm_b = speaker_mean(tok, "prob_bilabial")
                        sm_a = speaker_mean(tok, "prob_alveolar")
                        window_rows.append({
                            "protocol": protocol,
                            "system": system,
                            "source": source,
                            "seed": seed,
                            "context": context,
                            "window_group": group,
                            "n_frames": int(gg.frame_index.size),
                            "n_tokens": int(sm_r.n_tokens),
                            "n_speakers": int(sm_r.n_speakers),
                            "bilabial_rate": sm_r.speaker_mean,
                            "prob_bilabial": sm_b.speaker_mean,
                            "prob_alveolar": sm_a.speaker_mean,
                        })

        # Audio profile does not depend on the student. Store once per seed loop above
        # is redundant; the comparison file uses the student rows' audio column.

    profiles = pd.DataFrame(profile_rows)
    windows = pd.DataFrame(window_rows)

    # Context difference within each window group.
    diff_rows = []
    keys = ["protocol", "system", "source", "seed", "window_group"]
    for key, g in windows.groupby(keys):
        lab = g[g.context == "before_labial"]
        alv = g[g.context == "before_alveolar"]
        if lab.empty or alv.empty:
            continue
        lab = lab.iloc[0]
        alv = alv.iloc[0]
        diff_rows.append({
            **dict(zip(keys, key)),
            "n_frames_labial": int(lab.n_frames),
            "n_tokens_labial": int(lab.n_tokens),
            "n_speakers_labial": int(lab.n_speakers),
            "n_frames_alveolar": int(alv.n_frames),
            "n_tokens_alveolar": int(alv.n_tokens),
            "n_speakers_alveolar": int(alv.n_speakers),
            "bilabial_rate_labial_context": lab.bilabial_rate,
            "bilabial_rate_alveolar_context": alv.bilabial_rate,
            "delta_bilabial_rate": lab.bilabial_rate - alv.bilabial_rate,
            "prob_bilabial_labial_context": lab.prob_bilabial,
            "prob_bilabial_alveolar_context": alv.prob_bilabial,
            "delta_prob_bilabial": lab.prob_bilabial - alv.prob_bilabial,
            "prob_alveolar_labial_context": lab.prob_alveolar,
            "prob_alveolar_alveolar_context": alv.prob_alveolar,
            "delta_prob_alveolar": lab.prob_alveolar - alv.prob_alveolar,
        })
    window_diff = pd.DataFrame(diff_rows)
    sign_rows = []
    for (protocol, system, group), g in window_diff.groupby(["protocol", "system", "window_group"]):
        signs = np.sign(g.delta_bilabial_rate.dropna().to_numpy())
        signs = signs[signs != 0]
        sign_rows.append({
            "protocol": protocol,
            "system": system,
            "window_group": group,
            "delta_same_sign_across_seeds": bool(len(signs) == 3 and len(set(signs.tolist())) == 1),
            "mean_delta_bilabial_rate": float(g.delta_bilabial_rate.mean()),
        })
    window_diff = window_diff.merge(pd.DataFrame(sign_rows), on=["protocol", "system", "window_group"], how="left")

    audio_cmp = profiles[[
        "protocol", "system", "source", "seed", "context", "bin", "bin_lo", "bin_hi",
        "n_tokens", "n_speakers", "n_frames",
        "prob_bilabial", "prob_alveolar", "audio_labial_minus_alveolar",
    ]].copy()
    audio_cmp["student_bilabial_minus_alveolar"] = audio_cmp.prob_bilabial - audio_cmp.prob_alveolar

    # Profile correlation across the four bins, within protocol/system/seed/context.
    corr_rows = []
    for key, g in audio_cmp.groupby(["protocol", "system", "seed", "context"]):
        g = g.sort_values("bin")
        if len(g) < 4 or g.student_bilabial_minus_alveolar.nunique() < 2:
            rho = np.nan
        else:
            rho = float(g.student_bilabial_minus_alveolar.corr(g.audio_labial_minus_alveolar, method="spearman"))
        corr_rows.append({
            "protocol": key[0], "system": key[1], "seed": key[2], "context": key[3],
            "bin_profile_spearman": rho,
        })
    audio_cmp = audio_cmp.merge(pd.DataFrame(corr_rows), on=["protocol", "system", "seed", "context"], how="left")

    profiles.to_csv(OUT / "nasal_temporal_profiles.csv", index=False)
    window_diff.to_csv(OUT / "nasal_window_overlap_analysis.csv", index=False)
    audio_cmp.to_csv(OUT / "nasal_audio_student_comparison.csv", index=False)
    plot_profiles(profiles, audio_cmp)
    print("inside nasal tokens by protocol/context/seed (phonoq, seed-averaged later)")
    sub = window_diff[window_diff.window_group == "inside_nasal"][
        ["protocol", "system", "seed", "n_tokens_labial", "n_frames_labial", "n_tokens_alveolar", "delta_bilabial_rate", "delta_same_sign_across_seeds"]
    ]
    print(sub.to_string(index=False))
    print("wrote csv and plots")


def plot_profiles(profiles: pd.DataFrame, audio: pd.DataFrame):
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    colors = {
        ("before_labial", "wavlm+phonoq_a0.75"): "#003865",
        ("before_labial", "wavlm+hubert_a0.75"): "#9B2E2E",
        ("before_alveolar", "wavlm+phonoq_a0.75"): "#90A7C6",
        ("before_alveolar", "wavlm+hubert_a0.75"): "#D4A0A0",
    }
    labels = {
        ("before_labial", "wavlm+phonoq_a0.75"): "Before labial, WavLM+PhonoQ",
        ("before_labial", "wavlm+hubert_a0.75"): "Before labial, WavLM+HuBERT",
        ("before_alveolar", "wavlm+phonoq_a0.75"): "Before alveolar, WavLM+PhonoQ",
        ("before_alveolar", "wavlm+hubert_a0.75"): "Before alveolar, WavLM+HuBERT",
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), sharey=True)
    for ax, protocol, title in zip(
        axes,
        ["unseen_speech", "unseen_speaker"],
        ["Unseen speech", "Unseen subjects"],
    ):
        sub = profiles[profiles.protocol == protocol]
        for (context, system), g in sub.groupby(["context", "system"]):
            mean = g.groupby("bin").prob_bilabial.mean()
            x = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2
            ax.plot(x, mean.loc[range(4)].to_numpy(), color=colors[(context, system)],
                    marker="o", lw=1.8, ms=4.5, label=labels[(context, system)])
            for seed, gs in g.groupby("seed"):
                ax.plot(x, gs.sort_values("bin").prob_bilabial.to_numpy(),
                        color=colors[(context, system)], lw=0.6, alpha=0.35)
        ax.set_title(title)
        ax.set_xlabel("Position in canonical /n/")
        ax.set_xlim(0, 1)
        ax.set_xticks([0.125, 0.375, 0.625, 0.875], ["0–25%", "25–50%", "50–75%", "75–100%"])
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Bilabial probability")
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(OUT / "nasal_temporal_bilabial_probability.pdf", bbox_inches="tight")
    fig.savefig(OUT / "nasal_temporal_bilabial_probability.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.2), sharex=True)
    for col, protocol, title in zip([0, 1], ["unseen_speech", "unseen_speaker"], ["Unseen speech", "Unseen subjects"]):
        sub = audio[(audio.protocol == protocol) & (audio.system == "wavlm+phonoq_a0.75")]
        ax = axes[0, col]
        for context, color, label in (
            ("before_labial", "#003865", "Before labial"),
            ("before_alveolar", "#90A7C6", "Before alveolar"),
        ):
            g = sub[sub.context == context]
            mean = g.groupby("bin").student_bilabial_minus_alveolar.mean()
            x = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2
            ax.plot(x, mean.loc[range(4)].to_numpy(), color=color, marker="o", lw=1.8, label=label)
        ax.axhline(0, color="#666666", lw=0.6)
        ax.set_title(title)
        ax.set_ylabel("WavLM+PhonoQ\nbilabial − alveolar" if col == 0 else "")
        ax_a = axes[1, col]
        for context, color, label in (
            ("before_labial", "#003865", "Before labial"),
            ("before_alveolar", "#90A7C6", "Before alveolar"),
        ):
            g = sub[sub.context == context]
            mean = g.groupby("bin").audio_labial_minus_alveolar.mean()
            x = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2
            ax_a.plot(x, mean.loc[range(4)].to_numpy(), color=color, marker="o", lw=1.8, label=label)
        ax_a.axhline(0, color="#666666", lw=0.6)
        ax_a.set_xlabel("Position in canonical /n/")
        ax_a.set_xticks([0.125, 0.375, 0.625, 0.875], ["0–25%", "25–50%", "50–75%", "75–100%"])
        ax_a.set_ylabel("Audio PhonoQ labial − alveolar" if col == 0 else "")
        if col == 1:
            ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "nasal_audio_student_temporal.pdf", bbox_inches="tight")
    fig.savefig(OUT / "nasal_audio_student_temporal.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
