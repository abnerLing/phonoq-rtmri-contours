#!/usr/bin/env python3
"""Exploratory context comparison of saved contour students.

Uses the paper's interval tables, restricted to the teacher-supervision test
splits. Does not train.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARCH = ROOT / "archive/extracted_old_results/old/outputs/native50_phonoq"
OUT = ROOT / "poster_preparation" / "context_teacher_analysis"
PRED = OUT / "predictions"

SYSTEMS = ["wavlm+phonoq_a0.75", "wavlm+hubert_a0.75"]
PROTOCOLS = ["unseen_speech", "unseen_speaker"]
SEEDS = [1234, 2345, 3456]

PHONOQ_NAMES = [
    "silence", "stop", "nasal", "rhotic", "fricative", "affricate",
    "approximant", "lateral", "vowel",
    "high", "mid", "low",
    "front", "central", "back",
    "labial", "alveolar", "velar", "palatal", "postalveolar",
    "voiceless", "voiced",
]


def base_phone(p: str) -> str:
    return re.sub(r"[0-2]$", "", str(p).replace("??", "").strip().upper())


def load_contexts() -> dict[str, pd.DataFrame]:
    flap = pd.read_csv(ARCH / "flapping_native50_native_english/native50_flap_interval_summary.csv")
    tr = pd.read_csv(ARCH / "tr_dr_affrication_native50_native_english_within_word/native50_td_interval_summary.csv")
    nasal = pd.read_csv(ARCH / "nasal_assimilation_native50_native_english/native50_nasal_interval_summary.csv")
    flap = flap[flap.n_native50_frames > 0].copy()
    tr = tr[tr.n_native50_frames > 0].copy()
    nasal = nasal[nasal.n_native50_frames > 0].copy()
    clear = tr[
        (tr.phone_base == "T")
        & (tr.context_group == "before_vowel")
        & tr.word_start.notna()
        & tr.td_start.notna()
        & ((tr.td_start - tr.word_start).abs() <= 0.020)
    ].copy()
    tr_t = tr[(tr.phone_base == "T") & (tr.context_group == "before_R")].copy()
    return {
        "flap_process": flap.assign(start=flap.t_start, end=flap.t_end, word=flap.word),
        "clear_t": clear.assign(start=clear.td_start, end=clear.td_end, word=clear.word),
        "tr_process": tr_t.assign(start=tr_t.td_start, end=tr_t.td_end, word=tr_t.word),
        "nasal_labial": nasal[nasal.context_group == "before_labial"].assign(
            start=lambda d: d.n_start, end=lambda d: d.n_end, word=lambda d: d.word
        ),
        "nasal_alveolar": nasal[nasal.context_group == "before_alveolar"].assign(
            start=lambda d: d.n_start, end=lambda d: d.n_end, word=lambda d: d.word
        ),
    }


PROCESSES = [
    {
        "process": "flapping_voicing",
        "process_key": "flap_process",
        "control_key": "clear_t",
        "target": "phone_cons_voice",
        "canonical": "voiceless",
        "surface": "voiced",
        "audio_surface": "voiced",
        "audio_canonical": "voiceless",
        "audio_head": "voice",
    },
    {
        "process": "tr_affrication",
        "process_key": "tr_process",
        "control_key": "clear_t",
        "target": "phone_manner",
        "canonical": "stop",
        "surface": "affricate",
        "audio_surface": "affricate",
        "audio_canonical": "stop",
        "audio_head": "manner",
    },
    {
        "process": "tr_retraction",
        "process_key": "tr_process",
        "control_key": "clear_t",
        "target": "phone_cons_place",
        "canonical": "alveolar",
        "surface": "postalveolar",
        "audio_surface": "postalveolar",
        "audio_canonical": "alveolar",
        "audio_head": "place",
    },
    {
        "process": "nasal_labial_assimilation",
        "process_key": "nasal_labial",
        "control_key": "nasal_alveolar",
        "target": "phone_cons_place",
        "canonical": "alveolar",
        "surface": "bilabial",
        "audio_surface": "labial",
        "audio_canonical": "alveolar",
        "audio_head": "place",
    },
]


def attach_frames(meta: pd.DataFrame, intervals: pd.DataFrame, protocol: str, condition: str) -> pd.DataFrame:
    grouped = {str(u): g for u, g in meta.groupby("utterance_id", sort=False)}
    rows = []
    for n, r in enumerate(intervals.itertuples(index=False)):
        g = grouped.get(str(r.utterance_id))
        if g is None:
            continue
        sl = g[(g.time_sec >= r.start) & (g.time_sec <= r.end)]
        if sl.empty:
            continue
        token_id = f"{protocol}|{condition}|{r.utterance_id}|{r.start:.5f}|{n}"
        part = sl.copy()
        part["token_id"] = token_id
        part["condition"] = condition
        part["word"] = r.word
        part["interval_start"] = r.start
        part["interval_end"] = r.end
        part["paper_speaker_id"] = str(r.speaker_id)
        rows.append(part)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def load_predictions(system: str, protocol: str, target: str, seed: int) -> pd.DataFrame:
    path = PRED / system / protocol / target / f"seed{seed}.csv.gz"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def main():
    contexts = load_contexts()
    name_index = {name: i for i, name in enumerate(PHONOQ_NAMES)}
    inventory_rows = []
    token_rows = []

    for protocol in PROTOCOLS:
        meta = pd.read_csv(
            ROOT / "outputs/final_v2/features" / protocol / "test" / "meta.csv.gz",
            low_memory=False,
        )
        meta["utterance_id"] = meta.utterance_id.astype(str)
        meta["phone_base"] = meta.phone.map(base_phone)
        meta["frame_index"] = np.arange(len(meta), dtype=np.int64)
        probs = np.load(
            ROOT / "outputs/final_v2/features" / protocol / "test" / "phonoq_probs.npy",
            mmap_mode="r",
        )
        if len(probs) != len(meta):
            raise RuntimeError(f"{protocol} phonoq_probs {probs.shape} vs meta {len(meta)}")

        frame_tables = {}
        for key, intervals in contexts.items():
            frame_tables[key] = attach_frames(meta, intervals, protocol, key)

        for spec in PROCESSES:
            for role, key in (("process", spec["process_key"]), ("control", spec["control_key"])):
                frames = frame_tables[key]
                n_tokens = frames.token_id.nunique() if len(frames) else 0
                n_spk = frames.speaker_id.nunique() if len(frames) else 0
                inventory_rows.append({
                    "protocol": protocol,
                    "process": spec["process"],
                    "role": role,
                    "context_key": key,
                    "target": spec["target"],
                    "canonical_class": spec["canonical"],
                    "surface_class": spec["surface"],
                    "n_tokens": int(n_tokens),
                    "n_frames": int(len(frames)),
                    "n_speakers": int(n_spk),
                    "n_utterances": int(frames.utterance_id.nunique()) if len(frames) else 0,
                })

            for system in SYSTEMS:
                for seed in SEEDS:
                    raw_pred = load_predictions(system, protocol, spec["target"], seed)
                    cols = ["frame_index", "label_pred", f"prob_{spec['canonical']}", f"prob_{spec['surface']}"]
                    if spec["surface"] == "bilabial":
                        cols.append("prob_labiodental")
                    pred = raw_pred[cols].copy()
                    for role, key in (("process", spec["process_key"]), ("control", spec["control_key"])):
                        frames = frame_tables[key]
                        if frames.empty:
                            continue
                        joined = frames.merge(pred, on="frame_index", how="inner")
                        if joined.empty:
                            continue
                        joined["audio_surface"] = probs[joined.frame_index.to_numpy(), name_index[spec["audio_surface"]]]
                        joined["audio_canonical"] = probs[joined.frame_index.to_numpy(), name_index[spec["audio_canonical"]]]
                        joined["audio_score"] = joined.audio_surface - joined.audio_canonical
                        joined["canonical_hit"] = (joined.label_pred == spec["canonical"]).astype(float)
                        joined["surface_hit"] = (joined.label_pred == spec["surface"]).astype(float)
                        if spec["surface"] == "bilabial":
                            joined["labiodental_hit"] = (joined.label_pred == "labiodental").astype(float)
                        else:
                            joined["labiodental_hit"] = np.nan
                        tok = joined.groupby("token_id").agg(
                            n_frames=("frame_index", "size"),
                            speaker_id=("speaker_id", "first"),
                            utterance_id=("utterance_id", "first"),
                            word=("word", "first"),
                            canonical_accuracy=("canonical_hit", "mean"),
                            surface_rate=("surface_hit", "mean"),
                            mean_prob_canonical=(f"prob_{spec['canonical']}", "mean"),
                            mean_prob_surface=(f"prob_{spec['surface']}", "mean"),
                            audio_score=("audio_score", "mean"),
                            labiodental_rate=("labiodental_hit", "mean"),
                        ).reset_index()
                        tok.insert(0, "protocol", protocol)
                        tok.insert(1, "process", spec["process"])
                        tok.insert(2, "role", role)
                        tok.insert(3, "system", system)
                        tok.insert(4, "source", "supplementary" if "hubert" in system else "accepted_paper")
                        tok.insert(5, "seed", seed)
                        tok.insert(6, "target", spec["target"])
                        token_rows.append(tok)

    inventory = pd.DataFrame(inventory_rows)
    tokens = pd.concat(token_rows, ignore_index=True)

    speaker = (
        tokens.groupby(
            ["protocol", "process", "role", "system", "source", "seed", "target", "speaker_id"],
            as_index=False,
        )
        .agg(
            n_tokens=("token_id", "nunique"),
            n_frames=("n_frames", "sum"),
            canonical_accuracy=("canonical_accuracy", "mean"),
            surface_rate=("surface_rate", "mean"),
            mean_prob_canonical=("mean_prob_canonical", "mean"),
            mean_prob_surface=("mean_prob_surface", "mean"),
            audio_score=("audio_score", "mean"),
            labiodental_rate=("labiodental_rate", "mean"),
        )
    )

    seed_rows = []
    summary_rows = []
    for (protocol, process, system, seed), g in tokens.groupby(["protocol", "process", "system", "seed"]):
        proc = g[g.role == "process"]
        ctrl = g[g.role == "control"]
        sp = speaker[
            (speaker.protocol == protocol)
            & (speaker.process == process)
            & (speaker.system == system)
            & (speaker.seed == seed)
        ]
        sp_p = sp[sp.role == "process"].set_index("speaker_id")
        sp_c = sp[sp.role == "control"].set_index("speaker_id")
        paired = sp_p.join(sp_c, lsuffix="_process", rsuffix="_control", how="inner")
        def mean_or_nan(s):
            return float(s.mean()) if len(s) else np.nan
        row = {
            "protocol": protocol,
            "process": process,
            "system": system,
            "source": "supplementary" if "hubert" in system else "accepted_paper",
            "seed": seed,
            "target": proc.target.iloc[0] if len(proc) else ctrl.target.iloc[0],
            "n_process_tokens": int(proc.token_id.nunique()) if len(proc) else 0,
            "n_control_tokens": int(ctrl.token_id.nunique()) if len(ctrl) else 0,
            "n_process_speakers": int(proc.speaker_id.nunique()) if len(proc) else 0,
            "n_control_speakers": int(ctrl.speaker_id.nunique()) if len(ctrl) else 0,
            "n_paired_speakers": int(len(paired)),
            "process_canonical_accuracy": mean_or_nan(proc.canonical_accuracy),
            "control_canonical_accuracy": mean_or_nan(ctrl.canonical_accuracy),
            "process_surface_rate": mean_or_nan(proc.surface_rate),
            "control_surface_rate": mean_or_nan(ctrl.surface_rate),
            "process_prob_canonical": mean_or_nan(proc.mean_prob_canonical),
            "control_prob_canonical": mean_or_nan(ctrl.mean_prob_canonical),
            "process_prob_surface": mean_or_nan(proc.mean_prob_surface),
            "control_prob_surface": mean_or_nan(ctrl.mean_prob_surface),
            "process_audio_score": mean_or_nan(proc.audio_score),
            "control_audio_score": mean_or_nan(ctrl.audio_score),
        }
        row["delta_canonical_accuracy"] = row["process_canonical_accuracy"] - row["control_canonical_accuracy"]
        row["delta_surface_rate"] = row["process_surface_rate"] - row["control_surface_rate"]
        row["delta_prob_surface"] = row["process_prob_surface"] - row["control_prob_surface"]
        if len(paired):
            row["paired_delta_canonical_accuracy"] = float(
                (paired.canonical_accuracy_process - paired.canonical_accuracy_control).mean()
            )
            row["paired_delta_surface_rate"] = float(
                (paired.surface_rate_process - paired.surface_rate_control).mean()
            )
            row["n_speakers_surface_positive"] = int(
                (paired.surface_rate_process - paired.surface_rate_control > 0).sum()
            )
        else:
            row["paired_delta_canonical_accuracy"] = np.nan
            row["paired_delta_surface_rate"] = np.nan
            row["n_speakers_surface_positive"] = 0
        if len(proc) >= 3 and proc.audio_score.nunique() > 1 and proc.surface_rate.nunique() > 1:
            row["process_audio_surface_spearman"] = float(proc.audio_score.corr(proc.surface_rate, method="spearman"))
        else:
            row["process_audio_surface_spearman"] = np.nan
        seed_rows.append(row)

    by_seed = pd.DataFrame(seed_rows)

    for (protocol, process, system), g in by_seed.groupby(["protocol", "process", "system"]):
        def consistent(col):
            vals = g[col].dropna().to_numpy()
            if len(vals) < 3:
                return False
            signs = np.sign(vals)
            signs = signs[signs != 0]
            return len(signs) > 0 and len(set(signs.tolist())) == 1
        summary_rows.append({
            "protocol": protocol,
            "process": process,
            "system": system,
            "source": g.source.iloc[0],
            "target": g.target.iloc[0],
            "n_process_tokens": int(g.n_process_tokens.iloc[0]),
            "n_control_tokens": int(g.n_control_tokens.iloc[0]),
            "n_process_speakers": int(g.n_process_speakers.max()),
            "n_paired_speakers": int(g.n_paired_speakers.max()),
            "mean_process_canonical_accuracy": g.process_canonical_accuracy.mean(),
            "mean_control_canonical_accuracy": g.control_canonical_accuracy.mean(),
            "mean_delta_canonical_accuracy": g.delta_canonical_accuracy.mean(),
            "canonical_delta_same_sign_across_seeds": consistent("delta_canonical_accuracy"),
            "mean_process_surface_rate": g.process_surface_rate.mean(),
            "mean_control_surface_rate": g.control_surface_rate.mean(),
            "mean_delta_surface_rate": g.delta_surface_rate.mean(),
            "surface_delta_same_sign_across_seeds": consistent("delta_surface_rate"),
            "mean_process_prob_surface": g.process_prob_surface.mean(),
            "mean_control_prob_surface": g.control_prob_surface.mean(),
            "mean_delta_prob_surface": g.delta_prob_surface.mean(),
            "prob_surface_delta_same_sign_across_seeds": consistent("delta_prob_surface"),
            "mean_paired_delta_surface_rate": g.paired_delta_surface_rate.mean(),
            "paired_surface_same_sign_across_seeds": consistent("paired_delta_surface_rate"),
            "mean_process_audio_score": g.process_audio_score.mean(),
            "mean_control_audio_score": g.control_audio_score.mean(),
            "mean_audio_surface_spearman": g.process_audio_surface_spearman.mean(),
            "audio_spearman_same_sign_across_seeds": consistent("process_audio_surface_spearman"),
        })

    summary = pd.DataFrame(summary_rows)
    # system difference on the seed-mean surface delta
    wide_bits = []
    for (protocol, process), g in summary.groupby(["protocol", "process"]):
        wp = g[g.system == "wavlm+phonoq_a0.75"]
        wh = g[g.system == "wavlm+hubert_a0.75"]
        if len(wp) != 1 or len(wh) != 1:
            continue
        wp = wp.iloc[0]
        wh = wh.iloc[0]
        wide_bits.append({
            "protocol": protocol,
            "process": process,
            "phonoq_minus_hubert_delta_surface_rate": wp.mean_delta_surface_rate - wh.mean_delta_surface_rate,
            "phonoq_minus_hubert_delta_canonical_accuracy": wp.mean_delta_canonical_accuracy - wh.mean_delta_canonical_accuracy,
            "phonoq_minus_hubert_delta_prob_surface": wp.mean_delta_prob_surface - wh.mean_delta_prob_surface,
        })
    if wide_bits:
        summary = summary.merge(pd.DataFrame(wide_bits), on=["protocol", "process"], how="left")

    inventory.to_csv(OUT / "context_inventory.csv", index=False)
    tokens.to_csv(OUT / "context_results_by_token.csv", index=False)
    speaker.to_csv(OUT / "context_results_by_speaker.csv", index=False)
    by_seed.to_csv(OUT / "context_results_by_seed.csv", index=False)
    summary.to_csv(OUT / "context_comparison_summary.csv", index=False)
    print(inventory.to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
