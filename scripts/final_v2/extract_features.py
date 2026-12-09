#!/usr/bin/env python3
"""
Final-v2 contour-aligned feature extraction.

Core design:
  one row = one contour frame/window
  contour frames are the canonical timeline
  SSL/audio features are locally pooled around each contour-frame timestamp
  training targets are derived later in 02_train.py

This script builds:
  outputs/final_v2/features/<protocol>/<split>/
    meta.csv.gz
    contour.npy
    wavlm.npy                  optional
    hubert.npy                 optional
    xlsr.npy                   optional
    phonoq_head.npy            optional
    phonoq_conformer.npy       optional
    manifest.json
"""

from __future__ import annotations

import os
import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from src.annot16_contours import load_track_mat, make_windows
from phonoq_extract_utils import (
    PHONOQ_FEATURE_KIND,
    load_phonoq_model,
    extract_phonoq_sequence_from_numpy,
    sample_features_at_times as sample_phonoq_features_at_times,
    maybe_normalize as maybe_normalize_phonoq,
)

# Local aliases for final-v2 experiments.
# These reuse the same PhonoQ internal feature kind but save to a different .npy name.
PHONOQ_FEATURE_KIND = dict(PHONOQ_FEATURE_KIND)

if "phonoq_embed" in PHONOQ_FEATURE_KIND:
    PHONOQ_FEATURE_KIND.setdefault("phonoq_embed_p50", PHONOQ_FEATURE_KIND["phonoq_embed"])
elif "phonoq_conformer" in PHONOQ_FEATURE_KIND:
    PHONOQ_FEATURE_KIND.setdefault("phonoq_embed_p50", PHONOQ_FEATURE_KIND["phonoq_conformer"])
else:
    # Most recent PhonoQ extractor names the 512-D representation "conformer".
    PHONOQ_FEATURE_KIND.setdefault("phonoq_embed_p50", "conformer")


FPS_DEFAULT = 83.0

PHONEMES = [
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH",
    "EH", "ER", "EY",
    "F", "G", "HH",
    "IH", "IY",
    "JH", "K", "L", "M", "N", "NG",
    "OW", "OY",
    "P", "R", "S", "SH",
    "T", "TH",
    "UH", "UW",
    "V", "W", "Y", "Z", "ZH",
]
PHONEME_SET = set(PHONEMES)


def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


@dataclass
class Interval:
    start: float
    end: float
    label: str


def normalize_phone_label(phone: str) -> str:
    phone = str(phone).strip().upper()
    if phone == "H":
        phone = "HH"
    phone = re.sub(r"^([A-Z]+)[012]$", r"\1", phone)
    return phone


def parse_textgrid_intervals(textgrid_path: Path, tier_name: str = "phones") -> List[Interval]:
    lines = textgrid_path.read_text(errors="ignore").splitlines()

    intervals = []
    in_tier = False
    current = {}

    for line in lines:
        s = line.strip()

        if s.startswith("name = "):
            name = s.split("=", 1)[1].strip().strip('"')
            in_tier = name.lower() == tier_name.lower()
            continue

        if not in_tier:
            continue

        if s.startswith("intervals ["):
            if {"xmin", "xmax", "text"} <= set(current.keys()):
                intervals.append(Interval(current["xmin"], current["xmax"], current["text"]))
            current = {}
            continue

        if s.startswith("xmin = "):
            current["xmin"] = float(s.split("=", 1)[1].strip())
        elif s.startswith("xmax = "):
            current["xmax"] = float(s.split("=", 1)[1].strip())
        elif s.startswith("text = "):
            raw_phone = s.split("=", 1)[1].strip().strip('"').strip()
            current["text"] = normalize_phone_label(raw_phone)

    if {"xmin", "xmax", "text"} <= set(current.keys()):
        intervals.append(Interval(current["xmin"], current["xmax"], current["text"]))

    intervals = [iv for iv in intervals if iv.end > iv.start]

    if not intervals:
        raise ValueError(f"No intervals found for tier={tier_name} in {textgrid_path}")

    return intervals


def assign_intervals(times: np.ndarray, intervals: Sequence[Interval]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = np.full(len(times), "", dtype=object)
    starts = np.full(len(times), np.nan, dtype=np.float32)
    ends = np.full(len(times), np.nan, dtype=np.float32)

    j = 0
    for i, t in enumerate(times):
        while j + 1 < len(intervals) and t >= intervals[j].end:
            j += 1
        if j < len(intervals):
            iv = intervals[j]
            if iv.start <= t < iv.end:
                labels[i] = iv.label
                starts[i] = iv.start
                ends[i] = iv.end

    return labels, starts, ends


def load_contour_windows_mat(path: Path, fps: float, radius: int, normalize: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    contour = load_track_mat(path, normalize=normalize)
    x = np.asarray(contour["x"], dtype=np.float32)

    windows_out = make_windows(x, radius=radius)
    if isinstance(windows_out, tuple):
        windows = windows_out[0]
    else:
        windows = windows_out

    windows = np.asarray(windows, dtype=np.float32)
    frame_idx = np.arange(x.shape[0], dtype=np.int64)
    time_sec = frame_idx.astype(np.float32) / float(fps)

    if len(windows) != len(frame_idx):
        raise ValueError(f"Window/frame mismatch for {path}: windows={len(windows)} frames={len(frame_idx)}")

    return windows, frame_idx, time_sec


@dataclass
class ModelSpec:
    name: str
    hf_id: str
    auto_class: str = "AutoModel"
    feature_mode: str = "last_hidden_state"
    trust_remote_code: bool = False
    sample_rate: int = 16000


def load_model_specs(path: Path) -> Dict[str, ModelSpec]:
    data = json.loads(path.read_text())
    return {name: ModelSpec(name=name, **d) for name, d in data.items()}


def load_feature_model(spec: ModelSpec, device: str):
    from transformers import AutoFeatureExtractor, AutoModel, AutoModelForAudioClassification, AutoProcessor

    try:
        processor = AutoProcessor.from_pretrained(spec.hf_id, trust_remote_code=spec.trust_remote_code)
    except Exception:
        processor = AutoFeatureExtractor.from_pretrained(spec.hf_id, trust_remote_code=spec.trust_remote_code)

    if spec.auto_class == "AutoModelForAudioClassification":
        model = AutoModelForAudioClassification.from_pretrained(
            spec.hf_id,
            trust_remote_code=spec.trust_remote_code,
        )
    elif spec.auto_class == "AutoModel":
        model = AutoModel.from_pretrained(
            spec.hf_id,
            trust_remote_code=spec.trust_remote_code,
        )
    else:
        raise ValueError(f"Unsupported auto_class={spec.auto_class} for {spec.name}")

    model.eval().to(device)
    return processor, model


def read_audio(path: Path, target_sr: int) -> Tuple[np.ndarray, int]:
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)

    if sr != target_sr:
        from scipy.signal import resample_poly
        g = math.gcd(int(sr), int(target_sr))
        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
        sr = target_sr

    return wav.astype(np.float32), int(sr)


def extract_sequence(processor, model, wav: np.ndarray, sr: int, spec: ModelSpec, device: str) -> np.ndarray:
    import torch

    inputs = processor(wav, sampling_rate=sr, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}

    with torch.no_grad():
        try:
            out = model(**inputs, output_hidden_states=True, return_dict=True)
        except TypeError:
            out = model(**inputs)

    mode = spec.feature_mode
    seq = None

    if mode == "last_hidden_state":
        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            seq = out.last_hidden_state
        elif hasattr(out, "hidden_states") and out.hidden_states is not None:
            seq = out.hidden_states[-1]

    elif mode == "logits":
        if hasattr(out, "logits") and out.logits is not None:
            seq = out.logits
        elif isinstance(out, dict) and "logits" in out:
            seq = out["logits"]

    elif mode.startswith("hidden_states["):
        idx = int(mode[len("hidden_states["):-1])
        seq = out.hidden_states[idx]

    else:
        raise ValueError(f"Unknown feature_mode={mode}")

    if seq is None:
        raise RuntimeError(f"Could not extract feature_mode={mode} from model={spec.name}")

    # Expected [B,T,D]. If [B,D], make one pseudo-frame.
    if seq.ndim == 2:
        seq = seq[:, None, :]
    if seq.ndim != 3:
        raise RuntimeError(f"Expected [B,T,D] for {spec.name}, got {tuple(seq.shape)}")

    return seq[0].detach().cpu().float().numpy().astype(np.float32)


def sequence_times(n_frames: int, wav_len: int, sr: int, model) -> np.ndarray:
    duration = wav_len / float(sr)
    ratio = getattr(getattr(model, "config", None), "inputs_to_logits_ratio", None)

    if ratio:
        stride = float(ratio) / float(sr)
        times = (np.arange(n_frames, dtype=np.float32) + 0.5) * stride
        if len(times) and times[-1] > duration + 0.5:
            times = (np.arange(n_frames, dtype=np.float32) + 0.5) * (duration / n_frames)
    else:
        times = (np.arange(n_frames, dtype=np.float32) + 0.5) * (duration / n_frames)

    return times.astype(np.float32)


def pool_to_times(seq: np.ndarray, seq_times: np.ndarray, target_times: np.ndarray, pool_ms: float) -> np.ndarray:
    half = pool_ms / 1000.0 / 2.0
    out = np.empty((len(target_times), seq.shape[1]), dtype=np.float32)

    left = np.searchsorted(seq_times, target_times - half, side="left")
    right = np.searchsorted(seq_times, target_times + half, side="right")

    for i, (l, r, t) in enumerate(zip(left, right, target_times)):
        if r > l:
            out[i] = seq[l:r].mean(axis=0)
        else:
            j = int(np.argmin(np.abs(seq_times - t)))
            out[i] = seq[j]

    return out


def build_arg_parser():
    ap = argparse.ArgumentParser()

    ap.add_argument("--source_manifest", default="configs/final_v2/source_manifest.csv")
    ap.add_argument("--model_config", default="configs/final_v2/feature_models.json")
    ap.add_argument(
        "--phonoq_ckpt",
        default=os.environ.get("PHONOQ_CKPT", "checkpoints/phonoq_en_best.ckpt"),
    )
    ap.add_argument("--phonoq_code_dir", default=".")
    ap.add_argument("--phonoq_dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--phonoq_feature_norm", choices=["none", "utterance_z"], default="none")
    ap.add_argument("--phonoq_pool_stat", choices=["mean", "meanstd"], default="mean")
    ap.add_argument("--protocol", required=True, choices=["unseen_speech", "unseen_speaker"])
    ap.add_argument("--split", required=True, choices=["train", "dev", "test"])

    ap.add_argument("--models", nargs="+", default=["contour"])
    ap.add_argument("--out_root", default="outputs/final_v2/features")

    ap.add_argument("--fps", type=float, default=FPS_DEFAULT)
    ap.add_argument("--radius", type=int, default=4)
    ap.add_argument("--contour_normalize", default="utterance_z")
    ap.add_argument("--pool_ms", type=float, default=25.0)

    ap.add_argument("--phone_tier", default="phones")
    ap.add_argument("--keep_inventory", default="phonemes", choices=["phonemes", "all_labeled"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit_utterances", type=int, default=None)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--inspect_one", action="store_true")
    ap.add_argument(
        "--reuse_existing_meta",
        action="store_true",
        help="Reuse existing meta.csv.gz in the output split directory and only add requested audio features.",
    )

    return ap



def extract_audio_features_reusing_meta(args, requested, audio_models, model_specs, loaded, device):
    """
    Reuse existing outputs/final_v2/features/<protocol>/<split>/meta.csv.gz
    and append audio features aligned to the existing contour-frame rows.

    This avoids recomputing contour windows and guarantees exact row alignment.
    """
    out_dir = Path(args.out_root) / args.protocol / args.split
    meta_path = out_dir / "meta.csv.gz"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing existing meta file: {meta_path}")

    meta = pd.read_csv(meta_path, low_memory=False)
    if "row_id" not in meta.columns or "utterance_id" not in meta.columns or "time_sec" not in meta.columns:
        raise ValueError(f"{meta_path} does not contain required columns row_id/utterance_id/time_sec")

    source = pd.read_csv(args.source_manifest, low_memory=False)
    source = source[(source["protocol"] == args.protocol) & (source["split"] == args.split)].copy()

    wav_by_utt = dict(zip(source["utterance_id"].astype(str), source["wav_path"].astype(str)))

    print(f"Reusing existing meta: {meta_path}")
    print(f"Rows: {len(meta):,}")
    print(f"Utterances in meta: {meta['utterance_id'].nunique():,}")
    print(f"Audio models to write: {audio_models}")

    feature_parts = {m: [] for m in audio_models}
    skipped = []

    # groupby(sort=False) preserves the current meta row order.
    for utt, g in tqdm(meta.groupby("utterance_id", sort=False), total=meta["utterance_id"].nunique(), desc=f"audio {args.protocol}/{args.split}"):
        utt = str(utt)
        if utt not in wav_by_utt:
            raise KeyError(f"Utterance {utt} is in meta but not in source manifest for {args.protocol}/{args.split}")

        wav_path = Path(wav_by_utt[utt])
        target_times = g["time_sec"].to_numpy(dtype=np.float32)

        try:
            wav, sr = read_audio(wav_path, target_sr=16000)

            for name in audio_models:
                if name in PHONOQ_FEATURE_KIND:
                    phonoq_model = loaded["__phonoq__"]
                    feature_kind = PHONOQ_FEATURE_KIND[name]
                    duration_sec = float(len(wav)) / float(sr)

                    seq = extract_phonoq_sequence_from_numpy(
                        wav_np=wav,
                        sr=sr,
                        model=phonoq_model,
                        device=next(phonoq_model.parameters()).device,
                        feature_kind=feature_kind,
                    )
                    seq = maybe_normalize_phonoq(seq, args.phonoq_feature_norm)

                    pooled = sample_phonoq_features_at_times(
                        seq,
                        target_times,
                        duration_sec=duration_sec,
                        pool_ms=args.pool_ms,
                        pool_stat=args.phonoq_pool_stat,
                    )

                    if args.phonoq_dtype == "float16":
                        pooled = pooled.astype(np.float16)
                    else:
                        pooled = pooled.astype(np.float32)

                else:
                    spec = model_specs[name]
                    processor, model = loaded[name]

                    seq = extract_sequence(processor, model, wav, sr, spec, device)
                    seq_t = sequence_times(len(seq), len(wav), sr, model)
                    pooled = pool_to_times(seq, seq_t, target_times, args.pool_ms).astype(np.float32)

                feature_parts[name].append(pooled)

                if args.inspect_one:
                    print(
                        f"\nINSPECT {utt} {name}: "
                        f"seq={seq.shape}, pooled={pooled.shape}, "
                        f"wav_dur={len(wav)/sr:.3f}s, rows={len(g)}",
                        flush=True,
                    )

            args.inspect_one = False

        except Exception as exc:
            skipped.append({"utterance_id": utt, "reason": repr(exc)})
            raise

    shapes = {}
    for name, parts in feature_parts.items():
        arr = np.concatenate(parts, axis=0)
        if len(arr) != len(meta):
            raise RuntimeError(f"Length mismatch for {name}: {len(arr)} vs meta={len(meta)}")

        out_path = out_dir / f"{name}.npy"
        np.save(out_path, arr)
        shapes[name] = list(arr.shape)
        print(f"Saved {name}: {arr.shape} -> {out_path}", flush=True)

    # Save/update audio extraction manifest.
    audio_manifest = {
        "protocol": args.protocol,
        "split": args.split,
        "mode": "reuse_existing_meta",
        "n_rows": int(len(meta)),
        "n_utterances": int(meta["utterance_id"].nunique()),
        "models": audio_models,
        "feature_shapes": shapes,
        "pool_ms": args.pool_ms,
        "source_manifest": str(args.source_manifest),
        "model_config": str(args.model_config),
    }
    (out_dir / f"audio_manifest_{'_'.join(audio_models)}.json").write_text(json.dumps(audio_manifest, indent=2))

    # Also update main manifest.json if present.
    main_manifest_path = out_dir / "manifest.json"
    if main_manifest_path.exists():
        man = json.loads(main_manifest_path.read_text())
        man.setdefault("models", [])
        for name in audio_models:
            if name not in man["models"]:
                man["models"].append(name)
        man.setdefault("feature_shapes", {})
        man["feature_shapes"].update(shapes)
        man["last_audio_update"] = audio_manifest
        main_manifest_path.write_text(json.dumps(man, indent=2))

    print("\nDone audio feature extraction:")
    print(json.dumps(audio_manifest, indent=2))


def main():
    args = build_arg_parser().parse_args()

    out_dir = Path(args.out_root) / args.protocol / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    done_marker = out_dir / "DONE"
    if args.skip_existing and done_marker.exists():
        print(f"Already complete, skipping: {out_dir}")
        return

    requested = args.models
    if requested == ["all"]:
        requested = ["contour", "wavlm", "hubert", "xlsr", "phonoq_head", "phonoq_conformer"]
    requested = list(dict.fromkeys(requested))

    if "contour" not in requested:
        requested = ["contour"] + requested

    source = pd.read_csv(args.source_manifest)
    df = source[(source["protocol"] == args.protocol) & (source["split"] == args.split)].copy()
    if args.limit_utterances is not None:
        df = df.head(args.limit_utterances).copy()

    if df.empty:
        raise ValueError(f"No manifest rows for protocol={args.protocol}, split={args.split}")

    audio_models = [m for m in requested if m != "contour"]

    loaded = {}
    model_specs = {}
    device = "cpu"

    if audio_models:
        import torch

        device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

        generic_audio_models = [m for m in audio_models if m not in PHONOQ_FEATURE_KIND]
        phonoq_audio_models = [m for m in audio_models if m in PHONOQ_FEATURE_KIND]

        if generic_audio_models:
            model_specs = load_model_specs(Path(args.model_config))

            for name in generic_audio_models:
                if name not in model_specs:
                    raise KeyError(f"Model {name!r} not found in {args.model_config}")
                print(f"Loading {name}: {model_specs[name].hf_id}", flush=True)
                loaded[name] = load_feature_model(model_specs[name], device)

        if phonoq_audio_models:
            loaded["__phonoq__"] = load_phonoq_model(
                ckpt_path=Path(args.phonoq_ckpt),
                phonoq_code_dir=Path(args.phonoq_code_dir),
                device=torch.device(device),
            )
            print("PhonoQ feature models requested:", phonoq_audio_models, flush=True)

    if any(m in PHONOQ_FEATURE_KIND for m in audio_models) and not args.reuse_existing_meta:
        raise ValueError("PhonoQ feature extraction currently requires --reuse_existing_meta.")

    if args.reuse_existing_meta:
        if not audio_models:
            raise ValueError("--reuse_existing_meta is only useful for audio models; requested only contour.")
        extract_audio_features_reusing_meta(
            args=args,
            requested=requested,
            audio_models=audio_models,
            model_specs=model_specs,
            loaded=loaded,
            device=device,
        )
        return

    meta_parts = []
    feature_parts = {m: [] for m in requested}
    skipped = []

    for row in tqdm(df.itertuples(index=False), total=len(df), desc=f"{args.protocol}/{args.split}"):
        utterance_id = str(row.utterance_id)
        speaker_id = str(row.speaker_id)
        contour_path = Path(row.contour_path)
        textgrid_path = Path(row.textgrid_path)
        wav_path = Path(row.wav_path)

        try:
            contour_windows, frame_idx, time_sec = load_contour_windows_mat(
                contour_path,
                fps=args.fps,
                radius=args.radius,
                normalize=args.contour_normalize,
            )

            intervals = parse_textgrid_intervals(textgrid_path, tier_name=args.phone_tier)
            phone, phone_start, phone_end = assign_intervals(time_sec, intervals)

            if args.keep_inventory == "phonemes":
                keep = np.array([p in PHONEME_SET for p in phone], dtype=bool)
            else:
                keep = np.array([str(p).strip() != "" for p in phone], dtype=bool)

            if keep.sum() == 0:
                skipped.append({
                    "utterance_id": utterance_id,
                    "reason": "no kept phone labels",
                })
                continue

            contour_windows = contour_windows[keep].astype(np.float32)
            frame_idx_keep = frame_idx[keep]
            time_sec_keep = time_sec[keep]
            phone_keep = phone[keep]
            phone_start_keep = phone_start[keep]
            phone_end_keep = phone_end[keep]

            m = pd.DataFrame({
                "row_id": [f"{utterance_id}:{int(i)}" for i in frame_idx_keep],
                "protocol": args.protocol,
                "split": args.split,
                "speaker_id": speaker_id,
                "utterance_id": utterance_id,
                "task_name": str(row.task_name),
                "task_family": str(row.task_family),
                "rep": "" if pd.isna(row.rep) else str(row.rep),
                "contour_frame_idx": frame_idx_keep.astype(int),
                "time_sec": time_sec_keep.astype(float),
                "phone": phone_keep.astype(str),
                "phone_start": phone_start_keep.astype(float),
                "phone_end": phone_end_keep.astype(float),
            })

            meta_parts.append(m)
            feature_parts["contour"].append(contour_windows)

            if audio_models:
                wav, sr = read_audio(wav_path, target_sr=16000)

                for name in audio_models:
                    spec = model_specs[name]
                    processor, model = loaded[name]

                    seq = extract_sequence(processor, model, wav, sr, spec, device)
                    seq_t = sequence_times(len(seq), len(wav), sr, model)
                    pooled = pool_to_times(seq, seq_t, time_sec_keep, args.pool_ms)

                    feature_parts[name].append(pooled.astype(np.float32))

                    if args.inspect_one:
                        print(
                            f"\nINSPECT {utterance_id} {name}: "
                            f"seq={seq.shape}, pooled={pooled.shape}, "
                            f"wav_dur={len(wav)/sr:.3f}s, contour_frames={len(time_sec)}",
                            flush=True,
                        )

                args.inspect_one = False

        except Exception as exc:
            skipped.append({
                "utterance_id": utterance_id,
                "reason": repr(exc),
            })

    if not meta_parts:
        raise RuntimeError(f"No usable rows for {args.protocol}/{args.split}. Skipped={len(skipped)}")

    meta = pd.concat(meta_parts, ignore_index=True)
    meta.to_csv(out_dir / "meta.csv.gz", index=False)

    shapes = {}
    for name, parts in feature_parts.items():
        if not parts:
            continue
        arr = np.concatenate(parts, axis=0)
        if len(arr) != len(meta):
            raise RuntimeError(f"Length mismatch for {name}: {len(arr)} vs meta={len(meta)}")
        np.save(out_dir / f"{name}.npy", arr)
        shapes[name] = list(arr.shape)
        print(f"Saved {name}: {arr.shape}", flush=True)

    skipped_df = pd.DataFrame(skipped)
    skipped_df.to_csv(out_dir / "skipped.csv", index=False)

    manifest_out = {
        "protocol": args.protocol,
        "split": args.split,
        "n_manifest_utterances": int(len(df)),
        "n_rows": int(len(meta)),
        "n_skipped_utterances": int(len(skipped_df)),
        "models": requested,
        "feature_shapes": shapes,
        "fps": args.fps,
        "radius": args.radius,
        "contour_normalize": args.contour_normalize,
        "pool_ms": args.pool_ms,
        "keep_inventory": args.keep_inventory,
        "source_manifest": str(args.source_manifest),
        "model_config": str(args.model_config),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest_out, indent=2))
    done_marker.write_text("ok\n")

    print("\nPhone counts:")
    print(meta["phone"].value_counts().sort_index().to_string())

    print("\nDone:")
    print(json.dumps(manifest_out, indent=2))


if __name__ == "__main__":
    main()
