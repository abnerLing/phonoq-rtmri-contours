from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


PHONOQ_FEATURE_KIND = {
    "phonoq_embed": "conformer",
    "phonoq_embed_p50": "conformer",
    "phonoq_probs": "probs",
    "phonoq_logits": "logits",
}


def load_phonoq_model(ckpt_path: Path, phonoq_code_dir: Path, device: torch.device):
    sys.path.insert(0, str(phonoq_code_dir))
    from wav2vec_phonoq_finetune_conf import Wav2VecPhonoQFineTuner

    print(f"Loading PhonoQ checkpoint: {ckpt_path}", flush=True)
    model = Wav2VecPhonoQFineTuner.load_from_checkpoint(str(ckpt_path), map_location="cpu")
    model.eval()
    model.to(device)
    return model


def feature_mask_from_encoder(model, attention_mask: torch.Tensor, t_feat: int) -> torch.Tensor:
    device = attention_mask.device
    audio_lengths = attention_mask.sum(dim=-1)

    if hasattr(model.encoder, "_get_feat_extract_output_lengths"):
        feat_lengths = model.encoder._get_feat_extract_output_lengths(audio_lengths).to(device)
    else:
        feat_lengths = torch.full(
            (attention_mask.shape[0],),
            t_feat,
            device=device,
            dtype=torch.long,
        )

    t_idx = torch.arange(t_feat, device=device).unsqueeze(0).expand(attention_mask.shape[0], t_feat)
    return t_idx < feat_lengths.unsqueeze(1)


@torch.no_grad()
def extract_exact_phonoq_head_outputs(model, conf):
    h = model.phonoq_heads.post_dropout(conf)

    logits_manner = model.phonoq_heads.head_manner(h)
    logits_vowel = model.phonoq_heads.head_vowel(h)
    logits_place = model.phonoq_heads.head_place(h)
    logits_voice = model.phonoq_heads.head_voice(h)

    logits = torch.cat(
        [logits_manner, logits_vowel, logits_place, logits_voice],
        dim=-1,
    )

    probs = torch.cat(
        [
            torch.softmax(logits_manner, dim=-1),
            torch.softmax(logits_vowel, dim=-1),
            torch.softmax(logits_place, dim=-1),
            torch.softmax(logits_voice, dim=-1),
        ],
        dim=-1,
    )

    return logits, probs


@torch.no_grad()
def extract_phonoq_sequence_from_numpy(
    wav_np: np.ndarray,
    sr: int,
    model,
    device: torch.device,
    feature_kind: str = "conformer",
) -> np.ndarray:
    audio = np.asarray(wav_np, dtype=np.float32)

    inputs = model.feature_extractor(
        audio,
        sampling_rate=sr,
        return_tensors="pt",
        padding=True,
    )

    input_values = inputs["input_values"].to(device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_values, dtype=torch.long)
    attention_mask = attention_mask.to(device)

    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        enc_out = model.encoder(
            input_values=input_values,
            attention_mask=attention_mask,
            output_hidden_states=False,
        )

        hidden = enc_out.last_hidden_state
        _, t_feat, _ = hidden.shape
        enc_mask = feature_mask_from_encoder(model, attention_mask, t_feat)

        pre = model.phonoq_heads.layer_norm(hidden)
        pre = model.phonoq_heads.proj(pre)

        conf = model.phonoq_heads.encoder(pre, enc_mask)

        if feature_kind == "preconformer":
            x = pre
        elif feature_kind == "conformer":
            x = conf
        elif feature_kind in {"logits", "probs", "conformer_plus_probs", "preconformer_plus_probs"}:
            logits, probs = extract_exact_phonoq_head_outputs(model, conf)

            if feature_kind == "logits":
                x = logits
            elif feature_kind == "probs":
                x = probs
            elif feature_kind == "conformer_plus_probs":
                x = torch.cat([conf, probs], dim=-1)
            elif feature_kind == "preconformer_plus_probs":
                x = torch.cat([pre, probs], dim=-1)
            else:
                raise ValueError(feature_kind)
        else:
            raise ValueError(f"Unknown PhonoQ feature_kind: {feature_kind}")

    return x.squeeze(0).detach().float().cpu().numpy().astype(np.float32)


def sample_features_at_times(
    feats: np.ndarray,
    times_sec: np.ndarray,
    duration_sec: float,
    pool_ms: float = 25.0,
    pool_stat: str = "mean",
) -> np.ndarray:
    feats = np.asarray(feats, dtype=np.float32)
    times_sec = np.asarray(times_sec, dtype=np.float32)

    n, d = feats.shape
    duration_sec = max(float(duration_sec), 1e-8)

    if n <= 1:
        center = np.repeat(feats[:1], len(times_sec), axis=0)
        if pool_stat == "mean":
            return center.astype(np.float32)
        if pool_stat == "meanstd":
            return np.concatenate([center, np.zeros_like(center)], axis=-1).astype(np.float32)
        raise ValueError(pool_stat)

    if pool_stat not in {"mean", "meanstd"}:
        raise ValueError(pool_stat)

    half_sec = float(pool_ms) / 1000.0 / 2.0
    feat_times = (np.arange(n, dtype=np.float32) + 0.5) * duration_sec / n

    out_mean = np.empty((len(times_sec), d), dtype=np.float32)
    out_std = np.empty((len(times_sec), d), dtype=np.float32) if pool_stat == "meanstd" else None

    for i, t in enumerate(times_sec):
        lo = float(t) - half_sec
        hi = float(t) + half_sec
        mask = (feat_times >= lo) & (feat_times <= hi)

        if not np.any(mask):
            idx = int(np.rint((float(t) / duration_sec) * (n - 1)))
            idx = max(0, min(idx, n - 1))
            w = feats[idx:idx + 1]
        else:
            w = feats[mask]

        out_mean[i] = w.mean(axis=0)
        if out_std is not None:
            out_std[i] = w.std(axis=0)

    if pool_stat == "mean":
        return out_mean.astype(np.float32)

    return np.concatenate([out_mean, out_std], axis=-1).astype(np.float32)


def maybe_normalize(feats: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return feats
    if mode == "utterance_z":
        mu = feats.mean(axis=0, keepdims=True)
        sd = feats.std(axis=0, keepdims=True)
        return ((feats - mu) / (sd + 1e-6)).astype(np.float32)
    raise ValueError(f"Unknown PhonoQ feature_norm: {mode}")
