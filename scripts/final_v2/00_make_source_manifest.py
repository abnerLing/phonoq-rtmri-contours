#!/usr/bin/env python3
"""
Build final-v2 source_manifest.csv for Annot-16.

Final-v2 design:
  - use only non-BVT / non-VCV utterances
  - match old split logic
  - one row per utterance per protocol
  - protocols:
      unseen_speech
      unseen_speaker

Expected data layout:
  DATA_ROOT/subXXX/alignment/*_text.TextGrid
  DATA_ROOT/subXXX/track/*_track.mat
  WAV_ROOT/*.wav
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


DEV_SPEAKERS = {"sub070", "sub071"}
TEST_SPEAKERS = {"sub072", "sub074"}

# Old defaults were:
#   dev:  vcv2, grandfather2, topic2
#   test: vcv3, grandfather1, topic1
# After no_bvt_vcv filtering, vcv2/vcv3 disappear.
UNSEEN_SPEECH_DEV_TASKS = {"grandfather2", "topic2"}
UNSEEN_SPEECH_TEST_TASKS = {"grandfather1", "topic1"}


def norm_key(path: Path) -> str:
    stem = path.stem
    stem = re.sub(r"_text$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"_track$", "", stem, flags=re.IGNORECASE)
    return stem.lower()


def parse_utterance_id(utt: str) -> dict:
    """
    Example:
      sub009_2drt_04_bvt_r1
      sub009_2drt_07_grandfather1_r1
      sub009_2drt_12_picture1
    """
    u = utt.lower()
    parts = u.split("_")

    if len(parts) < 4:
        return {
            "speaker_id": "",
            "session": "",
            "item_id": "",
            "task_name": u,
            "task_family": "other",
            "rep": "",
        }

    speaker_id = parts[0]
    session = parts[1]
    item_id = parts[2]

    rest = parts[3:]
    rep = ""
    if rest and re.fullmatch(r"r\d+", rest[-1]):
        rep = rest[-1]
        rest = rest[:-1]

    task_name = "_".join(rest)

    if task_name.startswith("vcv"):
        task_family = "vcv"
    elif task_name == "bvt" or "bvt" in task_name:
        task_family = "bvt"
    elif task_name.startswith("shibboleth"):
        task_family = "shibboleth"
    elif task_name.startswith("rainbow"):
        task_family = "rainbow"
    elif task_name.startswith("grandfather"):
        task_family = "grandfather"
    elif task_name.startswith("northwind"):
        task_family = "northwind"
    elif task_name.startswith("picture"):
        task_family = "picture"
    elif task_name.startswith("topic"):
        task_family = "topic"
    elif task_name.startswith("postures"):
        task_family = "postures"
    else:
        task_family = "other"

    return {
        "speaker_id": speaker_id,
        "session": session,
        "item_id": item_id,
        "task_name": task_name,
        "task_family": task_family,
        "rep": rep,
    }


def split_unseen_speaker(speaker_id: str) -> str:
    speaker_id = speaker_id.lower()
    if speaker_id in DEV_SPEAKERS:
        return "dev"
    if speaker_id in TEST_SPEAKERS:
        return "test"
    return "train"


def split_unseen_speech(task_name: str) -> str:
    task_name = task_name.lower()
    if task_name in UNSEEN_SPEECH_TEST_TASKS:
        return "test"
    if task_name in UNSEEN_SPEECH_DEV_TASKS:
        return "dev"
    return "train"


def collect_files(data_root: Path, wav_root: Path):
    textgrids = {}
    tracks = {}
    wavs = {}

    for p in sorted(data_root.glob("sub*/alignment/*.TextGrid")):
        textgrids[norm_key(p)] = p.resolve()

    for p in sorted(data_root.glob("sub*/track/*_track.mat")):
        tracks[norm_key(p)] = p.resolve()

    for p in sorted(wav_root.glob("*.wav")):
        wavs[norm_key(p)] = p.resolve()

    return textgrids, tracks, wavs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/75SpeakerAnnot16")
    ap.add_argument("--wav_root", default="data/75speaker_raw_downloads/extracted_wav_annot16")
    ap.add_argument("--out_dir", default="configs/final_v2")
    args = ap.parse_args()

    data_root = Path(args.data_root).expanduser().resolve()
    wav_root = Path(args.wav_root).expanduser().resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    textgrids, tracks, wavs = collect_files(data_root, wav_root)

    all_keys = sorted(set(textgrids) | set(tracks) | set(wavs))
    matched_keys = sorted(set(textgrids) & set(tracks) & set(wavs))

    all_rows = []
    for key in matched_keys:
        info = parse_utterance_id(key)
        all_rows.append({
            "utterance_id": key,
            "speaker_id": info["speaker_id"],
            "session": info["session"],
            "item_id": info["item_id"],
            "task_name": info["task_name"],
            "task_family": info["task_family"],
            "rep": info["rep"],
            "wav_path": str(wavs[key]),
            "textgrid_path": str(textgrids[key]),
            "contour_path": str(tracks[key]),
        })

    all_df = pd.DataFrame(all_rows).sort_values(
        ["speaker_id", "item_id", "task_name", "rep", "utterance_id"]
    )

    # Final-v2 filter: non-BVT / non-VCV only.
    df = all_df[~all_df["task_family"].isin(["bvt", "vcv"])].copy()

    source_rows = []

    for _, r in df.iterrows():
        rr = r.to_dict()
        rr["protocol"] = "unseen_speaker"
        rr["split"] = split_unseen_speaker(r["speaker_id"])
        source_rows.append(rr)

    for _, r in df.iterrows():
        rr = r.to_dict()
        rr["protocol"] = "unseen_speech"
        rr["split"] = split_unseen_speech(r["task_name"])
        source_rows.append(rr)

    source = pd.DataFrame(source_rows)

    first_cols = [
        "protocol",
        "split",
        "utterance_id",
        "speaker_id",
        "wav_path",
        "textgrid_path",
        "contour_path",
        "session",
        "item_id",
        "task_name",
        "task_family",
        "rep",
    ]
    source = source[first_cols + [c for c in source.columns if c not in first_cols]]

    # Missing report.
    missing_rows = []
    for key in all_keys:
        missing = []
        if key not in textgrids:
            missing.append("TextGrid")
        if key not in tracks:
            missing.append("track")
        if key not in wavs:
            missing.append("wav")
        if missing:
            info = parse_utterance_id(key)
            missing_rows.append({
                "utterance_id": key,
                "speaker_id": info["speaker_id"],
                "task_name": info["task_name"],
                "task_family": info["task_family"],
                "missing": ",".join(missing),
                "has_textgrid": key in textgrids,
                "has_track": key in tracks,
                "has_wav": key in wavs,
            })

    missing_df = pd.DataFrame(missing_rows)

    split_config = {
        "filter": "exclude task_family in {bvt, vcv}",
        "unseen_speaker": {
            "train": sorted(set(df["speaker_id"]) - DEV_SPEAKERS - TEST_SPEAKERS),
            "dev": sorted(DEV_SPEAKERS),
            "test": sorted(TEST_SPEAKERS),
        },
        "unseen_speech": {
            "train": sorted(set(df["task_name"]) - UNSEEN_SPEECH_DEV_TASKS - UNSEEN_SPEECH_TEST_TASKS),
            "dev": sorted(UNSEEN_SPEECH_DEV_TASKS),
            "test": sorted(UNSEEN_SPEECH_TEST_TASKS),
        },
    }

    all_df.to_csv(out_dir / "all_matched_utterances_before_filter.csv", index=False)
    df.to_csv(out_dir / "all_matched_utterances_no_bvt_vcv.csv", index=False)
    source.to_csv(out_dir / "source_manifest.csv", index=False)
    missing_df.to_csv(out_dir / "unmatched_files_report.csv", index=False)
    (out_dir / "split_config.json").write_text(json.dumps(split_config, indent=2))

    print("\nRaw files found:")
    print(f"  TextGrids: {len(textgrids)}")
    print(f"  tracks:    {len(tracks)}")
    print(f"  wavs:      {len(wavs)}")

    print("\nMatched utterances:")
    print(f"  before filter: {len(all_df)}")
    print(f"  after no_bvt_vcv filter: {len(df)}")

    print("\nTask families before filter:")
    print(all_df["task_family"].value_counts().sort_index().to_string())

    print("\nTask families after filter:")
    print(df["task_family"].value_counts().sort_index().to_string())

    print("\nSource manifest counts:")
    print(source.groupby(["protocol", "split"]).size().to_string())

    print("\nSpeakers per protocol/split:")
    print(source.groupby(["protocol", "split"])["speaker_id"].nunique().to_string())

    print("\nUnseen speaker split:")
    for split in ["train", "dev", "test"]:
        print(f"  {split}: {split_config['unseen_speaker'][split]}")

    print("\nUnseen speech split:")
    for split in ["train", "dev", "test"]:
        print(f"  {split}: {split_config['unseen_speech'][split]}")

    bad = source[source["task_family"].isin(["bvt", "vcv"])]
    print(f"\nBVT/VCV rows in source_manifest: {len(bad)}")

    print("\nSaved:")
    print(f"  {out_dir / 'source_manifest.csv'}")
    print(f"  {out_dir / 'split_config.json'}")
    print(f"  {out_dir / 'all_matched_utterances_no_bvt_vcv.csv'}")
    print(f"  {out_dir / 'unmatched_files_report.csv'}")


if __name__ == "__main__":
    main()
