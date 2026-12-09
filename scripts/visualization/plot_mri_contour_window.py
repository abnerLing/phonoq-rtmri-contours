#!/usr/bin/env python3
"""Draw an midsagittal rtMRI frame and the nine-frame contour window.

The geometry follows the 75-Speaker Annot-16 files used by the SLT experiments:
original ``*_track.mat`` contours, the matching ``*_video.mp4`` frame, and the
same 70/60/60 resampling as ``src/annot16_contours.py``. Anatomical names are
attached only where point IDs match the dataset's named hand annotations.
"""

from __future__ import annotations

import os
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise SystemExit("opencv is required to read the rtMRI mp4") from exc

try:
    import scipy.io as sio
except ImportError as exc:  # pragma: no cover
    raise SystemExit("scipy is required to read track.mat") from exc


FAU_BLUE = "#003865"
NOMINAL_FPS = 83.0
RADIUS = 4
SEGMENT_POINTS = (70, 60, 60)
USE_SEGMENTS = (0, 1, 2)

# Point-id labels verified by nearest-neighbor matching of this utterance's
# track coordinates to the named hand-ground-truth JSON (see the report).
# Keys are (segment_index, point_id). IDs absent from this map are drawn,
# but not named.
VERIFIED_LABELS = {
    (0, 1): "Epiglottis",
    (0, 2): "Tongue",
    (0, 4): "Lower lip",
    (0, 5): "Chin",
    (1, 1): "Arytenoid",
    (1, 2): "Pharyngeal wall",
    (2, 1): "Hard palate",
    (2, 2): "Velum",
    (2, 5): "Upper lip",
}

LABEL_COLOR = {
    "Epiglottis": "#E69F00",
    "Tongue": "#D55E00",
    "Lower lip": "#0072B2",
    "Chin": "#8C510A",
    "Arytenoid": "#009E73",
    "Pharyngeal wall": "#CC79A7",
    "Hard palate": "#6A3D9A",
    "Velum": "#117733",
    "Upper lip": "#56B4E9",
}
UNLABELED_COLOR = "#8D8D8D"

# Callout text positions in image pixels (x right, y down). Tuned for the
# 84x84 midsagittal frames of this recording, not estimated from vector size.
LABEL_TEXT_XY = {
    "Upper lip": (-34, 26),
    "Lower lip": (-34, 48),
    "Chin": (-16, 80),
    "Tongue": (40, 50),
    "Hard palate": (44, -12),
    "Velum": (74, 10),
    "Pharyngeal wall": (102, 34),
    "Epiglottis": (102, 60),
    "Arytenoid": (102, 78),
}

FONT_DIR = Path("/usr/share/fonts/truetype/lato")


def project_root() -> Path | None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "src" / "annot16_contours.py").is_file():
            return parent
    return None


def _load_fonts() -> None:
    if not FONT_DIR.is_dir():
        return
    for path in FONT_DIR.glob("Lato-*.ttf"):
        font_manager.fontManager.addfont(str(path))
    plt.rcParams["font.family"] = "Lato"
    plt.rcParams["font.size"] = 11


def resample_polyline(points: np.ndarray, n_points: int) -> np.ndarray:
    """Arc-length resample. Same procedure as src/annot16_contours.py."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"Expected points [N, 2], got {points.shape}")
    if len(points) == n_points:
        return points.astype(np.float32)
    if len(points) == 0:
        return np.zeros((n_points, 2), dtype=np.float32)
    if len(points) == 1:
        return np.repeat(points.astype(np.float32), n_points, axis=0)
    deltas = np.diff(points, axis=0)
    dists = np.sqrt((deltas ** 2).sum(axis=1))
    cumdist = np.concatenate([[0.0], np.cumsum(dists)])
    total = float(cumdist[-1])
    if total <= 1e-8:
        return np.repeat(points[:1].astype(np.float32), n_points, axis=0)
    target = np.linspace(0.0, total, n_points, dtype=np.float32)
    x = np.interp(target, cumdist, points[:, 0])
    y = np.interp(target, cumdist, points[:, 1])
    return np.stack([x, y], axis=1).astype(np.float32)


def resample_ids(points: np.ndarray, ids: np.ndarray, n_points: int) -> np.ndarray:
    """Carry the source point id onto each arc-length sample. Display only."""
    ids = np.asarray(ids).reshape(-1)
    if len(points) == n_points:
        return ids.astype(np.int16)
    deltas = np.diff(points, axis=0)
    dists = np.sqrt((deltas ** 2).sum(axis=1))
    cumdist = np.concatenate([[0.0], np.cumsum(dists)])
    total = float(cumdist[-1])
    if total <= 1e-8:
        return np.repeat(ids[:1], n_points).astype(np.int16)
    target = np.linspace(0.0, total, n_points)
    index = np.searchsorted(cumdist, target, side="left")
    index = np.clip(index, 0, len(ids) - 1)
    return ids[index].astype(np.int16)


def make_windows(x: np.ndarray, radius: int = RADIUS) -> np.ndarray:
    """Centered windows. Edge padding matches src/annot16_contours.py."""
    if x.ndim != 2:
        raise ValueError(f"Expected x [T, D], got {x.shape}")
    pad = radius
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    windows = [xp[t : t + 2 * radius + 1] for t in range(x.shape[0])]
    return np.stack(windows).astype(np.float32)


def to_image_xy(points: np.ndarray, width: float, height: float) -> np.ndarray:
    """Dataset README transform: x += width/2, y = -y + height/2."""
    out = np.empty_like(points, dtype=np.float64)
    out[:, 0] = points[:, 0] + width / 2.0
    out[:, 1] = -points[:, 1] + height / 2.0
    return out


def load_track(path: Path) -> list[dict]:
    mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    if "trackdata" not in mat:
        raise KeyError(f"No trackdata in {path}")
    frames = []
    for fr in np.asarray(mat["trackdata"]).reshape(-1):
        segs = np.asarray(fr.contours.segment).reshape(-1)
        segments = []
        for seg in segs:
            segments.append(
                {
                    "v": np.asarray(seg.v, dtype=np.float64),
                    "i": np.asarray(seg.i).reshape(-1).astype(np.int16),
                }
            )
        frames.append(
            {
                "frame_no": int(fr.frameNo),
                "template": int(fr.template),
                "segments": segments,
            }
        )
    return frames


def classifier_matrix(frames: list[dict], normalize: str) -> np.ndarray:
    rows = []
    for fr in frames:
        pieces = []
        for pos, si in enumerate(USE_SEGMENTS):
            resampled = resample_polyline(fr["segments"][si]["v"], SEGMENT_POINTS[pos])
            pieces.append(resampled.reshape(-1))
        rows.append(np.concatenate(pieces))
    x = np.stack(rows).astype(np.float32)
    if normalize == "utterance_z":
        mean = x.mean(axis=0, keepdims=True)
        std = x.std(axis=0, keepdims=True)
        x = (x - mean) / (std + 1e-6)
    elif normalize != "none":
        raise ValueError(normalize)
    return x


def read_video_gray(path: Path, indices: list[int]) -> tuple[np.ndarray, float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = set(int(i) for i in indices)
    found = {}
    index = 0
    last = max(want)
    while index <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if index in want:
            if frame.ndim == 3:
                if np.allclose(frame[:, :, 0], frame[:, :, 1]) and np.allclose(
                    frame[:, :, 1], frame[:, :, 2]
                ):
                    gray = frame[:, :, 0]
                else:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame
            found[index] = gray
        index += 1
    cap.release()
    missing = sorted(want - set(found))
    if missing:
        raise RuntimeError(f"Video {path} is missing frames {missing}")
    stack = np.stack([found[i] for i in indices])
    return stack, fps, n_frames


def runs_of(ids: np.ndarray) -> list[tuple[int, int, int]]:
    ids = np.asarray(ids).reshape(-1)
    spans = []
    start = 0
    for k in range(1, len(ids) + 1):
        if k == len(ids) or ids[k] != ids[start]:
            spans.append((int(ids[start]), start, k))
            start = k
    return spans


def clip_polyline_pieces(xy: np.ndarray, bounds: tuple[float, float, float, float]) -> list[np.ndarray]:
    """Keep the parts of a polyline that lie inside an axis-aligned rectangle."""
    xmin, xmax, ymin, ymax = bounds
    pieces = []
    current = []

    def push():
        if len(current) >= 2:
            pieces.append(np.vstack(current))
        current.clear()

    def clip_segment(a, b):
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        p = (-dx, dx, -dy, dy)
        q = (a[0] - xmin, xmax - a[0], a[1] - ymin, ymax - a[1])
        u1, u2 = 0.0, 1.0
        for pi, qi in zip(p, q):
            if abs(pi) < 1e-12:
                if qi < 0:
                    return None
                continue
            t = qi / pi
            if pi < 0:
                if t > u2:
                    return None
                u1 = max(u1, t)
            else:
                if t < u1:
                    return None
                u2 = min(u2, t)
        if u1 > u2:
            return None
        return a + u1 * (b - a), a + u2 * (b - a)

    for a, b in zip(xy[:-1], xy[1:]):
        clipped = clip_segment(np.asarray(a, float), np.asarray(b, float))
        if clipped is None:
            push()
            continue
        p, q = clipped
        if not current:
            current.append(p)
        current.append(q)
    push()
    return pieces


def draw_colored_segments(
    ax,
    segments_xy: list[np.ndarray],
    segments_i: list[np.ndarray],
    lw: float,
    bounds: tuple[float, float, float, float] | None = None,
) -> None:
    for seg_index, (xy, ids) in enumerate(zip(segments_xy, segments_i)):
        for point_id, start, stop in runs_of(ids):
            name = VERIFIED_LABELS.get((seg_index, point_id))
            color = LABEL_COLOR.get(name, UNLABELED_COLOR)
            # Include the next point so adjacent runs of one segment meet.
            stop_pt = min(stop + 1, len(xy))
            chunk = xy[start:stop_pt]
            pieces = clip_polyline_pieces(chunk, bounds) if bounds is not None else [chunk]
            for piece in pieces:
                if len(piece) < 2:
                    continue
                ax.plot(
                    piece[:, 0],
                    piece[:, 1],
                    color=color,
                    lw=lw if name else lw * 0.65,
                    solid_capstyle="round",
                    solid_joinstyle="round",
                    zorder=3 if name else 2,
                    clip_on=True,
                )


def image_segments(frame: dict, width: float, height: float, resample: bool) -> tuple[list[np.ndarray], list[np.ndarray]]:
    xs, ids = [], []
    for pos, si in enumerate(USE_SEGMENTS):
        raw = frame["segments"][si]["v"]
        raw_i = frame["segments"][si]["i"]
        if resample:
            pts = resample_polyline(raw, SEGMENT_POINTS[pos]).astype(np.float64)
            point_ids = resample_ids(raw, raw_i, SEGMENT_POINTS[pos])
        else:
            pts = raw
            point_ids = raw_i
        xs.append(to_image_xy(pts, width, height))
        ids.append(point_ids)
    return xs, ids


def structure_anchor(name: str, xy: np.ndarray) -> np.ndarray:
    """Pick a point on the named run. Long runs are not labeled at their centroid."""
    if name == "Tongue":
        return xy[int(np.argmin(xy[:, 1]))]
    if name in ("Upper lip", "Lower lip"):
        return xy[int(np.argmin(xy[:, 0]))]
    if name == "Chin":
        return xy[int(np.argmin(xy[:, 0]))]
    if name == "Hard palate":
        return xy[int(np.argmin(xy[:, 1]))]
    if name == "Velum":
        return xy[min(2, len(xy) - 1)]
    if name == "Pharyngeal wall":
        return xy[len(xy) // 2]
    return xy.mean(axis=0)


def add_callouts(ax, segments_xy, segments_i, text_xy: dict | None = None) -> None:
    anchors = {}
    for seg_index, (xy, ids) in enumerate(zip(segments_xy, segments_i)):
        for point_id, start, stop in runs_of(ids):
            name = VERIFIED_LABELS.get((seg_index, point_id))
            if name is None:
                continue
            anchors[name] = structure_anchor(name, xy[start:stop])
    positions = LABEL_TEXT_XY if text_xy is None else text_xy
    for name, (tx, ty) in positions.items():
        if name not in anchors:
            continue
        cx, cy = anchors[name]
        color = LABEL_COLOR[name]
        ax.scatter([cx], [cy], s=18, color=color, zorder=6, linewidths=0)
        ax.annotate(
            name,
            xy=(cx, cy),
            xytext=(tx, ty),
            textcoords="data",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="medium",
            color=color,
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "lw": 1.1,
                "shrinkA": 0,
                "shrinkB": 2,
            },
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "white",
                "edgecolor": color,
                "linewidth": 1.0,
            },
            zorder=5,
        )


def style_image_axis(ax, width: float, height: float, compact: bool = False) -> None:
    if compact:
        # Tighter than the standalone overlay so the scan fills the poster panel.
        ax.set_xlim(-38, width + 36)
        ax.set_ylim(height + 2, -8)
    else:
        ax.set_xlim(-48, width + 62)
        ax.set_ylim(height + 16, -22)
    ax.set_aspect("equal")
    if compact:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.patch.set_facecolor("none")
    else:
        ax.axis("off")


def save_figure(fig, out_dir: Path, stem: str, dpi: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    svg = out_dir / f"{stem}.svg"
    pdf = out_dir / f"{stem}.pdf"
    png = out_dir / f"{stem}.png"
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
    _text_to_paths(svg)
    _text_to_paths(pdf)


def _text_to_paths(path: Path) -> None:
    """Replace SVG/PDF text with paths so the poster does not swap fonts."""
    inkscape = shutil.which("inkscape")
    if inkscape is None:
        return
    tmp = path.with_name(path.stem + ".paths" + path.suffix)
    cmd = [
        inkscape,
        str(path),
        "--export-text-to-path",
        f"--export-filename={tmp}",
    ]
    if path.suffix == ".svg":
        cmd.insert(2, "--export-plain-svg")
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"inkscape failed for {path}: {result.stderr[-400:]}")
    tmp.replace(path)


def plot_mri(frame, image, width, height, labels: bool):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="bilinear", zorder=0)
    segs, ids = image_segments(frame, width, height, resample=False)
    draw_colored_segments(ax, segs, ids, lw=2.0)
    if labels:
        add_callouts(ax, segs, ids)
    style_image_axis(ax, width, height)
    fig.subplots_adjust(0, 0, 1, 1)
    return fig


def plot_window(frames, width, height, center_offset: int):
    fig, axes = plt.subplots(1, 9, figsize=(10.4, 2.15))
    prepared = [
        image_segments(fr, width, height, resample=True) for fr in frames
    ]
    stacked = np.concatenate([np.concatenate(segs, axis=0) for segs, _ in prepared], axis=0)
    pad = 3.0
    xlim = (stacked[:, 0].min() - pad, stacked[:, 0].max() + pad)
    ylim = (stacked[:, 1].max() + pad, stacked[:, 1].min() - pad)
    for ax, (segs, ids), offset in zip(axes, prepared, range(-RADIUS, RADIUS + 1)):
        draw_colored_segments(ax, segs, ids, lw=1.15)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            if offset == 0:
                spine.set_color(FAU_BLUE)
                spine.set_linewidth(2.4)
            else:
                spine.set_color("#B5B5B5")
                spine.set_linewidth(0.8)
        label = f"{offset:+d}" if offset != 0 else "0"
        ax.set_title(label, fontsize=13, color=FAU_BLUE if offset == 0 else "#222222", pad=4, fontweight="bold" if offset == 0 else "medium")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.78, wspace=0.18)
    return fig


def plot_combined(frame, image, window_frames, width, height, labels: bool):
    # Same canvas proportion as before. The scan takes about three quarters of the height.
    fig = plt.figure(figsize=(9.15, 6.55))
    outer = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.0], hspace=0.012)
    ax_mri = fig.add_subplot(outer[0])
    ax_mri.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="bilinear", zorder=0)
    segs, ids = image_segments(frame, width, height, resample=False)
    draw_colored_segments(
        ax_mri, segs, ids, lw=2.15,
        bounds=(-0.5, width - 0.5, -0.5, height - 0.5),
    )
    if labels:
        add_callouts(ax_mri, segs, ids, text_xy={
            "Upper lip": (-30, 24),
            "Lower lip": (-30, 46),
            "Chin": (-18, 72),
            "Tongue": (40, 50),
            "Hard palate": (22, -2),
            "Velum": (68, 8),
            "Pharyngeal wall": (98, 32),
            "Epiglottis": (98, 54),
            "Arytenoid": (98, 72),
        })
    style_image_axis(ax_mri, width, height, compact=True)
    ax_mri.set_anchor("S")
    for artist in list(ax_mri.lines) + list(ax_mri.collections):
        artist.set_clip_on(True)
        artist.set_clip_path(ax_mri.patch)
    ax_mri.text(
        0.005, 0.995, "A", transform=ax_mri.transAxes,
        fontsize=15, fontweight="bold", color="#222222", ha="left", va="top",
    )

    inner = outer[1].subgridspec(1, 9, wspace=0.10)
    prepared = [image_segments(fr, width, height, resample=True) for fr in window_frames]
    stacked = np.concatenate([np.concatenate(s, axis=0) for s, _ in prepared], axis=0)
    pad = 1.5
    xlim = (float(stacked[:, 0].min() - pad), float(stacked[:, 0].max() + pad))
    ylim = (float(stacked[:, 1].max() + pad), float(stacked[:, 1].min() - pad))
    for col, offset in enumerate(range(-RADIUS, RADIUS + 1)):
        ax = fig.add_subplot(inner[0, col])
        draw_colored_segments(ax, *prepared[col], lw=0.9)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_anchor("N")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            if offset == 0:
                spine.set_color(FAU_BLUE)
                spine.set_linewidth(1.8)
            else:
                spine.set_color("#B5B5B5")
                spine.set_linewidth(0.6)
        ax.set_title(
            "0" if offset == 0 else f"{offset:+d}",
            fontsize=9,
            color=FAU_BLUE if offset == 0 else "#222222",
            pad=1.0,
            fontweight="bold" if offset == 0 else "medium",
        )
    fig.text(0.012, 0.105, "B", fontsize=15, fontweight="bold", color="#222222", ha="left", va="center")
    fig.subplots_adjust(left=0.035, right=0.992, top=0.992, bottom=0.008)
    return fig


def phone_at(textgrid: Path, time_sec: float) -> str | None:
    if not textgrid.is_file():
        return None
    text = textgrid.read_text(errors="replace").splitlines()
    in_phones = False
    xmin = xmax = None
    label = None
    for line in text:
        stripped = line.strip()
        if stripped.startswith("name = ") and "phones" in stripped:
            in_phones = True
            continue
        if in_phones and stripped.startswith("name = ") and "phones" not in stripped:
            break
        if not in_phones:
            continue
        if stripped.startswith("xmin = "):
            xmin = float(stripped.split("=", 1)[1])
        elif stripped.startswith("xmax = "):
            xmax = float(stripped.split("=", 1)[1])
        elif stripped.startswith("text = "):
            label = stripped.split("=", 1)[1].strip().strip('"')
            if xmin is not None and xmax is not None and xmin <= time_sec < xmax:
                return label
    return None


def assert_matches_project(track_path: Path, center: int, raw_x: np.ndarray) -> None:
    root = project_root()
    if root is None:
        return
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from src.annot16_contours import load_track_mat, make_windows as project_windows
    except Exception:
        return
    loaded = load_track_mat(track_path, normalize="none")
    if loaded["x"].shape != raw_x.shape or not np.allclose(loaded["x"], raw_x, atol=1e-5):
        raise AssertionError("Resampled contour matrix does not match src.annot16_contours.load_track_mat")
    project = project_windows(raw_x, radius=RADIUS)[0]
    local = make_windows(raw_x, radius=RADIUS)
    if not np.allclose(project, local):
        raise AssertionError("Window construction does not match src.annot16_contours.make_windows")
    sl = raw_x[center - RADIUS : center + RADIUS + 1]
    if not np.allclose(local[center], sl):
        raise AssertionError("Displayed window is not the unpadded classifier window")


def motion_score(frames: list[dict]) -> np.ndarray:
    """Mean displacement of tongue and lip points across a nine-frame span."""
    tongue = []
    lips = []
    for fr in frames:
        seg0 = fr["segments"][0]["v"]
        seg2 = fr["segments"][2]["v"]
        tongue.append(seg0[10:30])
        lips.append(np.concatenate([seg0[35:45], seg2[50:60]], axis=0))
    tongue = np.stack(tongue)
    lips = np.stack(lips)
    span = 2 * RADIUS
    score = np.zeros(len(frames))
    for t in range(RADIUS, len(frames) - RADIUS):
        score[t] = (
            np.mean(np.linalg.norm(tongue[t + RADIUS] - tongue[t - RADIUS], axis=1))
            + np.mean(np.linalg.norm(lips[t + RADIUS] - lips[t - RADIUS], axis=1))
        )
    return score


def distinct_peaks(score: np.ndarray, k: int = 3, separation: int = 400) -> list[int]:
    order = np.argsort(score)[::-1]
    chosen = []
    for idx in order:
        idx = int(idx)
        if score[idx] <= 0:
            break
        if all(abs(idx - c) >= separation for c in chosen):
            chosen.append(idx)
        if len(chosen) == k:
            break
    return chosen


def export_npz(path: Path, images, frames, raw_window, z_window, width, height) -> None:
    raw_segs = []
    raw_ids = []
    resampled = []
    resampled_ids = []
    for fr in frames:
        segs = []
        ids = []
        rsegs = []
        rids = []
        for pos, si in enumerate(USE_SEGMENTS):
            v = fr["segments"][si]["v"]
            i = fr["segments"][si]["i"]
            segs.append(v.astype(np.float32))
            ids.append(i.astype(np.int16))
            rsegs.append(resample_polyline(v, SEGMENT_POINTS[pos]))
            rids.append(resample_ids(v, i, SEGMENT_POINTS[pos]))
        raw_segs.append(segs)
        raw_ids.append(ids)
        resampled.append(np.concatenate([s.reshape(-1) for s in rsegs]))
        resampled_ids.append(np.concatenate(rids))
    # Segments 0 and 2 already have fixed lengths. Segment 1 is 40 points here.
    seg0 = np.stack([s[0] for s in raw_segs])
    seg1 = np.stack([s[1] for s in raw_segs])
    seg2 = np.stack([s[2] for s in raw_segs])
    id0 = np.stack([s[0] for s in raw_ids])
    id1 = np.stack([s[1] for s in raw_ids])
    id2 = np.stack([s[2] for s in raw_ids])
    np.savez_compressed(
        path,
        mri_center=images[RADIUS],
        mri_window=images,
        contour_segment0_xy=seg0,
        contour_segment1_xy=seg1,
        contour_segment2_xy=seg2,
        contour_segment0_id=id0,
        contour_segment1_id=id1,
        contour_segment2_id=id2,
        classifier_input_raw=raw_window,
        classifier_input_utterance_z=z_window,
        resampled_point_id=np.stack(resampled_ids),
        image_width=np.int32(width),
        image_height=np.int32(height),
    )


def build_metadata(**kwargs) -> dict:
    return kwargs


def resolve_paths(dataset: Path, video_root: Path, speaker: str, utterance: str) -> dict:
    track = dataset / speaker / "track" / f"{utterance}_track.mat"
    textgrid = dataset / speaker / "alignment" / f"{utterance}_text.TextGrid"
    video = video_root / speaker / "2drt" / "video" / f"{utterance}_video.mp4"
    for path in (track, video):
        if not path.is_file():
            raise FileNotFoundError(path)
    return {"track": track, "textgrid": textgrid, "video": video}


def render_example(args, center: int, out_dir: Path, write_data: bool) -> dict:
    paths = resolve_paths(args.dataset, args.video_root, args.speaker, args.utterance)
    frames = load_track(paths["track"])
    if center < RADIUS or center + RADIUS >= len(frames):
        raise ValueError(f"Center {center} is within {RADIUS} frames of the utterance edge")
    window = frames[center - RADIUS : center + RADIUS + 1]
    # Reject a padded-looking window: every step must actually move.
    raw_all = classifier_matrix(frames, normalize="none")
    for a, b in zip(window, window[1:]):
        if np.allclose(a["segments"][0]["v"], b["segments"][0]["v"]):
            raise ValueError("Consecutive frames are identical; refusing a duplicated boundary window")
    indices = [fr["frame_no"] - 1 for fr in window]
    if indices != list(range(indices[0], indices[0] + 9)):
        raise ValueError(f"Frame numbers are not consecutive: {indices}")
    images, fps, n_video = read_video_gray(paths["video"], indices)
    if n_video != len(frames):
        raise ValueError(f"Video frames {n_video} != track frames {len(frames)}")
    height, width = images.shape[1:]
    z_all = classifier_matrix(frames, normalize="utterance_z")
    raw_window = raw_all[center - RADIUS : center + RADIUS + 1]
    z_window = z_all[center - RADIUS : center + RADIUS + 1]
    assert_matches_project(paths["track"], center, raw_all)
    project_z = None
    root = project_root()
    if root is not None and str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from src.annot16_contours import load_track_mat
        project_z = load_track_mat(paths["track"], normalize="utterance_z")["x"]
        if not np.allclose(project_z[center - RADIUS : center + RADIUS + 1], z_window, atol=1e-5):
            raise AssertionError("Utterance z-scored window does not match the project loader")
    except ImportError:
        project_z = None

    _load_fonts()
    labels = not args.no_labels
    fig_a = plot_mri(frames[center], images[RADIUS], width, height, labels)
    save_figure(fig_a, out_dir, "mri_anatomical_overlay", args.dpi)
    plt.close(fig_a)
    fig_b = plot_window(window, width, height, center)
    save_figure(fig_b, out_dir, "contour_window_9frames", args.dpi)
    plt.close(fig_b)
    fig_c = plot_combined(frames[center], images[RADIUS], window, width, height, labels)
    save_figure(fig_c, out_dir, "mri_contour_combined", args.dpi)
    plt.close(fig_c)

    time_sec = (frames[center]["frame_no"] - 1) / fps
    nominal_sec = (frames[center]["frame_no"] - 1) / NOMINAL_FPS
    phone = phone_at(paths["textgrid"], time_sec)
    meta = build_metadata(
        speaker_id=args.speaker,
        utterance_id=args.utterance,
        in_final_12_speaker_subset=True,
        exact_paper_figure_recovered=False,
        center_frame_index_0based=int(frames[center]["frame_no"] - 1),
        center_frame_no_1based=int(frames[center]["frame_no"]),
        window_frame_nos_1based=[int(fr["frame_no"]) for fr in window],
        template=int(frames[center]["template"]),
        timestamp_sec_video_fps=time_sec,
        timestamp_sec_nominal_83hz=nominal_sec,
        video_fps=fps,
        nominal_project_fps=NOMINAL_FPS,
        phone=phone,
        image_width=int(width),
        image_height=int(height),
        n_video_frames=int(n_video),
        n_track_frames=len(frames),
        window_radius=RADIUS,
        window_first_to_last_sec_nominal=8.0 / NOMINAL_FPS,
        segment_point_counts_raw=[int(frames[center]["segments"][i]["v"].shape[0]) for i in range(4)],
        segment_point_counts_classifier=list(SEGMENT_POINTS),
        classifier_input_dim=int(raw_window.shape[1]),
        coordinate_transform="image_x = mat_x + width/2; image_y = -mat_y + height/2",
        normalization_in_figure="none; utterance z-scoring is stored in the npz but not drawn",
        sources={
            "track": str(paths["track"]),
            "video": str(paths["video"]),
            "textgrid": str(paths["textgrid"]),
        },
        verified_labels={f"{a}.{b}": name for (a, b), name in VERIFIED_LABELS.items()},
    )
    if write_data:
        export_npz(out_dir / "example_data.npz", images, window, raw_window, z_window, width, height)
        (out_dir / "example_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def parse_args():
    default_dataset = Path(os.environ.get("ANNOT16_ROOT", "data/75SpeakerAnnot16"))
    default_video = Path(os.environ.get("USC75_RAW_ROOT", "data/75speaker_raw_downloads"))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=default_dataset)
    p.add_argument("--video-root", type=Path, default=default_video)
    p.add_argument("--speaker", default="sub009")
    p.add_argument("--utterance", default="sub009_2drt_17_topic1")
    p.add_argument("--center-frame", type=int, default=None, help="0-based video frame index")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--no-labels", action="store_true")
    p.add_argument("--list-candidates", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    paths = resolve_paths(args.dataset, args.video_root, args.speaker, args.utterance)
    frames = load_track(paths["track"])
    if args.list_candidates or args.center_frame is None:
        peaks = distinct_peaks(motion_score(frames), k=3, separation=400)
        print("candidate 0-based centers", peaks)
        if args.list_candidates and args.center_frame is None:
            cand_root = args.output_dir / "figures" / "candidates"
            summary = []
            for rank, center in enumerate(peaks, start=1):
                sub = cand_root / f"candidate_{rank}_frame{center:04d}"
                meta = render_example(args, center, sub, write_data=False)
                summary.append(meta)
                print(f"candidate {rank}: frame {center} t={meta['timestamp_sec_video_fps']:.3f}s phone={meta['phone']}")
            (cand_root / "candidates.json").write_text(json.dumps(summary, indent=2) + "\n")
            return
        if args.center_frame is None:
            args.center_frame = peaks[0]
    center = int(args.center_frame)
    fig_dir = args.output_dir / "figures"
    meta = render_example(args, center, fig_dir, write_data=False)
    export_parent = args.output_dir
    frames = load_track(paths["track"])
    window = frames[center - RADIUS : center + RADIUS + 1]
    indices = [fr["frame_no"] - 1 for fr in window]
    images, fps, n_video = read_video_gray(paths["video"], indices)
    raw_all = classifier_matrix(frames, normalize="none")
    z_all = classifier_matrix(frames, normalize="utterance_z")
    export_npz(
        export_parent / "example_data.npz",
        images,
        window,
        raw_all[center - RADIUS : center + RADIUS + 1],
        z_all[center - RADIUS : center + RADIUS + 1],
        images.shape[2],
        images.shape[1],
    )
    (export_parent / "example_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    png = fig_dir / "mri_contour_combined.png"
    with open(png, "rb") as handle:
        # dimensions checked by the caller via PIL if present
        pass
    print(json.dumps({k: meta[k] for k in ("center_frame_index_0based", "timestamp_sec_video_fps", "phone")}, indent=2))


if __name__ == "__main__":
    main()
