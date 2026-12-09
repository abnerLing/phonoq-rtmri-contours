from pathlib import Path
from typing import Iterable, Tuple, Dict, Any, Sequence

import numpy as np
import scipy.io as sio


DEFAULT_USE_SEGMENTS = (0, 1, 2)
DEFAULT_TARGET_POINTS = (70, 60, 60)


def resample_polyline(points: np.ndarray, n_points: int) -> np.ndarray:
    """
    Resample an ordered 2D polyline to a fixed number of points using arc length.

    Args:
        points: [N, 2]
        n_points: target number of points

    Returns:
        [n_points, 2]
    """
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

    total = cumdist[-1]

    if total <= 1e-8:
        return np.repeat(points[:1].astype(np.float32), n_points, axis=0)

    target = np.linspace(0.0, total, n_points, dtype=np.float32)

    x = np.interp(target, cumdist, points[:, 0])
    y = np.interp(target, cumdist, points[:, 1])

    return np.stack([x, y], axis=1).astype(np.float32)


def load_track_mat(
    path: str | Path,
    use_segments: Iterable[int] = DEFAULT_USE_SEGMENTS,
    target_points: Sequence[int] | None = DEFAULT_TARGET_POINTS,
    normalize: str = "utterance_z",
) -> Dict[str, Any]:
    """
    Load one Annot-16 *_track.mat file.

    Returns:
        {
            "x": np.ndarray [T, D], flattened contour coordinates,
            "frame_no": np.ndarray [T],
            "template": np.ndarray [T],
            "raw_segment_shapes": list of per-frame raw shapes,
            "target_segment_shapes": list of target shapes
        }

    By default, segments 0, 1, 2 are used and resampled to
    70/60/60 points. Segment 3 appears to be a constant bounding box
    and is excluded.
    """
    path = Path(path)
    mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)

    if "trackdata" not in mat:
        raise KeyError(f"No 'trackdata' in {path}")

    track = np.asarray(mat["trackdata"]).reshape(-1)
    use_segments = tuple(use_segments)

    if target_points is not None:
        target_points = tuple(target_points)
        if len(target_points) != len(use_segments):
            raise ValueError(
                f"target_points length {len(target_points)} must match "
                f"use_segments length {len(use_segments)}"
            )

    frames = []
    frame_nos = []
    templates = []
    raw_segment_shapes_seen = set()

    for fr in track:
        segs = np.asarray(fr.contours.segment).reshape(-1)

        pieces = []
        raw_shapes = []

        for pos, si in enumerate(use_segments):
            if si >= len(segs):
                raise IndexError(
                    f"{path}: requested segment {si}, but only {len(segs)} segments found"
                )

            v = np.asarray(segs[si].v, dtype=np.float32)

            if v.ndim != 2 or v.shape[1] != 2:
                raise ValueError(f"{path}: segment {si} has unexpected shape {v.shape}")

            raw_shapes.append(tuple(v.shape))

            if target_points is not None:
                v = resample_polyline(v, int(target_points[pos]))

            pieces.append(v.reshape(-1))

        raw_segment_shapes_seen.add(tuple(raw_shapes))

        frames.append(np.concatenate(pieces, axis=0))
        frame_nos.append(int(fr.frameNo))
        templates.append(int(fr.template))

    x = np.stack(frames).astype(np.float32)
    frame_no = np.asarray(frame_nos, dtype=np.int64)
    template = np.asarray(templates, dtype=np.int64)

    if normalize == "utterance_z":
        mean = x.mean(axis=0, keepdims=True)
        std = x.std(axis=0, keepdims=True)
        x = (x - mean) / (std + 1e-6)
    elif normalize == "none":
        pass
    else:
        raise ValueError(f"Unknown normalize={normalize}")

    if target_points is None:
        target_segment_shapes = None
    else:
        target_segment_shapes = [(int(n), 2) for n in target_points]

    return {
        "x": x,
        "frame_no": frame_no,
        "template": template,
        "raw_segment_shapes_seen": sorted(raw_segment_shapes_seen),
        "target_segment_shapes": target_segment_shapes,
        "path": str(path),
    }


def make_windows(
    x: np.ndarray,
    radius: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert [T, D] frame features into centered temporal windows.

    radius=4 gives a 9-frame window.

    Returns:
        windows: [T, 2*radius+1, D]
        center_indices: [T]
    """
    if x.ndim != 2:
        raise ValueError(f"Expected x [T, D], got {x.shape}")

    T, D = x.shape
    pad = radius
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")

    windows = []
    for t in range(T):
        windows.append(xp[t : t + 2 * radius + 1])

    windows = np.stack(windows).astype(np.float32)
    center_indices = np.arange(T, dtype=np.int64)

    return windows, center_indices
