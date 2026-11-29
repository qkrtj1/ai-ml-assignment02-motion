"""
mocap_utils.py
Shared helpers for the 3D motion-data assignment:
  - BlazePose (MediaPipe Pose) 33-landmark topology
  - format-agnostic loading / saving of keypoint sequences
  - quality metrics used to compare raw vs. post-processed motion

All sequences are handled internally as a float array of shape (T, 33, 3)
in metres, with NaN marking frames/joints where the detector failed.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

# --------------------------------------------------------------------------
# BlazePose topology
# --------------------------------------------------------------------------
NAMES = [
    "nose", "l_eye_in", "l_eye", "l_eye_out", "r_eye_in", "r_eye", "r_eye_out",
    "l_ear", "r_ear", "mouth_l", "mouth_r",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_pinky", "r_pinky", "l_index", "r_index", "l_thumb", "r_thumb",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
    "l_heel", "r_heel", "l_foot", "r_foot",
]
J = 33

# Edges drawn in the skeleton plots
EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
    (15, 17), (15, 19), (17, 19), (15, 21),
    (16, 18), (16, 20), (18, 20), (16, 22),
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
]
LEFT = {1, 2, 3, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31}

# Main body bones used for bone-length statistics (name, parent, child)
BONES = [
    ("L upper arm", 11, 13), ("R upper arm", 12, 14),
    ("L forearm", 13, 15), ("R forearm", 14, 16),
    ("L thigh", 23, 25), ("R thigh", 24, 26),
    ("L shin", 25, 27), ("R shin", 26, 28),
    ("Shoulder width", 11, 12), ("Hip width", 23, 24),
    ("L torso side", 11, 23), ("R torso side", 12, 24),
]
# Left/right bone pairs for symmetry checks
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (10, 11)]

# Kinematic tree used for bone-length normalisation.
# Hips (23, 24) are roots; face joints are carried rigidly with the shoulders.
PARENT = {
    11: 23, 12: 24,
    13: 11, 15: 13, 17: 15, 19: 15, 21: 15,
    14: 12, 16: 14, 18: 16, 20: 16, 22: 16,
    25: 23, 27: 25, 29: 27, 31: 27,
    26: 24, 28: 26, 30: 28, 32: 28,
}
TREE_ORDER = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
              25, 26, 27, 28, 29, 30, 31, 32]
FACE = list(range(0, 11))
MIRROR = {i: i for i in range(J)}
for a, b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(i, i + 1) for i in range(11, 33, 2)]:
    MIRROR[a], MIRROR[b] = b, a


# --------------------------------------------------------------------------
# Loading / saving
# --------------------------------------------------------------------------
@dataclass
class Motion:
    xyz: np.ndarray                       # (T, 33, 3), NaN = missing
    vis: np.ndarray | None = None         # (T, 33) visibility in [0,1] if available
    fps: float = 30.0
    source: str = ""
    _writer: Callable[[np.ndarray, str], None] | None = field(default=None, repr=False)

    @property
    def T(self) -> int:
        return self.xyz.shape[0]

    def save(self, path: str, xyz: np.ndarray | None = None) -> None:
        """Save `xyz` (default: self.xyz). Writes .npy always-compatible; for
        .json/.csv mirrors the structure of the file it was loaded from."""
        xyz = self.xyz if xyz is None else xyz
        ext = os.path.splitext(path)[1].lower()
        if ext == ".npy":
            np.save(path, xyz)
        elif self._writer is not None and ext == os.path.splitext(self.source)[1].lower():
            self._writer(xyz, path)
        elif ext == ".csv":
            _write_csv(xyz, path)
        else:
            raise ValueError(f"Don't know how to write {path}")


def _as_frames(arr: np.ndarray) -> np.ndarray:
    """Reshape (T, 99|132|33x3|33x4 ...) to (T, 33, C)."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 3 and arr.shape[1] == J:
        return arr
    if arr.ndim == 2 and arr.shape[1] in (J * 3, J * 4):
        return arr.reshape(arr.shape[0], J, -1)
    raise ValueError(f"Unexpected keypoint array shape {arr.shape}")


def _split(arr: np.ndarray):
    arr = _as_frames(arr)
    xyz = arr[..., :3].copy()
    vis = arr[..., 3].copy() if arr.shape[-1] >= 4 else None
    # treat all-zero frames as missing (some exporters write zeros on failure)
    zero = np.all(np.abs(arr[..., :3]) < 1e-9, axis=(1, 2))
    xyz[zero] = np.nan
    return xyz, vis


def _landmark_dicts(node: Any) -> list[dict]:
    """Depth-first list of dicts that look like landmarks ({x, y, z, ...})."""
    out: list[dict] = []
    if isinstance(node, dict):
        if all(k in node for k in ("x", "y", "z")):
            out.append(node)
        else:
            # prefer world landmarks if both image and world landmarks exist
            keys = sorted(node.keys(), key=lambda k: 0 if "world" in str(k).lower() else 1)
            for k in keys:
                sub = _landmark_dicts(node[k])
                if len(sub) >= J:
                    return sub[:J]
                out.extend(sub)
    elif isinstance(node, list):
        # flat [x0,y0,z0,(v0),x1,...] or nested [[x,y,z,(v)], ...] layouts
        if len(node) in (J * 3, J * 4) and all(isinstance(v, (int, float)) for v in node):
            c = len(node) // J
            return [dict(zip("xyzv", node[k * c:(k + 1) * c]), _synthetic=True) for k in range(J)]
        if len(node) == J and all(isinstance(v, list) and len(v) in (3, 4) for v in node):
            return [dict(zip("xyzv", v), _synthetic=True) for v in node]
        for v in node:
            out.extend(_landmark_dicts(v))
    return out


def _frame_list(data: Any) -> list:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for k in ("frames", "data", "keypoints", "poses", "landmarks", "world_landmarks"):
            if k in data and isinstance(data[k], list):
                return data[k]
        lists = [v for v in data.values() if isinstance(v, list) and len(v) > 1]
        if lists:
            return max(lists, key=len)
    raise ValueError("Could not find a list of frames in the JSON file")


def load_motion(path: str, fps: float | None = None) -> Motion:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        xyz, vis = _split(np.load(path))
        return Motion(xyz, vis, fps or 30.0, path)
    if ext == ".npz":
        z = np.load(path, allow_pickle=True)
        key = "data" if "data" in z.files else next(k for k in z.files if z[k].ndim >= 2)
        arr = np.asarray(z[key], dtype=float)
        f = float(z["fps"]) if "fps" in z.files else (fps or 30.0)
        if arr.ndim == 2 and arr.shape[1] == 6:
            return _load_long_table(arr, f, path)
        xyz, vis = _split(arr)
        return Motion(xyz, vis, f, path)
    if ext == ".json":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        frames = _frame_list(data)
        T = len(frames)
        xyz = np.full((T, J, 3), np.nan)
        vis = np.full((T, J), np.nan)
        refs: list[list[dict] | None] = []
        for t, fr in enumerate(frames):
            lms = _landmark_dicts(fr) if fr else []
            if len(lms) >= J:
                lms = lms[:J]
                xyz[t] = [[float(d["x"]), float(d["y"]), float(d["z"])] for d in lms]
                vk = "visibility" if "visibility" in lms[0] else ("v" if "v" in lms[0] else None)
                if vk:
                    vis[t] = [float(d[vk]) for d in lms]
                refs.append(lms)
            else:
                refs.append(None)
        zero = np.all(np.abs(np.nan_to_num(xyz)) < 1e-9, axis=(1, 2))
        xyz[zero] = np.nan
        if np.all(np.isnan(vis)):
            vis = None
        f = fps or float(data.get("fps", 30.0)) if isinstance(data, dict) else (fps or 30.0)

        tmpl_idx = next((i for i, r in enumerate(refs) if r is not None), None)

        def writer(new_xyz: np.ndarray, out_path: str, _data=data, _refs=refs, _frames=frames):
            import copy
            for t, lms in enumerate(_refs):
                if np.any(np.isnan(new_xyz[t])):
                    continue
                if lms is None and tmpl_idx is not None:
                    # frame was empty (detector failed): rebuild it from a template frame,
                    # keeping the frame's own scalar fields (frame index, timestamp, ...)
                    new_fr = copy.deepcopy(_frames[tmpl_idx])
                    if isinstance(new_fr, dict) and isinstance(_frames[t], dict):
                        for k, v in _frames[t].items():
                            if not isinstance(v, (list, dict)):
                                new_fr[k] = v
                    _frames[t] = new_fr
                    lms = _landmark_dicts(new_fr)[:J]
                for j, d in enumerate(lms):
                    if isinstance(d, dict):
                        d["x"], d["y"], d["z"] = (float(v) for v in new_xyz[t, j])
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(_data, fh, ensure_ascii=False)

        # The writer edits the original JSON in place, which only works when the
        # landmarks are {x,y,z} dicts; other layouts fall back to CSV/NPY output.
        inplace = all(r is None or "_synthetic" not in r[0] for r in refs)
        return Motion(xyz, vis, f, path, writer if inplace else None)
    if ext in (".csv", ".txt"):
        rows = []
        with open(path, newline="", encoding="utf-8") as fh:
            sample = fh.read(2048)
            fh.seek(0)
            delim = "," if sample.count(",") >= sample.count("\t") else "\t"
            for row in csv.reader(fh, delimiter=delim):
                try:
                    rows.append([float(v) if v not in ("", "nan", "NaN") else np.nan for v in row])
                except ValueError:
                    continue  # header
        arr = np.array([r for r in rows if r], dtype=float)
        if arr.shape[1] == 6:          # Unity / course long format: frame,landmark,x,y,z,visibility
            return _load_long_table(arr, fps or 30.0, path)
        # drop leading index / timestamp columns
        while arr.shape[1] not in (J * 3, J * 4) and arr.shape[1] > J * 3:
            arr = arr[:, 1:]
        xyz, vis = _split(arr)
        return Motion(xyz, vis, fps or 30.0, path)
    raise ValueError(f"Unsupported file type: {path}")


def _load_long_table(arr: np.ndarray, fps: float, path: str) -> Motion:
    """Course format from p1_create_raw_keypoints.py: rows of
    [frame, landmark, x, y, z, visibility]; frames where BlazePose found no
    person have no rows at all. They become NaN frames here, so the time axis
    stays intact (stacking only the existing frames would silently shorten
    the clip and shift every later frame)."""
    frames = arr[:, 0].astype(int)
    lms = arr[:, 1].astype(int)
    T = int(frames.max()) + 1
    xyz = np.full((T, J, 3), np.nan)
    vis = np.full((T, J), np.nan)
    xyz[frames, lms] = arr[:, 2:5]
    vis[frames, lms] = arr[:, 5]

    def writer(new_xyz: np.ndarray, out_path: str, _vis=vis):
        rows = []
        for t in range(new_xyz.shape[0]):
            if np.any(np.isnan(new_xyz[t])):
                continue
            for j in range(J):
                v = _vis[t, j] if t < len(_vis) and not np.isnan(_vis[t, j]) else 0.0
                rows.append([t, j, *new_xyz[t, j], v])
        np.savez(out_path, data=np.asarray(rows, dtype=float))

    return Motion(xyz, vis, fps, path, writer)


def video_fps(path: str | None, default: float = 30.0) -> float:
    if not path:
        return default
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        f = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return float(f) if f and f > 1 else default
    except Exception:
        return default


def write_unity_csv(xyz: np.ndarray, path: str) -> None:
    """Unity CSV (header + frame,landmark,x,y,z,visibility), like export_unity_csv()
    in p1_2_post_processing.py. Frames that are still empty are skipped."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "landmark", "x", "y", "z", "visibility"])
        t_out = 0
        for t in range(xyz.shape[0]):
            if np.any(np.isnan(xyz[t])):
                continue
            for j in range(J):
                w.writerow([t_out, j, *(f"{v:.6f}" for v in xyz[t, j]), 1.0])
            t_out += 1


def _write_csv(xyz: np.ndarray, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame"] + [f"{n}_{a}" for n in NAMES for a in "xyz"])
        for t in range(xyz.shape[0]):
            w.writerow([t] + [f"{v:.6f}" for v in xyz[t].reshape(-1)])


# --------------------------------------------------------------------------
# Shots (scene cuts) – an edited video is a sequence of unrelated camera shots;
# nothing should be interpolated, filtered or differentiated across a cut.
# --------------------------------------------------------------------------
def detect_cuts(video_path: str | None, thresh: float = 0.25) -> list[int]:
    """Frame indices where a new shot starts (HSV-histogram Bhattacharyya distance
    between consecutive frames > thresh)."""
    if not video_path or not os.path.exists(video_path):
        return []
    import cv2
    cap = cv2.VideoCapture(video_path)
    prev, cuts, i = None, [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        s = cv2.resize(f, (90, 160))
        h = cv2.calcHist([cv2.cvtColor(s, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(h, h)
        if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA) > thresh:
            cuts.append(i)
        prev, i = h, i + 1
    cap.release()
    return cuts


def shot_info(root, name: str, video: str | None = None, thresh: float = 0.25) -> tuple[float, list[int]]:
    """fps and scene cuts of a clip. Detected from the video when it is present
    and cached in data/cuts/<name>.json, so the pipeline can be reproduced from
    the keypoints alone (the video itself is not redistributed)."""
    path = os.path.join(str(root), "data", "cuts", f"{name}.json")
    if video and os.path.exists(video):
        info = {"fps": video_fps(video), "cuts": detect_cuts(video, thresh)}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(info, fh)
        return info["fps"], info["cuts"]
    if os.path.exists(path):
        with open(path) as fh:
            info = json.load(fh)
        return float(info["fps"]), list(info["cuts"])
    return 30.0, []


def segments(T: int, cuts: list[int] | None) -> list[tuple[int, int]]:
    """[(start, end), ...] shots between cuts (end exclusive)."""
    b = [0] + sorted(c for c in (cuts or []) if 0 < c < T) + [T]
    return [(b[i], b[i + 1]) for i in range(len(b) - 1) if b[i + 1] > b[i]]


def _cross_mask(n: int, cuts: list[int] | None, span: int) -> np.ndarray:
    """For a k-th difference array of length n (span = k), True where the
    difference straddles a cut."""
    m = np.zeros(n, bool)
    for c in cuts or []:
        lo, hi = max(c - span, 0), min(c, n)
        m[lo:hi] = True
    return m


# --------------------------------------------------------------------------
# Coordinate helpers
# --------------------------------------------------------------------------
def up_axis(xyz: np.ndarray) -> tuple[int, float]:
    """Return (axis, sign) such that sign*xyz[..., axis] points 'up'.
    Determined from nose vs. ankles, so it works for MediaPipe (y-down)
    and Unity (y-up) conventions alike."""
    head = np.nanmean(xyz[:, 0], axis=0)
    feet = np.nanmean(xyz[:, [27, 28]], axis=(0, 1))
    d = head - feet
    ax = int(np.argmax(np.abs(d)))
    return ax, float(np.sign(d[ax]) or 1.0)


def to_plot_frame(xyz: np.ndarray) -> np.ndarray:
    """Re-order axes to (x, depth, up) for matplotlib's z-up 3D axes."""
    ax, s = up_axis(xyz)
    others = [i for i in range(3) if i != ax]
    out = np.stack([xyz[..., others[0]], xyz[..., others[1]], s * xyz[..., ax]], axis=-1)
    return out


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def missing_mask(xyz: np.ndarray) -> np.ndarray:
    return np.any(np.isnan(xyz), axis=-1)            # (T, J)


def bone_lengths(xyz: np.ndarray) -> np.ndarray:
    """(T, n_bones) lengths of BONES."""
    return np.stack([np.linalg.norm(xyz[:, c] - xyz[:, p], axis=-1) for _, p, c in BONES], axis=1)


def accel(xyz: np.ndarray, fps: float) -> np.ndarray:
    """Second finite difference -> acceleration (T-2, J, 3) in units/s^2."""
    return (xyz[2:] - 2 * xyz[1:-1] + xyz[:-2]) * fps * fps


def speed(xyz: np.ndarray, fps: float) -> np.ndarray:
    return np.linalg.norm(np.diff(xyz, axis=0), axis=-1) * fps   # (T-1, J)


def spike_thresholds(xyz: np.ndarray, fps: float, k: float = 6.0, cuts=None) -> np.ndarray:
    """Per-joint speed limit = median + k*MAD of the given (raw) sequence."""
    v = speed(xyz, fps)
    v[_cross_mask(len(v), cuts, 1)] = np.nan
    med = np.nanmedian(v, axis=0)
    mad = np.nanmedian(np.abs(v - med), axis=0) + 1e-6
    return med + k * 1.4826 * mad


def spike_frames(xyz: np.ndarray, fps: float, k: float = 6.0, cuts=None, thresh=None) -> np.ndarray:
    """Frames where some joint moves faster than its speed limit (jumps caused by
    scene cuts are not counted). Pass the raw data's thresholds via `thresh`
    so raw and processed sequences are judged by the same limit."""
    v = speed(xyz, fps)
    v[_cross_mask(len(v), cuts, 1)] = np.nan
    if thresh is None:
        thresh = spike_thresholds(xyz, fps, k, cuts)
    bad = v > thresh
    return np.where(np.any(bad[:, 11:], axis=1))[0] + 1


def lr_swap_frames(xyz: np.ndarray, cuts=None) -> np.ndarray:
    """Frames where the left->right hip vector suddenly flips direction
    relative to the previous frame (typical left/right confusion)."""
    v = xyz[:, 24] - xyz[:, 23]
    v = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
    dot = np.einsum("ij,ij->i", v[1:], v[:-1])
    dot[_cross_mask(len(dot), cuts, 1)] = np.nan
    return np.where(dot < 0)[0] + 1


def summary(xyz: np.ndarray, fps: float, cuts=None, spike_thresh=None, body_only: bool = True) -> dict:
    """Quality metrics. Differences that straddle a scene cut are ignored and
    bone statistics are computed per shot (different shots can show different
    people), so the numbers describe within-shot quality."""
    jsel = slice(11, 33) if body_only else slice(0, 33)
    miss = missing_mask(xyz)
    rel = root_relative(xyz)          # pose quality, independent of the root/ground shift
    a = accel(rel, fps)[:, jsel]
    a[_cross_mask(len(a), cuts, 2)] = np.nan
    an = np.linalg.norm(a, axis=-1)
    bl = bone_lengths(xyz)
    cvs, asyms, ws = [], [], []
    for s, e in segments(len(xyz), cuts):
        seg = bl[s:e]
        if np.sum(~np.isnan(seg[:, 0])) < 5:
            continue
        m_ = np.nanmean(seg, axis=0)
        cvs.append(np.nanmean(np.nanstd(seg, axis=0) / m_))
        asyms.append(np.nanmean([abs(m_[p] - m_[q]) / ((m_[p] + m_[q]) / 2) for p, q in PAIRS]))
        ws.append(np.sum(~np.isnan(seg[:, 0])))
    cv = np.average(cvs, weights=ws) if ws else np.nan
    asym = np.average(asyms, weights=ws) if ws else np.nan
    per_axis = np.nanmean(np.abs(a), axis=(0, 1))
    ax, sg = up_axis(xyz)
    up = sg * xyz[..., ax]
    foot_low = np.nanmin(up[:, [29, 30, 31, 32]], axis=1)
    hip_up = 0.5 * (up[:, 23] + up[:, 24])
    root_acc = np.abs(hip_up[2:] - 2 * hip_up[1:-1] + hip_up[:-2]) * fps * fps
    root_acc[_cross_mask(len(root_acc), cuts, 2)] = np.nan
    # one joint sits exactly on the floor by construction; two or more means
    # other joints were clamped onto it (e.g. heels flattened to the toe level)
    clamped = np.sum(np.abs(up) < 1e-9, axis=1) >= 2
    return {
        "frames": int(xyz.shape[0]),
        "missing_frames": int(np.sum(np.all(miss, axis=1))),
        "missing_joint_pct": float(100 * np.mean(miss)),
        "mean_accel": float(np.nanmean(an)),            # jitter proxy (units/s^2)
        "p95_accel": float(np.nanpercentile(an, 95)),
        "accel_x": float(per_axis[0]), "accel_y": float(per_axis[1]), "accel_z": float(per_axis[2]),
        "bone_cv_pct": float(100 * cv),                 # limb-length instability (within shot)
        "lr_asym_pct": float(100 * asym),               # left vs right limb length difference
        "spike_frames": int(len(spike_frames(rel, fps, cuts=cuts, thresh=spike_thresh))),
        "lr_swaps": int(len(lr_swap_frames(xyz, cuts))),
        "shots": len(segments(len(xyz), cuts)),
        "foot_float_std_cm": float(100 * np.nanstd(foot_low)),   # floating / sinking vs. a fixed floor
        "root_vjitter": float(np.nanmean(root_acc)),             # pelvis vertical shaking (m/s^2)
        "clamped_frames": int(np.sum(clamped)),                  # joints squashed onto y=0
    }


def root_relative(xyz: np.ndarray) -> np.ndarray:
    """Positions relative to the pelvis centre (removes global translation such
    as the per-frame height shift of the ground alignment)."""
    return xyz - 0.5 * (xyz[:, 23:24] + xyz[:, 24:25])


def mean_displacement(a: np.ndarray, b: np.ndarray) -> float:
    """Mean per-joint distance between two sequences after removing the pelvis
    position (so a global height shift doesn't count) – a fidelity check."""
    ra = a - 0.5 * (a[:, 23:24] + a[:, 24:25])
    rb = b - 0.5 * (b[:, 23:24] + b[:, 24:25])
    d = np.linalg.norm(ra[:, 11:] - rb[:, 11:], axis=-1)
    return float(np.nanmean(d))
