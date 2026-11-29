"""
p1_3_extra_post_processing.py  (Bonus)
Additional post-processing for BlazePose 3D keypoints. Runs on the raw
keypoints and ends with an improved version of the provided height
adjustment, so the output can replace data/processed/<name>.npy/.csv.

The clip is first split into shots at scene cuts (detected from the video);
every step below runs inside one shot only, so nothing is interpolated,
filtered or compared across a cut.

Pipeline (each step can be switched off):
  1. shots        – scene-cut detection on the source video
  2. lr_fix       – left/right label swaps (mirror test vs. previous frame)
  3. outliers     – isolated spikes (median-filter residual, robust MAD) -> NaN
  4. interpolate  – fill gaps up to --max-gap frames (PCHIP, shape-preserving)
  5. smooth       – zero-phase Butterworth low-pass, visibility-aware:
                    joints that are mostly hidden in a shot (visibility < 0.5,
                    e.g. legs out of frame) are BlazePose guesses and get a much
                    lower cutoff (--occluded-cutoff) than visible joints (--cutoff)
  6. bones        – constant, left/right-symmetric bone lengths per shot (direction kept)
  7. ground       – height adjustment on the smoothed skeleton, using heels and toes
                    (29-32) as the floor reference, so nothing has to be clamped

Usage
  python scripts/p1_3_extra_post_processing.py --name <video_name>
      reads  data/raw_keypoints/<video_name>.npz   (+ data/raw_videos/<video_name>.mp4 for fps and cuts,
             or data/cuts/<video_name>.json when the video is not there)
      writes data/processed/<video_name>_extra.npy (T,33,3) – Viser / comparison
             data/processed/<video_name>_extra.csv Unity CSV (same layout as p1_2's export)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt, savgol_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils import motion_utils as mu  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------- helpers
def valid_runs(mask):
    """[(s, e), ...] contiguous True runs of a 1-D boolean mask (e exclusive)."""
    runs, s = [], None
    for i, m in enumerate(np.append(mask, False)):
        if m and s is None:
            s = i
        if not m and s is not None:
            runs.append((s, i)); s = None
    return runs


def _fill_linear(x):
    x = x.copy()
    ok = ~np.isnan(x)
    if ok.sum() == 0:
        return x
    idx = np.arange(len(x))
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    return x


# ---------------------------------------------------------------- 2. L/R swaps
def fix_lr_swaps(xyz, ratio=0.6):
    """If mirroring the left/right labels of frame t makes it much closer to the
    previous frame, the detector swapped sides -> swap back."""
    out = xyz.copy()
    mirror = [mu.MIRROR[j] for j in range(mu.J)]
    body = list(range(11, 33))
    prev, n = None, 0
    for t in range(out.shape[0]):
        cur = out[t]
        if np.sum(~np.isnan(cur[body, 0])) < 10:
            continue
        if prev is not None:
            d0 = np.nanmean(np.linalg.norm(cur[body] - prev[body], axis=-1))
            d1 = np.nanmean(np.linalg.norm(cur[mirror][body] - prev[body], axis=-1))
            if d1 < ratio * d0:
                out[t] = cur[mirror]
                n += 1
        prev = out[t]
    return out, n


# ---------------------------------------------------------------- 3. outliers
def remove_outliers(xyz, k=5.0, win=7):
    """A joint is an outlier at frame t if its distance from the running median
    exceeds k robust standard deviations (MAD) of that joint's residuals."""
    if len(xyz) < win:
        return xyz.copy(), 0
    filled = np.stack([[_fill_linear(xyz[:, j, a]) for a in range(3)] for j in range(mu.J)]).transpose(2, 0, 1)
    if np.isnan(filled).all():
        return xyz.copy(), 0
    med = median_filter(filled, size=(win, 1, 1), mode="nearest")
    r = np.linalg.norm(filled - med, axis=-1)
    mad = np.nanmedian(np.abs(r - np.nanmedian(r, axis=0)), axis=0) * 1.4826 + 1e-4
    bad = (r > np.nanmedian(r, axis=0) + k * mad) & ~np.isnan(xyz[..., 0])
    out = xyz.copy()
    out[bad] = np.nan
    return out, int(bad[:, 11:].sum())


# ---------------------------------------------------------------- 4. gaps
def interpolate_gaps(xyz, max_gap=15):
    """PCHIP interpolation of interior gaps <= max_gap frames. Longer gaps
    (the person is really gone) stay empty instead of inventing motion."""
    out = xyz.copy()
    t = np.arange(len(xyz))
    filled = 0
    for j in range(mu.J):
        ok = ~np.any(np.isnan(xyz[:, j]), axis=-1)
        if ok.sum() < 2:
            continue
        f = PchipInterpolator(t[ok], xyz[ok, j], axis=0, extrapolate=False) if ok.sum() >= 4 else None
        for a, b in valid_runs(~ok):
            if b - a > max_gap:
                continue
            if a == 0 or b == len(xyz):           # short gap at a shot boundary: hold nearest pose
                out[a:b, j] = xyz[b if a == 0 else a - 1, j]
                filled += b - a
                continue
            seg = np.arange(a, b)
            out[seg, j] = f(seg) if f is not None else np.stack(
                [np.interp(seg, t[ok], xyz[ok, j, ax]) for ax in range(3)], -1)
            filled += b - a
    return out, filled


# ---------------------------------------------------------------- 5. smoothing
def _butter(x, fps, cutoff, order=4):
    """Zero-phase low-pass on each NaN-free run (runs shorter than 10 frames are left as they are)."""
    out = x.copy()
    wn = min(cutoff / (fps / 2.0), 0.99)
    b, a = butter(order, wn, btype="low")
    ok = ~np.any(np.isnan(x.reshape(len(x), -1)), axis=1)
    for s, e in valid_runs(ok):
        if e - s >= 10:
            out[s:e] = filtfilt(b, a, x[s:e], axis=0, padlen=min(3 * max(len(a), len(b)), e - s - 1))
    return out


def smooth_butter(xyz, fps, cutoff=6.0, vis=None, vis_thresh=0.5, occluded_cutoff=1.5):
    out = xyz.copy()
    if vis is None:
        return _butter(xyz, fps, cutoff), 0
    hidden = np.nanmean(vis, axis=0) < vis_thresh        # per joint, within this shot
    for j in range(mu.J):
        out[:, j] = _butter(xyz[:, j], fps, occluded_cutoff if hidden[j] else cutoff)
    return out, int(hidden.sum())


def smooth_savgol(xyz, window=11, poly=3):
    out = xyz.copy()
    ok = ~np.any(np.isnan(xyz.reshape(len(xyz), -1)), axis=1)
    for s, e in valid_runs(ok):
        w = min(window, (e - s) - (1 - (e - s) % 2))
        if w > poly + 1:
            out[s:e] = savgol_filter(xyz[s:e], w | 1, poly, axis=0, mode="interp")
    return out


# ---------------------------------------------------------------- 6. bones
def target_lengths(xyz):
    """Per-bone target length = median over the shot, averaged over left/right."""
    L = {c: np.nanmedian(np.linalg.norm(xyz[:, c] - xyz[:, p], axis=-1)) for c, p in mu.PARENT.items()}
    for c in list(L):
        m = mu.MIRROR[c]
        if m in L and m != c:
            L[c] = L[m] = 0.5 * (L[c] + L[m])
    return L


def normalize_bones(xyz):
    """Keep each bone's 3D direction per frame but set its length to the
    left/right-symmetric median, walking the kinematic tree from the hips out."""
    out = xyz.copy()
    L = target_lengths(xyz)
    mid = 0.5 * (xyz[:, 23] + xyz[:, 24])
    hw = np.nanmedian(np.linalg.norm(xyz[:, 24] - xyz[:, 23], axis=-1))
    d = xyz[:, 24] - xyz[:, 23]
    d = d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9)
    out[:, 23], out[:, 24] = mid - 0.5 * hw * d, mid + 0.5 * hw * d
    old_sh = 0.5 * (xyz[:, 11] + xyz[:, 12])
    for c in mu.TREE_ORDER:
        p = mu.PARENT[c]
        v = xyz[:, c] - xyz[:, p]
        out[:, c] = out[:, p] + v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9) * L[c]
    new_sh = 0.5 * (out[:, 11] + out[:, 12])
    out[:, mu.FACE] = xyz[:, mu.FACE] + (new_sh - old_sh)[:, None, :]
    return out


# ---------------------------------------------------------------- 7. ground
def ground_align(xyz):
    """Improved height adjustment. The provided method grounds every frame on
    the lower toe (31/32) and clamps everything else at y >= 0, which passes
    toe jitter to the whole body and flattens heels that sit below the toe.
    Here the floor is the lowest of heels+toes (29-32) of the already smoothed
    skeleton, so the body moves smoothly and no joint needs clamping."""
    out = xyz.copy()
    ax, sg = mu.up_axis(xyz)
    floor = np.nanmin(sg * xyz[:, [29, 30, 31, 32], ax], axis=1)
    # a frame whose feet were removed as outliers still has a body: take its
    # floor from the neighbouring frames instead of losing the whole frame
    has_body = ~np.all(np.isnan(xyz[..., ax]), axis=1)
    if np.any(np.isnan(floor) & has_body) and np.sum(~np.isnan(floor)) >= 2:
        floor = _fill_linear(floor)
    out[..., ax] -= sg * floor[:, None]
    return out


# ---------------------------------------------------------------- pipeline
def run(m: mu.Motion, args, cuts) -> tuple[np.ndarray, dict]:
    log = {"shots": 0, "lr_swaps_fixed": 0, "outlier_joints": 0, "interpolated_joint_frames": 0,
           "hidden_joint_shots": 0}
    x = m.xyz.copy()
    if args.drop_low_vis and m.vis is not None:
        x[m.vis < args.vis_thresh] = np.nan
    for s, e in mu.segments(m.T, cuts):
        seg = x[s:e]
        if np.sum(~np.isnan(seg[:, 0, 0])) < 3:
            continue
        log["shots"] += 1
        if not args.no_lr:          # before outlier removal, so swapped frames are repaired, not discarded
            seg, n = fix_lr_swaps(seg); log["lr_swaps_fixed"] += n
        if not args.no_outliers:
            seg, n = remove_outliers(seg, args.outlier_k); log["outlier_joints"] += n
        seg, n = interpolate_gaps(seg, args.max_gap); log["interpolated_joint_frames"] += n
        if args.smooth == "butter":
            vis = m.vis[s:e] if (m.vis is not None and not args.no_vis_weight) else None
            seg, n = smooth_butter(seg, m.fps, args.cutoff, vis, args.vis_thresh, args.occluded_cutoff)
            log["hidden_joint_shots"] += n
        elif args.smooth == "savgol":
            seg = smooth_savgol(seg, args.window)
        if not args.no_bones:
            seg = normalize_bones(seg)
        x[s:e] = seg
    if not args.no_ground:
        x = ground_align(x)
    log["frames_still_empty"] = int(np.sum(np.all(np.isnan(x[:, :, 0]), axis=1)))
    return x, log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="video name used by p1_create_raw_keypoints.py")
    ap.add_argument("--input", help="keypoint file (default: data/raw_keypoints/<name>.npz)")
    ap.add_argument("--output", help="default: data/processed/<name>_extra.npy (+ .csv for Unity)")
    ap.add_argument("--video", help="source video (default: data/raw_videos/<name>.mp4)")
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--cut-thresh", type=float, default=0.25)
    ap.add_argument("--vis-thresh", type=float, default=0.5)
    ap.add_argument("--outlier-k", type=float, default=5.0)
    ap.add_argument("--max-gap", type=int, default=12, help="largest gap (frames) to interpolate")
    ap.add_argument("--smooth", choices=["butter", "savgol", "none"], default="butter")
    ap.add_argument("--cutoff", type=float, default=6.0, help="Butterworth cutoff for visible joints (Hz)")
    ap.add_argument("--occluded-cutoff", type=float, default=1.5, help="cutoff for mostly hidden joints (Hz)")
    ap.add_argument("--window", type=int, default=11, help="Savitzky-Golay window (frames)")
    ap.add_argument("--drop-low-vis", action="store_true", help="delete low-visibility joints instead")
    ap.add_argument("--no-vis-weight", action="store_true")
    ap.add_argument("--no-cuts", action="store_true")
    ap.add_argument("--no-outliers", action="store_true")
    ap.add_argument("--no-lr", action="store_true")
    ap.add_argument("--no-bones", action="store_true")
    ap.add_argument("--no-ground", action="store_true")
    args = ap.parse_args()

    if args.name:
        args.input = args.input or str(ROOT / "data" / "raw_keypoints" / f"{args.name}.npz")
        args.output = args.output or str(ROOT / "data" / "processed" / f"{args.name}_extra.npy")
    if not (args.input and args.output):
        ap.error("give --name, or --input and --output")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    stem = Path(args.input).stem
    video = args.video or str(ROOT / "data" / "raw_videos" / f"{stem}.mp4")
    fps, cuts = mu.shot_info(ROOT, stem, video, args.cut_thresh)   # video, else data/cuts/<name>.json
    m = mu.load_motion(args.input, args.fps or fps)
    if args.no_cuts:
        cuts = []

    out, log = run(m, args, cuts)
    m.save(args.output, out)
    if args.output.endswith(".npy"):      # Unity CSV next to it, same layout as p1_2's export
        mu.write_unity_csv(out, os.path.splitext(args.output)[0] + ".csv")
    print(json.dumps({"input": args.input, "output": args.output, "frames": m.T, "fps": round(m.fps, 3),
                      "cuts": len(cuts), **log}, indent=2))


if __name__ == "__main__":
    main()
