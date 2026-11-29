"""
p1_4_compare_visualize.py
Problem identification + before/after comparison for BlazePose 3D keypoints.

  python scripts/p1_4_compare_visualize.py --name <video_name> [--video]
      raw    data/raw_keypoints/<video_name>.npz
      post   data/processed/<video_name>.npy         (p1_2_post_processing.py)
      extra  data/processed/<video_name>_extra.npy   (p1_3_extra_post_processing.py, if it exists)
      video  data/raw_videos/<video_name>.mp4        (fps + source frames for --video)
      out    data/output/<video_name>_results/
  or give every path explicitly: --raw --post [--extra] [--src-video] [--out]

Outputs (in --out):
  fig1_problems.png     raw data only: trajectory with gaps/spikes, bone-length drift,
                        3D skeleton at the worst frame
  fig2_skeletons.png    3D skeletons at problem frames, raw vs. post-processed overlaid
  fig3_trajectory.png   one joint over time, raw vs. post (vs. extra)
  fig4_metrics.png      quality metrics before/after (small multiples)
  fig5_ground.png       floor contact: lowest-foot height and pelvis height over time
  metrics.csv / .json   the numbers behind fig4
  compare.mp4           (--video) side-by-side skeleton animation, optionally with the source video
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils import motion_utils as mu  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN frames are expected

# Palette: first three categorical slots of the validated reference palette
C_RAW, C_POST, C_EXTRA = "#f47230", "#257de0", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.titlecolor": INK, "savefig.dpi": 200, "savefig.bbox": "tight", "axes.axisbelow": True,
})


# ------------------------------------------------------------------ drawing
def draw_skeleton(ax, P, color, lw=2.0, alpha=1.0, label=None, ms=10):
    """P: (33, 3) in plot frame (x, depth, up)."""
    first = True
    for a, b in mu.EDGES:
        if np.any(np.isnan(P[[a, b]])):
            continue
        ax.plot(*P[[a, b]].T, color=color, lw=lw, alpha=alpha,
                solid_capstyle="round", label=label if first else None)
        first = False
    body = P[11:]
    ok = ~np.any(np.isnan(body), axis=1)
    ax.scatter(*body[ok].T, s=ms, color=color, alpha=alpha, depthshade=False,
               edgecolors="white", linewidths=0.6)


def setup_3d(ax, pts, title=None, elev=12, azim=-70):
    pts = pts[~np.any(np.isnan(pts), axis=-1)]
    c = (pts.max(0) + pts.min(0)) / 2 if len(pts) else np.zeros(3)
    r = (pts.max(0) - pts.min(0)).max() / 2 * 1.1 if len(pts) else 1
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("x", labelpad=-8); ax.set_ylabel("depth", labelpad=-8); ax.set_zlabel("up", labelpad=-8)
    ax.tick_params(labelsize=7, pad=-2)
    ax.locator_params(nbins=3)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor(GRID)
    if title:
        ax.set_title(title, fontsize=10, color=INK)


def shade_missing(ax, t, miss, color="#bdbdbd"):
    """Shade runs of missing frames."""
    s = None
    for i, m in enumerate(np.append(miss, False)):
        if m and s is None:
            s = i
        if not m and s is not None:
            ax.axvspan(t[s] - 0.5 / FPS, t[min(i, len(t) - 1)] - 0.5 / FPS, color=color, alpha=0.35, lw=0)
            s = None


def mark_cuts(ax, color="#9a9a9a"):
    for i, c in enumerate(CUTS):
        ax.axvline(c / FPS, color=color, lw=0.7, ls=(0, (2, 2)), label="scene cut" if i == 0 else None)


# ------------------------------------------------------------------ figures
def fig_problems(raw, joint, out):
    P = mu.to_plot_frame(raw)
    t = np.arange(len(P)) / FPS
    miss = np.all(mu.missing_mask(raw), axis=1)
    spikes = mu.spike_frames(raw, FPS, cuts=CUTS)
    bl = mu.bone_lengths(raw)

    fig = plt.figure(figsize=(13, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 0.9], wspace=0.28)

    ax = fig.add_subplot(gs[0])
    ax.plot(t, P[:, joint, 2], color=C_RAW, lw=1.6, label="up (vertical)")
    ax.plot(t, P[:, joint, 1], color=C_POST, lw=1.6, label="depth")
    shade_missing(ax, t, miss)
    mark_cuts(ax)
    sp = spikes[spikes < len(P)]
    ax.scatter(t[sp], P[sp, joint, 2], s=22, color=INK, zorder=5, label="spike frames (any joint)")
    ax.set_title(f"(a) {mu.NAMES[joint]} trajectory (raw)")
    ax.set_xlabel("time (s)"); ax.set_ylabel("position (m)")
    ax.legend(loc="upper right", fontsize=8, ncol=3)

    ax = fig.add_subplot(gs[1])
    for i, col in [(2, C_RAW), (3, C_POST), (6, C_EXTRA)]:
        name = mu.BONES[i][0]
        ax.plot(t, bl[:, i] * 100, color=col, lw=1.6, label=name)
    shade_missing(ax, t, miss)
    mark_cuts(ax)
    ax.set_title("(b) bone length should be constant (raw)")
    ax.set_xlabel("time (s)"); ax.set_ylabel("length (cm)")
    ax.legend(loc="upper right", fontsize=8, ncol=3)

    # worst frame: biggest deviation from median bone lengths
    dev = np.nanmax(np.abs(bl - np.nanmedian(bl, 0)) / np.nanmedian(bl, 0), axis=1)
    dev[np.isnan(dev)] = -1
    wf = int(np.argmax(dev))
    ax = fig.add_subplot(gs[2], projection="3d")
    draw_skeleton(ax, P[wf], C_RAW)
    setup_3d(ax, P[wf], f"(c) frame {wf}: worst limb stretch")
    fig.savefig(os.path.join(out, "fig1_problems.png"))
    plt.close(fig)
    return wf


def pick_problem_frames(raw, n=3):
    """Spike frames first, then frames with the largest bone-length deviation."""
    sp = list(mu.spike_frames(raw, FPS, cuts=CUTS))
    bl = mu.bone_lengths(raw)
    dev = np.nanmax(np.abs(bl - np.nanmedian(bl, 0)) / np.nanmedian(bl, 0), axis=1)
    dev[np.isnan(dev)] = -1
    order = [int(i) for i in np.argsort(-dev)]
    picks: list[int] = []
    for f in sp[:1] + order + sp[1:]:
        if all(abs(f - p) > FPS // 2 for p in picks) and not np.any(np.isnan(raw[f, 11:])):
            picks.append(int(f))
        if len(picks) == n:
            break
    return sorted(picks)


def fig_skeletons(raw, post, extra, frames, out):
    Pr, Pp = mu.to_plot_frame(raw), mu.to_plot_frame(post)
    Pe = mu.to_plot_frame(extra) if extra is not None else None
    fig = plt.figure(figsize=(4.2 * len(frames), 4.2))
    for k, f in enumerate(frames):
        ax = fig.add_subplot(1, len(frames), k + 1, projection="3d")
        draw_skeleton(ax, Pr[f], C_RAW, lw=1.6, alpha=0.9, label="raw")
        draw_skeleton(ax, Pp[f], C_POST, lw=2.0, label="post-processed")
        pts = [Pr[f], Pp[f]]
        if Pe is not None:
            draw_skeleton(ax, Pe[f], C_EXTRA, lw=2.0, label="+ extra")
            pts.append(Pe[f])
        setup_3d(ax, np.concatenate(pts), f"frame {f}  (t = {f / FPS:.2f}s)")
        if k == 0:
            ax.legend(loc="upper left", fontsize=8)
    fig.savefig(os.path.join(out, "fig2_skeletons.png"))
    plt.close(fig)


def fig_trajectory(raw, post, extra, joint, out, window=None):
    Pr, Pp = mu.to_plot_frame(raw), mu.to_plot_frame(post)
    Pe = mu.to_plot_frame(extra) if extra is not None else None
    t = np.arange(len(Pr)) / FPS
    sl = slice(*window) if window else slice(None)
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.4), sharex=True)
    for ax, comp, name in [(axes[0], 2, "up (vertical)"), (axes[1], 1, "depth")]:
        ax.plot(t[sl], Pr[sl, joint, comp], color=C_RAW, lw=1.4, label="raw")
        ax.plot(t[sl], Pp[sl, joint, comp], color=C_POST, lw=2.0, label="post-processed")
        if Pe is not None:
            ax.plot(t[sl], Pe[sl, joint, comp], color=C_EXTRA, lw=2.0, label="+ extra")
        ax.set_title(f"{mu.NAMES[joint]} – {name}")
        ax.set_xlabel("time (s)"); ax.set_ylabel("position (m)")
    axes[0].legend(loc="upper right", fontsize=8, ncol=3)
    fig.savefig(os.path.join(out, "fig3_trajectory.png"))
    plt.close(fig)


METRICS = [
    ("mean_accel", "Jitter: mean |accel| (m/s²)"),
    ("bone_cv_pct", "Bone-length variation CV (%)"),
    ("spike_frames", "Spike frames (count)"),
    ("missing_frames", "Missing frames (count)"),
    ("root_vjitter", "Pelvis vertical shake (m/s²)"),
    ("clamped_frames", "Frames with clamped joints"),
]


def fig_metrics(rows, out):
    fig, axes = plt.subplots(2, 3, figsize=(13, 5.6))
    axes = axes.ravel()
    colors = {"raw": C_RAW, "post": C_POST, "extra": C_EXTRA}
    for ax, (key, title) in zip(axes, METRICS):
        names = [r["data"] for r in rows]
        vals = [r[key] for r in rows]
        bars = ax.bar(range(len(vals)), vals, width=0.62, color=[colors[n] for n in names],
                      edgecolor="white", linewidth=2)
        ax.set_xticks(range(len(vals)), [{"raw": "raw", "post": "provided", "extra": "+ extra"}[n] for n in names])
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
        top = max(vals) if max(vals) > 0 else 1
        ax.set_ylim(0, top * 1.22)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + top * 0.03,
                    f"{v:.1f}" if isinstance(v, float) and v < 100 else f"{v:.0f}",
                    ha="center", va="bottom", fontsize=9, color=INK)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(out, "fig4_metrics.png"))
    plt.close(fig)


def make_video(seqs, out, src_video=None, max_frames=None, start=0):
    """Side-by-side animation: [source video] | raw | post | (extra)."""
    import cv2
    cap = cv2.VideoCapture(src_video) if src_video else None
    labels = [s[0] for s in seqs]
    Ps = [mu.to_plot_frame(s[1]) for s in seqs]
    cols = [s[2] for s in seqs]
    T = min(len(P) for P in Ps)
    if max_frames:
        T = min(T, start + max_frames)
    if cap and start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    lims = []                       # each panel gets its own box (raw is pelvis-centred, the others are grounded)
    for P in Ps:
        pts = P[start:T].reshape(-1, 3)
        pts = pts[~np.any(np.isnan(pts), 1)]
        lo, hi = np.percentile(pts, 1, 0), np.percentile(pts, 99, 0)
        lims.append(((lo + hi) / 2, (hi - lo).max() / 2 * 1.05))
    n = len(Ps) + (1 if cap else 0)
    fig = plt.figure(figsize=(3.2 * n, 4.0))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.92, wspace=0.0)
    axes = []
    if cap:
        axv = fig.add_subplot(1, n, 1); axv.axis("off"); axv.set_title("source video", fontsize=10)
        im = None
    for k in range(len(Ps)):
        axes.append(fig.add_subplot(1, n, k + 1 + (1 if cap else 0), projection="3d"))
    writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast"])
    path = os.path.join(out, "compare.mp4")
    with writer.saving(fig, path, dpi=100):
        for t in range(start, T):
            if cap:
                ok, frame = cap.read()
                if ok:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    if im is None:
                        im = axv.imshow(frame)
                    else:
                        im.set_data(frame)
            for ax, P, col, lab, (c, r) in zip(axes, Ps, cols, labels, lims):
                ax.cla()
                draw_skeleton(ax, P[t], col, lw=2.4, ms=10)
                ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
                ax.set_box_aspect((1, 1, 1)); ax.view_init(8, -80)
                ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
                ax.set_title(f"{lab}   frame {t}", fontsize=10)
            writer.grab_frame()
    plt.close(fig)
    return path


def align_to_raw(seq, raw):
    """The provided loader stacks only the frames where a person was detected,
    so its output is shorter than the video when detections are missing.
    Put those frames back on the raw time axis (NaN where nothing was detected)."""
    valid = ~np.all(np.isnan(raw[:, :, 0]), axis=1)
    if len(seq) != len(raw) and len(seq) == valid.sum():
        out = np.full_like(raw, np.nan)
        out[valid] = seq
        print(f"[align] {len(seq)} frames re-mapped onto {len(raw)}-frame timeline")
        return out
    return seq


def fig_ground(raw, post, extra, out):
    t = np.arange(len(raw)) / FPS

    def up(x):
        ax, sg = mu.up_axis(x)
        return sg * x[..., ax]

    fig, axes = plt.subplots(1, 2, figsize=(13, 3.4), sharex=True)
    ax = axes[0]
    r = np.nanmin(up(raw)[:, 29:33], axis=1)
    ax.plot(t, (r - np.nanmedian(r)) * 100, color=C_RAW, lw=1.4, label="raw (floor at median foot level)")
    ax.plot(t, np.nanmin(up(post)[:, 29:33], axis=1) * 100, color=C_POST, lw=2.0, label="post-processed")
    if extra is not None:
        ax.plot(t, np.nanmin(up(extra)[:, 29:33], axis=1) * 100, color=C_EXTRA, lw=2.0, ls=(0, (4, 2)), label="+ extra")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_title("(a) lowest foot vs. floor  (+ floating / − sinking)")
    ax.set_xlabel("time (s)"); ax.set_ylabel("height (cm)")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1]
    ax.plot(t, 0.5 * (up(post)[:, 23] + up(post)[:, 24]) * 100, color=C_POST, lw=2.0, label="post-processed")
    if extra is not None:
        ax.plot(t, 0.5 * (up(extra)[:, 23] + up(extra)[:, 24]) * 100, color=C_EXTRA, lw=2.0, label="+ extra")
    ax.set_title("(b) pelvis height above floor")
    ax.set_xlabel("time (s)"); ax.set_ylabel("height (cm)")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(os.path.join(out, "fig5_ground.png"))
    plt.close(fig)


# ------------------------------------------------------------------ main
FPS = 30.0
CUTS: list[int] = []


def main():
    global FPS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="video name used by p1_create_raw_keypoints.py")
    ap.add_argument("--raw")
    ap.add_argument("--post")
    ap.add_argument("--extra", default=None)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--joint", default=None, help="joint name for trajectory plots (default: noisiest)")
    ap.add_argument("--window", type=int, nargs=2, default=None, help="frame range for fig3")
    ap.add_argument("--frames", type=int, nargs="*", default=None, help="frames for fig2")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--src-video", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--start-frame", type=int, default=0, help="first frame of the comparison video")
    ap.add_argument("--no-cuts", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.name:
        d = ROOT / "data"
        args.raw = args.raw or str(d / "raw_keypoints" / f"{args.name}.npz")
        args.post = args.post or str(d / "processed" / f"{args.name}.npy")
        ex = d / "processed" / f"{args.name}_extra.npy"
        args.extra = args.extra or (str(ex) if ex.exists() else None)
        vid = d / "raw_videos" / f"{args.name}.mp4"
        args.src_video = args.src_video or (str(vid) if vid.exists() else None)
        if not args.fps:
            args.fps = mu.shot_info(ROOT, args.name)[0] if not args.src_video else None
        args.out = args.out or str(d / "output" / f"{args.name}_results")
    if not (args.raw and args.post):
        ap.error("give --name, or --raw and --post")
    args.out = args.out or "results"
    os.makedirs(args.out, exist_ok=True)

    raw_m = mu.load_motion(args.raw, args.fps or mu.video_fps(args.src_video))
    FPS = raw_m.fps
    raw = raw_m.xyz
    post = align_to_raw(mu.load_motion(args.post, FPS).xyz, raw)
    extra = align_to_raw(mu.load_motion(args.extra, FPS).xyz, raw) if args.extra else None
    T = min(len(raw), len(post), len(extra) if extra is not None else 10 ** 9)
    raw, post = raw[:T], post[:T]
    if extra is not None:
        extra = extra[:T]

    global CUTS
    stem = Path(args.raw).stem
    cj = ROOT / "data" / "cuts" / f"{stem}.json"
    if args.no_cuts:
        CUTS = []
    elif cj.exists():
        CUTS = json.load(open(cj))["cuts"]
    else:
        CUTS = mu.detect_cuts(args.src_video)
    print(f"scene cuts: {len(CUTS)}")

    if args.joint:
        joint = mu.NAMES.index(args.joint)
    else:   # noisiest limb end in the raw data
        a = np.linalg.norm(mu.accel(raw, FPS), axis=-1)
        a[mu._cross_mask(len(a), CUTS, 2)] = np.nan
        cand = [15, 16, 27, 28]
        joint = cand[int(np.argmax([np.nanmean(a[:, j]) for j in cand]))]

    wf = fig_problems(raw, joint, args.out)
    frames = args.frames or pick_problem_frames(raw)
    fig_skeletons(raw, post, extra, frames, args.out)
    fig_trajectory(raw, post, extra, joint, args.out, args.window)
    fig_ground(raw, post, extra, args.out)

    th = mu.spike_thresholds(mu.root_relative(raw), FPS, cuts=CUTS)   # one speed limit for all three
    rows = [{"data": "raw", **mu.summary(raw, FPS, CUTS, th)},
            {"data": "post", **mu.summary(post, FPS, CUTS, th), "displacement_from_raw_cm": 100 * mu.mean_displacement(raw, post)}]
    if extra is not None:
        rows.append({"data": "extra", **mu.summary(extra, FPS, CUTS, th),
                     "displacement_from_raw_cm": 100 * mu.mean_displacement(raw, extra)})
    fig_metrics(rows, args.out)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    info = {"fps": FPS, "frames": T, "joint": mu.NAMES[joint], "worst_frame": wf,
            "problem_frames": frames, "cuts": CUTS,
            "spike_frames_raw": mu.spike_frames(raw, FPS, cuts=CUTS).tolist()[:50],
            "lr_swap_frames_raw": mu.lr_swap_frames(raw, CUTS).tolist()[:50], "metrics": rows}
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    print(json.dumps(info, indent=2)[:3000])

    if args.video:
        seqs = [("raw", raw, C_RAW), ("provided (p1_2)", post, C_POST)]
        if extra is not None:
            seqs.append(("+ extra (p1_3)", extra, C_EXTRA))
        print("video:", make_video(seqs, args.out, args.src_video, args.max_frames, args.start_frame))


if __name__ == "__main__":
    main()
