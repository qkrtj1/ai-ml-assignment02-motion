"""
p1_5_report_figures.py
Curated figures for the report (one shot of the clip + a few example frames).

  python scripts/p1_5_report_figures.py --name <video_name> --shot 1501 1816 --frames 1650 1330 260

  figA_frames.png    video frame next to the raw 3D skeleton (hidden joints dashed grey)
  figB_timeline.png  detection / visibility of body parts over the whole clip, scene cuts
  figC_shot.png      inside one shot: wrist trajectory and forearm lengths, raw vs. processed
  figD_ground.png    inside one shot: pelvis height after height adjustment, provided vs. extra
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils import motion_utils as mu  # noqa: E402
from p1_4_compare_visualize import (C_RAW, C_POST, C_EXTRA, INK, INK2, GRID,  # noqa: E402
                                    align_to_raw, draw_skeleton)

warnings.filterwarnings("ignore", category=RuntimeWarning)
C_HIDDEN = "#9a9a9a"


def video_frame(path, f):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, im = cap.read()
    cap.release()
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if ok else None


def skeleton_vis(ax, P, vis, color):
    """Visible joints solid, joints with visibility < 0.5 dashed grey."""
    for a, b in mu.EDGES:
        if np.any(np.isnan(P[[a, b]])):
            continue
        hidden = vis is not None and (vis[a] < 0.5 or vis[b] < 0.5)
        ax.plot(*P[[a, b]].T, color=C_HIDDEN if hidden else color, lw=1.4 if hidden else 2.2,
                ls=(0, (3, 2)) if hidden else "-", solid_capstyle="round")
    ok = ~np.any(np.isnan(P), axis=1)
    sel = np.arange(33) >= 11
    if vis is not None:
        h = sel & ok & (vis < 0.5)
        v = sel & ok & (vis >= 0.5)
        ax.scatter(*P[h].T, s=8, color=C_HIDDEN, depthshade=False)
        ax.scatter(*P[v].T, s=14, color=color, depthshade=False, edgecolors="white", linewidths=0.5)


def front_view(ax, P):
    pts = P[~np.any(np.isnan(P), axis=1)]
    c = (pts.max(0) + pts.min(0)) / 2
    r = (pts.max(0) - pts.min(0)).max() / 2 * 1.05
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=8, azim=-90)          # camera's point of view
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor(GRID)


def fig_frames(raw, vis, video, frames, labels, out):
    P = mu.to_plot_frame(raw)
    fig = plt.figure(figsize=(4.0 * len(frames), 3.6))
    gs = fig.add_gridspec(1, 2 * len(frames), width_ratios=[0.62, 1.0] * len(frames), wspace=0.02)
    for k, (f, lab) in enumerate(zip(frames, labels)):
        ax = fig.add_subplot(gs[2 * k])
        im = video_frame(video, f)
        if im is not None:
            ax.imshow(im)
        ax.axis("off")
        ax.set_title(f"frame {f}", fontsize=9, color=INK2, loc="left")
        ax = fig.add_subplot(gs[2 * k + 1], projection="3d")
        skeleton_vis(ax, P[f], vis[f], C_RAW)
        front_view(ax, P[f])
        ax.set_title(lab.replace(": ", ":\n"), fontsize=9.5, color=INK)
    fig.savefig(os.path.join(out, "figA_frames.png"))
    plt.close(fig)


def fig_timeline(raw, vis, fps, cuts, out, shot=None):
    T = len(raw)
    t = np.arange(T) / fps
    parts = [("face", range(0, 11)), ("shoulders", [11, 12]), ("elbows", [13, 14]), ("wrists/hands", range(15, 23)),
             ("hips", [23, 24]), ("knees", [25, 26]), ("ankles/feet", range(27, 33))]
    M = np.stack([np.nanmean(vis[:, list(idx)], axis=1) for _, idx in parts])
    fig, ax = plt.subplots(figsize=(13, 1.7))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#f4c7b8")                      # no detection
    ax.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=cmap, vmin=0, vmax=1,
              extent=[0, T / fps, len(parts) - 0.5, -0.5], interpolation="nearest")
    ax.set_yticks(range(len(parts)), [p for p, _ in parts], fontsize=9)
    for c in cuts:
        ax.axvline(c / fps, color=INK, lw=0.8, ls=(0, (2, 2)))
    if shot:
        ax.axvspan(shot[0] / fps, shot[1] / fps, ymin=0, ymax=1, fill=False, ec=C_RAW, lw=2.0)
    ax.set_xlabel("time (s)")
    ax.grid(False)
    ax.set_title("BlazePose visibility per body part (dark = visible · light = guessed · "
                 "salmon = no person detected · dashed = scene cut)", fontsize=10, loc="left")
    fig.savefig(os.path.join(out, "figB_timeline.png"))
    plt.close(fig)


def fig_shot(raw, post, extra, fps, shot, out, joint=16):
    s, e = shot
    t = np.arange(s, e) / fps
    R, Pp, E = (mu.root_relative(x)[s:e] for x in (raw, post, extra))
    ax_up, sg = mu.up_axis(raw)
    fig, axes = plt.subplots(1, 3, figsize=(13, 2.75))
    ax = axes[0]
    ax.plot(t, sg * R[:, joint, ax_up] * 100, color=C_RAW, lw=1.3, label="raw")
    ax.plot(t, sg * Pp[:, joint, ax_up] * 100, color=C_POST, lw=1.8, ls=(0, (4, 2)), label="provided")
    ax.plot(t, sg * E[:, joint, ax_up] * 100, color=C_EXTRA, lw=2.2, label="+ extra")
    ax.set_title(f"(a) {mu.NAMES[joint]} height rel. to pelvis")
    ax.set_ylabel("cm"); ax.set_xlabel("time (s)")
    ax = axes[1]
    ax.plot(t, R[:, joint, 2] * 100, color=C_RAW, lw=1.3, label="raw")
    ax.plot(t, E[:, joint, 2] * 100, color=C_EXTRA, lw=2.2, label="+ extra")
    ax.set_title(f"(b) {mu.NAMES[joint]} depth (z)")
    ax.set_ylabel("cm"); ax.set_xlabel("time (s)")
    ax = axes[2]
    for (name, p, c), ls in zip([("L", 13, 15), ("R", 14, 16)], ["-", (0, (4, 2))]):
        lr = np.linalg.norm(raw[s:e, c] - raw[s:e, p], axis=-1) * 100
        ax.plot(t, lr, color=C_RAW, lw=1.3, ls=ls)
        ax.text(t[-1] + 0.2, np.nanmedian(lr[-40:]), name, color=INK2, fontsize=9, va="center")
        ax.plot(t, np.linalg.norm(extra[s:e, c] - extra[s:e, p], axis=-1) * 100, color=C_EXTRA, lw=2.2, ls=ls)
    ax.set_title("(c) L / R forearm length (should be constant, equal)")
    ax.set_ylabel("cm"); ax.set_xlabel("time (s)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=C_RAW, lw=1.5, label="raw"),
               Line2D([], [], color=C_POST, lw=1.8, ls=(0, (4, 2)), label="provided (p1_2)"),
               Line2D([], [], color=C_EXTRA, lw=2.2, label="+ extra (p1_3)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=9)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(os.path.join(out, "figC_shot.png"))
    plt.close(fig)


def fig_ground(post, extra, fps, shot, out):
    s, e = shot
    t = np.arange(s, e) / fps
    ax_up, sg = mu.up_axis(post)
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for x, col, lab, lw in [(post, C_POST, "provided (lowest toe = 0, clamp)", 1.6),
                            (extra, C_EXTRA, "+ extra (smoothed, heels+toes)", 2.2)]:
        ax.plot(t, sg * 0.5 * (x[s:e, 23, ax_up] + x[s:e, 24, ax_up]) * 100, color=col, lw=lw, label=lab)
    ax.set_title("pelvis height above floor")
    ax.set_ylabel("cm"); ax.set_xlabel("time (s)")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(os.path.join(out, "figD_ground.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--shot", type=int, nargs=2, required=True)
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--joint", default="r_wrist")
    args = ap.parse_args()
    d = ROOT / "data"
    video = str(d / "raw_videos" / f"{args.name}.mp4")
    fps0, cuts = mu.shot_info(ROOT, args.name)
    raw_m = mu.load_motion(str(d / "raw_keypoints" / f"{args.name}.npz"), mu.video_fps(video, fps0))
    raw, vis, fps = raw_m.xyz, raw_m.vis, raw_m.fps
    post = align_to_raw(mu.load_motion(str(d / "processed" / f"{args.name}.npy"), fps).xyz, raw)
    extra = mu.load_motion(str(d / "processed" / f"{args.name}_extra.npy"), fps).xyz
    out = d / "output" / f"{args.name}_results"
    os.makedirs(out, exist_ok=True)
    labels = args.labels or [f"raw skeleton" for _ in args.frames]
    if os.path.exists(video):        # needs the source video frames
        fig_frames(raw, vis, video, args.frames, labels, out)
    fig_timeline(raw, vis, fps, cuts, out, args.shot)
    fig_shot(raw, post, extra, fps, args.shot, out, mu.NAMES.index(args.joint))
    fig_ground(post, extra, fps, args.shot, out)
    print("figures ->", out)


if __name__ == "__main__":
    main()
