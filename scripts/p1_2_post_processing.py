"""
p1_2_post_processing.py  (provided method – height adjustment)

Reconstructed from the AI & Machine Learning Week 11 lecture slides (62-64):
main(), create_height_corrected_target() and export_unity_csv() follow the
slides; loading uses the same loader as p2_create_dataset.py.
If you have the original course file, use that one instead.

For every .npz in data/raw_keypoints/:
  raw (T,33,3) -> height-corrected (ground = 0) -> data/processed/<name>.npy
                                                 -> data/processed/<name>.csv  (Unity)
"""
import os
import sys
from glob import glob

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    pts_seq = []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x", "y", "z"]].values.astype(np.float64)  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    df.to_csv(output_path, index=False)


def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        output = os.path.splitext(os.path.basename(path))[0]
        raw = load_raw_keypoints(path)
        target = create_height_corrected_target(raw)

        np.save(os.path.join(PROCESSED_DIR, f"{output}.npy"), target)
        export_unity_csv(target, os.path.join(PROCESSED_DIR, f"{output}.csv"))
        print(f"  {output}: {raw.shape} -> data/processed/{output}.npy / .csv")

        # IF you want to visualize the output
        # from utils.viser_test import PoseViser
        # vis = PoseViser(fps=60)
        # raw = np.load(f"./data/processed/{output}.npy")
        # print(raw.shape)
        # vis.play_sequence(raw)


if __name__ == "__main__":
    main()
