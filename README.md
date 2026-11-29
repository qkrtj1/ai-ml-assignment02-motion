# Assignment 02 – 3D Motion Data Post-Processing

**Park Seohyeon (20232559)** · AI & Machine Learning, Chung-Ang University

3D body keypoints are extracted from a video with MediaPipe BlazePose, inspected for
errors, post-processed with the provided method and with an additional pipeline (bonus),
and compared before and after.

| Step | Script | Output |
|---|---|---|
| 1. Data acquisition *(provided)* | `scripts/p1_create_raw_keypoints.py` | `data/raw_keypoints/<name>.npz` |
| 3. Post-processing *(provided)* | `scripts/p1_2_post_processing.py` | `data/processed/<name>.npy / .csv` |
| 3. **Bonus** post-processing | `scripts/p1_3_extra_post_processing.py` | `data/processed/<name>_extra.npy / .csv` |
| 2 + 4. Problems, before/after comparison | `scripts/p1_4_compare_visualize.py` | `data/output/<name>_results/` |
| Report figures | `scripts/p1_5_report_figures.py` | `data/output/<name>_results/fig*.png` |
| Shared helpers | `utils/motion_utils.py` | topology, loaders, cut detection, metrics |

## Run

The raw keypoints of the clip used in the report are included, so the results can be
reproduced **without the video**:

```bash
conda env create -f environment.yml && conda activate ai_ml_final
python scripts/p1_2_post_processing.py
python scripts/p1_3_extra_post_processing.py --name afp_india_ai_trainers
python scripts/p1_4_compare_visualize.py   --name afp_india_ai_trainers
python scripts/p1_5_report_figures.py      --name afp_india_ai_trainers --shot 1501 1816 --frames 520 1650 300
```

From a new video: put its YouTube URL in `url_list` of `p1_create_raw_keypoints.py`, run it,
then the commands above with `--name <file name without .mp4>`. With the video in
`data/raw_videos/`, `p1_4_compare_visualize.py --video` also renders a side-by-side clip
(source video | raw | provided | extra).

## Data

AFP news short *“The Indian workers training AI robots to take their jobs”*
(YouTube `4cXq-NPj4Gc`) · 102 s · 23.976 fps · 2,452 frames · 1080×1920.
The video is not included (copyright); `data/cuts/afp_india_ai_trainers.json` keeps its
frame rate and the 17 detected scene cuts.

![visibility timeline](docs/figB_timeline.png)

## Problems found

| | Problem | Evidence |
|---|---|---|
| P1 | Missing frames & scene cuts | 294 / 2,452 frames (12%) without a person; 17 cuts → 18 unrelated shots. The course loader stacks only detected frames, so later frames shift by up to 12 s |
| P2 | Guessed body parts | knees, ankles, feet below 0.5 visibility in 97–100% of frames; whole lower body invented in close-ups, false “person” on hand/robot shots |
| P3 | Jitter & spikes | pelvis-relative joint acceleration 40 m/s²; 382 spike frames |
| P4 | Unstable, asymmetric bones | limb lengths vary 13% inside a shot; left vs right differ 19% |

## Provided method (`p1_2_post_processing.py`)

Height adjustment from the Week 11 slides: per frame, the lower toe (31/32) becomes the
floor, `y -= floor`, then `y = max(y, 0)`; saves `.npy` (Viser) and a Unity CSV.
The full file was not available, so it was rebuilt from the slides (`main`,
`create_height_corrected_target`, `export_unity_csv`); loading follows `p2_create_dataset.py`.

On this clip the toes are guesses (P2), so the floor jumps: the pelvis height changes by
more than 10 cm between two frames 98 times (up to 77 cm), and heels below the toe are
clamped flat in 722 frames.

## Bonus pipeline (`p1_3_extra_post_processing.py`)

Every step runs inside one camera shot, so nothing is interpolated or filtered across a cut.

1. **Split into shots** – HSV-histogram change between frames (P1)
2. **Left/right repair** – mirror a frame’s labels if that brings it much closer to the previous frame (P3)
3. **Spike removal** – residual from a 7-frame running median > 5 robust SD (MAD) (P3)
4. **Gap filling** – PCHIP for gaps ≤ 12 frames; longer gaps stay empty (P1)
5. **Visibility-aware smoothing** – zero-phase Butterworth, 6 Hz for visible joints, 1.5 Hz for joints hidden in the shot (P2, P3)
6. **Bone-length constraint** – keep each bone’s direction, length = shot median, equal left/right (P4)
7. **Better height adjustment** – floor = lowest of heels + toes of the smoothed skeleton, no clamping

## Results

| Metric | raw | provided | + extra |
|---|---|---|---|
| Pose jitter, mean \|accel\| (m/s²) | 40.1 | 39.9 | **6.6** |
| Spike frames | 382 | 381 | **120** |
| Bone-length variation (%) | 13.4 | 15.5 | **1.0** |
| Left/right limb difference (%) | 19.0 | 18.7 | **0.0** |
| Pelvis vertical shake (m/s²) | – | 19.5 | **2.5** |
| Frames with clamped joints | 0 | 722 | **0** |
| Empty frames | 294 | 294 | 267 |

Measured on pelvis-relative positions inside shots (differences across cuts ignored);
spikes use the raw data’s per-joint speed limit (median + 6·MAD) for all three.

![metrics](docs/fig4_metrics.png)

Inside one shot (62.6–75.7 s, seated, arms visible, legs under the table):

![one shot](docs/figC_shot.png)

<img src="docs/figD_ground.png" width="480" alt="pelvis height above floor">

## Limitations

- Hidden legs become stable, not correct – there is no ground truth for them.
- The bone constraint moves joints by 7.5 cm on average (wrist ≈ +4 cm in the shot above).
- World landmarks are pelvis-centred, so global movement (walking, jumping) is lost.
- 267 frames with no person stay empty; the Unity CSV skips them, like `p1_2`.
