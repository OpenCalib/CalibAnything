---
venue: ICRA
year: 2024
repo: OpenCalib__CalibAnything
url: https://github.com/OpenCalib/CalibAnything
commit: 4122ea1
paper: "Calib-Anything: Zero-training LiDAR-Camera Extrinsic Calibration Method Using Segment Anything"
languages: C++ (PCL, OpenCV, Eigen, jsoncpp), Python (mask preprocessing)
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/compat.cmake, docker/run_demo.sh, docker/calib_tools.py
base_image: ubuntu:20.04
gpu_required: "no"
data: "downloaded: authors' processed sample data from the README Google Drive link (59 MB zip; 5 KITTI odometry frames + 10 nuScenes frames with SAM masks already computed)"
demo: "run_lidar2camera on the authors' KITTI and nuScenes sample configs, then on KITTI from 5 initial guesses = GT perturbed by 3 deg / 0.1 m; rotation and translation error vs the bundled GT compared with Table I"
run_command: docker build -t osrr/opencalib__calibanything:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/opencalib__calibanything:demo
result: partial
result_detail: "Authors' 5-frame KITTI sample, 7 runs (2 from the authors' config, 5 from GT perturbed by 3 deg/0.1 m): rotation error 0.32-0.66 deg (mean 0.48) and translation 0.08-0.34 m (mean 0.155) vs Table I 0.174 deg / 10.7 cm; perturbed starts reduced from 3.0 to 0.40-0.66 deg; demo criterion (2x Table I) PASS on run 1 (0.324 deg, 0.157 m), FAIL on run 2 (0.560 deg; perturbed mean 0.500 deg); nuScenes sample drifts from GT start to 0.53-0.77 deg, 0.075-0.078 m"
fixes: "#include <random> and opencv2/imgproc/types_c.h (CV_HSV2BGR, OpenCV 4) injected through -DCMAKE_PROJECT_INCLUDE=docker/compat.cmake with SHELL:-include (no upstream edit); sample data fetched from Google Drive at build time with sha256 check (the repo's data/ directory was deleted upstream)"
image_size: 3.9 GB
build_minutes: 4
work_minutes: 80
date: "2026-12-21"
---

## Summary

Partial. CalibAnything calibrates a LiDAR-camera extrinsic without targets or training: SAM masks of the
image, point-cloud attributes (normals, intensity, segments) and a random search that maximises their
consistency inside each mask. The C++ program builds on Ubuntu 20.04 after two missing-include fixes (no
upstream file edited). It runs headless and CPU-only on the authors' processed sample data, which already
contains SAM masks, so SAM itself was not run. On the 5 bundled KITTI frames it consistently converges near
the ground truth: from 3 deg it gets to 0.4-0.66 deg. But the final rotation error (mean 0.48 deg over 7
runs) is about 2.8x the paper's Table I value (0.174 deg); translation (mean 15.5 cm) is 1.4x (10.7 cm).
The pass criterion fixed before the first run (both errors within 2x Table I) passed on the first run and
failed on the second. The search is seeded from the clock, so runs differ.

## Repository

- Single CMake project: `src/run_lidar2camera.cpp` (reads `calib.json`, writes `extrinsic.txt`), `src/calibration.cpp`
  (preprocessing, `CalScore`, multi-threaded `RandomSearch`, projections), headers in `include/`, `processed_mask.py`
  (trims large SAM masks to a band near their edges).
- The repo's `data/` directory was removed upstream ("Delete data directory", HEAD 4122ea1). The README points to a
  Google Drive zip (59 MB, sha256 66cbcfd4…c9) with `data/kitti` (5 frames, KITTI odometry, GT from KITTI calib) and
  `data/nuscenes` (10 frames, init = GT = identity), each with images, PCD clouds, `masks/` (SAM) and `processed_masks/`.
- Paper: arXiv 2306.02656 (ICRA 2024 version DOI 10.1109/ICRA57147.2024.10610983).
  Table I (L2 loss): ours on KITTI ∥Δt∥ 10.7 cm, ∥Δα∥ 0.174°; ours on their own Pandar64 dataset 12.8 cm, 0.203°;
  [19] on KITTI 20.2 cm, 0.34°. The paper does not say how many frames/initial errors Table I uses; Sec. IV-B
  says initial errors of "about 5 degrees" are corrected (Fig. 4 caption: around 3 degrees).

## Steps

1. Read README, code and paper. No Dockerfile upstream; no ROS; no network training (SAM is used pretrained,
   offline). Triage: CPU-only C++ for the calibration itself.
2. Data: downloaded the README's Google Drive zip with curl (`drive.usercontent.google.com/download?...&confirm=t`).
   It contains the precomputed SAM masks, so SAM was not run; no GPU used.
   Note: the zip is the authors' own sample data (5 KITTI odometry frames and 10 nuScenes frames). Nothing was
   fetched from the KITTI or nuScenes sites and no account was used.
3. Pass criterion written before the first run (in `docker/run_demo.sh` header): on KITTI, the authors' config run
   **and** the mean of 5 perturbed runs (init = GT·Δ, Δ = 3° about a random axis + 0.1 m in a random direction,
   seeds 1-5) must have rotation error ≤ 0.35° and translation error ≤ 0.214 m (2x Table I). nuScenes is reported
   only (not in Table I; the paper's second dataset is their own Pandar64 data, not released).
   Error = rotation angle and translation of E = T_gt·T_est⁻¹, the same convention as `Calibrator::PrintCurrentError`
   (my `calib_tools.py error` reproduces the program's own `Error(roll pitch yaw x y z)` line to 4 digits).
4. Dockerfile (ubuntu:20.04, PCL 1.10, OpenCV 4.2, jsoncpp, Boost) — build 1 failed:
   `calibration.cpp:27:36: error: 'CV_HSV2BGR' was not declared in this scope` and
   `calibration.cpp:482:10: error: 'default_random_engine' is not a member of 'std'`.
   Upstream CMakeLists overwrites CMAKE_CXX_FLAGS, so the fix is `docker/compat.cmake` passed as
   `-DCMAKE_PROJECT_INCLUDE` with `add_compile_options("SHELL:-include random" "SHELL:-include opencv2/imgproc/types_c.h")`.
   Build 2 failed because CMake de-duplicated the repeated `-include` (`c++: error: opencv2/imgproc/types_c.h: No such
   file or directory`); the `SHELL:` prefix fixed it. Build 3 succeeded.
   Build uses `cmake --build -j3`; every run used `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void`. The authors' configs use
   4 search threads; kept as is (throttled to 3 CPUs).
5. Demo `docker/run_demo.sh` (default CMD, non-root user `calib`): KITTI config, nuScenes config, then 5 perturbed
   KITTI configs (`calib_tools.py make-config`, data folders symlinked into a temp dir), prints per-run errors and
   `[demo] RESULT: PASS|FAIL`. Outputs (projection PNGs, extrinsic.txt, stdout.log) go to `DEMO_OUT` or a mktemp dir.
6. Run 1 (`DEMO_PERTURB_RUNS=0`, 12 min): PASS. Run 2 (full, 51 min): FAIL.
   Visual check of run 1: refined projection (`kitti/refined_proj.png` in the output dir) aligns with the GT projection; the
   initial guess is visibly shifted.

## Result

Run 1 (quick, `DEMO_PERTURB_RUNS=0`):
```
[err] kitti-init rot_angle_deg=0.6213 rpy_norm_deg=0.6210 trans_m=0.2974
[err] kitti-final rot_angle_deg=0.3239 rpy_norm_deg=0.3253 trans_m=0.1570
[err] nuscenes-final rot_angle_deg=0.7667 rpy_norm_deg=0.7677 trans_m=0.0748
[demo] RESULT: PASS (kitti rot=0.324deg trans=0.157m; nuscenes rot=0.767deg trans=0.075m; paper Table I KITTI: 0.174deg 0.107m; threshold 0.350deg 0.214m)
```
Run 2 (full demo):
```
[err] kitti-final rot_angle_deg=0.5598 rpy_norm_deg=0.5604 trans_m=0.1371
[err] nuscenes-final rot_angle_deg=0.5345 rpy_norm_deg=0.5360 trans_m=0.0782
[err] pert1-init rot_angle_deg=3.0000 trans_m=0.1032 -> pert1-final rot_angle_deg=0.6552 trans_m=0.1398
[err] pert2-init rot_angle_deg=3.0000 trans_m=0.0992 -> pert2-final rot_angle_deg=0.4036 trans_m=0.1103
[err] pert3-init rot_angle_deg=3.0000 trans_m=0.0935 -> pert3-final rot_angle_deg=0.3976 trans_m=0.0765
[err] pert4-init rot_angle_deg=3.0000 trans_m=0.0882 -> pert4-final rot_angle_deg=0.5695 trans_m=0.3412
[err] pert5-init rot_angle_deg=3.0000 trans_m=0.0994 -> pert5-final rot_angle_deg=0.4730 trans_m=0.1213
[demo] RESULT: FAIL (kitti rot=0.560deg trans=0.137m; nuscenes rot=0.534deg trans=0.078m; kitti perturbed x5 mean rot=0.500deg trans=0.158m (max 0.655 / 0.341); paper Table I KITTI: 0.174deg 0.107m; threshold 0.350deg 0.214m)
```
(pert lines condensed from two lines each.) Each KITTI run takes 444-519 s on 3 CPUs; nuScenes 220-226 s.

| KITTI (5 bundled frames) | ∥Δα∥ (°) | ∥Δt∥ (m) |
| --- | --- | --- |
| Paper Table I, ours, L2 | 0.174 | 0.107 |
| Paper Table I, [19] | 0.34 | 0.202 |
| Initial guess of authors' config | 0.621 | 0.297 |
| Authors' config, run 1 / run 2 | 0.324 / 0.560 | 0.157 / 0.137 |
| Perturbed (3°, 0.1 m), 5 runs, mean (range) | 0.500 (0.398-0.655) | 0.158 (0.077-0.341) |
| All 7 runs, mean | 0.483 | 0.155 |

All seven KITTI results share a sign pattern (roll −0.19…−0.55°, yaw +0.13…+0.30°, z +0.04…+0.28 m), i.e. the
loss minimum on these 5 frames seems offset from the KITTI GT rather than the search being noisy. Is it because
the bundled sample has only 5 consecutive frames, while Table I may use more? Not confirmed.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/OpenCalib__CalibAnything.git
cd OpenCalib__CalibAnything
docker build -t osrr/opencalib__calibanything:demo .          # downloads the 59 MB sample zip from Google Drive
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/opencalib__calibanything:demo
# keep outputs: add -v <out>:/out -e DEMO_OUT=/out ; fewer runs: -e DEMO_PERTURB_RUNS=0
```

## Limitations / notes

- SAM was not run: the authors' precomputed masks/processed masks were used, so the mask-generation step
  (`amg.py` with vit_l) and `processed_mask.py` are not verified here. No GPU needed for the rest.
- Only the authors' 5-frame KITTI sample; the full KITTI odometry set (registration) and the authors' Pandar64
  dataset (unreleased) were not used, so Table I's setting (frames, initial errors, number of trials) cannot be
  matched; the paper does not state it.
- The random search is seeded from `clock()`/`time()` (calibration.cpp:482), so results vary between runs; 7 KITTI
  runs are all reported.
- nuScenes sample: init = GT = identity, and the method moves away from it to 0.53-0.77°, 7.5-7.8 cm, i.e. the loss
  minimum is not at the supplied GT there either (the paper notes GT itself may be inaccurate).
- CMakeLists sets `-pthread` after `-std=c++14` (the second `set` overwrites the first); GCC 9 defaults to C++14 anyway.

## Reviewer note (2026-12-21)

Checked: the run 1 output gives KITTI 0.324° / 0.157 m and `[demo] RESULT: PASS`; the run 2 output gives KITTI 0.560° / 0.137 m, the five perturbed starts mean 0.500° / 0.158 m (max 0.655° / 0.341 m), and `[demo] RESULT: FAIL`, against the threshold of 0.350° / 0.214 m (2× Table I). The random search is seeded from the clock (`src/calibration.cpp:482`), so the runs differ.

The result stays `partial`: the method builds and calibrates the authors' 5-frame KITTI and nuScenes samples, but the pre-set criterion passed in one run and failed in the other, and the estimates are consistently offset from the ground truth. SAM was not run (the sample ships its masks), the Table I setting is unknown, and the perturbation protocol is our own. The 5 KITTI frames come from the authors' own sample zip linked in their README; nothing was downloaded from the KITTI site and no account was used.
