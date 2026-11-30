# Usage guide (command line)

This guide describes the complete Label Factory workflow from the command line.
The same stages are available in the graphical interface, which is described
step by step in the [user interface guide](UI_GUIDE.md). Installation is
described in [`INSTALL_DOCKER.md`](INSTALL_DOCKER.md) and
[`INSTALL_NATIVE.md`](INSTALL_NATIVE.md).

**Contents**

- [Configuration](#configuration)
- [Input and output layout](#input-and-output-layout)
- [1. Camera calibration](#1-camera-calibration)
- [2. Record an aligned RGB-D sequence](#2-record-an-aligned-rgb-d-sequence)
- [3. Reconstruct and scale the scene](#3-reconstruct-and-scale-the-scene)
- [4. Known-object poses with SAM-6D](#4-known-object-poses-with-sam-6d)
  - [Multi-frame pose consolidation](#multi-frame-pose-consolidation)
- [5. Create the posed scene and frame annotations](#5-create-the-posed-scene-and-frame-annotations)
- [6. Review and publish to Hugging Face](#6-review-and-publish-to-hugging-face)
- [7. Evaluate on YCB-Video (BOP19)](#7-evaluate-on-ycb-video-bop19)
- [Evaluate on T-LESS (BOP19)](#evaluate-on-t-less-bop19)
- [8. Measure the runtime](#8-measure-the-runtime)
- [Troubleshooting](#troubleshooting)
- [Reproducibility checklist](#reproducibility-checklist)

## Configuration

Edit `scripts/configs/default.yaml`:

```yaml
path: .
dataset_id: "0000"
fps: 5
n_points: 20000
```

`dataset_id: 0` resolves to `data/0000`; `dataset_id: 3` resolves to
`data/0003`. The interface changes this entry when you select a dataset.

The camera intrinsics are not configured here. They come from the dataset's `camera.json`, see [Input and output layout](#input-and-output-layout).

## Input and output layout

The inputs you provide are the **CAD models** of the objects and an **RGB-D
recording** of the scene. The camera calibration is **not** an input you have to
supply: the framework creates it (step 1) and reuses it for every later recording
with the same camera and resolution. If you already have a calibration, it can be
used instead (see step 1). Only a sequence recorded outside the framework must be
imported together with its `camera.json`.

```text
data/0000/
├── camera.json                 intrinsics; written by the calibration/recording step
├── images/000000.png ...       RGB, written by the recording step
├── depth_maps/depth_000000.png ...   depth in millimetres (uint16), aligned to RGB
└── objects/
    ├── stl/Pliers.stl          CAD model (you provide this)
    └── textured/               optional textured model
        ├── Pliers.obj
        ├── Pliers.mtl
        └── Pliers.png
```

RGB and depth files are paired by numeric frame ID. STL files are required for
the known-object SAM-6D workflow; their file names become the object names. If a
complete textured OBJ exists, it is used for the template rendering.

The main outputs, created by the steps below:

```text
data/0000/
├── reconstruction_frame_selection.json   frames used for dense reconstruction
├── sam6d_frame_selection.json            frames used for pose estimation
├── reconstruction/                       sparse model, metric dense cloud, camera poses
├── sam6d_shared/                         SAM proposals shared by all objects
├── experimental_multi_instance/          candidates and poses of every processed frame
├── sam6d_sequences/<object>/             templates, <object>_pose_clusters.json, <object>_world_pose.json
├── sam6d_scene/                          annotations.json, instance masks, overlays, video
├── pipeline_timings.json                 wall-clock time of every stage
└── publishing/                           file inventory and task-specific Parquet tables
```

## 1. Camera calibration

The framework creates the calibration itself, so it is not a required input. Do it
**once per camera and RGB resolution**; the result is stored in
`calibration/cameras/<camera>_<date>/camera.json` and reused afterwards. If you
already have a calibration for the camera, you can skip this step and use it: copy
its `camera.json` into the dataset folder (`data/0000/camera.json`), or activate it
in the interface (**Capture** tab, *Use selected calibration*).

Capture ChArUco views and estimate the RGB intrinsics:

```bash
conda activate label-factory
python scripts/calibrate_charuco_camera.py \
  --config scripts/configs/default.yaml \
  --serial CAMERA_SERIAL \
  --width 1280 --height 800 \
  --squares-x 7 --squares-y 5 \
  --square-length 0.030 \
  --marker-length 0.023 \
  --views 25 \
  --output-dir calibration/cameras/Intel_RealSense_D455_2026-09-03 \
  --activate-dataset
```

Use `--input-dir` to calibrate from existing images and `--generate-board` to
write a printable board. Incorrect physical board dimensions produce an
incorrect metric calibration. The Capture tab can create dated, reusable
calibrations or activate a previous calibration. Activating one copies its
`camera.json` into the current dataset, which keeps reconstruction and SAM-6D
independent of the calibration-library layout.

## 2. Record an aligned RGB-D sequence

```bash
conda activate label-factory
python scripts/record_realsense_rgbd.py \
  --config scripts/configs/default.yaml \
  --width 1280 --height 800 \
  --depth-width 1280 --depth-height 720 \
  --fps 30
```

Any camera supported by the RealSense SDK (`pyrealsense2`) can be used. The requested stream combination must be supported by the connected camera. If
`Couldn't resolve requests` occurs, lower the resolution or FPS. Keep enough
texture, avoid motion blur, and observe every object from several angles.

## 3. Reconstruct and scale the scene

The reconstruction script performs feature extraction/matching, sparse SfM,
sparse filtering, MVS densification, dense filtering, and optional RGB-D metric
alignment:

```bash
conda activate label-factory
python scripts/reconstruct_rgbd_scene.py \
  --config scripts/configs/default.yaml
```

Structure from motion runs on all frames, so that every frame obtains a camera
pose. Dense reconstruction uses a subset selected by visual overlap
(`--target-overlap`, default 0.80, or `FRAME_SELECTION_TARGET_OVERLAP`).

Use `--overwrite` only when the existing reconstruction may be replaced. To
perform metric scaling separately:

```bash
python scripts/scale_reconstruction_from_depth.py \
  --config scripts/configs/default.yaml
```

Important outputs:

```text
data/0000/reconstruction/
├── sfm/                              Sparse COLMAP model
├── sfm_filtered/                     Filtered sparse model
├── mvs/                              MVS workspace
├── mvs_filtered.ply                  Dense cloud, SfM scale
├── mvs_filtered_metric.ply           Dense cloud, metres
└── metric_alignment/
    ├── camera_poses_metric.json       Metric camera-to-world poses
    ├── scale.npy
    ├── rotation.npy
    ├── translation.npy
    └── depth_scale_report.json
```

Visualize the configured reconstruction:

```bash
python scripts/visualize_reconstruction.py \
  --config scripts/configs/default.yaml
```

## 4. Known-object poses with SAM-6D

Place known CAD models under `data/####/objects/stl/`. Each filename stem is an
object name.

**Optional textures.** If an object has a textured model, add it to
`data/####/objects/textured/` as `<name>.obj` + `<name>.mtl` + the texture image
(e.g. `<name>.png`) that the MTL references. The STL stays required: it provides
the geometry for every stage. The textured model must use the **same coordinates
and units as the STL** (the OBJ is imported unchanged, without Blender's usual
Y-up conversion). It is used automatically, and only, for rendering the SAM-6D
templates, which lets the segmentation and pose networks match appearance as well
as shape. If the textured model is missing or incomplete (no `mtllib`, no texture
image, missing file) the pipeline prints a warning and uses the STL, so existing
datasets behave as before. Adding, changing or removing a texture re-renders that
object's templates and re-runs its SAM-6D stage. Use `--texture off` (or
`LABEL_FACTORY_TEXTURE=off`) to ignore textures without deleting them, for example
to compare textured and untextured runs.

Run SAM-6D with several candidates per image. If the dataset has no pose-estimation
frame selection yet, it is created first with an overlap of 0.85
(`--frame-overlap`). An existing selection is kept; change it with:

```bash
python scripts/select_sam6d_frames.py \
  --config scripts/configs/default.yaml --target-overlap 0.85
```

```bash
python scripts/SAM6D_multi_instance_inference.py \
  --config scripts/configs/default.yaml \
  --python /path/to/conda/envs/sam6d/bin/python \
  --segmentor-model sam \
  --stability-score-thresh 0.85 \
  --det-score-thresh 0.2
```

Before a long run, validate resolved inputs:

```bash
python scripts/SAM6D_batch_inference.py \
  --config scripts/configs/default.yaml \
  --python /path/to/conda/envs/sam6d/bin/python \
  --check-inputs
```

Templates and results are isolated under
`data/####/sam6d_sequences/<object_name>/`. Raw SAM proposals are shared under:

```text
data/0000/sam6d_shared/ism/frames/<frame_id>/sam_proposals.npz
```

This prevents rerunning SAM for every CAD object. PEM remains object-specific.

### Multi-frame pose consolidation

```bash
python scripts/fit_multi_instance_poses.py --config scripts/configs/default.yaml
python scripts/visualize_ransac_poses.py --config scripts/configs/default.yaml
```

The consolidation has two levels:

1. **Clustering** (`RANSAC_object_pose.py`), separately for every object: the
   frame-level poses are transformed into the metric world frame, a
   multi-instance position consensus with one vote per frame forms clusters
   (tolerance = CAD bounding-box diagonal / 16, limited to 4-20 mm), and the
   orientation of every cluster is found by a symmetry-aware consensus whose
   tolerance grows from 5 to 30 degrees. A cluster needs at least 3 supporting
   frames and 5 % of the frames with a candidate.
2. **Scene-level selection** (`consolidate_scene.py`), jointly for all objects:
   every cluster is measured against the instance masks and the sensor depth
   (support, silhouette IoU, visible frames, free-space violation, explained depth
   points). Eligible clusters (support at least 25 % of the visible frames) are
   accepted in the order of support x IoU x (1 - violation) if at least half of the
   depth points they explain are new. An object without an accepted cluster keeps
   its best one, flagged `unverified` or `low_support`. Of two instances whose CAD
   volumes overlap by half or more, the one with the smaller evidence is removed.

| Option | Default | Meaning |
|---|---|---|
| `--translation-divisions` | 16 | size-dependent position tolerance; 0 uses `--translation-threshold` |
| `--rotation-threshold-deg` / `--maximum-rotation-threshold-deg` | 5 / 30 | orientation tolerance |
| `--minimum-inliers` / `--minimum-instance-frame-fraction` | 3 / 0.05 | cluster support |
| `--support-visible-fraction` | 0.25 | eligibility relative to the visible frames |
| `--scene-max-depth` | 1.0 | far limit (m) of the measured depth; increase it for distant scenes |
| `--volume-overlap` | 0.5 | volume share at which two instances are in conflict |
| `--no-scene-consolidation` | - | keep the clustering result of every object |

These defaults do not guarantee error-free annotations and may need adaptation to
the object shapes, the mask quality and the recording conditions. Check flagged
poses.

The results are `data/####/sam6d_sequences/<object>/<object>_world_pose.json`
(consolidated instances with their `flag`) and `<object>_pose_clusters.json`
(clusters before the scene-level selection, with the orientation status). An
object without any remaining instance has no world pose file. The scene-level
selection can be repeated alone with
`python scripts/consolidate_scene.py --config ...`.

In the UI, **Generate pose-fitting visualization** shows the position and
axis-angle plots in the pose-fitting tab. The PNG files are also stored under
`data/####/sam6d_scene/ransac_visualizations/`.

The clustering is evaluated independently for each object. Objects without the
required support are reported and the remaining objects continue through the
workflow. The run summary is written to
`data/####/sam6d_sequences/ransac_run_summary.json`. The command fails only
when no requested object produces a usable pose.

An additional, optional silhouette filter (`--min-silhouette-iou`, default 0 =
off) rejects clusters whose CAD silhouette overlaps the observed masks too little.
It is not used for the results of the paper.

## 5. Create the posed scene and frame annotations

After the pose consolidation, construct the scene, render the masks for every
registered camera and create the overlays:

```bash
python scripts/generate_scene_annotations.py \
  --config scripts/configs/default.yaml \
  --python /path/to/conda/envs/sam6d/bin/python
```

It runs `create_blender_scene_annotations.py` and
`visualize_scene_annotations.py`; both can also be called separately.

Objects without a valid current `*_world_pose.json` are reported and excluded
from the Blender scene. They are also recorded under `excluded_objects` in the
scene manifest.

By default, STL coordinates are interpreted as millimetres and converted to
metres with `--model-scale 0.001`. Override this only when the CAD models use a
different unit. Generated scene data is stored under:

```text
data/0000/sam6d_scene/
├── annotations.json
├── masks/
├── segmentation_raw/
└── visualizations/
```

The RGB overlays, with a stable, visible color for each object instance, are
written to `data/0000/sam6d_scene/visualizations/`.

Encode the overlays as a 20 FPS MP4:

```bash
python scripts/create_annotation_video.py \
  --config scripts/configs/default.yaml \
  --fps 20 \
  --overwrite
```

The UI exposes the same action and plays
`data/####/sam6d_scene/annotation_overlays.mp4` directly in the browser.

## 6. Review and publish to Hugging Face

The **Review & publish** tab provides visual review evidence, a technical file
inventory and a guarded upload. A dataset cannot be uploaded until

1. the technical inventory confirms that the required files are present,
2. a person has reviewed the reconstruction, the pose-fitting plots, the
   RGB/depth/mask frames and the overlay video, and
3. a valid `owner/dataset-name` repository ID and a write token are provided.

Human review is intentionally not a checkbox: the person inspects the
visualizations directly. The upload always creates a **pull request** on the
repository, so the files and the generated dataset card can be inspected on
Hugging Face before merging. A Hugging Face `403` response means that the token
has no write access to the repository; it is unrelated to the local inventory.

The format of the uploaded dataset (configurations, repository layout, splits)
is described in [`DATASETS.md`](DATASETS.md).

The technical inventory can also be generated from the command line. It checks
file presence and consistency; it is not a substitute for human validation:

```bash
python scripts/publish_huggingface_dataset.py \
  --config scripts/configs/default.yaml
```

For a reviewed upload, keep the token out of command history:

```bash
export HF_TOKEN=hf_...your_write_token...
python scripts/publish_huggingface_dataset.py \
  --config scripts/configs/default.yaml \
  --repo-id owner/dataset-name \
  --license cc-by-4.0 \
  --private \
  --upload
```

The script refreshes the technical inventory immediately before creating or updating the dataset
repository. Hugging Face renders the generated `README.md` as the dataset card.

## 7. Evaluate on YCB-Video (BOP19)

The scripts used for the paper evaluate the framework on the 12 YCB-Video test
sequences of the BOP19 benchmark. They are optional and not needed to annotate
your own scenes.

1. Download the BOP `ycbv` dataset (test images, models and `test_targets_bop19.json`).
2. Convert the scenes into Label Factory datasets. Each scene becomes
   `data/comparison_NN/` together with `scripts/configs/comparison_NN.yaml`:
   ```bash
   python scripts/convert_ycbv_bop19.py --bop-root /path/to/BOP/ycbv
   ```
   Use `--scenes 48 49` to convert a subset and `--overwrite` to replace existing output.
3. Run the pipeline for every `comparison_NN` configuration as described above
   (calibration and capture are not needed). The YCB-V sequences cover a small range
   of viewpoints, so higher frame-selection overlaps were used: 0.975 for
   `select_sam6d_frames.py`, and 0.90 for `reconstruct_rgbd_scene.py`
   (0.925 for `comparison_03` and `comparison_04`).
4. Evaluate ADD-S, ADD(-S), the BOP recall scores and the mask IoU (the latter
   needs the rendered annotations):
   ```bash
   python scripts/evaluate_ycbv.py --bop-root /path/to/BOP/ycbv
   ```
   Results are written to `evaluation/ycbv/` (`summary.json`, `per_object.csv`,
   `per_target.csv`, tables in Markdown and LaTeX, and BOP-format result CSVs).
5. Optional: compute the official BOP recall scores (AR$_{VSD}$, AR$_{MSSD}$, AR$_{MSPD}$)
   with the `bop_toolkit`, which is cloned separately and not part of this repository:
   ```bash
   git clone https://github.com/thodan/bop_toolkit external/bop_toolkit
   python3.9 -m venv external/bop_toolkit/.venv
   external/bop_toolkit/.venv/bin/python -m pip install -e external/bop_toolkit
   scripts/run_bop19_eval.sh /path/to/BOP_root evaluation/ycbv/bop_results_labelfactory_all.csv ycbv
   ```
   The wrapper renders headlessly with EGL; set `EGL_VENDOR_FILE` if your NVIDIA
   vendor file is in another location.

The result files of the paper are included in
[`evaluation/ycbv/`](../evaluation/ycbv).

## Evaluate on T-LESS (BOP19)

1. Put `tless_test_primesense_all.zip`, `tless_models.zip` and `tless_base.zip` of
   the BOP release into one folder.
2. Convert the scenes. The static background around the turntable is removed with
   the depth and the camera pose relative to the marker board, and a configuration
   per scene is written to `data/configs/`:
   ```bash
   python scripts/convert_tless_bop19.py --bop-root /path/to/tless_zips \
     --scenes $(seq 1 20)
   ```
3. Run the pipeline for every configuration with the default parameters (steps 3
   to 5, for example with `--config data/configs/tless_01.yaml`). The camera
   trajectory is estimated from the masked images.
4. Evaluate with the targets of `tless_base.zip` (`tless/test_targets_bop19.json`).
   The mask IoU is computed if the annotations have been rendered:
   ```bash
   python scripts/evaluate_tless.py --targets /path/to/test_targets_bop19.json
   scripts/run_bop19_eval.sh /path/to/BOP_root \
     evaluation/tless/labelfactory_tless-test.csv tless
   ```
   The script also reports the false and missed instances.

## 8. Measure the runtime

Every pipeline stage records its wall-clock time in `data/####/pipeline_timings.json`
(see `scripts/stage_timing.py`). To aggregate several scenes:

```bash
python scripts/summarize_runtime.py --datasets 0000 0001 0002
```

The summary tables, the scaling plot and a draft results paragraph are written to
`evaluation/runtime/`. Measure on clean scenes: stages that resume from earlier
results report only the time of the work that was actually repeated. The script
`scripts/cleanup_dataset_intermediates.py` removes reproducible intermediates
(including the shared SAM cache) so that a scene can be timed again from scratch.

## Troubleshooting

### CUDA out of memory

- Lower the input image resolution or SAM proposal count.
- Process a shorter frame range while validating the setup.
- Stop unrelated GPU processes.
- Keep reconstruction and SAM-6D environments separate.

SAM-6D workers use `data/####/.sam6d_gpu.lock` to prevent two UI sessions from
loading ISM/PEM networks simultaneously. A worker prints free/total CUDA memory
before initialization. If DINOv2-L still cannot load, close external CUDA
applications (including old Python, Blender, and visualization processes) and
retry; the failed initialization does not consume a frame.

### Missing `open3d`, `cv2`, or `plyfile`

The wrong interpreter is usually active. Use `label-factory` for reconstruction
and the dedicated `sam6d` environment for SAM-6D inference.

### RealSense `Couldn't resolve requests`

The RGB/depth resolution and FPS combination is unsupported. Reduce FPS or
choose a stream mode supported by your camera.

### BlenderProc `StructRNA ... Material has been removed`

Use the tested Blender 3.3.1 path and the patched template renderer. This error
usually indicates Blender/BlenderProc incompatibility or a deleted material
still referenced by BlenderProc.

### PEM `stack expects a non-empty TensorList`

No detection had enough valid metric depth points. Check ISM masks, RGB/depth
alignment, depth range, camera intrinsics, and detection threshold. Invalid
frames should be skipped instead of becoming pose estimates.

## Reproducibility checklist

- The YAML selects the intended dataset.
- RGB/depth frame IDs match.
- `camera.json` exists (written by the calibration or recording step, or supplied for an imported sequence), with correct intrinsics and millimetre depth units.
- `mvs_filtered_metric.ply` and `camera_poses_metric.json` exist.
- Every STL filename matches its intended object name.
- SAM-6D templates were generated with the correct CAD scale.
- The consolidated poses, in particular the flagged ones, were checked before annotation generation.
- Annotation masks align with the source RGB frames.
- Every command runs in its intended Conda environment.

Every script exposes additional parameters through `--help`.
