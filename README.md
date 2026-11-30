# Label Factory: Real-World Dataset Generation for Robotic Perception

[![Version](https://img.shields.io/badge/version-1.0.0-blue)](https://github.com/ABC-iRobotics/Label_Factory/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white)](environment.yml)
[![CUDA](https://img.shields.io/badge/CUDA-11.8-76B900?logo=nvidia&logoColor=white)](docker/Dockerfile)
[![Docker](https://img.shields.io/badge/docker-compose-2496ED?logo=docker&logoColor=white)](docs/INSTALL_DOCKER.md)
[![Project page](https://img.shields.io/badge/project-page-orange)](https://abc-irobotics.github.io/Label_Factory/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-datasets-yellow)](https://huggingface.co/ABC-iRobotics)


Label Factory turns a short, hand-held RGB-D recording of a static scene and the
CAD models of the objects in it into training data for **depth estimation**,
**instance segmentation** and **6DoF object pose estimation**, without
object-specific network training and without frame-by-frame manual annotation.

| | |
|---|---|
| **Project page** | <https://abc-irobotics.github.io/Label_Factory/> |
| **Hugging Face datasets** | [Hand tools](https://huggingface.co/datasets/ABC-iRobotics/Hand_Tools) · [Labware items](https://huggingface.co/datasets/ABC-iRobotics/LabWare_Items) · [organization](https://huggingface.co/ABC-iRobotics) |
| **Documentation** | [`docs/`](docs/README.md): installation, user interface guide, command-line usage, dataset format |
| **Paper** | *In preparation.* |

## Table of contents

- [Overview](#overview)
  - [How it works](#how-it-works)
  - [Key results](#key-results)
  - [Published datasets](#published-datasets)
- [Installation](#installation)
- [Usage](#usage)
- [Default parameters](#default-parameters)
- [Reproducing the paper results](#reproducing-the-paper-results)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [License](#license)
- [Acknowledgement](#acknowledgement)

## Overview

Collecting accurately annotated real-world data is a bottleneck for learning-based
robotic perception. Manual annotation is slow and inconsistent, and purely
synthetic data differs from what real sensors observe. Label Factory keeps the
real RGB-D observations and obtains the annotations from geometry: the objects
are located once in a metric reconstruction of the scene, and the result is then
projected into every recorded frame.

The framework needs

- an RGB-D recording of a **static** scene, moved around the objects,
- a calibrated RGB-D camera: the calibration is part of the framework and is done once per camera and resolution, see [Usage](#usage),
- a **metric CAD model** (STL, optionally a textured OBJ) of every object.

It produces, for every registered frame, instance masks, bounding boxes,
6DoF object poses, aligned depth and the camera trajectory, organized as
task-specific datasets that can be published to Hugging Face.

### How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/workflow_dark.svg">
  <img src="docs/images/workflow.svg" alt="Framework overview: the RGB-D sequence and the metric CAD models pass through metric scene reconstruction, object pose estimation, multi-frame pose consolidation and scene-level annotation generation, which yields datasets for depth estimation, instance segmentation and classification, and 6DoF pose estimation">
</picture>

Click the figure to enlarge it; an animated version is on the
[project page](https://abc-irobotics.github.io/Label_Factory/). Its source is
[`docs/figures/workflow.tex`](docs/figures/workflow.tex).

1. **Frame selection.** Two subsets of the recorded frames are selected by visual
   overlap: a sparser one for the reconstruction and a denser one for pose
   estimation. All frames are kept for the final dataset.
2. **Metric scene reconstruction.** COLMAP recovers the camera trajectory and a
   dense point cloud; the depth measurements of the sensor fix the metric scale.
3. **Zero-shot pose estimation.** SAM-6D estimates frame-level poses of the known
   objects from their CAD models. Templates are rendered with BlenderProc, with
   the textured model if one is available.
4. **Multi-frame consolidation.** The poses are transformed into the common
   metric frame and grouped into clusters by deterministic RANSAC with a
   size-dependent position tolerance and symmetry-aware orientation consensus.
   CAD symmetries are detected automatically and several instances of an object
   are supported. The clusters of all objects are then selected jointly at scene
   level using the instance masks and the measured depth, and overlapping volumes
   are resolved. Uncertain results are flagged as unverified or low-support.
5. **Annotation rendering.** The consolidated scene is rendered from every
   registered camera, which also annotates frames that SAM-6D never processed.
6. **Dataset generation.** The annotations are written as per-frame JSON and
   mask images and as Parquet tables for the three tasks.

### Key results

Annotation accuracy on the BOP19 test sets of YCB-Video (YCB-V) and T-LESS. The
CAD models are given; no ground-truth object poses are used.

| Dataset | ADD-S | ADD(-S) | AR VSD | AR MSSD | AR MSPD | BOP AR | mIoU |
|---|---|---|---|---|---|---|---|
| YCB-V | 97.1 | 92.9 | 84.5 | 93.4 | 89.1 | 89.0 | 87.7 |
| T-LESS | 82.1 | 81.5 | 71.9 | 79.0 | 80.1 | 77.0 | 70.9 |

YCB-V: 12 sequences; T-LESS: 20 scenes. AUC threshold: 10 cm; on T-LESS, ADD(-S) applies ADD-S to the objects with symmetries. AR computed with the `bop_toolkit`, AUC and mIoU with our own implementation. All values in %. On T-LESS, the static background around the turntable is
removed with the depth and the dataset camera pose relative to the marker board,
so these results are not directly comparable with published T-LESS results.

#### Comparison on YCB-V and effect of the consolidation

| Method | Input | Train | Views | Cam. | ADD-S | ADD(-S) | MSSD | MSPD | BOP AR | mIoU |
|---|---|---|---|---|---|---|---|---|---|---|
| *Trained single-view methods* |  |  |  |  |  |  |  |  |  |  |
| PoseCNN | RGB | yes | 1 | – | 75.8 | 59.9 | – | – | – | – |
| DenseFusion | RGB-D | yes | 1 | – | 91.2 | 82.9 | – | – | – | – |
| PVN3D | RGB-D | yes | 1 | – | 95.5 | 91.8 | – | – | – | – |
| FFB6D | RGB-D | yes | 1 | – | 96.6 | 92.7 | – | – | – | – |
| GDR-Net | RGB | yes | 1 | – | 91.6 | 84.3 | – | – | – | – |
| CosyPose | RGB | yes | 1 | – | 89.8 | 84.5 | – | – | – | – |
| *Zero-shot single-view methods* |  |  |  |  |  |  |  |  |  |  |
| MegaPose | RGB(-D) | no | 1 | – | – | – | – | – | 65.3 | – |
| FoundationPose | RGB-D | no | 1 | – | 97.4 | 91.5 | – | – | – | – |
| SAM-6D (published) | RGB-D | no | 1 | – | – | – | – | – | 77.6 | – |
| SAM-6D (8 GB config.)‡ | RGB-D | no | 1 | – | 88.9 | 81.5 | 79.7 | 73.9 | – | 76.9 |
| *Multi-view methods* |  |  |  |  |  |  |  |  |  |  |
| CosyPose (5 views) | RGB | yes | 5 | est. | 93.4 | – | – | – | – | – |
| CosyPose MV† | RGB | – | multi | est. | – | – | – | – | 79.2 | – |
| AlignPose† | RGB | no | multi | given | – | – | – | – | 83.9 | – |
| *Proposed framework* |  |  |  |  |  |  |  |  |  |  |
| **Label Factory (1,673 targets)‡** | RGB-D | no | 17–43/75 | est. | 97.0 | 93.0 | 93.3 | 89.1 | – | 87.8 |
| **Label Factory (4,123 targets)** | RGB-D | no | 17–43/75 | est. | 97.1 | 92.9 | 93.4 | 89.1 | 89.0 | 87.7 |

Train: trained on YCB-V. Cam.: camera poses given or estimated (est.). –: not applicable, not reported or not computed. † From the AlignPose paper, FoundPose initialization. ‡ Evaluated on the 1,673 targets of the frames processed by SAM-6D, with targets without a candidate counted as failures; SAM-6D (8 GB) is the single-frame baseline without consolidation. Literature values are taken from the respective publications; their
inputs and evaluation protocols partly differ, so the comparison is indicative
(sources: [`literature_ycbv.csv`](evaluation/ycbv/literature_ycbv.csv),
[AlignPose](https://arxiv.org/abs/2512.20538)).

<details>
<summary>Accuracy per YCB-V sequence</summary>

| Sequence | IoU | ADD-S | ADD(-S) | AR MSSD | AR MSPD | *e<sub>t</sub>* (mm) |
|---|---|---|---|---|---|---|
| YCB-V 01 | 81.2 | 95.9 | 79.4 | 90.3 | 83.4 | 7.6 |
| YCB-V 02 | 88.6 | 97.5 | 96.5 | 95.9 | 91.7 | 3.6 |
| YCB-V 03 | 83.2 | 97.8 | 96.1 | 98.5 | 94.7 | 3.4 |
| YCB-V 04 | 87.1 | 96.0 | 87.6 | 78.8 | 76.4 | 6.5 |
| YCB-V 05 | 93.7 | 97.6 | 96.3 | 97.5 | 97.3 | 3.0 |
| YCB-V 06 | 90.1 | 97.3 | 96.6 | 95.8 | 92.4 | 3.5 |
| YCB-V 07 | 89.7 | 97.4 | 96.6 | 98.0 | 95.8 | 3.6 |
| YCB-V 08 | 91.1 | 97.3 | 95.6 | 97.6 | 93.7 | 3.4 |
| YCB-V 09 | 87.6 | 96.6 | 94.4 | 97.3 | 85.6 | 3.3 |
| YCB-V 10 | 85.2 | 97.1 | 95.6 | 95.9 | 91.7 | 4.7 |
| YCB-V 11 | 90.9 | 97.4 | 96.1 | 99.5 | 96.3 | 3.3 |
| YCB-V 12 | 87.7 | 97.3 | 88.5 | 81.8 | 77.8 | 3.5 |
| **All (pooled)** | 87.7 | 97.1 | 92.9 | 93.4 | 89.1 | 4.0 |

IoU: mean mask IoU against the visible-instance masks. AUC threshold: 10 cm. *e<sub>t</sub>*: median translational error. All other values in %.
</details>

<details>
<summary>Accuracy per YCB-V object</summary>

| Object | IoU | ADD-S | ADD(-S) | AR MSSD | AR MSPD | *e<sub>t</sub>* (mm) |
|---|---|---|---|---|---|---|
| Master chef can | 88.5 | 95.6 | 74.2 | 89.3 | 83.3 | 5.1 |
| Cracker box | 76.4 | 97.2 | 96.4 | 99.8 | 94.9 | 2.7 |
| Sugar box | 93.5 | 97.7 | 96.7 | 99.7 | 97.5 | 2.7 |
| Tomato soup can | 88.7 | 97.2 | 95.2 | 94.5 | 94.5 | 3.7 |
| Mustard bottle | 95.8 | 98.0 | 97.1 | 99.9 | 99.1 | 2.3 |
| Tuna fish can | 89.2 | 97.5 | 84.9 | 67.7 | 68.9 | 4.1 |
| Pudding box | 84.8 | 97.3 | 95.9 | 99.1 | 97.5 | 4.0 |
| Gelatin box | 93.9 | 97.7 | 96.6 | 99.1 | 98.7 | 3.1 |
| Potted meat can | 86.4 | 97.5 | 96.0 | 96.4 | 93.9 | 3.4 |
| Banana | 81.6 | 96.5 | 92.0 | 94.5 | 73.1 | 4.1 |
| Pitcher base | 94.2 | 97.2 | 96.1 | 100.0 | 93.2 | 2.6 |
| Bleach cleanser | 89.9 | 96.5 | 94.2 | 99.6 | 93.9 | 4.7 |
| Bowl | 84.6 | 96.4 | 96.4 | 95.2 | 85.8 | 5.9 |
| Mug | 88.8 | 97.2 | 95.2 | 94.6 | 96.2 | 4.9 |
| Power drill | 91.7 | 97.2 | 95.8 | 99.3 | 95.1 | 3.9 |
| Wood block | 86.4 | 96.0 | 96.0 | 99.2 | 86.5 | 8.0 |
| Scissors | 71.7 | 95.6 | 65.4 | 16.3 | 0.0 | 36.7 |
| Large marker | 85.2 | 98.2 | 96.0 | 97.3 | 97.9 | 3.2 |
| Large clamp | 81.9 | 97.0 | 97.0 | 94.7 | 90.0 | 16.8 |
| Extra large clamp | 79.4 | 96.8 | 96.8 | 98.6 | 88.2 | 7.1 |
| Foam brick | 85.9 | 97.4 | 97.4 | 93.3 | 92.8 | 4.0 |
| **All (pooled)** | 87.7 | 97.1 | 92.9 | 93.4 | 89.1 | 4.0 |

IoU: mean mask IoU against the visible-instance masks. AUC threshold: 10 cm. *e<sub>t</sub>*: median translational error. All other values in %.
</details>

#### False and missed instances on T-LESS

| Type of false instance | Of generated (%) | Of false (%) |
|---|---|---|
| Another object at the location of a real one | 6.7 | 84.4 |
| Correct object, displaced by 10–40 mm | 0.9 | 11.8 |
| No matching annotated object nearby | 0.3 | 3.8 |
| **All false instances** | 7.9 | 100 |

Missed instances: 19.3 % of the annotated instances. Correct instance: matched one-to-one to an annotated instance of the same object within 10 mm. Another object: annotated within 20 mm. Counts averaged over the frames of each scene and summed over the 20 scenes.

#### Processing time

| Stage (min) | Hand tools | Labware items | All |
|---|---|---|---|
| Frame selection | 0.2 ± 0.0 | 0.2 ± 0.0 | 0.2 ± 0.0 |
| SfM/MVS reconstruction | 6.7 ± 0.8 | 8.6 ± 0.5 | 7.6 ± 1.1 |
| SAM-6D templates | 1.3 ± 0.0 | 1.9 ± 0.6 | 1.6 ± 0.5 |
| SAM-6D seg. + pose | 16.5 ± 2.0 | 19.2 ± 1.6 | 17.9 ± 2.2 |
| Consolidation | 0.1 ± 0.1 | 0.0 ± 0.0 | 0.1 ± 0.1 |
| Annotation rendering | 2.4 ± 0.1 | 3.1 ± 0.2 | 2.8 ± 0.4 |
| **Total per scene** | 27.3 ± 2.5 | 33.0 ± 1.5 | 30.1 ± 3.6 |

Mean ± sample std over 10 scenes per dataset and all 20 scenes (Hand tools: 3 object types; Labware items: 4 object types), each with 250 RGB-D frames. Workstation: NVIDIA RTX 2000 Ada (8 GB VRAM), Intel Core i5-13600HX, 32 GB RAM. These runs used a reconstruction overlap of 70 %, a fixed position tolerance (5 mm and 10 mm) and no scene-level selection; the latter takes a median of 6 s per YCB-V sequence and 14 s per T-LESS scene.

The result files are in [`evaluation/`](evaluation).

### Published datasets

The datasets recorded with the framework (ten scenes each) are published on
Hugging Face:

- Hand tools: <https://huggingface.co/datasets/ABC-iRobotics/Hand_Tools>
- Labware items: <https://huggingface.co/datasets/ABC-iRobotics/LabWare_Items>

Each dataset provides the configurations `depth_estimation`,
`instance_segmentation`, `object_pose_estimation` and `object_pose_models`
(CAD meshes). RGB, depth and masks are embedded as images, so they render in the
Hub dataset viewer, and the train/validation/test split is deterministic.

```python
from datasets import load_dataset

poses = load_dataset("ABC-iRobotics/Hand_Tools", "object_pose_estimation")
sample = poses["test"][0]
rgb = sample["image"].convert("RGB")
```

The dataset cards and [`docs/DATASETS.md`](docs/DATASETS.md) contain complete
loading examples for all four configurations.

## Installation

| | |
|---|---|
| Operating system | Linux |
| GPU | NVIDIA, 8 GB VRAM or more; driver compatible with CUDA 11.8 (dense reconstruction has no CPU fallback) |
| Camera (only for recording) | any camera supported by the RealSense SDK (`pyrealsense2`), USB 3. The recordings of the paper were made with an Intel RealSense D455. The pipeline also runs on existing RGB-D sequences |
| Disk | about 25 GB for the Docker image, about 5 GB for the model weights, and several GB per recorded scene |

Choose one of the two installation methods:

- **[Docker-based installation](docs/INSTALL_DOCKER.md) (recommended).** The image
  contains both Python environments, the CUDA build tools, Blender and
  BlenderProc. In short:

  ```bash
  git clone https://github.com/ABC-iRobotics/Label_Factory.git && cd Label_Factory
  mkdir -p data calibration/cameras checkpoints/ism checkpoints/pem   # then add the SAM-6D checkpoints
  docker compose build
  xhost +local:docker && docker compose up
  ```

- **[Native installation](docs/INSTALL_NATIVE.md).** Two Conda environments
  (`label-factory`, `sam6d`), CUDA 11.8, Blender 3.3.1 and the PointNet2
  extension are set up on the host.

In both cases the SAM-6D model weights are downloaded separately from the upstream
[SAM-6D](https://github.com/JiehongLin/SAM-6D) project; they are not part of this
repository.

## Usage

The framework is operated from the graphical user interface or from the command
line. Open <http://localhost:8501> after starting the application. The
progression bar at the top shows whether the expected outputs of each stage exist
(`✅`), whether the prerequisites are ready (`▶️`) or whether inputs are missing
(`⛔`); the tabs below it lead through the workflow:

1. **Setup**: dataset selection, environment check, STL model upload,
2. **Capture**: ChArUco calibration (once per camera) and RGB-D recording,
3. **Reconstruction**: SfM, dense reconstruction and metric scaling,
4. **Instance segmentation & pose estimation**: SAM-6D,
5. **Pose fitting**: multi-frame pose consolidation,
6. **Scene & annotation**: masks, overlays and the review video,
7. **Review & publish**: inspection, dataset splitting and reviewed upload to
   Hugging Face.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ui_overview_dark.png">
  <img src="docs/images/ui_overview.png" alt="Label Factory user interface">
</picture>

The only inputs are the **CAD models** of the objects and an **RGB-D recording**
of the scene. The camera calibration is built into the framework: it is created
once per camera and resolution, and an existing calibration can be reused.

- **[User interface guide](docs/UI_GUIDE.md):** every tab step by step, with
  screenshots and all settings.
- **[Command-line guide](docs/USAGE.md):** every stage as a script, the input and
  output layout, troubleshooting.
- **[Datasets](docs/DATASETS.md):** format and loading examples of the published
  datasets.

## Default parameters

| Parameter | Default |
|---|---|
| *Frame selection* |  |
| Overlap, reconstruction subset | 80% |
| Overlap, SAM-6D subset | 85% |
| *Pose estimation (SAM-6D)* |  |
| Template views per object | 42 |
| SAM stability / detection score | 0.85 / 0.2 |
| Semantic score threshold | 0.4 |
| Duplicate mask IoU / containment | 0.8 / 0.9 |
| *Pose clustering* |  |
| Position tolerance | d/16, 4–20 mm |
| Angular tolerance, initial / max. | 5° / 30° |
| Min. supporting frames / fraction | 3 / 5% |
| Low-support fallback (min. frames) | 1 |
| Symmetry tolerance (bbox diagonal) | 1% |
| *Scene-level consolidation* |  |
| Min. visible surface fraction | 30% |
| Min. support / visible frames | 25% |
| Depth tolerance | 4 mm |
| Scene cloud depth range | 0.2–1.0 m |
| Scene cloud voxel | 3 mm |
| Min. explained points / new share | 20 / 50% |
| Volume conflict threshold | 0.5 |
| Voxel pitch (d/32, range) | 2–10 mm |

*d*: bounding-box diagonal of the object model. All values can be changed through
the command-line options and the user interface, see [`docs/USAGE.md`](docs/USAGE.md).

## Reproducing the paper results

The [YCB-Video](docs/USAGE.md#7-evaluate-on-ycb-video-bop19) and
[T-LESS](docs/USAGE.md#evaluate-on-t-less-bop19) evaluations and the runtime
measurement are described in the command-line guide. The result files are stored in
[`evaluation/ycbv/`](evaluation/ycbv), [`evaluation/tless/`](evaluation/tless) and
[`evaluation/runtime/`](evaluation/runtime). The official BOP scores are in
`bop_toolkit_scores.json`; the per-sequence and per-object MSSD and MSPD recalls
are computed with the own implementation of `evaluate_ycbv.py`.

## Limitations

- The scene must be **static** during the recording, and every object needs a
  CAD model with the correct metric scale.
- The accuracy depends on the RGB-D alignment, the camera intrinsics and the
  viewpoint coverage. Errors of the reconstruction propagate into the object
  poses.
- Objects that are almost rotationally symmetric and differ only by their texture
  (for example the master chef can and the tuna fish can of YCB-Video) have a
  lower orientation accuracy.
- Objects that SAM-6D detects in too few frames are kept only as flagged
  low-support estimates, and objects that are never detected are not annotated.
- Instances whose CAD volumes overlap by half or more are treated as one object,
  and nearly identical models at the same place are not reliably distinguished.
- Parts hidden behind objects or surfaces without a CAD model, such as the table,
  remain in the rendered masks.
- The annotation accuracy is evaluated on YCB-Video and T-LESS. For the recorded
  hand-tool and labware datasets there is no independent ground truth, so only
  their run time is reported.

## Repository layout

```text
.
├── scripts/            pipeline stages, evaluation and utilities
│   └── configs/        project configuration (default.yaml)
├── ui/                 Streamlit user interface
├── docker/             Dockerfile, entrypoint, SAM-6D requirements, hardware profiles
├── external/SAM-6D/    SAM-6D source with the patches used by the pipeline
├── evaluation/         YCB-Video, T-LESS and runtime results
├── docs/               documentation index, installation, user interface and usage guides, dataset format, project page
├── compose.yaml        Docker Compose service
├── environment.yml     conda environment of the reconstruction pipeline
└── LICENSE             MIT license
```

## Citation

The article describing Label Factory has not been published yet. The citation
will be added here after publication. Until then, please refer to this
repository.

## License

The Label Factory code is released under the [MIT License](LICENSE).

The repository uses the following third-party software, which keeps its own
license. Check the terms of each component, in particular for the model weights,
before redistribution or commercial use.

| Component | Use | License |
|---|---|---|
| [SAM-6D](https://github.com/JiehongLin/SAM-6D) (`external/SAM-6D`, with patches) | zero-shot segmentation and pose estimation | see the upstream repository and the notices in `external/SAM-6D/` |
| SAM-6D checkpoints, Segment Anything, DINOv2, FastSAM | model weights, not distributed here | license of each upstream project |
| [COLMAP](https://colmap.github.io/) / PyCOLMAP | SfM and MVS | BSD |
| [BlenderProc](https://github.com/DLR-RM/BlenderProc) and [Blender](https://www.blender.org/) 3.3.1 | template and annotation rendering | GPL-3.0 (downloaded in the Docker image, not redistributed here) |
| [bop_toolkit](https://github.com/thodan/bop_toolkit) | official BOP evaluation, cloned separately | MIT |
| [Open3D](https://www.open3d.org/), PyTorch, Streamlit, and other Python dependencies | see `environment.yml`, `ui/requirements.txt`, `docker/` | their respective licenses |

The YCB-Video, T-LESS and other BOP data are subject to the terms of their authors. The
datasets published on Hugging Face state their license in their dataset cards.

## Acknowledgement

This work was supported in part by Project 2024-1.2.3-HU-RIZONT-00069
(MedLaBotX), implemented with support provided by the Ministry of Culture and
Innovation of Hungary from the National Research, Development, and Innovation
Fund, financed under the 2024-1.2.3-HU-RIZONT funding scheme; in part by the
Consolidator Researcher Grant of Óbuda University under Grant OKPPKPC004.

Label Factory was developed at the Antal Bejczy Center for Intelligent Robotics,
Óbuda University, Budapest. It builds on SAM-6D, COLMAP, BlenderProc, Segment
Anything, DINOv2, Open3D, the BOP benchmark and the YCB-Video and T-LESS datasets, and
follows the idea of the Blender Annotation Tool (BAT). We thank the authors of
these projects for making their work available.
