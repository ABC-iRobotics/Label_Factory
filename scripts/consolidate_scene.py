#!/usr/bin/env python3
"""Scene-level consolidation of the pose clusters of all objects of a static scene.

Input are the per-object pose clusters written by the clustering stage
(RANSAC_object_pose.py).  All clusters of all objects compete for the same measured surface:

1. every cluster is measured: support (frames with a position inlier), silhouette IoU, the frames
   in which it is visible, free-space violation, and the depth points of the scene it explains;
2. a cluster is eligible if its support is at least max(3, ceil(0.25 * visible frames));
3. the eligible clusters are accepted greedily in the order of support * IoU * (1 - violation) if
   they explain more than 20 points and at least 50 % of them are not yet explained;
4. an object without an accepted cluster keeps its best eligible cluster ("unverified") or its
   best supported one ("low_support");
5. of two selected clusters whose CAD volumes overlap, the one with the smaller evidence
   (explained points * share of the visible frames with support) is removed.

The consolidated instances replace the instances in
sam6d_sequences/<object>/<object>_world_pose.json, which the annotation stage reads.  The
clusters of the clustering stage are kept in <object>_pose_clusters.json, so that this script can
be run again.  An object without any remaining instance has no world pose file.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree

from dataset_config import dataset_path
from volume_overlap import VoxelModel, inside_shares

DEPTH_TOLERANCE_M = 0.004          # free-space violation and explained points
CLOUD_VOXEL_M = 0.003
CLOUD_FRAME_STEP = 2
CLOUD_PIXEL_STRIDE = 2
CLOUD_MIN_DEPTH_M = 0.2
FRONT_FACING_CELL_PX = 4
FRONT_FACING_MARGIN_M = 0.005
MINIMUM_SUPPORT = 3
VOXEL_DIVISIONS = 32               # voxel pitch = bounding-box diagonal / 32, 2-10 mm
SURFACE_SAMPLES = 20000


def load_camera(dataset: Path):
    camera = json.loads((dataset / "camera.json").read_text())
    intrinsic = np.asarray(camera["cam_K"], dtype=np.float64).reshape(3, 3)
    return intrinsic, float(camera.get("depth_scale", 1.0))  # raw unit in millimetres


def load_camera_poses(dataset: Path) -> dict[int, np.ndarray]:
    path = dataset / "reconstruction/metric_alignment/camera_poses_metric.json"
    return {pose["frame_id"]: np.array(pose["world_from_camera"])
            for pose in json.loads(path.read_text())["poses"]}


def load_depth_m(dataset: Path, frame_id: int, depth_scale: float):
    raw = cv2.imread(str(dataset / "depth_maps" / f"depth_{frame_id:06d}.png"),
                     cv2.IMREAD_UNCHANGED)
    return None if raw is None else raw.astype(np.float64) * depth_scale / 1000.0


def scene_cloud(dataset: Path, poses, intrinsic, depth_scale, max_depth_m) -> np.ndarray:
    """Measured depth of every second registered frame in the world frame, voxelised."""
    points = []
    for frame_id in sorted(poses)[::CLOUD_FRAME_STEP]:
        depth = load_depth_m(dataset, frame_id, depth_scale)
        if depth is None:
            continue
        v, u = np.mgrid[0:depth.shape[0]:CLOUD_PIXEL_STRIDE,
                        0:depth.shape[1]:CLOUD_PIXEL_STRIDE]
        d = depth[v, u]
        valid = (d > CLOUD_MIN_DEPTH_M) & (d < max_depth_m)
        u, v, d = u[valid], v[valid], d[valid]
        camera_points = np.stack(
            [(u - intrinsic[0, 2]) * d / intrinsic[0, 0],
             (v - intrinsic[1, 2]) * d / intrinsic[1, 1], d], 1)
        points.append(camera_points @ poses[frame_id][:3, :3].T + poses[frame_id][:3, 3])
    if not points:
        raise RuntimeError(f"No usable depth maps in {dataset / 'depth_maps'}")
    cloud = np.concatenate(points)
    _, keep = np.unique(np.round(cloud / CLOUD_VOXEL_M).astype(np.int64), axis=0,
                        return_index=True)
    return cloud[keep]


def visibility(surface_world, intrinsic, frames, minimum_visible_fraction):
    """(number of frames in which the posed model is visible, free-space violation)."""
    visible = violated = measured_total = 0
    for camera_from_world, depth in frames:
        points = surface_world @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
        z = points[:, 2]
        in_front = z > 0.05
        safe_z = np.where(in_front, z, 1)
        u = np.round(intrinsic[0, 0] * points[:, 0] / safe_z + intrinsic[0, 2]).astype(int)
        v = np.round(intrinsic[1, 1] * points[:, 1] / safe_z + intrinsic[1, 2]).astype(int)
        inside = in_front & (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
        if not inside.any():
            continue
        cell = ((v // FRONT_FACING_CELL_PX) * (depth.shape[1] // FRONT_FACING_CELL_PX + 1)
                + (u // FRONT_FACING_CELL_PX))
        nearest: dict[int, float] = {}
        for c, value in zip(cell[inside], z[inside]):
            if c not in nearest or value < nearest[c]:
                nearest[c] = value
        ui, vi, zi, ci = u[inside], v[inside], z[inside], cell[inside]
        front = np.array([value <= nearest[c] + FRONT_FACING_MARGIN_M
                          for value, c in zip(zi, ci)])
        if front.sum() == 0:
            continue
        d = depth[vi[front], ui[front]]
        unoccluded = (d == 0) | (d >= zi[front] - DEPTH_TOLERANCE_M)
        # extrapolated to all surface points, including those outside the image
        total_front = front.sum() * len(surface_world) / max(1, inside.sum())
        if unoccluded.sum() / total_front >= minimum_visible_fraction:
            visible += 1
            measured = d > 0
            violated += int((d[measured] > zi[front][measured] + DEPTH_TOLERANCE_M).sum())
            measured_total += int(measured.sum())
    return visible, (violated / measured_total if measured_total else 0.0)


def pose_files(object_dir: Path) -> tuple[Path, Path]:
    name = object_dir.name
    return (object_dir / f"{name}_world_pose.json",
            object_dir / f"{name}_pose_clusters.json")


def load_clusters(dataset: Path) -> dict[str, dict]:
    """Cluster payload of every object; a new clustering result replaces the stored one."""
    result = {}
    for object_dir in sorted((dataset / "sam6d_sequences").iterdir()):
        if not object_dir.is_dir():
            continue
        world, clusters = pose_files(object_dir)
        payload = json.loads(world.read_text()) if world.is_file() else None
        if payload is not None and "consolidation" not in payload:
            clusters.write_text(json.dumps(payload, indent=2) + "\n")
        elif clusters.is_file():
            payload = json.loads(clusters.read_text())
        else:
            continue
        result[object_dir.name] = payload
    return result


def consolidate(dataset: Path, args: argparse.Namespace) -> dict[str, list[dict]]:
    """Return {object name: selected clusters, best score first} and write the pose files."""
    payloads = load_clusters(dataset)
    if not payloads:
        raise RuntimeError(f"No pose clusters found under {dataset / 'sam6d_sequences'}")
    intrinsic, depth_scale = load_camera(dataset)
    poses = load_camera_poses(dataset)
    cloud = scene_cloud(dataset, poses, intrinsic, depth_scale, args.scene_max_depth)
    tree = cKDTree(cloud)

    clusters, voxel_models = [], {}
    for name, payload in payloads.items():
        model_path = dataset / "objects/stl" / f"{name}.stl"
        if not model_path.is_file():
            model_path = Path(payload["object_path"])
        mesh = trimesh.load(model_path, force="mesh")
        surface = trimesh.sample.sample_surface(
            mesh, SURFACE_SAMPLES, seed=args.seed)[0] * args.model_scale
        voxel_models[name] = VoxelModel(model_path, args.model_scale, divisions=VOXEL_DIVISIONS)
        # every frame processed by the pose estimator for this object
        aggregate = json.loads((dataset / "experimental_multi_instance/pem" / name
                                / f"{name}_poses_per_frame.json").read_text())
        frames = []
        for frame_id in sorted({int(item["frame_id"]) for item in aggregate["frames"]}):
            depth = load_depth_m(dataset, frame_id, depth_scale)
            if depth is not None and frame_id in poses:
                frames.append((np.linalg.inv(poses[frame_id]), depth))
        candidate_frames = payload["ransac"]["number_of_candidate_frames"]
        for instance in payload["instances"]:
            pose = np.array(instance["world_from_object"])
            posed = surface @ pose[:3, :3].T + pose[:3, 3]
            near = tree.query_ball_point(posed, DEPTH_TOLERANCE_M)
            explained = np.unique(np.fromiter((k for hits in near for k in hits), int))
            visible, violation = visibility(posed, intrinsic, frames,
                                            args.minimum_visible_fraction)
            support = instance["number_of_position_inliers"]
            iou = instance.get("silhouette_iou_median") or 0.0
            clusters.append({
                "key": len(clusters), "object": name, "instance": instance, "pose": pose,
                "support": support, "visible": visible, "violation": violation,
                "explained": explained, "candidate_frames": candidate_frames,
                "eligible": support >= max(MINIMUM_SUPPORT,
                                           math.ceil(args.support_visible_fraction * visible)),
                "score": float(support * iou * (1 - violation)),
            })

    cache: dict[tuple[int, int], tuple[float, float]] = {}

    def shares(a, b):
        key = (a["key"], b["key"])
        if key not in cache:
            fa, fb = inside_shares(a["pose"], voxel_models[a["object"]],
                                   b["pose"], voxel_models[b["object"]])
            cache[key] = (fa, fb)
            cache[key[::-1]] = (fb, fa)
        return cache[key]

    threshold = args.volume_overlap
    flags: dict[int, str | None] = {}

    def fallback(name, selected, excluded=frozenset()):
        """Best cluster of an object that does not conflict with another selected object."""
        mine = [c for c in clusters if c["object"] == name and c["key"] not in excluded]

        def free(c):
            return all(max(shares(c, other)) < threshold
                       for other in selected if other["object"] != name)

        return ([c for c in mine if c["eligible"] and free(c)][:1]
                or [c for c in sorted(mine, key=lambda c: -c["support"]) if free(c)][:1])

    # greedy selection by explained depth points
    accepted, covered = [], np.zeros(len(cloud), bool)
    for c in sorted((c for c in clusters if c["eligible"]), key=lambda c: -c["score"]):
        own = len(c["explained"])
        new = int((~covered[c["explained"]]).sum())
        if own <= args.minimum_explained_points or new < args.minimum_new_fraction * own:
            continue
        accepted.append(c)
        covered[c["explained"]] = True

    # low-support fallback
    start = []
    for name in payloads:
        mine = [c for c in accepted if c["object"] == name]
        if mine:
            start += mine
            continue
        flag = ("unverified" if any(c["eligible"] for c in clusters if c["object"] == name)
                else "low_support")
        for c in fallback(name, []):
            start.append(c)
            flags[c["key"]] = flag

    # volume-based conflict resolution
    pairs = []
    for index, a in enumerate(start):
        for b in start[index + 1:]:
            fa, fb = shares(a, b)
            if max(fa, fb) >= threshold:                    # (larger share first)
                pairs.append((a, b, fa, fb) if fa >= fb else (b, a, fb, fa))
    pairs.sort(key=lambda p: (-p[2], -p[3], p[0]["key"], p[1]["key"]))

    def evidence(c):
        return len(c["explained"]) * min(1.0, c["support"] / max(1, c["visible"]))

    alive = {c["key"]: c for c in start}
    removed = set()
    for small, large, _, _ in pairs:
        if small["key"] in alive and large["key"] in alive:
            loser = small if evidence(small) <= evidence(large) else large
            del alive[loser["key"]]
            removed.add(loser["key"])
    for name in payloads:
        lost_all = not any(c["object"] == name for c in alive.values())
        if lost_all and any(clusters[key]["object"] == name for key in removed):
            for c in fallback(name, list(alive.values()), removed):
                alive[c["key"]] = c
                flags[c["key"]] = "unverified" if c["eligible"] else "low_support"

    selected = {name: [] for name in payloads}
    for c in sorted(alive.values(), key=lambda c: -c["score"]):
        c["flag"] = flags.get(c["key"])
        selected[c["object"]].append(c)
    write_pose_files(dataset, payloads, selected, args)
    return selected


def write_pose_files(dataset, payloads, selected, args) -> None:
    for name, payload in payloads.items():
        world, _ = pose_files(dataset / "sam6d_sequences" / name)
        if not selected[name]:
            world.unlink(missing_ok=True)
            continue
        instances = []
        for number, c in enumerate(selected[name], 1):
            instances.append({
                **c["instance"],
                "instance_id": f"{name}_{number:03d}",
                "cluster_id": c["instance"].get("instance_id"),
                "flag": c["flag"],
                "score": c["score"],
                "visible_frames": c["visible"],
                "free_space_violation": c["violation"],
                "explained_points": int(len(c["explained"])),
            })
        result = {**payload, "instances": instances, "instance_count": len(instances),
                  "low_support": any(i["flag"] == "low_support" for i in instances)}
        for key in ("R", "quaternion_xyzw", "translation", "world_from_object"):
            if key in result and key in instances[0]:
                result[key] = instances[0][key]
        result["consolidation"] = {
            "method": "scene_level_selection_with_volume_conflicts",
            "minimum_visible_fraction": args.minimum_visible_fraction,
            "support_visible_fraction": args.support_visible_fraction,
            "depth_tolerance_m": DEPTH_TOLERANCE_M,
            "scene_max_depth_m": args.scene_max_depth,
            "minimum_explained_points": args.minimum_explained_points,
            "minimum_new_fraction": args.minimum_new_fraction,
            "volume_overlap_threshold": args.volume_overlap,
            "seed": args.seed,
        }
        world.write_text(json.dumps(result, indent=2) + "\n")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Options of the scene-level consolidation (also used by fit_multi_instance_poses.py)."""
    group = parser.add_argument_group("scene-level consolidation")
    group.add_argument("--support-visible-fraction", type=float, default=0.25,
                       help="Minimum support as a fraction of the visible frames.")
    group.add_argument("--minimum-visible-fraction", type=float, default=0.30,
                       help="Surface fraction that makes a posed model visible in a frame.")
    group.add_argument("--scene-max-depth", type=float, default=1.0,
                       help="Far limit of the measured scene cloud in metres.")
    group.add_argument("--minimum-explained-points", type=int, default=20,
                       help="A cluster must explain more than this number of scene points.")
    group.add_argument("--minimum-new-fraction", type=float, default=0.5,
                       help="Minimum share of not yet explained points of an accepted cluster.")
    group.add_argument("--volume-overlap", type=float, default=0.5,
                       help="Volume share at which two selected instances are in conflict.")
    group.add_argument("--seed", type=int, default=0, help="Seed of the CAD surface sampling.")


def print_summary(selected) -> None:
    for name, instances in selected.items():
        text = ", ".join(
            f"support {c['support']}" + (f" ({c['flag']})" if c["flag"] else "")
            for c in instances) or "no instance"
        print(f"{name}: {len(instances)} instance(s): {text}")


def main() -> int:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path,
                        default=project / "scripts/configs/default.yaml")
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--model-scale", type=float, default=0.001,
                        help="CAD model unit in metres (default: millimetres).")
    add_arguments(parser)
    args = parser.parse_args()
    if args.dataset_dir:
        dataset = args.dataset_dir.expanduser().resolve()
    else:
        config = yaml.safe_load(args.config.expanduser().resolve().read_text()) or {}
        dataset = dataset_path(config["path"], config["dataset_id"])
    print_summary(consolidate(dataset, args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
