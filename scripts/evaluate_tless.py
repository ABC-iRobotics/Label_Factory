#!/usr/bin/env python3
"""Evaluate consolidated Label Factory results on the converted T-LESS scenes (tless_NN).

For every dataset the instances of sam6d_sequences/<object>/<object>_world_pose.json are
transformed into the camera frames and

  1. written as a BOP result CSV for the BOP19 targets (the highest-scoring instances of an
     object, as many as the target requests) for the official bop_toolkit;
  2. scored with the metrics of the YCB-Video protocol: every ground-truth instance of a target
     that is at least 10 % visible is assigned one-to-one to an estimate (closest first),
     unassigned instances count as failures; ADD-S replaces ADD for the objects with symmetries.
     With rendered annotation masks, the mask IoU of the best matching mask of the object;
  3. analysed for false and missed instances over all frames: an instance is correct if it can be
     matched one-to-one to an annotated instance of the same object within 10 mm.

Usage: evaluate_tless.py --targets test_targets_bop19.json [--project-root .] [--output-dir ...]
"""
import argparse
import collections
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import evaluate_ycbv as ev

CORRECT_MM = 10.0


def parse_args():
    project = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--targets", type=Path, required=True, help="BOP19 test_targets_bop19.json")
    p.add_argument("--project-root", type=Path, default=project)
    p.add_argument("--datasets", nargs="*", help="default: every data/tless_NN")
    p.add_argument("--output-dir", type=Path, help="default: <project>/evaluation/tless")
    return p.parse_args()


def load_instances(dataset):
    """{obj_id: [instance dicts]} from the consolidated pose files."""
    result = {}
    for path in sorted((dataset / "sam6d_sequences").glob("obj_*/obj_*_world_pose.json")):
        payload = ev.load_json(path)
        frames = payload["ransac"]["number_of_candidate_frames"]
        result[int(path.parent.name.split("_")[1])] = [
            dict(pose=np.array(i["world_from_object"]), support=i["number_of_position_inliers"],
                 score=i.get("score", i["number_of_position_inliers"]), flag=i.get("flag"),
                 candidate_frames=frames)
            for i in payload["instances"]]
    return result


def match(distances, limit=np.inf):
    """Greedy one-to-one assignment of (distance, estimate, truth) triples."""
    used_e, used_g, pairs = set(), set(), {}
    for distance, e, g in sorted(distances):
        if distance <= limit and e not in used_e and g not in used_g:
            used_e.add(e)
            used_g.add(g)
            pairs[g] = e
    return pairs


def main():
    args = parse_args()
    project = args.project_root.resolve()
    out = (args.output_dir or project / "evaluation/tless").resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = args.datasets or sorted(p.name for p in (project / "data").glob("tless_*"))
    targets = ev.load_json(args.targets)
    rows, record = [], collections.defaultdict(list)
    correct = false = missed = 0.0
    false_types, false_flagged = collections.Counter(), 0.0
    for name in names:
        ds = project / "data" / name
        scene = ev.load_json(ds / "bop_gt/source.json")["scene_id"]
        frame_map = ev.load_json(ds / "bop_gt/frame_map.json")
        local = {v: int(k) for k, v in frame_map.items()}
        cams = {p["frame_id"]: np.array(p["world_from_camera"]) for p in ev.load_json(
            ds / "reconstruction/metric_alignment/camera_poses_metric.json")["poses"]}
        estimates = load_instances(ds)
        gt = ev.load_json(ds / "bop_gt/scene_gt.json")
        info = ev.load_json(ds / "bop_gt/scene_gt_info.json")
        models = ev.load_json(ds / "bop_gt/models_info.json")
        masks, mask_ids, _ = ev.annotation_lookup(ds)

        # BOP19 targets: result CSV and pose metrics
        for target in (t for t in targets if t["scene_id"] == scene):
            frame, obj = local.get(target["im_id"]), target["obj_id"]
            if frame is None or frame not in cams:
                continue
            chosen = sorted(estimates.get(obj, []),
                            key=lambda i: -i["score"])[: target["inst_count"]]
            camera_poses = [np.linalg.inv(cams[frame]) @ i["pose"] for i in chosen]
            for instance, pose in zip(chosen, camera_poses):
                rows.append([scene, target["im_id"], obj,
                             instance["support"] / max(1, instance["candidate_frames"]),
                             " ".join(f"{v:.8f}" for v in pose[:3, :3].flatten()),
                             " ".join(f"{v * 1000:.6f}" for v in pose[:3, 3]), -1])
            indices = [k for k, o in enumerate(gt[str(frame)]) if o["obj_id"] == obj
                       and info[str(frame)][k]["visib_fract"] >= 0.1]
            truth = [ev.se3(np.array(gt[str(frame)][k]["cam_R_m2c"]).reshape(3, 3),
                            np.array(gt[str(frame)][k]["cam_t_m2c"]) / 1000.0) for k in indices]
            assigned = match([(np.linalg.norm(e[:3, 3] - g[:3, 3]), a, b)
                              for a, e in enumerate(camera_poses)
                              for b, g in enumerate(truth)])
            points = ev.model_points(ds, obj, 5000)
            symmetric = any(key in models[str(obj)]
                            for key in ("symmetries_discrete", "symmetries_continuous"))
            rendered = (cv2.imread(str(masks / f"{frame:06d}.png"), cv2.IMREAD_UNCHANGED)
                        if masks else None)
            for b, k in enumerate(indices):
                if b in assigned:
                    estimate = camera_poses[assigned[b]]
                    adds = ev.adds_error(points, estimate, truth[b])
                    add = ev.add_error(points, estimate, truth[b])
                    record["adds"].append(adds)
                    record["add_or_adds"].append(adds if symmetric else add)
                    record["t"].append(float(np.linalg.norm(estimate[:3, 3] - truth[b][:3, 3])))
                else:
                    record["adds"].append(np.inf)
                    record["add_or_adds"].append(np.inf)
                if rendered is not None:
                    visible = cv2.imread(str(ds / "bop_gt/mask_visib" / f"{frame:06d}_{k:06d}.png"),
                                         cv2.IMREAD_UNCHANGED) > 0
                    record["iou"].append(max(
                        [ev.mask_iou(rendered == v, visible)
                         for v, o in mask_ids.items() if o == obj] or [0.0]))

        # false and missed instances, averaged over the frames of the scene
        frames = [n for n in sorted(cams) if str(n) in gt]
        for frame in frames:
            inverse = np.linalg.inv(cams[frame])
            truth_all = [(o["obj_id"], np.array(o["cam_t_m2c"])) for o in gt[str(frame)]]
            for obj in set(estimates) | {o for o, _ in truth_all}:
                found = [((inverse @ i["pose"])[:3, 3] * 1000, i["flag"])
                         for i in estimates.get(obj, [])]
                truth = [t for o, t in truth_all if o == obj]
                pairs = match([(np.linalg.norm(e[0] - g), a, b) for a, e in enumerate(found)
                               for b, g in enumerate(truth)], CORRECT_MM)
                matched = set(pairs.values())
                correct += len(matched) / len(frames)
                false += (len(found) - len(matched)) / len(frames)
                missed += (len(truth) - len(matched)) / len(frames)
                for a, (position, flag) in enumerate(found):
                    if a in matched:
                        continue
                    if any(o != obj and np.linalg.norm(position - t) <= 2 * CORRECT_MM
                           for o, t in truth_all):
                        kind = "another object at the location of a real one"
                    elif any(o == obj and np.linalg.norm(position - t) <= 40
                             for o, t in truth_all):
                        kind = "correct object, displaced by 10-40 mm"
                    else:
                        kind = "no annotated object nearby"
                    false_types[kind] += 1 / len(frames)
                    false_flagged += (flag is not None) / len(frames)

    csv_path = out / "labelfactory_tless-test.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene_id", "im_id", "obj_id", "score", "R", "t", "time"])
        writer.writerows(rows)

    adds, add_or_adds, t = (np.array(record[k]) for k in ("adds", "add_or_adds", "t"))
    summary = {
        "datasets": names,
        "target_instances": len(adds),
        "target_instances_with_estimate": int(np.isfinite(adds).sum()),
        "adds_auc_10cm": 100 * ev.auc(adds, 0.1),
        "add_or_adds_auc_10cm": 100 * ev.auc(add_or_adds, 0.1),
        "median_translation_error_mm": float(1000 * np.median(t)) if len(t) else None,
        "mean_mask_iou": float(100 * np.mean(record["iou"])) if record["iou"] else None,
        "instances": {
            "correct": correct, "false": false, "missed": missed,
            "precision": correct / max(1e-9, correct + false),
            "recall": correct / max(1e-9, correct + missed),
            "false_by_type": dict(false_types), "false_with_flag": false_flagged,
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"BOP result CSV: {csv_path}")


if __name__ == "__main__":
    main()
