#!/usr/bin/env python3
"""Convert BOP T-LESS test_primesense scenes into background-free Label Factory datasets.

T-LESS test scenes were captured with a static camera while the objects stand on a marker
board on a turntable.  In the image the board rotates, the surroundings (shelf, floor, wall)
stay fixed, which contradicts the rigid-scene assumption of structure-from-motion.  Everything
that does not belong to the turntable is therefore blanked.  Using the depth and the BOP
board-frame camera pose, a pixel is kept if its viewing ray meets the 680 x 680 mm board area
(plus a margin), or if its 3-D point lies above this area below a maximum height.  RGB and depth
outside the mask are set to zero.  Only camera poses (marker calibration, not object
annotations) and depth are used for this; the pipeline estimates its own camera trajectory.

--bop-root must contain tless_test_primesense_all.zip, tless_models.zip and tless_base.zip.
Output per scene:  <out-root>/data/<name>/{images,depth_maps,camera.json,objects/stl,bop_gt}
and  <cfg-dir>/<name>.yaml
Frames: every `--stride`-th frame plus all BOP19 target frames of the scene.
"""
import argparse, json, shutil, zipfile
from pathlib import Path
import cv2, numpy as np, trimesh, yaml

HALF = 340.0      # board half size [mm]
PROJECT = Path(__file__).resolve().parents[1]


def background_mask(depth_mm, K, R, t, margin, zmax):
    h, w = depth_mm.shape
    v, u = np.mgrid[0:h, 0:w]
    x = (u - K[0, 2]) / K[0, 0]; y = (v - K[1, 2]) / K[1, 1]
    ray = np.stack([x, y, np.ones_like(x)], -1)                       # camera rays, z = 1
    Rt = R.T
    c_w = -Rt @ t                                                     # camera centre, world
    d_w = ray @ R                                                     # R^T applied to rows
    valid = depth_mm > 0
    P = ray * depth_mm[..., None]
    W = (P - t) @ R
    inside = (np.abs(W[..., 0]) <= HALF + margin) & (np.abs(W[..., 1]) <= HALF + margin) \
        & (W[..., 2] >= -40) & (W[..., 2] <= zmax)
    # keep if the ray meets the board plane z = 0 inside the margin
    s = -c_w[2] / np.where(np.abs(d_w[..., 2]) < 1e-9, 1e-9, d_w[..., 2])
    hit = c_w + s[..., None] * d_w
    plane = (s > 0) & (np.abs(hit[..., 0]) <= HALF + margin) & (np.abs(hit[..., 1]) <= HALF + margin)
    # board footprint by ray-plane intersection (robust to the noisy depth of the black board),
    # united with the depth-based test that keeps tall objects near the board edge
    m = (plane | (valid & inside)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return m.astype(bool)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bop-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, default=PROJECT)
    p.add_argument("--cfg-dir", type=Path, help="default: <out-root>/data/configs")
    p.add_argument("--default-config", type=Path, default=PROJECT / "scripts/configs/default.yaml")
    p.add_argument("--scenes", type=int, nargs="+", required=True)
    p.add_argument("--stride", type=int, default=6)
    p.add_argument("--margin", type=float, default=15.0)
    p.add_argument("--zmax", type=float, default=120.0)
    p.add_argument("--keep-background", action="store_true", help="do not mask the background")
    p.add_argument("--prefix", default="tless")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    a.cfg_dir = a.cfg_dir or a.out_root / "data/configs"

    zs = zipfile.ZipFile(a.bop_root / "tless_test_primesense_all.zip")
    zm = zipfile.ZipFile(a.bop_root / "tless_models.zip")
    targets = json.loads(zipfile.ZipFile(a.bop_root / "tless_base.zip").read("tless/test_targets_bop19.json"))
    base = yaml.safe_load(open(a.default_config))
    a.cfg_dir.mkdir(parents=True, exist_ok=True)
    info = json.loads(zm.read("models_cad/models_info.json"))

    def read_png(name, flag):
        return cv2.imdecode(np.frombuffer(zs.read(name), np.uint8), flag)

    for scene in a.scenes:
        name = f"{a.prefix}_{scene:02d}"
        out = a.out_root / "data" / name
        if out.exists():
            if not a.overwrite:
                print("skip", name); continue
            shutil.rmtree(out)
        pre = f"test_primesense/{scene:06d}/"
        cams = json.loads(zs.read(pre + "scene_camera.json"))
        gts = json.loads(zs.read(pre + "scene_gt.json"))
        infos = json.loads(zs.read(pre + "scene_gt_info.json"))
        all_ids = sorted(cams, key=int)
        tgt = {t["im_id"] for t in targets if t["scene_id"] == scene}
        frame_ids = [f for f in all_ids if int(f) % a.stride == 0 or int(f) in tgt]
        # T-LESS crops each frame differently, so the principal point changes by whole pixels
        # between frames (focal length is constant).  Frames are translated onto one common
        # principal point (the median) so that a single camera.json is valid.
        Ks = np.array([cams[f]["cam_K"] for f in frame_ids]).reshape(-1, 3, 3)
        K = Ks[0].copy(); K[0, 2] = np.round(np.median(Ks[:, 0, 2])) + (Ks[0, 0, 2] % 1); K[1, 2] = np.round(np.median(Ks[:, 1, 2])) + (Ks[0, 1, 2] % 1)
        assert np.ptp(Ks[:, 0, 0]) < 1e-3 and np.ptp(Ks[:, 1, 1]) < 1e-3
        for sub in ("images", "depth_maps", "objects/stl", "bop_gt/mask_visib"):
            (out / sub).mkdir(parents=True)
        poses, frame_map, kept, shifts = {}, {}, [], {}
        for n, f in enumerate(frame_ids):
            fn = f"{int(f):06d}.png"
            rgb = read_png(pre + "rgb/" + fn, cv2.IMREAD_COLOR)
            raw = read_png(pre + "depth/" + fn, cv2.IMREAD_UNCHANGED)
            mm = np.clip(np.round(raw.astype(np.float32) * cams[f]["depth_scale"]), 0, 65535)
            R = np.array(cams[f]["cam_R_w2c"]).reshape(3, 3); t = np.array(cams[f]["cam_t_w2c"])
            Kf = np.array(cams[f]["cam_K"]).reshape(3, 3)
            if not a.keep_background:
                m = background_mask(mm, Kf, R, t, a.margin, a.zmax)       # frame's own intrinsics
                rgb[~m] = 0; mm[~m] = 0; kept.append(m.mean())
            dx, dy = K[0, 2] - Kf[0, 2], K[1, 2] - Kf[1, 2]
            assert abs(dx - round(dx)) < 1e-6 and abs(dy - round(dy)) < 1e-6
            shifts[f] = (int(round(dx)), int(round(dy)))
            M = np.float32([[1, 0, round(dx)], [0, 1, round(dy)]])
            rgb = cv2.warpAffine(rgb, M, (rgb.shape[1], rgb.shape[0]), flags=cv2.INTER_NEAREST)
            mm = cv2.warpAffine(mm, M, (mm.shape[1], mm.shape[0]), flags=cv2.INTER_NEAREST)
            cv2.imwrite(str(out / "images" / f"{n:06d}.png"), rgb)
            cv2.imwrite(str(out / "depth_maps" / f"depth_{n:06d}.png"), mm.astype(np.uint16))
            c2w = np.eye(4); c2w[:3, :3], c2w[:3, 3] = R.T, -R.T @ t
            poses[f"{n:06d}"] = {"camera_to_world_mm": c2w.tolist()}
            frame_map[f"{n:06d}"] = int(f)
            for index in range(len(gts[f])):
                mn = pre + f"mask_visib/{int(f):06d}_{index:06d}.png"
                mk = cv2.imdecode(np.frombuffer(zs.read(mn), np.uint8), cv2.IMREAD_UNCHANGED)
                mk = cv2.warpAffine(mk, M, (mk.shape[1], mk.shape[0]), flags=cv2.INTER_NEAREST)
                cv2.imwrite(str(out / "bop_gt/mask_visib" / f"{n:06d}_{index:06d}.png"), mk)
        h, w = rgb.shape[:2]
        json.dump({"cam_K": K.flatten().tolist(), "distortion": [0.0] * 5,
                   "distortion_names": ["k1", "k2", "p1", "p2", "k3"], "image_width": w, "image_height": h,
                   "depth_scale": 1.0, "depth_unit": "millimetre",
                   "source": f"BOP T-LESS test_primesense scene {scene:06d}"
                             + ("" if a.keep_background else ", background removed (turntable board only)"),
                   "depth_alignment": "depth_to_color", "images_undistorted": True,
                   "note": "frames translated by whole pixels onto this principal point; see bop_gt/frame_shift_px.json"},
                  open(out / "camera.json", "w"), indent=2)
        json.dump({f"{n:06d}": list(shifts[f]) for n, f in enumerate(frame_ids)}, open(out / "bop_gt/frame_shift_px.json", "w"))
        for fname, data in (("scene_camera.json", cams), ("scene_gt.json", gts), ("scene_gt_info.json", infos)):
            json.dump({str(n): (dict(data[f], cam_K_original=data[f]["cam_K"], cam_K=K.flatten().tolist())
                                if fname == "scene_camera.json" else data[f]) for n, f in enumerate(frame_ids)},
                      open(out / "bop_gt" / fname, "w"))
        json.dump(frame_map, open(out / "bop_gt/frame_map.json", "w"), indent=1)
        json.dump({"units": "millimetre", "frames": poses}, open(out / "bop_gt/gt_camera_poses.json", "w"))
        json.dump({"dataset": "tless", "split": "test_primesense", "scene_id": scene,
                   "target_frames": sorted(tgt)}, open(out / "bop_gt/source.json", "w"), indent=1)
        present = sorted({o["obj_id"] for f in frame_ids for o in gts[f]})
        for oid in present:
            tmp = out / f"_o{oid}.ply"; tmp.write_bytes(zm.read(f"models_cad/obj_{oid:06d}.ply"))
            trimesh.load(tmp, process=False).export(out / "objects/stl" / f"obj_{oid:06d}.stl"); tmp.unlink()
        json.dump({str(o): info[str(o)] for o in present}, open(out / "bop_gt/models_info.json", "w"), indent=1)
        cfg = dict(base); cfg["dataset_id"] = name; cfg["path"] = "."
        cam = dict(cfg.get("camera", {})); cam.update(fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]))
        for k in ("k1", "k2", "p1", "p2", "k3"):
            if k in cam: cam[k] = 0.0
        cfg["camera"] = cam
        yaml.safe_dump(cfg, open(a.cfg_dir / f"{name}.yaml", "w"), sort_keys=False)
        print(f"{name} <- scene {scene:06d}: {len(frame_ids)} frames, {w}x{h}, objects {present}"
              + ("" if a.keep_background else f", board pixels kept {np.mean(kept):.2f}"))


if __name__ == "__main__":
    main()
