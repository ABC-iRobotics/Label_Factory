"""Volume overlap of posed CAD models (conflict test of the scene-level consolidation).

A CAD model is voxelised once, filled, and the volume it is tested against is dilated by one voxel
to allow for the pose uncertainty.  For two posed models the two fractions of one model's voxel
centres lying inside the other are returned, so that a small object inside a large one and two
similar models at the same place give a high value, while models that merely touch give a low one.
"""
from __future__ import annotations

import numpy as np

PITCH = 0.005   # m


def object_pitch(extents_m, divisions: int, lo: float = 0.002, hi: float = 0.010) -> float:
    """Voxel pitch tied to the object size: bounding-box diagonal / divisions, clamped to [lo, hi] metres."""
    return float(np.clip(np.linalg.norm(extents_m) / divisions, lo, hi))


class VoxelModel:
    def __init__(self, model_path, model_scale: float, pitch: float = PITCH, divisions: int = 0):
        """divisions > 0: pitch = object bounding-box diagonal / divisions (size-dependent); else the fixed pitch."""
        import trimesh
        from scipy.ndimage import binary_dilation
        mesh = trimesh.load(model_path, force="mesh", process=False)
        mesh.apply_scale(model_scale)
        if divisions > 0:
            pitch = object_pitch(mesh.extents, divisions)
        grid = mesh.voxelized(pitch).fill()
        occupied = np.pad(grid.matrix.copy(), 2)
        self.pitch = pitch
        self.origin = grid.transform[:3, 3] - 2 * pitch
        self.dilated = binary_dilation(occupied, iterations=1)
        self.points = self.origin + np.argwhere(occupied) * pitch      # voxel centres, model frame
        self.radius = float(np.linalg.norm(self.points - self.points.mean(0), axis=1).max()) + pitch


def _inside(model: VoxelModel, points: np.ndarray) -> np.ndarray:
    index = np.floor((points - model.origin) / model.pitch + 0.5).astype(int)
    ok = (index >= 0).all(1) & (index < np.array(model.dilated.shape)).all(1)
    result = np.zeros(len(points), bool)
    result[ok] = model.dilated[index[ok, 0], index[ok, 1], index[ok, 2]]
    return result


def _apply(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return points @ pose[:3, :3].T + pose[:3, 3]


def inside_shares(pose_a: np.ndarray, model_a: VoxelModel,
                  pose_b: np.ndarray, model_b: VoxelModel) -> tuple[float, float]:
    """(fraction of A inside B, fraction of B inside A); poses are world_from_object (4x4, metres)."""
    if np.linalg.norm(pose_a[:3, 3] - pose_b[:3, 3]) > model_a.radius + model_b.radius:
        return 0.0, 0.0
    a_in_b = _inside(model_b, _apply(_apply(model_a.points, pose_a), np.linalg.inv(pose_b))).mean()
    b_in_a = _inside(model_a, _apply(_apply(model_b.points, pose_b), np.linalg.inv(pose_a))).mean()
    return float(a_in_b), float(b_in_a)
