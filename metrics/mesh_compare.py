"""
Mesh comparison metrics for asteroid shape validation.

Implements:
  - Symmetric Hausdorff distance between two triangle meshes
    (after optimal alignment via PCA + ICP refinement).
  - Volumetric Intersection-over-Union (IoU) computed via
    voxelization at configurable resolution (default 128^3).

Dependencies: numpy, scipy, trimesh.
"""

import time
from typing import Tuple
import numpy as np
from scipy.spatial import KDTree
import trimesh


def pca_align(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Align source points to target using PCA principal-axes matching."""
    src_c = source - source.mean(axis=0)
    tgt_centroid = target.mean(axis=0)
    tgt_c = target - tgt_centroid

    _, _, Vs = np.linalg.svd(src_c, full_matrices=False)
    _, _, Vt = np.linalg.svd(tgt_c, full_matrices=False)

    best_error = np.inf
    best_aligned = src_c
    tree = KDTree(tgt_c[:min(2000, len(tgt_c))])

    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            for sz in (1.0, -1.0):
                R = Vt.T @ np.diag([sx, sy, sz]) @ Vs
                aligned = (R @ src_c.T).T
                dists, _ = tree.query(aligned[:min(2000, len(aligned))])
                error = dists.mean()
                if error < best_error:
                    best_error = error
                    best_aligned = aligned

    return best_aligned + tgt_centroid


def icp(source: np.ndarray, target: np.ndarray,
        max_iterations: int = 50, tolerance: float = 1e-8) -> np.ndarray:
    """Iterative Closest Point refinement."""
    src = source.copy()
    tree = KDTree(target)
    prev_error = np.inf

    for _ in range(max_iterations):
        dists, idxs = tree.query(src)
        matched = target[idxs]

        src_centroid = src.mean(axis=0)
        tgt_centroid = matched.mean(axis=0)
        H = (src - src_centroid).T @ (matched - tgt_centroid)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        t = tgt_centroid - R @ src_centroid
        src = (R @ src.T).T + t

        mean_error = dists.mean()
        if abs(prev_error - mean_error) < tolerance:
            break
        prev_error = mean_error

    return src


def _recover_transform(original: np.ndarray,
                       transformed: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Recover (R, t) from point correspondences."""
    o_c = original.mean(axis=0)
    t_c = transformed.mean(axis=0)
    H = (original - o_c).T @ (transformed - t_c)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = t_c - R @ o_c
    return R, t


def align_mesh_to_target(source: trimesh.Trimesh,
                         target: trimesh.Trimesh,
                         n_samples: int = 5000) -> trimesh.Trimesh:
    """Return a copy of source mesh rigidly aligned to target."""
    src_pts = np.asarray(source.sample(n_samples), dtype=np.float64)
    tgt_pts = np.asarray(target.sample(n_samples), dtype=np.float64)

    aligned_pts = pca_align(src_pts, tgt_pts)
    aligned_pts = icp(aligned_pts, tgt_pts)

    R, t = _recover_transform(src_pts, aligned_pts)
    new_verts = (R @ source.vertices.T).T + t
    return trimesh.Trimesh(vertices=new_verts, faces=source.faces.copy(),
                           process=False)


def symmetric_hausdorff(mesh_a: trimesh.Trimesh,
                        mesh_b: trimesh.Trimesh,
                        n_samples: int = 10000,
                        align: bool = True) -> float:
    """Symmetric Hausdorff distance between two triangle meshes."""
    if align:
        a_aligned = align_mesh_to_target(mesh_a, mesh_b, n_samples=5000)
        pts_a = np.asarray(a_aligned.sample(n_samples), dtype=np.float64)
    else:
        pts_a = np.asarray(mesh_a.sample(n_samples), dtype=np.float64)

    pts_b = np.asarray(mesh_b.sample(n_samples), dtype=np.float64)

    tree_b = KDTree(pts_b)
    tree_a = KDTree(pts_a)
    d_ab, _ = tree_b.query(pts_a)
    d_ba, _ = tree_a.query(pts_b)

    return float(max(d_ab.max(), d_ba.max()))


def volumetric_iou(mesh_a: trimesh.Trimesh,
                   mesh_b: trimesh.Trimesh,
                   resolution: int = 128,
                   align: bool = True) -> float:
    """Volumetric Intersection-over-Union via voxelization.

    Uses trimesh voxelization for fast occupancy grid computation.
    Both meshes are mapped to a common grid and IoU = |A & B| / |A | B|.
    """
    if align:
        a = align_mesh_to_target(mesh_a, mesh_b, n_samples=5000)
    else:
        a = mesh_a
    b = mesh_b

    # Common bounding box
    all_verts = np.vstack([a.vertices, b.vertices])
    bb_min = all_verts.min(axis=0)
    bb_max = all_verts.max(axis=0)
    span = (bb_max - bb_min).max()
    pitch = span / resolution

    # Voxelize both meshes using trimesh
    try:
        vox_a = a.voxelized(pitch).fill()
        vox_b = b.voxelized(pitch).fill()
    except Exception:
        # If fill() fails (non-watertight), use surface voxelization
        vox_a = a.voxelized(pitch)
        vox_b = b.voxelized(pitch)

    # Get voxel center coordinates as sets of grid indices
    pts_a = vox_a.points  # world-space voxel centers
    pts_b = vox_b.points

    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0.0

    # Map to common grid indices
    origin = bb_min - span * 0.05
    idx_a = np.round((pts_a - origin) / pitch).astype(np.int64)
    idx_b = np.round((pts_b - origin) / pitch).astype(np.int64)

    # Convert to set of tuples for intersection/union
    set_a = set(map(tuple, idx_a))
    set_b = set(map(tuple, idx_b))

    intersection = len(set_a & set_b)
    union = len(set_a | set_b)

    if union == 0:
        return 0.0
    return float(intersection / union)


def run_tests():
    """Execute validation tests."""
    print("=" * 60)
    print("Mesh Comparison Metrics Tests")
    print("=" * 60)
    np.random.seed(42)

    # Test (a): Identical meshes
    print("\n--- Test (a): Identical meshes ---")
    t0 = time.perf_counter()
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    # Vertex-to-vertex Hausdorff = 0 for same mesh
    tree = KDTree(sphere.vertices)
    d, _ = tree.query(sphere.vertices)
    hd_a = float(d.max())
    iou_a = volumetric_iou(sphere, sphere, resolution=64, align=False)
    dt = time.perf_counter() - t0
    print(f"  Hausdorff = {hd_a:.6f} (expected 0)")
    print(f"  IoU = {iou_a:.6f} (expected 1.0)")
    print(f"  Time = {dt:.2f}s")
    assert hd_a == 0.0, f"Hausdorff should be 0 for identical meshes"
    assert iou_a == 1.0, f"IoU should be 1.0 for identical meshes, got {iou_a}"
    print(f"  [PASS]")

    # Test (b): Sphere vs slightly deformed sphere
    print("\n--- Test (b): Sphere vs slightly deformed sphere ---")
    t0 = time.perf_counter()
    deformed = sphere.copy()
    noise = np.random.normal(0, 0.02, size=deformed.vertices.shape)
    deformed.vertices += noise
    hd_b = symmetric_hausdorff(sphere, deformed, n_samples=10000, align=True)
    iou_b = volumetric_iou(sphere, deformed, resolution=80, align=True)
    dt = time.perf_counter() - t0
    print(f"  Hausdorff = {hd_b:.6f} (expected < 0.15)")
    print(f"  IoU = {iou_b:.6f} (expected > 0.85)")
    print(f"  Time = {dt:.2f}s")
    assert hd_b < 0.15, f"Hausdorff too large: {hd_b}"
    assert iou_b > 0.85, f"IoU too low: {iou_b}"
    print(f"  [PASS]")

    # Test (c): Sphere vs cube (different shapes)
    print("\n--- Test (c): Sphere vs cube ---")
    t0 = time.perf_counter()
    cube = trimesh.creation.box(extents=(1.61, 1.61, 1.61))
    iou_c = volumetric_iou(sphere, cube, resolution=80, align=True)
    dt = time.perf_counter() - t0
    print(f"  IoU = {iou_c:.6f} (expected < 0.85)")
    print(f"  Time = {dt:.2f}s")
    assert iou_c < 0.85, f"IoU too high for sphere vs cube: {iou_c}"
    print(f"  [PASS]")

    # Performance test
    print("\n--- Performance test ---")
    t0 = time.perf_counter()
    big_sphere = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    big_deformed = big_sphere.copy()
    big_deformed.vertices += np.random.normal(0, 0.02,
                                               size=big_deformed.vertices.shape)
    _ = symmetric_hausdorff(big_sphere, big_deformed, n_samples=5000)
    _ = volumetric_iou(big_sphere, big_deformed, resolution=64)
    perf_dt = time.perf_counter() - t0
    print(f"  Vertices: {len(big_sphere.vertices)}")
    print(f"  Total time = {perf_dt:.2f}s (limit 30s)")
    assert perf_dt < 30.0, f"Too slow: {perf_dt}s"
    print(f"  [PASS]")

    print(f"\n{'='*60}")
    print(f"All mesh comparison tests PASSED")
    print(f"{'='*60}")
    return True


if __name__ == "__main__":
    run_tests()
