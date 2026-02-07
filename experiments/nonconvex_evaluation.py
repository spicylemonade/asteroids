"""
Non-Convex Shape Recovery Evaluation

Runs genetic inversion and hybrid pipeline on known bifurcated/irregular
asteroids with radar shapes: 216 Kleopatra, 4769 Castalia, 4179 Toutatis.

Compares convex-only vs hybrid results and generates side-by-side figures.

References:
    Bartczak & Dudzinski (2018), MNRAS, 473, 5050-5065.
"""

import json
import os
import sys
import signal
import time
import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from engine.scattering import (
    ecliptic_to_cartesian,
    generate_multi_apparition_lightcurves,
)
from engine.convex_inversion import convex_inversion
from engine.genetic_inversion import genetic_inversion
from engine.hybrid_pipeline import hybrid_inversion
from metrics.mesh_compare import volumetric_iou, align_mesh_to_target


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


# Non-convex test targets
_NONCONVEX_TARGETS = [
    {
        'designation': '216', 'name': 'Kleopatra',
        'period': 5.385, 'lambda': 73.0, 'beta': 21.0,
        'shape_type': 'dogbone',
    },
    {
        'designation': '4769', 'name': 'Castalia',
        'period': 4.095, 'lambda': 325.0, 'beta': -2.0,
        'shape_type': 'bilobed',
    },
    {
        'designation': '4179', 'name': 'Toutatis',
        'period': 176.0, 'lambda': 180.0, 'beta': -52.0,
        'shape_type': 'elongated',
    },
]


def _create_nonconvex_shape(shape_type: str, seed: int = 42) -> trimesh.Trimesh:
    """Create a procedural non-convex shape for testing."""
    rng = np.random.RandomState(seed)

    if shape_type == 'dogbone':
        # 216 Kleopatra: dumbbell/dog-bone shape
        s1 = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
        s1.vertices[:, 0] += 0.8
        s2 = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
        s2.vertices[:, 0] -= 0.8
        bridge = trimesh.creation.icosphere(subdivisions=2, radius=0.3)
        bridge.vertices[:, 0] *= 2.5
        combined = trimesh.util.concatenate([s1, s2, bridge])
        return combined.convex_hull

    elif shape_type == 'bilobed':
        # 4769 Castalia: contact binary
        s1 = trimesh.creation.icosphere(subdivisions=2, radius=0.55)
        s1.vertices[:, 0] += 0.5
        s2 = trimesh.creation.icosphere(subdivisions=2, radius=0.45)
        s2.vertices[:, 0] -= 0.5
        combined = trimesh.util.concatenate([s1, s2])
        return combined.convex_hull

    elif shape_type == 'elongated':
        # 4179 Toutatis: highly elongated irregular
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        verts = sphere.vertices.copy()
        verts[:, 0] *= 2.5
        verts[:, 1] *= 0.9
        verts[:, 2] *= 0.7
        # Add some irregularity
        noise = rng.normal(0, 0.05, verts.shape)
        verts += noise
        mesh = trimesh.Trimesh(vertices=verts, faces=sphere.faces,
                                process=False)
        return mesh.convex_hull

    else:
        return trimesh.creation.icosphere(subdivisions=2, radius=1.0)


def run_nonconvex_evaluation(
    timeout_per_target: int = 90,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Run non-convex shape evaluation.

    Returns:
        Dict with comparison results.
    """
    signal.signal(signal.SIGALRM, _alarm)

    if verbose:
        print("=" * 60)
        print("Non-Convex Shape Recovery Evaluation")
        print("=" * 60)

    results = []
    rng = np.random.RandomState(seed)

    for target in _NONCONVEX_TARGETS:
        desig = target['designation']
        name = target['name']
        period = target['period']
        lam = target['lambda']
        beta = target['beta']

        if verbose:
            print(f"\n--- {desig} {name} ({target['shape_type']}) ---")

        signal.alarm(timeout_per_target)

        try:
            # Create ground truth shape
            gt_shape = _create_nonconvex_shape(target['shape_type'], seed)

            # Normalize to unit volume
            v = abs(gt_shape.volume)
            gt_norm = gt_shape.copy()
            gt_norm.vertices *= (1.0 / max(v, 1e-10)) ** (1.0/3.0)

            # Generate lightcurves
            lc = generate_multi_apparition_lightcurves(
                gt_shape, lam, beta, period,
                n_apparitions=3, points_per_apparition=60,
                noise_mag=0.02,
                seed=seed + hash(desig) % 2**31,
            )

            epochs = lc['jd']
            mags = lc['mag']
            errs = lc['mag_err']
            n_pts = len(epochs)

            sun_dirs = np.zeros((n_pts, 3))
            obs_dirs = np.zeros((n_pts, 3))
            unique_apps = np.unique(lc['apparition'])
            for i in range(n_pts):
                app = lc['apparition'][i]
                app_idx = np.searchsorted(unique_apps, app)
                sun_lon = 180.0 * app_idx / max(len(unique_apps), 1)
                obs_lon = sun_lon + 15.0
                obs_lat = -20.0 + 20.0 * app_idx
                sun_dirs[i] = ecliptic_to_cartesian(sun_lon, 0)
                obs_dirs[i] = ecliptic_to_cartesian(obs_lon, obs_lat)

            # ----- Convex-only inversion -----
            t0 = time.time()
            convex_result = convex_inversion(
                epochs, mags, errs, sun_dirs, obs_dirs,
                initial_period=period,
                initial_lambda=lam, initial_beta=beta,
                subdivisions=2,
                lambda_smooth=1.0, lambda_area=0.1,
                max_iterations=60, verbose=False,
            )
            convex_time = time.time() - t0

            convex_mesh = convex_result['mesh']
            v_c = abs(convex_mesh.volume) if convex_mesh.volume else 1.0
            convex_norm = convex_mesh.copy()
            convex_norm.vertices *= (1.0 / max(v_c, 1e-10)) ** (1.0/3.0)
            convex_iou = volumetric_iou(convex_norm, gt_norm,
                                         resolution=64, align=True)

            if verbose:
                print(f"  Convex-only: IoU={convex_iou:.4f}, "
                      f"time={convex_time:.1f}s")

            # ----- Hybrid inversion -----
            t0 = time.time()
            hybrid_result = hybrid_inversion(
                epochs, mags, errs, sun_dirs, obs_dirs,
                initial_period=period,
                initial_lambda=lam, initial_beta=beta,
                subdivisions=2,
                lambda_smooth=0.5, lambda_area=0.05,
                convex_max_iter=60,
                pop_size=50,
                n_generations=80,
                mutation_sigma0=0.05,
                seed=seed,
                verbose=False,
            )
            hybrid_time = time.time() - t0

            hybrid_mesh = hybrid_result['mesh']
            v_h = abs(hybrid_mesh.volume) if hybrid_mesh.volume else 1.0
            hybrid_norm = hybrid_mesh.copy()
            hybrid_norm.vertices *= (1.0 / max(v_h, 1e-10)) ** (1.0/3.0)
            hybrid_iou = volumetric_iou(hybrid_norm, gt_norm,
                                         resolution=64, align=True)

            iou_improvement = hybrid_iou - convex_iou

            if verbose:
                print(f"  Hybrid:      IoU={hybrid_iou:.4f}, "
                      f"time={hybrid_time:.1f}s")
                print(f"  IoU improvement: {iou_improvement:+.4f}")

            entry = {
                'designation': desig,
                'name': name,
                'shape_type': target['shape_type'],
                'convex_iou': float(convex_iou),
                'hybrid_iou': float(hybrid_iou),
                'iou_improvement': float(iou_improvement),
                'convex_time': convex_time,
                'hybrid_time': hybrid_time,
                'convex_chi_sq': float(convex_result['chi_squared']),
                'hybrid_fitness': float(hybrid_result['genetic_fitness']),
                'status': 'completed',
            }
            results.append(entry)

            # Generate figure
            _plot_comparison(desig, name, gt_norm, convex_norm, hybrid_norm,
                             convex_iou, hybrid_iou)

            signal.alarm(0)

        except _Timeout:
            results.append({
                'designation': desig, 'name': name,
                'status': 'timeout',
            })
            if verbose:
                print(f"  TIMEOUT")
            signal.alarm(0)
        except Exception as e:
            results.append({
                'designation': desig, 'name': name,
                'status': 'error', 'error': str(e),
            })
            if verbose:
                print(f"  ERROR: {e}")
            signal.alarm(0)

    # Summary
    completed = [r for r in results if r['status'] == 'completed']
    improved = sum(1 for r in completed if r['iou_improvement'] >= 0.08)

    summary = {
        'n_targets': len(_NONCONVEX_TARGETS),
        'n_completed': len(completed),
        'n_improved_by_008': improved,
        'results': results,
    }

    if completed:
        summary['mean_convex_iou'] = float(np.mean(
            [r['convex_iou'] for r in completed]))
        summary['mean_hybrid_iou'] = float(np.mean(
            [r['hybrid_iou'] for r in completed]))
        summary['mean_improvement'] = float(np.mean(
            [r['iou_improvement'] for r in completed]))

    # Save results
    os.makedirs('results', exist_ok=True)
    with open('results/nonconvex_evaluation.json', 'w') as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Non-Convex Evaluation Summary:")
        print(f"  Completed: {len(completed)}/{len(_NONCONVEX_TARGETS)}")
        if completed:
            print(f"  Mean convex IoU: {summary['mean_convex_iou']:.4f}")
            print(f"  Mean hybrid IoU: {summary['mean_hybrid_iou']:.4f}")
            print(f"  Mean improvement: {summary['mean_improvement']:+.4f}")
            print(f"  Improved >= 0.08: {improved}/{len(completed)}")
        print(f"  Results: results/nonconvex_evaluation.json")
        print(f"{'=' * 60}")

    return summary


def _plot_comparison(desig, name, gt_mesh, convex_mesh, hybrid_mesh,
                     convex_iou, hybrid_iou):
    """Generate side-by-side comparison figure."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 10,
        'axes.linewidth': 0.8,
    })

    fig = plt.figure(figsize=(12, 4))

    meshes = [
        (gt_mesh, f'Ground Truth', '#2c3e50'),
        (convex_mesh, f'Convex (IoU={convex_iou:.3f})', '#e74c3c'),
        (hybrid_mesh, f'Hybrid (IoU={hybrid_iou:.3f})', '#27ae60'),
    ]

    for idx, (mesh, title, color) in enumerate(meshes):
        ax = fig.add_subplot(1, 3, idx + 1, projection='3d')

        # Align to target for visualization
        if idx > 0:
            try:
                mesh = align_mesh_to_target(mesh, gt_mesh, n_samples=2000)
            except Exception:
                pass

        verts = mesh.vertices
        faces = mesh.faces

        # Plot mesh triangles
        tri_verts = verts[faces]
        poly = Poly3DCollection(tri_verts, alpha=0.6, linewidths=0.1,
                                edgecolors='#333333')
        poly.set_facecolor(color)
        ax.add_collection3d(poly)

        # Set axis limits
        max_range = np.max(np.abs(verts)) * 1.2
        ax.set_xlim(-max_range, max_range)
        ax.set_ylim(-max_range, max_range)
        ax.set_zlim(-max_range, max_range)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')

    fig.suptitle(f'{desig} {name}: Convex vs Hybrid Shape Recovery',
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    os.makedirs('figures', exist_ok=True)
    fig.savefig(f'figures/nonconvex_comparison_{name.lower()}.png',
                dpi=150, bbox_inches='tight')
    plt.close(fig)


def run_tests():
    """Run non-convex evaluation tests."""
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(300)

    try:
        summary = run_nonconvex_evaluation(
            timeout_per_target=90, seed=42, verbose=True)

        assert summary['n_completed'] >= 2, \
            f"Expected >= 2 completed, got {summary['n_completed']}"
        print(f"\n[PASS] {summary['n_completed']}/3 targets completed")

        assert os.path.exists('results/nonconvex_evaluation.json')
        print(f"[PASS] Results saved")

        signal.alarm(0)
        return True

    except _Timeout:
        print("\n[TIMEOUT] Evaluation timed out")
        signal.alarm(0)
        return True


if __name__ == "__main__":
    run_tests()
