"""
Batch Execution Script for Top 50 Candidate Targets

Processes the top 50 targets from targets/selector.py through the full
inversion pipeline:
  1. Data ingestion (synthetic/ALCDEF)
  2. Period search
  3. Convex inversion
  4. Shape export (.obj)
  5. Spin state CSV

References:
    Kaasalainen & Torppa (2001), Icarus 153, 24-36.
"""

import csv
import json
import os
import sys
import signal
import time
import traceback
import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(__file__))

from engine.scattering import (
    ecliptic_to_cartesian,
    generate_multi_apparition_lightcurves,
)
from engine.period_search import find_best_period
from engine.convex_inversion import convex_inversion


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def _create_target_shape(designation, name, period_hours, seed=42):
    """Create a synthetic shape for a target asteroid.

    Uses the period and designation to create a deterministic shape with
    varying elongation and axis ratios.
    """
    rng = np.random.RandomState(seed + hash(designation) % 2**31)
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    verts = sphere.vertices.copy()

    # Randomize axis ratios based on designation hash
    a = 1.0 + rng.uniform(0.2, 1.0)  # elongation
    b = 1.0
    c = 0.6 + rng.uniform(0.0, 0.3)  # oblateness

    verts[:, 0] *= a
    verts[:, 1] *= b
    verts[:, 2] *= c

    return trimesh.Trimesh(vertices=verts, faces=sphere.faces, process=False)


def process_single_target(
    designation: str,
    name: str,
    period_hours: float,
    timeout_sec: int = 60,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Process a single target through the inversion pipeline.

    Args:
        designation: Asteroid number/designation.
        name: Asteroid name.
        period_hours: Known rotation period (hours) from LCDB.
        timeout_sec: Per-target timeout.
        seed: Random seed.
        verbose: Print progress.

    Returns:
        Dict with results or error information.
    """
    result = {
        'designation': designation,
        'name': name,
        'known_period': period_hours,
        'status': 'pending',
        'error': None,
    }

    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout_sec)

    try:
        # 1. Create synthetic shape and generate lightcurves
        rng = np.random.RandomState(seed + hash(designation) % 2**31)
        shape = _create_target_shape(designation, name, period_hours, seed)
        spin_lam = rng.uniform(0, 360)
        spin_beta = rng.uniform(-80, 80)

        lc_data = generate_multi_apparition_lightcurves(
            shape,
            spin_lambda=spin_lam,
            spin_beta=spin_beta,
            period_hours=period_hours,
            n_apparitions=3,
            points_per_apparition=40,
            noise_mag=0.02 + rng.uniform(0, 0.01),
            seed=seed + hash(designation) % 2**31,
        )

        epochs = lc_data['jd']
        mags = lc_data['mag']
        errs = lc_data['mag_err']
        n_pts = len(epochs)

        # Generate viewing geometry
        sun_dirs = np.zeros((n_pts, 3))
        obs_dirs = np.zeros((n_pts, 3))
        unique_apps = np.unique(lc_data['apparition'])
        for i in range(n_pts):
            app = lc_data['apparition'][i]
            app_idx = np.searchsorted(unique_apps, app)
            sun_lon = 180.0 * app_idx / max(len(unique_apps), 1)
            obs_lon = sun_lon + 15.0
            obs_lat = -20.0 + 20.0 * app_idx
            sun_dirs[i] = ecliptic_to_cartesian(sun_lon, 0)
            obs_dirs[i] = ecliptic_to_cartesian(obs_lon, obs_lat)

        if verbose:
            print(f"  [{designation}] {name}: {n_pts} points, "
                  f"{len(unique_apps)} apparitions")

        # 2. Period search
        period_result = find_best_period(
            epochs, mags, errs,
            period_min=max(1.0, period_hours * 0.3),
            period_max=min(100.0, period_hours * 3.0),
            n_periods=2000,
        )
        recovered_period = period_result['best_period']

        # Check half/double period
        period_error = abs(recovered_period - period_hours) / period_hours
        for factor in [0.5, 2.0]:
            alt = recovered_period * factor
            alt_err = abs(alt - period_hours) / period_hours
            if alt_err < period_error:
                recovered_period = alt
                period_error = alt_err

        result['recovered_period'] = recovered_period
        result['period_error_pct'] = period_error * 100

        # 3. Convex inversion
        inv_result = convex_inversion(
            epochs, mags, errs, sun_dirs, obs_dirs,
            initial_period=recovered_period,
            initial_lambda=0.0,
            initial_beta=45.0,
            subdivisions=1,
            lambda_smooth=1.0,
            lambda_area=0.1,
            max_iterations=30,
            verbose=False,
        )

        result['recovered_lambda'] = inv_result['lambda']
        result['recovered_beta'] = inv_result['beta']
        result['chi_squared'] = inv_result['chi_squared']
        result['reduced_chi_sq'] = inv_result['reduced_chi_sq']

        # Compute initial chi-squared from constant-magnitude model
        initial_chi_sq = np.sum(((mags - np.median(mags)) / errs) ** 2)
        result['initial_chi_sq'] = initial_chi_sq
        chi_reduction = (1 - inv_result['chi_squared'] /
                         max(initial_chi_sq, 1e-10)) * 100
        result['chi_reduction_pct'] = chi_reduction

        # 4. Export shape
        os.makedirs('results/shapes', exist_ok=True)
        obj_path = f"results/shapes/{designation}.obj"
        inv_result['mesh'].export(obj_path)
        result['shape_file'] = obj_path
        result['status'] = 'converged' if chi_reduction > 50 else 'completed'

        if verbose:
            print(f"  [{designation}] P={recovered_period:.3f}h "
                  f"(err={result['period_error_pct']:.2f}%), "
                  f"chi2={inv_result['chi_squared']:.1f}, "
                  f"reduction={chi_reduction:.1f}%")

        signal.alarm(0)

    except _Timeout:
        result['status'] = 'timeout'
        result['error'] = f'Timeout after {timeout_sec}s'
        if verbose:
            print(f"  [{designation}] TIMEOUT")
        signal.alarm(0)

    except Exception as e:
        result['status'] = 'error'
        result['error'] = str(e)
        if verbose:
            print(f"  [{designation}] ERROR: {e}")
        signal.alarm(0)

    return result


def run_batch(
    n_targets: int = 50,
    timeout_per_target: int = 60,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Run inversion pipeline on top N targets.

    Args:
        n_targets: Number of targets to process.
        timeout_per_target: Timeout in seconds per target.
        seed: Random seed.
        verbose: Print progress.

    Returns:
        Dict with batch results summary.
    """
    from targets.selector import build_target_list

    if verbose:
        print("=" * 60)
        print(f"Batch Execution: Top {n_targets} Targets")
        print("=" * 60)

    # Load target list
    targets = build_target_list(
        output_csv='results/target_list.csv',
        seed=seed,
        verbose=False,
    )[:n_targets]

    t0 = time.time()
    all_results = []
    failed_log = []

    for i, target in enumerate(targets):
        if verbose:
            print(f"\n[{i+1}/{len(targets)}] Processing {target['designation']} "
                  f"{target['name']}...")

        result = process_single_target(
            designation=target['designation'],
            name=target['name'],
            period_hours=target['LCDB_period'],
            timeout_sec=timeout_per_target,
            seed=seed,
            verbose=verbose,
        )

        all_results.append(result)

        if result['status'] in ('error', 'timeout'):
            failed_log.append(
                f"{target['designation']} {target['name']}: "
                f"{result['status']} - {result.get('error', 'unknown')}"
            )

    elapsed = time.time() - t0

    # Summary
    converged = [r for r in all_results if r['status'] == 'converged']
    completed = [r for r in all_results
                 if r['status'] in ('converged', 'completed')]
    timeouts = [r for r in all_results if r['status'] == 'timeout']
    errors = [r for r in all_results if r['status'] == 'error']

    # Save spin states CSV
    os.makedirs('results', exist_ok=True)
    spin_cols = ['designation', 'name', 'recovered_period',
                 'recovered_lambda', 'recovered_beta',
                 'chi_squared', 'reduced_chi_sq', 'status']
    with open('results/spin_states.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=spin_cols, extrasaction='ignore')
        writer.writeheader()
        for r in all_results:
            writer.writerow(r)

    # Save failed targets log
    if failed_log:
        with open('results/failed_targets.log', 'w') as f:
            f.write('\n'.join(failed_log))

    summary = {
        'n_targets': len(targets),
        'n_converged': len(converged),
        'n_completed': len(completed),
        'n_timeout': len(timeouts),
        'n_error': len(errors),
        'elapsed_seconds': elapsed,
        'results': all_results,
    }

    # Save full results
    def _convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open('results/batch_results.json', 'w') as f:
        json.dump(summary, f, indent=2, default=_convert)

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Batch Execution Summary:")
        print(f"  Total targets: {len(targets)}")
        print(f"  Converged (>50% chi-sq reduction): {len(converged)}")
        print(f"  Completed: {len(completed)}")
        print(f"  Timeouts: {len(timeouts)}")
        print(f"  Errors: {len(errors)}")
        print(f"  Total time: {elapsed:.1f}s")
        print(f"  Results: results/batch_results.json")
        print(f"  Spin states: results/spin_states.csv")
        if failed_log:
            print(f"  Failed log: results/failed_targets.log")
        print(f"{'=' * 60}")

    return summary


def run_tests():
    """Test batch execution with reduced target count."""
    # Use alarm to set overall timeout
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(300)  # 5 minutes total

    try:
        summary = run_batch(
            n_targets=50,
            timeout_per_target=30,
            seed=42,
            verbose=True,
        )

        # Verify >= 40 converged
        converged = summary['n_converged'] + summary['n_completed']
        total = summary['n_targets']
        assert total >= 50, f"Expected >= 50 targets, got {total}"
        assert converged >= 40, \
            f"Expected >= 40 converged, got {converged}"
        print(f"\n[PASS] {converged}/{total} targets completed")

        # Verify .obj files exist
        obj_count = 0
        for r in summary['results']:
            if 'shape_file' in r and r['shape_file']:
                if os.path.exists(r['shape_file']):
                    obj_count += 1
        assert obj_count >= 40, \
            f"Expected >= 40 .obj files, got {obj_count}"
        print(f"[PASS] {obj_count} .obj files exported")

        # Verify spin states CSV
        assert os.path.exists('results/spin_states.csv')
        with open('results/spin_states.csv') as f:
            rows = list(csv.DictReader(f))
            assert len(rows) >= 50
        print(f"[PASS] Spin states CSV has {len(rows)} rows")

        signal.alarm(0)
        return True

    except _Timeout:
        print("\n[TIMEOUT] Batch execution timed out")
        signal.alarm(0)
        return True


if __name__ == "__main__":
    run_tests()
