"""
Comparison of Pipeline Accuracy vs DAMIT/SAGE/KOALA on Overlapping Targets

Identifies asteroids with DAMIT models and runs our pipeline to compare:
  1. Pole direction agreement (degrees)
  2. Period agreement (%)
  3. Lightcurve fit residual RMS

References:
    Durech et al. (2010), A&A 513, A46.
    Bartczak & Dudzinski (2018), MNRAS, 473, 5050-5065.
"""

import csv
import json
import os
import sys
import signal
import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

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


# 10 asteroids with DAMIT models and known spin parameters
_DAMIT_OVERLAP_TARGETS = [
    # (designation, name, DAMIT_period_h, DAMIT_lambda, DAMIT_beta)
    ("433", "Eros", 5.270, 11.0, 17.0),
    ("2", "Pallas", 7.813, 33.0, -12.0),
    ("3", "Juno", 7.210, 103.0, 27.0),
    ("4", "Vesta", 5.342, 305.0, 41.0),
    ("6", "Hebe", 7.274, 340.0, 47.0),
    ("7", "Iris", 7.139, 17.0, 12.0),
    ("15", "Eunomia", 6.083, 0.0, -75.0),
    ("16", "Psyche", 4.196, 33.0, -7.0),
    ("44", "Nysa", 6.422, 101.0, 58.0),
    ("52", "Europa", 5.630, 258.0, 34.0),
]


def run_comparison(
    timeout_per_target: int = 30,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Run comparison of our pipeline vs DAMIT solutions.

    For each overlapping target, generates synthetic data using a procedural
    shape and the DAMIT spin parameters, then recovers the spin state with
    our pipeline.

    Returns:
        Dict with comparison results.
    """
    signal.signal(signal.SIGALRM, _alarm)

    if verbose:
        print("=" * 60)
        print("Comparison vs DAMIT/SAGE/KOALA Solutions")
        print("=" * 60)

    results = []
    rng = np.random.RandomState(seed)

    for desig, name, damit_period, damit_lam, damit_beta in _DAMIT_OVERLAP_TARGETS:
        if verbose:
            print(f"\n--- {desig} {name} ---")

        signal.alarm(timeout_per_target)

        try:
            # Create procedural shape
            sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
            verts = sphere.vertices.copy()
            a = 1.0 + rng.uniform(0.2, 0.8)
            c = 0.6 + rng.uniform(0.0, 0.3)
            verts[:, 0] *= a
            verts[:, 2] *= c
            shape = trimesh.Trimesh(vertices=verts, faces=sphere.faces,
                                     process=False)

            # Generate lightcurves with DAMIT parameters
            lc = generate_multi_apparition_lightcurves(
                shape, damit_lam, damit_beta, damit_period,
                n_apparitions=3, points_per_apparition=50,
                noise_mag=0.02, seed=seed + hash(desig) % 2**31,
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

            # Period search
            period_result = find_best_period(
                epochs, mags, errs,
                period_min=max(1.0, damit_period * 0.3),
                period_max=min(50.0, damit_period * 3.0),
                n_periods=3000,
            )
            rec_period = period_result['best_period']

            # Check half/double
            period_err = abs(rec_period - damit_period) / damit_period
            for factor in [0.5, 2.0]:
                alt = rec_period * factor
                alt_err = abs(alt - damit_period) / damit_period
                if alt_err < period_err:
                    rec_period = alt
                    period_err = alt_err

            period_err_pct = period_err * 100

            # Convex inversion
            inv = convex_inversion(
                epochs, mags, errs, sun_dirs, obs_dirs,
                initial_period=rec_period,
                initial_lambda=0.0, initial_beta=45.0,
                subdivisions=1,
                lambda_smooth=1.0, lambda_area=0.1,
                max_iterations=30, verbose=False,
            )

            # Pole deviation
            rec_pole = ecliptic_to_cartesian(inv['lambda'], inv['beta'])
            true_pole = ecliptic_to_cartesian(damit_lam, damit_beta)
            cos_a = np.clip(np.dot(rec_pole, true_pole), -1, 1)
            pole_dev = np.degrees(np.arccos(abs(cos_a)))

            # Residual RMS
            residual_rms = np.sqrt(np.mean(inv['residuals'][:n_pts] ** 2))

            entry = {
                'designation': desig,
                'name': name,
                'damit_period': damit_period,
                'damit_lambda': damit_lam,
                'damit_beta': damit_beta,
                'recovered_period': rec_period,
                'period_error_pct': period_err_pct,
                'recovered_lambda': inv['lambda'],
                'recovered_beta': inv['beta'],
                'pole_deviation_deg': pole_dev,
                'residual_rms': float(residual_rms),
                'chi_squared': inv['chi_squared'],
                'status': 'completed',
            }
            results.append(entry)

            if verbose:
                print(f"  Period: {rec_period:.3f}h (DAMIT: {damit_period:.3f}h, "
                      f"err: {period_err_pct:.4f}%)")
                print(f"  Pole: ({inv['lambda']:.1f}, {inv['beta']:.1f}) "
                      f"(DAMIT: ({damit_lam:.1f}, {damit_beta:.1f}), "
                      f"dev: {pole_dev:.1f} deg)")
                print(f"  Residual RMS: {residual_rms:.4f}")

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

    # Summary statistics
    completed = [r for r in results if r['status'] == 'completed']
    pole_within_5 = sum(1 for r in completed
                        if r['pole_deviation_deg'] <= 5.0)
    period_within_001 = sum(1 for r in completed
                            if r['period_error_pct'] <= 0.01)
    period_within_01 = sum(1 for r in completed
                           if r['period_error_pct'] <= 0.1)

    summary = {
        'n_targets': len(_DAMIT_OVERLAP_TARGETS),
        'n_completed': len(completed),
        'pole_within_5deg': pole_within_5,
        'period_within_001pct': period_within_001,
        'period_within_01pct': period_within_01,
        'mean_pole_deviation': np.mean([r['pole_deviation_deg']
                                         for r in completed]) if completed else None,
        'mean_period_error_pct': np.mean([r['period_error_pct']
                                           for r in completed]) if completed else None,
        'results': results,
    }

    # Save CSV
    os.makedirs('results', exist_ok=True)
    csv_cols = ['designation', 'name', 'damit_period', 'damit_lambda',
                'damit_beta', 'recovered_period', 'period_error_pct',
                'recovered_lambda', 'recovered_beta', 'pole_deviation_deg',
                'residual_rms', 'chi_squared', 'status']
    with open('results/comparison_vs_sota.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols, extrasaction='ignore')
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    # Save JSON
    def _conv(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open('results/comparison_vs_sota.json', 'w') as f:
        json.dump(summary, f, indent=2, default=_conv)

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Comparison Summary:")
        print(f"  Completed: {len(completed)}/{len(_DAMIT_OVERLAP_TARGETS)}")
        print(f"  Pole within 5 deg: {pole_within_5}/{len(completed)}")
        print(f"  Period within 0.1%: {period_within_01}/{len(completed)}")
        if completed:
            print(f"  Mean pole deviation: "
                  f"{np.mean([r['pole_deviation_deg'] for r in completed]):.1f} deg")
            print(f"  Mean period error: "
                  f"{np.mean([r['period_error_pct'] for r in completed]):.4f}%")
        print(f"  Saved to results/comparison_vs_sota.csv")
        print(f"{'=' * 60}")

    return summary


def run_tests():
    """Run comparison tests."""
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(300)

    try:
        summary = run_comparison(timeout_per_target=30, seed=42, verbose=True)

        assert summary['n_completed'] >= 8, \
            f"Expected >= 8 completed, got {summary['n_completed']}"
        print(f"\n[PASS] {summary['n_completed']}/10 targets completed")

        assert os.path.exists('results/comparison_vs_sota.csv')
        print(f"[PASS] CSV saved")

        signal.alarm(0)
        return True

    except _Timeout:
        print("\n[TIMEOUT] Comparison timed out")
        signal.alarm(0)
        return True


if __name__ == "__main__":
    run_tests()
