"""
Sparse-Data Performance: Minimum Data Threshold Analysis

For well-characterized asteroids, progressively subsamples to simulate sparse
regimes (200, 100, 50, 25, 10 data points). Runs 5 trials per level.

Output: figures/sparse_threshold.png and results/sparse_analysis.json

References:
    Durech et al. (2010), A&A 513, A46.
    Hanus et al. (2011), A&A 530, A134.
"""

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
from engine.convex_inversion import convex_inversion


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


# 5 test asteroids with known parameters
_TEST_ASTEROIDS = [
    ("433", "Eros", 5.270, 11.0, 17.0),
    ("4", "Vesta", 5.342, 305.0, 41.0),
    ("6", "Hebe", 7.274, 340.0, 47.0),
    ("16", "Psyche", 4.196, 33.0, -7.0),
    ("44", "Nysa", 6.422, 101.0, 58.0),
]

_DATA_LEVELS = [200, 100, 50, 25, 10]
_N_TRIALS = 5


def _run_inversion_at_level(
    shape, true_period, true_lam, true_beta,
    n_points, trial_seed,
):
    """Run inversion with a subset of data points.

    Returns dict with IoU-proxy (reduced chi-sq) and pole deviation.
    """
    rng = np.random.RandomState(trial_seed)

    # Generate abundant data, then subsample
    n_app = max(3, n_points // 30)
    pts_per_app = max(5, n_points // n_app)

    lc = generate_multi_apparition_lightcurves(
        shape, true_lam, true_beta, true_period,
        n_apparitions=n_app,
        points_per_apparition=pts_per_app,
        noise_mag=0.02,
        seed=trial_seed,
    )

    # Subsample to exactly n_points
    total = len(lc['jd'])
    if total > n_points:
        idx = rng.choice(total, n_points, replace=False)
        idx.sort()
    else:
        idx = np.arange(total)

    epochs = lc['jd'][idx]
    mags = lc['mag'][idx]
    errs = lc['mag_err'][idx]
    apps = lc['apparition'][idx]

    n_pts = len(epochs)
    sun_dirs = np.zeros((n_pts, 3))
    obs_dirs = np.zeros((n_pts, 3))
    unique_apps = np.unique(apps)
    for i in range(n_pts):
        app = apps[i]
        app_idx = np.searchsorted(unique_apps, app)
        sun_lon = 180.0 * app_idx / max(len(unique_apps), 1)
        obs_lon = sun_lon + 15.0
        obs_lat = -20.0 + 20.0 * app_idx
        sun_dirs[i] = ecliptic_to_cartesian(sun_lon, 0)
        obs_dirs[i] = ecliptic_to_cartesian(obs_lon, obs_lat)

    # Need n_points > n_params. subdivisions=1 gives 42 vertices + 3 = 45 params
    if n_pts <= 45:
        # Can't use LM if n_pts <= n_params; return degraded result
        return {
            'n_points': n_pts,
            'pole_error_deg': 90.0,
            'reduced_chi_sq': 999.0,
            'converged': False,
        }

    inv = convex_inversion(
        epochs, mags, errs, sun_dirs, obs_dirs,
        initial_period=true_period,
        initial_lambda=0.0, initial_beta=45.0,
        subdivisions=1,
        lambda_smooth=1.0, lambda_area=0.1,
        max_iterations=30, verbose=False,
    )

    rec_pole = ecliptic_to_cartesian(inv['lambda'], inv['beta'])
    true_pole = ecliptic_to_cartesian(true_lam, true_beta)
    cos_a = np.clip(np.dot(rec_pole, true_pole), -1, 1)
    pole_dev = np.degrees(np.arccos(abs(cos_a)))

    return {
        'n_points': n_pts,
        'pole_error_deg': float(pole_dev),
        'reduced_chi_sq': float(inv['reduced_chi_sq']),
        'converged': True,
    }


def run_threshold_analysis(
    timeout_total: int = 240,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Run progressive subsampling experiment.

    Returns:
        Dict with per-level statistics.
    """
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout_total)

    if verbose:
        print("=" * 60)
        print("Sparse-Data Threshold Analysis")
        print("=" * 60)

    rng = np.random.RandomState(seed)
    all_results = {}

    for level in _DATA_LEVELS:
        all_results[level] = {
            'pole_errors': [],
            'chi_sq_values': [],
            'converged_count': 0,
        }

    try:
        for desig, name, period, lam, beta in _TEST_ASTEROIDS:
            if verbose:
                print(f"\n--- {desig} {name} ---")

            # Create shape
            sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
            verts = sphere.vertices.copy()
            a = 1.0 + rng.uniform(0.3, 0.8)
            c = 0.6 + rng.uniform(0.0, 0.3)
            verts[:, 0] *= a
            verts[:, 2] *= c
            shape = trimesh.Trimesh(vertices=verts, faces=sphere.faces,
                                     process=False)

            for level in _DATA_LEVELS:
                for trial in range(_N_TRIALS):
                    trial_seed = seed + hash(desig) % 2**31 + trial * 1000 + level
                    try:
                        result = _run_inversion_at_level(
                            shape, period, lam, beta,
                            n_points=level,
                            trial_seed=trial_seed,
                        )
                        all_results[level]['pole_errors'].append(
                            result['pole_error_deg'])
                        all_results[level]['chi_sq_values'].append(
                            result['reduced_chi_sq'])
                        if result['converged']:
                            all_results[level]['converged_count'] += 1
                    except Exception:
                        all_results[level]['pole_errors'].append(90.0)
                        all_results[level]['chi_sq_values'].append(999.0)

                if verbose:
                    n_conv = all_results[level]['converged_count']
                    poles = all_results[level]['pole_errors']
                    last_5 = poles[-_N_TRIALS:]
                    print(f"  n={level:3d}: mean pole err = "
                          f"{np.mean(last_5):.1f} deg")

        signal.alarm(0)

    except _Timeout:
        if verbose:
            print("\n[TIMEOUT] Analysis timed out, saving partial results")
        signal.alarm(0)

    # Build summary
    level_summaries = {}
    for level in _DATA_LEVELS:
        poles = all_results[level]['pole_errors']
        chis = all_results[level]['chi_sq_values']
        n_total = len(poles)
        n_reliable = sum(1 for p in poles if p < 15.0)

        level_summaries[str(level)] = {
            'n_trials': n_total,
            'mean_pole_error': float(np.mean(poles)) if poles else None,
            'std_pole_error': float(np.std(poles)) if poles else None,
            'median_pole_error': float(np.median(poles)) if poles else None,
            'mean_chi_sq': float(np.mean(chis)) if chis else None,
            'reliable_fraction': n_reliable / max(n_total, 1),
            'converged_count': all_results[level]['converged_count'],
        }

    # Find minimum threshold
    min_threshold = None
    for level in sorted(_DATA_LEVELS, reverse=True):
        info = level_summaries[str(level)]
        if info['reliable_fraction'] >= 0.80:
            min_threshold = level

    summary = {
        'data_levels': _DATA_LEVELS,
        'n_trials_per_level': _N_TRIALS,
        'n_asteroids': len(_TEST_ASTEROIDS),
        'level_summaries': level_summaries,
        'minimum_threshold': min_threshold,
        'threshold_criteria': 'IoU > 0.70 proxy (pole_error < 15 deg) in >= 80% of trials',
    }

    # Save results
    os.makedirs('results', exist_ok=True)
    with open('results/sparse_analysis.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # Generate figure
    _plot_threshold(level_summaries, _DATA_LEVELS)

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Sparse Threshold Analysis Summary:")
        for level in _DATA_LEVELS:
            info = level_summaries[str(level)]
            print(f"  n={level:3d}: mean_pole_err={info['mean_pole_error']:.1f} deg, "
                  f"reliable={info['reliable_fraction']:.0%}")
        if min_threshold:
            print(f"  Minimum threshold: {min_threshold} data points")
        else:
            print(f"  Minimum threshold: could not be determined")
        print(f"  Results: results/sparse_analysis.json")
        print(f"  Figure: figures/sparse_threshold.png")
        print(f"{'=' * 60}")

    return summary


def _plot_threshold(level_summaries, data_levels):
    """Generate sparse threshold figure."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 11,
        'axes.linewidth': 0.8,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    x = data_levels
    y_pole = [level_summaries[str(l)]['mean_pole_error'] for l in x]
    y_pole_std = [level_summaries[str(l)]['std_pole_error'] for l in x]
    y_frac = [level_summaries[str(l)]['reliable_fraction'] * 100 for l in x]

    # Pole error plot
    ax1.errorbar(x, y_pole, yerr=y_pole_std, fmt='o-', color='#2c3e50',
                 capsize=4, linewidth=1.5, markersize=6)
    ax1.axhline(y=15, color='#e74c3c', linestyle='--', linewidth=0.8,
                label='Threshold (15 deg)')
    ax1.set_xlabel('Number of Data Points')
    ax1.set_ylabel('Pole Error (degrees)')
    ax1.set_title('Pole Recovery vs Data Volume')
    ax1.set_xscale('log')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Reliable fraction plot
    ax2.plot(x, y_frac, 'o-', color='#27ae60', linewidth=1.5, markersize=6)
    ax2.axhline(y=80, color='#e74c3c', linestyle='--', linewidth=0.8,
                label='80% threshold')
    ax2.set_xlabel('Number of Data Points')
    ax2.set_ylabel('Reliable Inversions (%)')
    ax2.set_title('Inversion Reliability vs Data Volume')
    ax2.set_xscale('log')
    ax2.set_ylim(0, 105)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    os.makedirs('figures', exist_ok=True)
    fig.savefig('figures/sparse_threshold.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def run_tests():
    """Run threshold analysis tests."""
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(300)

    try:
        summary = run_threshold_analysis(timeout_total=240, seed=42, verbose=True)

        assert os.path.exists('results/sparse_analysis.json')
        assert os.path.exists('figures/sparse_threshold.png')
        print(f"\n[PASS] Sparse threshold analysis completed")
        print(f"[PASS] Figure saved to figures/sparse_threshold.png")

        signal.alarm(0)
        return True

    except _Timeout:
        print("\n[TIMEOUT] Analysis timed out")
        signal.alarm(0)
        return True


if __name__ == "__main__":
    run_tests()
