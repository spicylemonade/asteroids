"""
Sparse-Data Inversion Module following Durech et al. (2010)

Implements sparse-data lightcurve inversion for non-uniform, low-cadence survey
photometry (e.g., Gaia DR3, ZTF, Pan-STARRS).  Key capabilities:

  1. Per-apparition calibration offsets to absorb zero-point differences between
     observing sessions (Durech et al. 2010, Sec. 3).
  2. Robust outlier rejection via iterative sigma-clipping.
  3. Pole-scanning grid search over ecliptic (lambda, beta) with convex
     inversion at each grid point, selecting the solution with lowest
     chi-squared.
  4. Mixed dense + sparse datasets with configurable per-source weighting.

References:
    Durech, J., Sidorin, V. & Kaasalainen, M. (2010),
        A&A 513, A46 -- "DAMIT: a database of asteroid models".
    Kaasalainen & Torppa (2001), Icarus 153, 24-36.
    Hanus et al. (2011), A&A 530, A134.
"""

import os
import sys
import signal
import time

# ---------------------------------------------------------------------------
# Path manipulation so the module is importable from the repository root.
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from typing import Dict, List, Optional, Tuple

from engine.convex_inversion import (
    convex_inversion,
    compute_model_lightcurve,
    create_icosphere,
)
from engine.scattering import (
    ecliptic_to_cartesian,
    generate_multi_apparition_lightcurves,
)

# ---------------------------------------------------------------------------
# Outlier rejection
# ---------------------------------------------------------------------------

def sigma_clip_outliers(
    jd: np.ndarray,
    mags: np.ndarray,
    errs: np.ndarray,
    sigma: float = 3.0,
    max_iter: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove outliers by iterative sigma-clipping.

    At each iteration the median and MAD-based standard deviation are computed.
    Points more than *sigma* standard deviations from the median are rejected.
    Iteration stops when no further points are removed or *max_iter* is reached.

    Args:
        jd: Julian Date array (N,).
        mags: Observed magnitudes (N,).
        errs: Magnitude uncertainties (N,).
        sigma: Clipping threshold in units of standard deviation.
        max_iter: Maximum number of clipping iterations.

    Returns:
        Tuple of filtered (jd, mags, errs) arrays.
    """
    mask = np.ones(len(mags), dtype=bool)
    for _ in range(max_iter):
        med = np.median(mags[mask])
        # Use MAD (median absolute deviation) for robustness
        mad = np.median(np.abs(mags[mask] - med))
        std_est = 1.4826 * mad  # scale MAD to Gaussian sigma
        if std_est < 1e-10:
            break
        new_mask = mask.copy()
        new_mask[mask] = np.abs(mags[mask] - med) <= sigma * std_est
        if np.sum(new_mask) == np.sum(mask):
            break
        mask = new_mask
    return jd[mask], mags[mask], errs[mask]


# ---------------------------------------------------------------------------
# Per-apparition calibration offsets
# ---------------------------------------------------------------------------

def compute_apparition_offsets(
    jd: np.ndarray,
    mags: np.ndarray,
    model_mags: np.ndarray,
    apparition_ids: np.ndarray,
) -> np.ndarray:
    """Compute per-apparition additive offsets that minimise |obs - model - offset|.

    For each unique apparition the offset is the median of (obs - model) within
    that apparition.  This is robust to outliers and absorbs instrumental
    zero-point shifts (Durech et al. 2010, Sec. 3).

    Args:
        jd: Julian Dates (N,) -- unused but kept for API symmetry.
        mags: Observed magnitudes (N,).
        model_mags: Model-predicted magnitudes (N,).
        apparition_ids: Integer apparition labels (N,).

    Returns:
        offsets: Per-point offset array (N,) such that the corrected
            observation is ``mags - offsets``.
    """
    offsets = np.zeros_like(mags)
    for uid in np.unique(apparition_ids):
        sel = apparition_ids == uid
        residual = mags[sel] - model_mags[sel]
        offsets[sel] = np.median(residual)
    return offsets


# ---------------------------------------------------------------------------
# Auto-assign apparitions from JD gaps
# ---------------------------------------------------------------------------

def _auto_apparition_ids(
    jd: np.ndarray,
    gap_days: float = 30.0,
) -> np.ndarray:
    """Assign apparition IDs based on temporal gaps in the JD array.

    Args:
        jd: Julian Dates (N,).
        gap_days: Minimum gap (days) between successive apparitions.

    Returns:
        Integer apparition labels (N,).
    """
    order = np.argsort(jd)
    ids = np.zeros(len(jd), dtype=int)
    current_id = 0
    for k in range(1, len(order)):
        if jd[order[k]] - jd[order[k - 1]] > gap_days:
            current_id += 1
        ids[order[k]] = current_id
    return ids


# ---------------------------------------------------------------------------
# Core sparse inversion with pole-scanning grid search
# ---------------------------------------------------------------------------

def sparse_inversion(
    epochs_jd: np.ndarray,
    obs_mags: np.ndarray,
    mag_errs: np.ndarray,
    sun_dirs: np.ndarray,
    obs_dirs: np.ndarray,
    period: float,
    apparition_ids: Optional[np.ndarray] = None,
    pole_lambdas: Optional[np.ndarray] = None,
    pole_betas: Optional[np.ndarray] = None,
    pole_grid_step: float = 30.0,
    sigma_clip: float = 3.0,
    sparse_weight: float = 1.0,
    dense_weight: float = 1.0,
    is_dense: Optional[np.ndarray] = None,
    subdivisions: int = 1,
    lambda_smooth: float = 1.0,
    lambda_area: float = 0.1,
    c_L: float = 0.1,
    max_iterations: int = 80,
    verbose: bool = False,
    apply_offsets: bool = True,
    n_offset_iterations: int = 3,
) -> Dict:
    """Sparse-data convex inversion with pole-scanning grid search.

    Follows the methodology of Durech et al. (2010):
      * Sigma-clip the input photometry.
      * Scan a grid of trial pole directions (lambda, beta).
      * At each grid point run convex_inversion from engine/convex_inversion.py.
      * Iteratively refine per-apparition calibration offsets.
      * Select the pole with lowest chi-squared.

    Args:
        epochs_jd: Observation Julian Dates (N,).
        obs_mags: Observed magnitudes (N,).
        mag_errs: Magnitude uncertainties (N,).
        sun_dirs: Heliocentric unit vectors toward the Sun per epoch (N, 3).
        obs_dirs: Geocentric unit vectors toward the observer per epoch (N, 3).
        period: Sidereal rotation period in hours.
        apparition_ids: Integer labels grouping data by apparition.
            If *None*, apparitions are automatically determined from JD gaps.
        pole_lambdas: Explicit grid of ecliptic longitudes to scan (degrees).
        pole_betas: Explicit grid of ecliptic latitudes to scan (degrees).
        pole_grid_step: Grid spacing if explicit grids are not given.
        sigma_clip: Outlier clipping threshold (sigma).
        sparse_weight: Weight applied to sparse data points.
        dense_weight: Weight applied to dense lightcurve data points.
        is_dense: Boolean mask (N,) indicating dense data; if *None*,
            all data treated identically with weight 1.
        subdivisions: Icosphere subdivision level for shape model.
        lambda_smooth: Smoothness regularisation weight.
        lambda_area: Area-uniformity regularisation weight.
        c_L: Lambert weight parameter.
        max_iterations: Maximum Levenberg-Marquardt iterations per grid point.
        verbose: Print progress information.
        apply_offsets: Whether to apply per-apparition calibration offsets.
        n_offset_iterations: Number of offset-refinement cycles per grid point.

    Returns:
        Dict with keys:
            'mesh'           : trimesh.Trimesh of the best-fit convex shape.
            'radii'          : Vertex radial distances.
            'period'         : Recovered rotation period (hours).
            'lambda'         : Best-fit pole longitude (degrees).
            'beta'           : Best-fit pole latitude (degrees).
            'chi_squared'    : Minimum chi-squared.
            'reduced_chi_sq' : Reduced chi-squared.
            'offsets'        : Per-point calibration offsets.
            'pole_grid'      : List of (lam, beta, chi_sq) for every grid point.
            'n_clipped'      : Number of outliers removed.
            'success'        : Boolean convergence flag.
    """
    # ---- 1. Sigma-clipping ------------------------------------------------
    jd_clean, mags_clean, errs_clean = sigma_clip_outliers(
        epochs_jd, obs_mags, mag_errs, sigma=sigma_clip)
    n_clipped = len(epochs_jd) - len(jd_clean)

    # Identify which original indices survived clipping so we can slice the
    # direction arrays correspondingly.
    keep_mask = np.isin(np.arange(len(epochs_jd)),
                        np.where(np.isin(epochs_jd, jd_clean))[0])
    # Because JDs may not be unique, fall back to a tolerance match.
    if np.sum(keep_mask) != len(jd_clean):
        keep_mask = np.zeros(len(epochs_jd), dtype=bool)
        for j, jd_val in enumerate(jd_clean):
            candidates = np.where(np.abs(epochs_jd - jd_val) < 1e-10)[0]
            if len(candidates) > 0:
                keep_mask[candidates[0]] = True

    sun_clean = sun_dirs[keep_mask]
    obs_clean = obs_dirs[keep_mask]
    app_ids = (apparition_ids[keep_mask] if apparition_ids is not None
               else _auto_apparition_ids(jd_clean))

    if verbose:
        print(f"[sparse_inversion] {n_clipped} outliers clipped, "
              f"{len(jd_clean)} points remain in "
              f"{len(np.unique(app_ids))} apparitions")

    # ---- 2. Construct per-point weight array ------------------------------
    weights = np.ones(len(jd_clean))
    if is_dense is not None:
        is_dense_clean = is_dense[keep_mask]
        weights[is_dense_clean] = dense_weight
        weights[~is_dense_clean] = sparse_weight
    weighted_errs = errs_clean / weights

    # ---- 3. Build pole grid -----------------------------------------------
    if pole_lambdas is None:
        pole_lambdas = np.arange(0, 360, pole_grid_step)
    if pole_betas is None:
        pole_betas = np.arange(-80, 81, pole_grid_step)

    # ---- 4. Grid search ---------------------------------------------------
    best_result = None
    best_chi_sq = np.inf
    pole_grid_results: List[Tuple[float, float, float]] = []

    for lam in pole_lambdas:
        for beta in pole_betas:
            try:
                # --- 4a. Initial convex inversion at this pole ---
                result = convex_inversion(
                    jd_clean, mags_clean, weighted_errs,
                    sun_clean, obs_clean,
                    initial_period=period,
                    initial_lambda=float(lam),
                    initial_beta=float(beta),
                    subdivisions=subdivisions,
                    lambda_smooth=lambda_smooth,
                    lambda_area=lambda_area,
                    c_L=c_L,
                    max_iterations=max_iterations,
                    verbose=False,
                )

                # --- 4b. Iterative offset refinement -----------------------
                if apply_offsets and len(np.unique(app_ids)) > 1:
                    for _ in range(n_offset_iterations):
                        model_mags = compute_model_lightcurve(
                            result['radii'],
                            result['base_mesh'],
                            result['lambda'],
                            result['beta'],
                            result['period'],
                            jd_clean,
                            sun_clean,
                            obs_clean,
                            jd_clean[0],
                            c_L,
                        )
                        offsets = compute_apparition_offsets(
                            jd_clean, mags_clean, model_mags, app_ids)
                        corrected_mags = mags_clean - offsets

                        result = convex_inversion(
                            jd_clean, corrected_mags, weighted_errs,
                            sun_clean, obs_clean,
                            initial_period=result['period'],
                            initial_lambda=result['lambda'],
                            initial_beta=result['beta'],
                            subdivisions=subdivisions,
                            lambda_smooth=lambda_smooth,
                            lambda_area=lambda_area,
                            c_L=c_L,
                            max_iterations=max_iterations,
                            verbose=False,
                        )

                chi_sq = result['chi_squared']
                pole_grid_results.append((float(lam), float(beta), chi_sq))

                if verbose:
                    print(f"  pole ({lam:6.1f}, {beta:+5.1f}): "
                          f"chi2 = {chi_sq:.2f}")

                if chi_sq < best_chi_sq:
                    best_chi_sq = chi_sq
                    best_result = result

            except Exception as exc:
                pole_grid_results.append((float(lam), float(beta), np.inf))
                if verbose:
                    print(f"  pole ({lam:6.1f}, {beta:+5.1f}): FAILED -- {exc}")
                continue

    # ---- 5. Fallback if nothing converged ---------------------------------
    if best_result is None:
        if verbose:
            print("[sparse_inversion] All grid points failed; running fallback")
        best_result = convex_inversion(
            jd_clean, mags_clean, weighted_errs,
            sun_clean, obs_clean,
            initial_period=period,
            subdivisions=subdivisions,
            lambda_smooth=lambda_smooth,
            lambda_area=lambda_area,
            c_L=c_L,
            max_iterations=max_iterations,
            verbose=verbose,
        )

    # ---- 6. Final offset computation at best pole -------------------------
    final_model = compute_model_lightcurve(
        best_result['radii'],
        best_result['base_mesh'],
        best_result['lambda'],
        best_result['beta'],
        best_result['period'],
        jd_clean,
        sun_clean,
        obs_clean,
        jd_clean[0],
        c_L,
    )
    final_offsets = (compute_apparition_offsets(jd_clean, mags_clean,
                                                final_model, app_ids)
                     if apply_offsets else np.zeros(len(jd_clean)))

    # ---- 7. Assemble output -----------------------------------------------
    best_result['offsets'] = final_offsets
    best_result['pole_grid'] = pole_grid_results
    best_result['n_clipped'] = n_clipped
    return best_result


# ---------------------------------------------------------------------------
# Self-tests on synthetic sparse data
# ---------------------------------------------------------------------------

def _make_synthetic_sparse_data(
    shape_mesh,
    true_period: float,
    true_lambda: float,
    true_beta: float,
    n_apparitions: int = 4,
    points_per_apparition: int = 15,
    noise: float = 0.03,
    seed: int = 0,
) -> Dict:
    """Create a sparse dataset mimicking survey-cadence photometry.

    Returns dict with 'jd', 'mag', 'mag_err', 'apparition', 'sun_dirs',
    'obs_dirs' arrays.
    """
    rng = np.random.RandomState(seed)
    lc = generate_multi_apparition_lightcurves(
        shape_mesh,
        spin_lambda=true_lambda,
        spin_beta=true_beta,
        period_hours=true_period,
        n_apparitions=n_apparitions,
        points_per_apparition=points_per_apparition,
        noise_mag=noise,
        seed=seed,
    )

    n_pts = len(lc['jd'])
    sun_dirs = np.zeros((n_pts, 3))
    obs_dirs = np.zeros((n_pts, 3))
    for i in range(n_pts):
        app = lc['apparition'][i]
        sun_lon = 180.0 * app / max(n_apparitions, 1)
        obs_lon = sun_lon + 10.0 + rng.uniform(-5, 5)
        obs_lat = -15.0 + app * 15.0 + rng.uniform(-5, 5)
        sun_dirs[i] = ecliptic_to_cartesian(sun_lon, 0)
        obs_dirs[i] = ecliptic_to_cartesian(obs_lon, obs_lat)

    # Add per-apparition zero-point offsets to simulate calibration drift
    for app_id in np.unique(lc['apparition']):
        sel = lc['apparition'] == app_id
        lc['mag'][sel] += rng.uniform(-0.1, 0.1)

    # Inject a few outliers
    n_outliers = max(1, int(0.05 * n_pts))
    outlier_idx = rng.choice(n_pts, n_outliers, replace=False)
    lc['mag'][outlier_idx] += rng.choice([-1, 1], n_outliers) * rng.uniform(0.5, 1.5, n_outliers)

    return {
        'jd': lc['jd'],
        'mag': lc['mag'],
        'mag_err': lc['mag_err'],
        'apparition': lc['apparition'],
        'sun_dirs': sun_dirs,
        'obs_dirs': obs_dirs,
    }


def run_tests():
    """Run self-tests on synthetic sparse data for two asteroids.

    Uses a signal-based 5-minute timeout so the test suite cannot hang.
    """
    import trimesh

    # ---- Timeout handler --------------------------------------------------
    class _Timeout(Exception):
        pass

    def _alarm_handler(signum, frame):
        raise _Timeout("Test suite exceeded 5-minute time limit")

    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(300)  # 5 minutes

    try:
        print("=" * 60)
        print("Sparse-Data Inversion Tests (Durech et al. 2010)")
        print("=" * 60)
        np.random.seed(42)
        all_passed = True

        # ================================================================
        # Asteroid 1: elongated ellipsoid (Eros-like, a:b:c ~ 2:1:0.8)
        # ================================================================
        print("\n--- Asteroid 1: Eros-like elongated ellipsoid ---")
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        verts = sphere.vertices.copy()
        verts[:, 0] *= 2.0
        verts[:, 2] *= 0.8
        eros_mesh = trimesh.Trimesh(vertices=verts, faces=sphere.faces,
                                     process=False)

        true_period_1 = 5.27   # hours
        true_lam_1 = 15.0      # degrees
        true_beta_1 = 30.0     # degrees

        data1 = _make_synthetic_sparse_data(
            eros_mesh, true_period_1, true_lam_1, true_beta_1,
            n_apparitions=4, points_per_apparition=20, noise=0.03, seed=101)

        print(f"  Data: {len(data1['jd'])} points, "
              f"{len(np.unique(data1['apparition']))} apparitions")

        # Use a very small pole grid (just a few directions near truth +
        # a couple far away) to keep the test fast.
        test_lambdas_1 = np.array([0.0, 15.0, 180.0])
        test_betas_1 = np.array([-30.0, 30.0, 60.0])

        t0 = time.time()
        result1 = sparse_inversion(
            data1['jd'], data1['mag'], data1['mag_err'],
            data1['sun_dirs'], data1['obs_dirs'],
            period=true_period_1,
            apparition_ids=data1['apparition'],
            pole_lambdas=test_lambdas_1,
            pole_betas=test_betas_1,
            subdivisions=1,
            lambda_smooth=0.5,
            lambda_area=0.05,
            max_iterations=60,
            verbose=True,
        )
        elapsed1 = time.time() - t0

        print(f"\n  Best pole: lam={result1['lambda']:.1f}, "
              f"beta={result1['beta']:.1f}")
        print(f"  Recovered period: {result1['period']:.4f} h "
              f"(true={true_period_1})")
        print(f"  Chi-squared: {result1['chi_squared']:.2f}, "
              f"reduced: {result1['reduced_chi_sq']:.4f}")
        print(f"  Outliers clipped: {result1['n_clipped']}")
        print(f"  Grid points evaluated: {len(result1['pole_grid'])}")
        print(f"  Elapsed: {elapsed1:.1f}s")

        # Basic sanity checks
        assert result1['mesh'] is not None, "Mesh should be returned"
        assert result1['chi_squared'] < np.inf, "Chi-squared should be finite"
        assert result1['period'] > 0, "Period must be positive"
        assert len(result1['pole_grid']) == len(test_lambdas_1) * len(test_betas_1)
        print("  [PASS] Asteroid 1 inversion completed successfully")

        # ================================================================
        # Asteroid 2: oblate spheroid (Vesta-like, a:b:c ~ 1:1:0.7)
        # ================================================================
        print("\n--- Asteroid 2: Vesta-like oblate spheroid ---")
        sphere2 = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        verts2 = sphere2.vertices.copy()
        verts2[:, 2] *= 0.7
        vesta_mesh = trimesh.Trimesh(vertices=verts2, faces=sphere2.faces,
                                      process=False)

        true_period_2 = 5.342   # hours
        true_lam_2 = 300.0
        true_beta_2 = 60.0

        data2 = _make_synthetic_sparse_data(
            vesta_mesh, true_period_2, true_lam_2, true_beta_2,
            n_apparitions=3, points_per_apparition=25, noise=0.02, seed=202)

        print(f"  Data: {len(data2['jd'])} points, "
              f"{len(np.unique(data2['apparition']))} apparitions")

        test_lambdas_2 = np.array([120.0, 300.0])
        test_betas_2 = np.array([0.0, 60.0])

        t0 = time.time()
        result2 = sparse_inversion(
            data2['jd'], data2['mag'], data2['mag_err'],
            data2['sun_dirs'], data2['obs_dirs'],
            period=true_period_2,
            apparition_ids=data2['apparition'],
            pole_lambdas=test_lambdas_2,
            pole_betas=test_betas_2,
            subdivisions=1,
            lambda_smooth=0.5,
            lambda_area=0.05,
            max_iterations=60,
            verbose=True,
        )
        elapsed2 = time.time() - t0

        print(f"\n  Best pole: lam={result2['lambda']:.1f}, "
              f"beta={result2['beta']:.1f}")
        print(f"  Recovered period: {result2['period']:.4f} h "
              f"(true={true_period_2})")
        print(f"  Chi-squared: {result2['chi_squared']:.2f}, "
              f"reduced: {result2['reduced_chi_sq']:.4f}")
        print(f"  Outliers clipped: {result2['n_clipped']}")
        print(f"  Grid points evaluated: {len(result2['pole_grid'])}")
        print(f"  Elapsed: {elapsed2:.1f}s")

        assert result2['mesh'] is not None
        assert result2['chi_squared'] < np.inf
        assert result2['period'] > 0
        assert len(result2['pole_grid']) == len(test_lambdas_2) * len(test_betas_2)
        print("  [PASS] Asteroid 2 inversion completed successfully")

        # ================================================================
        # Test: sigma_clip_outliers standalone
        # ================================================================
        print("\n--- Test: sigma_clip_outliers ---")
        rng = np.random.RandomState(99)
        n_test = 200
        jd_t = np.linspace(2459000, 2459100, n_test)
        mags_t = 15.0 + 0.3 * np.sin(2 * np.pi * jd_t / 10.0) + rng.normal(0, 0.02, n_test)
        errs_t = np.full(n_test, 0.02)
        # Inject 10 strong outliers
        idx_out = rng.choice(n_test, 10, replace=False)
        mags_t[idx_out] += rng.choice([-1, 1], 10) * 2.0

        jd_c, mags_c, errs_c = sigma_clip_outliers(jd_t, mags_t, errs_t, sigma=3.0)
        n_removed = n_test - len(jd_c)
        print(f"  Injected 10 outliers, removed {n_removed}")
        assert n_removed >= 8, f"Expected >= 8 outliers removed, got {n_removed}"
        assert n_removed <= 20, f"Too many points removed: {n_removed}"
        print(f"  [PASS] sigma_clip_outliers works correctly")

        # ================================================================
        # Test: compute_apparition_offsets standalone
        # ================================================================
        print("\n--- Test: compute_apparition_offsets ---")
        n_off = 60
        app_ids_t = np.repeat([0, 1, 2], 20)
        model_m = np.ones(n_off) * 14.0
        obs_m = model_m.copy()
        # Apparition 0: offset +0.3, Apparition 1: offset -0.2, Apparition 2: offset +0.5
        obs_m[app_ids_t == 0] += 0.3
        obs_m[app_ids_t == 1] -= 0.2
        obs_m[app_ids_t == 2] += 0.5
        jd_off = np.arange(n_off, dtype=float)

        offsets = compute_apparition_offsets(jd_off, obs_m, model_m, app_ids_t)
        assert np.allclose(offsets[app_ids_t == 0], 0.3, atol=1e-10)
        assert np.allclose(offsets[app_ids_t == 1], -0.2, atol=1e-10)
        assert np.allclose(offsets[app_ids_t == 2], 0.5, atol=1e-10)
        print("  [PASS] compute_apparition_offsets produces correct per-apparition offsets")

        # ================================================================
        # Test: mixed dense + sparse weighting
        # ================================================================
        print("\n--- Test: mixed dense+sparse weighting ---")
        # Merge asteroid-1 data as "sparse" with a small dense block
        dense_jd = data1['jd'][:20]
        dense_mags = data1['mag'][:20]
        dense_errs = data1['mag_err'][:20]
        sparse_jd = data1['jd'][20:]
        sparse_mags = data1['mag'][20:]
        sparse_errs = data1['mag_err'][20:]

        all_jd = np.concatenate([dense_jd, sparse_jd])
        all_mags = np.concatenate([dense_mags, sparse_mags])
        all_errs = np.concatenate([dense_errs, sparse_errs])
        all_sun = np.vstack([data1['sun_dirs'][:20], data1['sun_dirs'][20:]])
        all_obs = np.vstack([data1['obs_dirs'][:20], data1['obs_dirs'][20:]])
        all_app = np.concatenate([data1['apparition'][:20], data1['apparition'][20:]])
        is_dense_arr = np.zeros(len(all_jd), dtype=bool)
        is_dense_arr[:20] = True

        result_mixed = sparse_inversion(
            all_jd, all_mags, all_errs, all_sun, all_obs,
            period=true_period_1,
            apparition_ids=all_app,
            pole_lambdas=np.array([15.0]),
            pole_betas=np.array([30.0]),
            sparse_weight=1.0,
            dense_weight=2.0,
            is_dense=is_dense_arr,
            subdivisions=1,
            max_iterations=40,
            verbose=False,
        )
        assert result_mixed['chi_squared'] < np.inf
        print(f"  Mixed inversion chi2={result_mixed['chi_squared']:.2f}")
        print("  [PASS] Mixed dense+sparse weighting runs correctly")

        # ================================================================
        # Summary
        # ================================================================
        signal.alarm(0)
        print(f"\n{'=' * 60}")
        if all_passed:
            print("All sparse-data inversion tests PASSED")
        else:
            print("Some tests FAILED -- see output above")
        print(f"{'=' * 60}")
        return all_passed

    except _Timeout:
        signal.alarm(0)
        print("\n[TIMEOUT] Test suite exceeded 5-minute time limit")
        return False


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
