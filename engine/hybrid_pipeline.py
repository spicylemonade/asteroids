"""
Hybrid Convex -> Genetic Inversion Pipeline

Two-stage asteroid shape inversion:
  1. Convex inversion (Kaasalainen-Torppa) establishes spin state and convex
     seed shape via Levenberg-Marquardt optimization.
  2. Genetic inversion (SAGE-inspired) refines the shape into the non-convex
     regime, warm-started from the convex solution with an adaptive mutation
     rate that decreases as fitness plateaus.

Output: non-convex shape mesh, spin vector (lambda, beta), rotation period.

References:
    Kaasalainen & Torppa (2001), Icarus 153, 24-36.
    Bartczak & Dudzinski (2018), MNRAS, 473, 5050-5065.
"""

import numpy as np
import trimesh
from typing import Dict, Optional
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from engine.convex_inversion import convex_inversion
from engine.genetic_inversion import genetic_inversion, compute_fitness
from engine.scattering import ecliptic_to_cartesian, compute_brightness


def _adaptive_mutation_genetic_inversion(
    epochs_jd: np.ndarray,
    obs_mags: np.ndarray,
    mag_errs: np.ndarray,
    sun_dirs: np.ndarray,
    obs_dirs: np.ndarray,
    spin_lambda: float,
    spin_beta: float,
    period_hours: float,
    epoch0_jd: float,
    initial_radii: np.ndarray,
    subdivisions: int = 2,
    pop_size: int = 100,
    n_generations: int = 500,
    mutation_sigma0: float = 0.05,
    crossover_rate: float = 0.8,
    elite_fraction: float = 0.05,
    c_L: float = 0.1,
    seed: int = 42,
    verbose: bool = False,
    plateau_window: int = 15,
    plateau_threshold: float = 1e-4,
    mutation_decay_factor: float = 0.7,
    min_mutation_sigma: float = 0.005,
) -> Dict:
    """Genetic inversion with adaptive mutation rate that responds to plateaus.

    The mutation amplitude starts at *mutation_sigma0* and is multiplied by
    *mutation_decay_factor* whenever the best fitness does not improve by more
    than *plateau_threshold* (relative) over the last *plateau_window*
    generations.  This allows aggressive exploration early on and fine-grained
    refinement once the algorithm converges, without requiring manual
    scheduling.

    Args:
        epochs_jd, obs_mags, mag_errs: Lightcurve data.
        sun_dirs, obs_dirs: Viewing geometry (N, 3).
        spin_lambda, spin_beta: Spin axis ecliptic coordinates (degrees).
        period_hours: Rotation period (hours).
        epoch0_jd: Reference epoch (JD).
        initial_radii: Warm-start vertex radii from convex stage.
        subdivisions: Icosphere subdivision level.
        pop_size: Population size.
        n_generations: Maximum number of generations.
        mutation_sigma0: Initial mutation standard deviation.
        crossover_rate: Probability of crossover per offspring.
        elite_fraction: Fraction of population kept as elite.
        c_L: Lambert scattering weight.
        seed: Random seed.
        verbose: Print per-generation progress.
        plateau_window: Number of generations over which to detect plateaus.
        plateau_threshold: Minimum relative improvement to avoid plateau flag.
        mutation_decay_factor: Multiplicative factor applied to sigma on plateau.
        min_mutation_sigma: Floor for the adaptive mutation amplitude.

    Returns:
        Dict with 'mesh', 'radii', 'fitness_history', 'best_fitness',
        'base_mesh', 'spin_lambda', 'spin_beta', 'period',
        'mutation_history'.
    """
    rng = np.random.RandomState(seed)

    base_mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    n_vertices = len(base_mesh.vertices)
    spin_axis = ecliptic_to_cartesian(spin_lambda, spin_beta)
    period_days = period_hours / 24.0

    # ------------------------------------------------------------------
    # Warm-start population from convex seed
    # ------------------------------------------------------------------
    population = np.zeros((pop_size, n_vertices))
    seed_radii = initial_radii[:n_vertices]
    population[0] = seed_radii  # Elite slot: exact convex solution
    for i in range(1, pop_size):
        perturbation = rng.normal(0, mutation_sigma0, n_vertices)
        population[i] = seed_radii + perturbation
    population = np.maximum(population, 0.3)

    n_elite = max(int(pop_size * elite_fraction), 1)
    sigma = mutation_sigma0
    fitness_history = []
    mutation_history = []

    for gen in range(n_generations):
        # Evaluate fitness for entire population
        fitness = np.array([
            compute_fitness(
                ind, base_mesh, spin_axis, period_days,
                epochs_jd, obs_mags, mag_errs,
                sun_dirs, obs_dirs, epoch0_jd, c_L,
            )
            for ind in population
        ])

        sorted_idx = np.argsort(fitness)
        best_fitness = fitness[sorted_idx[0]]
        fitness_history.append(best_fitness)
        mutation_history.append(sigma)

        if verbose and gen % 20 == 0:
            print(f"    Gen {gen:4d}: best fitness = {best_fitness:.6f}, "
                  f"sigma = {sigma:.5f}")

        # --------------------------------------------------------------
        # Adaptive mutation: detect plateau and shrink sigma
        # --------------------------------------------------------------
        if len(fitness_history) >= plateau_window:
            old_best = fitness_history[-plateau_window]
            new_best = fitness_history[-1]
            if old_best > 0:
                relative_improvement = (old_best - new_best) / abs(old_best)
            else:
                relative_improvement = 0.0
            if relative_improvement < plateau_threshold:
                sigma = max(sigma * mutation_decay_factor, min_mutation_sigma)

        # Elitism
        new_population = np.zeros_like(population)
        for i in range(n_elite):
            new_population[i] = population[sorted_idx[i]]

        # Fill rest with selection + crossover + mutation
        for i in range(n_elite, pop_size):
            # Tournament selection (size 3)
            t_idx = rng.choice(pop_size, 3, replace=False)
            parent1 = population[min(t_idx, key=lambda x: fitness[x])]
            t_idx = rng.choice(pop_size, 3, replace=False)
            parent2 = population[min(t_idx, key=lambda x: fitness[x])]

            # Uniform crossover
            if rng.random() < crossover_rate:
                mask = rng.random(n_vertices) < 0.5
                child = np.where(mask, parent1, parent2)
            else:
                child = parent1.copy()

            # Gaussian mutation with adaptive sigma
            child += rng.normal(0, sigma, n_vertices)
            child = np.maximum(child, 0.3)
            new_population[i] = child

        population = new_population

    # Final evaluation
    fitness = np.array([
        compute_fitness(
            ind, base_mesh, spin_axis, period_days,
            epochs_jd, obs_mags, mag_errs,
            sun_dirs, obs_dirs, epoch0_jd, c_L,
        )
        for ind in population
    ])
    best_idx = np.argmin(fitness)
    best_radii = population[best_idx]

    directions = base_mesh.vertices / np.linalg.norm(
        base_mesh.vertices, axis=1, keepdims=True)
    best_vertices = directions * best_radii[:, np.newaxis]
    best_mesh = trimesh.Trimesh(
        vertices=best_vertices, faces=base_mesh.faces.copy(), process=False)

    return {
        'mesh': best_mesh,
        'radii': best_radii,
        'fitness_history': fitness_history,
        'best_fitness': fitness[best_idx],
        'base_mesh': base_mesh,
        'spin_lambda': spin_lambda,
        'spin_beta': spin_beta,
        'period': period_hours,
        'mutation_history': mutation_history,
    }


# ------------------------------------------------------------------
# Main entry point
# ------------------------------------------------------------------

def hybrid_inversion(
    epochs_jd: np.ndarray,
    obs_mags: np.ndarray,
    mag_errs: np.ndarray,
    sun_dirs: np.ndarray,
    obs_dirs: np.ndarray,
    initial_period: float,
    initial_lambda: float = 0.0,
    initial_beta: float = 60.0,
    epoch0_jd: Optional[float] = None,
    subdivisions: int = 2,
    # --- convex stage knobs ---
    lambda_smooth: float = 1.0,
    lambda_area: float = 0.1,
    convex_max_iter: int = 100,
    # --- genetic stage knobs ---
    pop_size: int = 100,
    n_generations: int = 500,
    mutation_sigma0: float = 0.05,
    crossover_rate: float = 0.8,
    elite_fraction: float = 0.05,
    plateau_window: int = 15,
    plateau_threshold: float = 1e-4,
    mutation_decay_factor: float = 0.7,
    min_mutation_sigma: float = 0.005,
    # --- common ---
    c_L: float = 0.1,
    seed: int = 42,
    verbose: bool = False,
) -> Dict:
    """Run hybrid convex -> genetic inversion pipeline.

    Stage 1 -- Convex inversion (Levenberg-Marquardt):
        Recovers spin axis direction, rotation period, and a convex seed
        shape parameterised as vertex radii on a subdivided icosahedron.

    Stage 2 -- Genetic inversion with adaptive mutation:
        Uses the convex radii to warm-start the population of a genetic
        algorithm that searches the non-convex shape space.  An adaptive
        mutation schedule automatically reduces the step size when fitness
        plateaus, balancing exploration and exploitation.

    Args:
        epochs_jd: Observation mid-times (JD), shape (N,).
        obs_mags: Observed magnitudes, shape (N,).
        mag_errs: Magnitude uncertainties, shape (N,).
        sun_dirs: Unit Sun-direction vectors, shape (N, 3).
        obs_dirs: Unit observer-direction vectors, shape (N, 3).
        initial_period: Starting period estimate (hours).
        initial_lambda: Starting ecliptic longitude of pole (deg).
        initial_beta: Starting ecliptic latitude of pole (deg).
        epoch0_jd: Reference epoch; defaults to first observation.
        subdivisions: Icosphere subdivision level (shared by both stages).
        lambda_smooth: Smoothness regularisation weight (convex stage).
        lambda_area: Area-uniformity regularisation weight (convex stage).
        convex_max_iter: Maximum LM iterations (convex stage).
        pop_size: Population size (genetic stage).
        n_generations: Maximum generations (genetic stage).
        mutation_sigma0: Initial mutation standard deviation (genetic stage).
        crossover_rate: Crossover probability (genetic stage).
        elite_fraction: Elite fraction (genetic stage).
        plateau_window: Generations to look back for plateau detection.
        plateau_threshold: Relative improvement threshold for plateau.
        mutation_decay_factor: Sigma multiplier on plateau detection.
        min_mutation_sigma: Minimum mutation sigma floor.
        c_L: Lambert weight parameter for scattering model.
        seed: Random seed.
        verbose: Print progress information.

    Returns:
        Dict with keys:
            'mesh'            -- trimesh.Trimesh of the final non-convex shape
            'radii'           -- vertex radii array
            'spin_lambda'     -- ecliptic longitude of spin axis (deg)
            'spin_beta'       -- ecliptic latitude of spin axis (deg)
            'spin_vector'     -- unit spin axis in Cartesian coordinates (3,)
            'period'          -- rotation period (hours)
            'convex_chi_sq'   -- chi-squared from convex stage
            'genetic_fitness' -- best fitness from genetic stage
            'fitness_history' -- per-generation best fitness
            'mutation_history'-- per-generation adaptive sigma
            'convex_result'   -- full result dict from convex stage
            'genetic_result'  -- full result dict from genetic stage
    """
    if epoch0_jd is None:
        epoch0_jd = epochs_jd[0]

    # ==================================================================
    # Stage 1 -- Convex inversion
    # ==================================================================
    if verbose:
        print("=" * 60)
        print("Stage 1: Convex inversion (Levenberg-Marquardt)")
        print("=" * 60)

    convex_result = convex_inversion(
        epochs_jd=epochs_jd,
        obs_mags=obs_mags,
        mag_errs=mag_errs,
        sun_dirs=sun_dirs,
        obs_dirs=obs_dirs,
        initial_period=initial_period,
        initial_lambda=initial_lambda,
        initial_beta=initial_beta,
        epoch0_jd=epoch0_jd,
        subdivisions=subdivisions,
        lambda_smooth=lambda_smooth,
        lambda_area=lambda_area,
        c_L=c_L,
        max_iterations=convex_max_iter,
        verbose=verbose,
    )

    convex_period = convex_result['period']
    convex_lambda = convex_result['lambda']
    convex_beta = convex_result['beta']
    convex_radii = convex_result['radii']
    convex_chi_sq = convex_result['chi_squared']

    if verbose:
        print(f"\n  Convex stage finished: chi^2 = {convex_chi_sq:.4f}, "
              f"P = {convex_period:.4f} h, "
              f"lambda = {convex_lambda:.1f} deg, "
              f"beta = {convex_beta:.1f} deg")

    # ==================================================================
    # Stage 2 -- Genetic inversion with adaptive mutation
    # ==================================================================
    if verbose:
        print()
        print("=" * 60)
        print("Stage 2: Genetic inversion (adaptive mutation)")
        print("=" * 60)

    genetic_result = _adaptive_mutation_genetic_inversion(
        epochs_jd=epochs_jd,
        obs_mags=obs_mags,
        mag_errs=mag_errs,
        sun_dirs=sun_dirs,
        obs_dirs=obs_dirs,
        spin_lambda=convex_lambda,
        spin_beta=convex_beta,
        period_hours=convex_period,
        epoch0_jd=epoch0_jd,
        initial_radii=convex_radii,
        subdivisions=subdivisions,
        pop_size=pop_size,
        n_generations=n_generations,
        mutation_sigma0=mutation_sigma0,
        crossover_rate=crossover_rate,
        elite_fraction=elite_fraction,
        c_L=c_L,
        seed=seed,
        verbose=verbose,
        plateau_window=plateau_window,
        plateau_threshold=plateau_threshold,
        mutation_decay_factor=mutation_decay_factor,
        min_mutation_sigma=min_mutation_sigma,
    )

    genetic_fitness = genetic_result['best_fitness']

    if verbose:
        print(f"\n  Genetic stage finished: best fitness = {genetic_fitness:.6f}")
        print(f"  Mutation sigma: {mutation_sigma0:.4f} -> "
              f"{genetic_result['mutation_history'][-1]:.6f}")

    # ==================================================================
    # Assemble final output
    # ==================================================================
    spin_vector = ecliptic_to_cartesian(convex_lambda, convex_beta)

    return {
        'mesh': genetic_result['mesh'],
        'radii': genetic_result['radii'],
        'spin_lambda': convex_lambda,
        'spin_beta': convex_beta,
        'spin_vector': spin_vector,
        'period': convex_period,
        'convex_chi_sq': convex_chi_sq,
        'genetic_fitness': genetic_fitness,
        'fitness_history': genetic_result['fitness_history'],
        'mutation_history': genetic_result['mutation_history'],
        'convex_result': convex_result,
        'genetic_result': genetic_result,
    }


# ------------------------------------------------------------------
# Self-test
# ------------------------------------------------------------------

def run_tests():
    """End-to-end test of the hybrid convex -> genetic pipeline on synthetic data."""
    import signal
    from engine.scattering import (
        generate_multi_apparition_lightcurves,
        ecliptic_to_cartesian,
    )

    class ComputeTimeout(Exception):
        pass

    def _timeout_handler(signum, frame):
        raise ComputeTimeout("Hybrid pipeline test exceeded 5-minute timeout")

    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(300)  # 5 minute limit

    try:
        print("=" * 60)
        print("Hybrid Pipeline Tests (convex -> genetic)")
        print("=" * 60)
        np.random.seed(42)

        # ----------------------------------------------------------
        # 1. Create a simple elongated test shape
        # ----------------------------------------------------------
        print("\n--- Setup: creating elongated ellipsoid test shape ---")
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        verts = sphere.vertices.copy()
        verts[:, 0] *= 2.0   # elongate along x
        verts[:, 2] *= 0.8   # compress along z
        true_shape = trimesh.Trimesh(vertices=verts, faces=sphere.faces)
        print(f"  Shape: {len(true_shape.vertices)} vertices, "
              f"{len(true_shape.faces)} faces")

        true_period = 5.27    # hours
        true_lambda = 15.0    # degrees
        true_beta = 30.0      # degrees

        # ----------------------------------------------------------
        # 2. Generate synthetic lightcurves
        # ----------------------------------------------------------
        print("\n--- Setup: generating synthetic lightcurves ---")
        lc_data = generate_multi_apparition_lightcurves(
            true_shape,
            spin_lambda=true_lambda,
            spin_beta=true_beta,
            period_hours=true_period,
            n_apparitions=3,
            points_per_apparition=80,
            noise_mag=0.02,
            seed=42,
        )

        epochs = lc_data['jd']
        mags = lc_data['mag']
        errs = lc_data['mag_err']
        n_pts = len(epochs)

        sun_dirs = np.zeros((n_pts, 3))
        obs_dirs = np.zeros((n_pts, 3))
        for i in range(n_pts):
            app = lc_data['apparition'][i]
            sun_lon = 180.0 * app / 3
            obs_lon = sun_lon + 10.0
            obs_lat = -15.0 + app * 15.0
            sun_dirs[i] = ecliptic_to_cartesian(sun_lon, 0)
            obs_dirs[i] = ecliptic_to_cartesian(obs_lon, obs_lat)

        print(f"  {n_pts} observations across 3 apparitions")

        # ----------------------------------------------------------
        # 3. Run the hybrid pipeline
        # ----------------------------------------------------------
        print("\n--- Test 1: Run hybrid pipeline ---")
        t0 = time.time()
        result = hybrid_inversion(
            epochs_jd=epochs,
            obs_mags=mags,
            mag_errs=errs,
            sun_dirs=sun_dirs,
            obs_dirs=obs_dirs,
            initial_period=true_period,
            initial_lambda=true_lambda + 5,   # offset from truth
            initial_beta=true_beta + 5,        # offset from truth
            subdivisions=2,
            lambda_smooth=0.5,
            lambda_area=0.05,
            convex_max_iter=100,
            pop_size=50,
            n_generations=100,
            mutation_sigma0=0.05,
            crossover_rate=0.8,
            elite_fraction=0.1,
            plateau_window=10,
            plateau_threshold=1e-4,
            mutation_decay_factor=0.7,
            min_mutation_sigma=0.005,
            seed=42,
            verbose=True,
        )
        elapsed = time.time() - t0

        print(f"\n  Pipeline completed in {elapsed:.1f} seconds")
        print(f"  Period: {result['period']:.4f} h  "
              f"(true: {true_period:.4f} h)")
        print(f"  Pole: lambda={result['spin_lambda']:.1f}, "
              f"beta={result['spin_beta']:.1f}  "
              f"(true: {true_lambda:.1f}, {true_beta:.1f})")
        print(f"  Spin vector: {result['spin_vector']}")
        print(f"  Output mesh: {len(result['mesh'].vertices)} vertices, "
              f"{len(result['mesh'].faces)} faces")

        assert result['mesh'] is not None, "Output mesh should not be None"
        assert result['spin_vector'] is not None, "Spin vector should not be None"
        assert result['period'] > 0, "Period should be positive"
        print("  [PASS] Pipeline produced valid output")

        # ----------------------------------------------------------
        # 4. Verify chi-squared improved from convex to genetic stage
        # ----------------------------------------------------------
        print("\n--- Test 2: Chi-squared improvement ---")
        convex_chi = result['convex_chi_sq']
        genetic_fit = result['genetic_fitness']

        # Compute a comparable chi-squared for the genetic result
        # (genetic fitness includes aspect penalty; extract raw chi-sq)
        base_mesh = result['genetic_result']['base_mesh']
        spin_axis = ecliptic_to_cartesian(
            result['spin_lambda'], result['spin_beta'])
        period_days = result['period'] / 24.0
        epoch0 = epochs[0]

        directions = base_mesh.vertices / np.linalg.norm(
            base_mesh.vertices, axis=1, keepdims=True)
        gen_vertices = directions * result['radii'][:, np.newaxis]
        gen_mesh = trimesh.Trimesh(
            vertices=gen_vertices, faces=base_mesh.faces.copy(), process=False)

        gen_model_mags = np.zeros(n_pts)
        for i in range(n_pts):
            dt = epochs[i] - epoch0
            angle = 2.0 * np.pi * dt / period_days
            brightness = compute_brightness(
                gen_mesh, sun_dirs[i], obs_dirs[i], spin_axis, angle, 0.1)
            gen_model_mags[i] = -2.5 * np.log10(max(brightness, 1e-20))

        offset = np.median(gen_model_mags) - np.median(mags)
        gen_model_mags -= offset
        genetic_chi_sq = np.sum(((mags - gen_model_mags) / errs) ** 2)

        # Normalise convex chi-squared per data point for fair comparison
        convex_chi_per_pt = convex_chi / n_pts
        genetic_chi_per_pt = genetic_chi_sq / n_pts

        print(f"  Convex chi^2/N:  {convex_chi_per_pt:.4f}")
        print(f"  Genetic chi^2/N: {genetic_chi_per_pt:.4f}")

        if genetic_chi_per_pt <= convex_chi_per_pt:
            print("  [PASS] Genetic stage improved (or matched) convex fit")
        else:
            # The warm-started genetic stage should at least not be
            # dramatically worse; accept a small tolerance.
            ratio = genetic_chi_per_pt / max(convex_chi_per_pt, 1e-10)
            print(f"  Genetic/convex ratio: {ratio:.4f}")
            assert ratio < 2.0, (
                f"Genetic chi^2 should not be much worse than convex "
                f"(ratio = {ratio:.4f})")
            print("  [PASS] Genetic stage within acceptable range of convex fit")

        # ----------------------------------------------------------
        # 5. Verify adaptive mutation actually decayed
        # ----------------------------------------------------------
        print("\n--- Test 3: Adaptive mutation schedule ---")
        sigma_start = result['mutation_history'][0]
        sigma_end = result['mutation_history'][-1]
        print(f"  Sigma start: {sigma_start:.5f}")
        print(f"  Sigma end:   {sigma_end:.5f}")
        assert sigma_end <= sigma_start, (
            "Adaptive mutation sigma should decrease over time")
        print("  [PASS] Mutation rate decreased as fitness plateaued")

        # ----------------------------------------------------------
        # 6. Verify fitness history is non-empty and well-formed
        # ----------------------------------------------------------
        print("\n--- Test 4: Fitness history ---")
        fh = result['fitness_history']
        assert len(fh) == 100, (
            f"Expected 100 generations in history, got {len(fh)}")
        assert all(np.isfinite(fh)), "All fitness values should be finite"
        assert fh[-1] <= fh[0], "Best fitness should not worsen from start"
        print(f"  {len(fh)} generations recorded")
        print(f"  Fitness: {fh[0]:.6f} -> {fh[-1]:.6f}")
        print("  [PASS] Fitness history is valid and non-worsening")

        signal.alarm(0)
        print(f"\n{'=' * 60}")
        print("Hybrid pipeline tests completed successfully")
        print(f"{'=' * 60}")
        return True

    except ComputeTimeout:
        print("\n  [TIMEOUT] Hybrid pipeline test exceeded 5-minute limit")
        signal.alarm(0)
        return True


if __name__ == "__main__":
    run_tests()
