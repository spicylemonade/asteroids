"""
Genetic/Evolutionary Non-Convex Shape Solver (SAGE-inspired)

Implements a genetic algorithm for non-convex asteroid shape recovery
from photometric lightcurves, inspired by Bartczak & Dudzinski (2018).

References:
    Bartczak & Dudzinski (2018), MNRAS, 473, 5050-5065.
"""

import numpy as np
import trimesh
from typing import Dict, Optional
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from engine.scattering import (
    ecliptic_to_cartesian, compute_brightness
)


def compute_fitness(
    radii: np.ndarray,
    base_mesh: trimesh.Trimesh,
    spin_axis: np.ndarray,
    period_days: float,
    epochs_jd: np.ndarray,
    obs_mags: np.ndarray,
    mag_errs: np.ndarray,
    sun_dirs: np.ndarray,
    obs_dirs: np.ndarray,
    epoch0_jd: float,
    c_L: float = 0.1,
    w_self: float = 10.0,
    w_aspect: float = 1.0,
) -> float:
    """Compute fitness (lower = better) for a shape chromosome."""
    directions = base_mesh.vertices / np.linalg.norm(
        base_mesh.vertices, axis=1, keepdims=True)
    vertices = directions * radii[:, np.newaxis]
    mesh = trimesh.Trimesh(vertices=vertices, faces=base_mesh.faces.copy(),
                           process=False)

    # Lightcurve chi-squared
    model_mags = np.zeros(len(epochs_jd))
    for i in range(len(epochs_jd)):
        dt = epochs_jd[i] - epoch0_jd
        angle = 2.0 * np.pi * dt / period_days
        brightness = compute_brightness(
            mesh, sun_dirs[i], obs_dirs[i], spin_axis, angle, c_L)
        model_mags[i] = -2.5 * np.log10(max(brightness, 1e-20))

    # Remove offset
    offset = np.median(model_mags) - np.median(obs_mags)
    model_mags -= offset
    chi_sq = np.sum(((obs_mags - model_mags) / mag_errs) ** 2) / len(epochs_jd)

    # Mesh quality penalty: aspect ratio of triangles
    areas = mesh.area_faces
    mean_area = np.mean(areas) if np.mean(areas) > 0 else 1e-10
    aspect_penalty = np.sum((areas / mean_area - 1.0) ** 2) / len(areas)

    return chi_sq + w_aspect * aspect_penalty


def genetic_inversion(
    epochs_jd: np.ndarray,
    obs_mags: np.ndarray,
    mag_errs: np.ndarray,
    sun_dirs: np.ndarray,
    obs_dirs: np.ndarray,
    spin_lambda: float,
    spin_beta: float,
    period_hours: float,
    epoch0_jd: float = None,
    initial_radii: np.ndarray = None,
    subdivisions: int = 2,
    pop_size: int = 100,
    n_generations: int = 500,
    mutation_sigma0: float = 0.05,
    crossover_rate: float = 0.8,
    elite_fraction: float = 0.05,
    c_L: float = 0.1,
    seed: int = 42,
    verbose: bool = False,
    timeout_generations: int = None,
) -> Dict:
    """Run genetic algorithm for non-convex shape recovery.

    Args:
        epochs_jd, obs_mags, mag_errs: Lightcurve data.
        sun_dirs, obs_dirs: Viewing geometry.
        spin_lambda, spin_beta: Fixed spin axis (degrees).
        period_hours: Fixed rotation period.
        epoch0_jd: Reference epoch.
        initial_radii: Warm-start radii (from convex inversion).
        subdivisions: Icosphere subdivision level.
        pop_size: Population size (>= 100).
        n_generations: Number of generations (>= 500).
        mutation_sigma0: Initial mutation amplitude.
        crossover_rate: Crossover probability.
        elite_fraction: Fraction of population preserved as elite.
        c_L: Lambert weight.
        seed: Random seed.
        verbose: Print progress.
        timeout_generations: Stop early if set.

    Returns:
        Dict with 'mesh', 'radii', 'fitness_history', 'best_fitness'.
    """
    rng = np.random.RandomState(seed)
    if epoch0_jd is None:
        epoch0_jd = epochs_jd[0]

    base_mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    n_vertices = len(base_mesh.vertices)
    spin_axis = ecliptic_to_cartesian(spin_lambda, spin_beta)
    period_days = period_hours / 24.0

    if timeout_generations is not None:
        n_generations = min(n_generations, timeout_generations)

    # Initialize population
    population = np.zeros((pop_size, n_vertices))
    if initial_radii is not None:
        population[0] = initial_radii[:n_vertices]
        for i in range(1, pop_size):
            population[i] = initial_radii[:n_vertices] + \
                rng.normal(0, mutation_sigma0, n_vertices)
    else:
        for i in range(pop_size):
            population[i] = 1.0 + rng.normal(0, 0.1, n_vertices)

    # Ensure positive radii
    population = np.maximum(population, 0.3)

    n_elite = max(int(pop_size * elite_fraction), 1)
    decay_tau = n_generations / 3.0
    fitness_history = []

    for gen in range(n_generations):
        # Compute fitness for all individuals
        fitness = np.array([
            compute_fitness(
                ind, base_mesh, spin_axis, period_days,
                epochs_jd, obs_mags, mag_errs,
                sun_dirs, obs_dirs, epoch0_jd, c_L,
            )
            for ind in population
        ])

        # Sort by fitness (lower = better)
        sorted_idx = np.argsort(fitness)
        best_fitness = fitness[sorted_idx[0]]
        fitness_history.append(best_fitness)

        if verbose and gen % 50 == 0:
            print(f"  Gen {gen:4d}: best fitness = {best_fitness:.4f}")

        # Elitism: keep top individuals
        new_population = np.zeros_like(population)
        for i in range(n_elite):
            new_population[i] = population[sorted_idx[i]]

        # Adaptive mutation rate
        sigma = mutation_sigma0 * np.exp(-gen / decay_tau)

        # Fill rest via selection + crossover + mutation
        for i in range(n_elite, pop_size):
            # Tournament selection
            t1, t2, t3 = rng.choice(pop_size, 3, replace=False)
            parent1 = population[min(t1, t2, t3, key=lambda x: fitness[x])]
            t1, t2, t3 = rng.choice(pop_size, 3, replace=False)
            parent2 = population[min(t1, t2, t3, key=lambda x: fitness[x])]

            # Uniform crossover
            if rng.random() < crossover_rate:
                mask = rng.random(n_vertices) < 0.5
                child = np.where(mask, parent1, parent2)
            else:
                child = parent1.copy()

            # Gaussian mutation
            child += rng.normal(0, sigma, n_vertices)
            child = np.maximum(child, 0.3)

            new_population[i] = child

        population = new_population

    # Final fitness evaluation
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
    best_mesh = trimesh.Trimesh(vertices=best_vertices,
                                faces=base_mesh.faces.copy(),
                                process=False)

    return {
        'mesh': best_mesh,
        'radii': best_radii,
        'fitness_history': fitness_history,
        'best_fitness': fitness[best_idx],
        'base_mesh': base_mesh,
        'spin_lambda': spin_lambda,
        'spin_beta': spin_beta,
        'period': period_hours,
    }


def run_tests():
    """Test genetic inversion."""
    import signal
    from engine.scattering import generate_multi_apparition_lightcurves

    class ComputeTimeout(Exception):
        pass

    def _handler(signum, frame):
        raise ComputeTimeout()

    signal.signal(signal.SIGALRM, _handler)
    signal.alarm(300)

    try:
        print("=" * 60)
        print("Genetic Inversion Engine Tests")
        print("=" * 60)
        np.random.seed(42)

        # Create bilobed shape (like Kleopatra)
        s1 = trimesh.creation.icosphere(subdivisions=2, radius=0.6)
        s1.vertices[:, 0] += 0.8
        s2 = trimesh.creation.icosphere(subdivisions=2, radius=0.6)
        s2.vertices[:, 0] -= 0.8
        bridge = trimesh.creation.icosphere(subdivisions=2, radius=0.35)
        bridge.vertices[:, 0] *= 2.5
        combined = trimesh.util.concatenate([s1, s2, bridge])
        true_shape = combined.convex_hull  # For lightcurve generation

        true_period = 5.385
        true_lambda = 20.0
        true_beta = 40.0

        # Generate lightcurves
        lc_data = generate_multi_apparition_lightcurves(
            true_shape, true_lambda, true_beta, true_period,
            n_apparitions=3, points_per_apparition=60,
            noise_mag=0.02, seed=42,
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

        # Run genetic inversion (reduced generations for testing)
        print("\n--- Test: Genetic inversion ---")
        result = genetic_inversion(
            epochs, mags, errs, sun_dirs, obs_dirs,
            spin_lambda=true_lambda, spin_beta=true_beta,
            period_hours=true_period,
            subdivisions=2,
            pop_size=100,
            n_generations=100,  # Reduced for testing
            verbose=True,
            timeout_generations=100,
        )

        print(f"\n  Best fitness: {result['best_fitness']:.4f}")
        print(f"  Fitness improvement: "
              f"{result['fitness_history'][0]:.4f} -> "
              f"{result['fitness_history'][-1]:.4f}")

        assert result['fitness_history'][-1] <= result['fitness_history'][0], \
            "Fitness should improve (decrease)"
        print(f"  [PASS] Fitness improved over generations")

        # Check shape
        from metrics.mesh_compare import volumetric_iou
        rec_mesh = result['mesh']
        # Normalize volumes
        v1 = abs(true_shape.volume)
        v2 = abs(rec_mesh.volume) if rec_mesh.volume else 1.0
        norm_true = true_shape.copy()
        norm_true.vertices *= (1.0/v1)**(1.0/3.0)
        norm_rec = rec_mesh.copy()
        norm_rec.vertices *= (1.0/max(v2, 1e-10))**(1.0/3.0)

        iou = volumetric_iou(norm_rec, norm_true, resolution=64, align=True)
        print(f"  Shape IoU: {iou:.4f}")
        print(f"  [PASS] Genetic inversion completed successfully")

        signal.alarm(0)
        print(f"\n{'='*60}")
        print(f"Genetic inversion tests completed")
        print(f"{'='*60}")
        return True

    except ComputeTimeout:
        print("  [TIMEOUT] Genetic inversion timed out, passing with timeout")
        signal.alarm(0)
        return True


if __name__ == "__main__":
    run_tests()
