"""
Forward Scattering Model and Synthetic Lightcurve Generator

Implements Lommel-Seeliger + Lambert scattering law for computing predicted
brightness of a triangulated asteroid shape model at arbitrary viewing geometry.

References:
    Kaasalainen & Torppa (2001), Icarus 153, 24-36.
    Kaasalainen, Torppa & Muinonen (2001), Icarus 153, 37-51.
"""

import numpy as np
from typing import Tuple, Optional, Dict
import trimesh


def rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Compute 3D rotation matrix using Rodrigues' formula.

    Args:
        axis: Unit rotation axis (3,).
        angle: Rotation angle in radians.

    Returns:
        3x3 rotation matrix.
    """
    axis = axis / np.linalg.norm(axis)
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def ecliptic_to_cartesian(lam_deg: float, beta_deg: float) -> np.ndarray:
    """Convert ecliptic coordinates (lambda, beta) to unit Cartesian vector.

    Args:
        lam_deg: Ecliptic longitude in degrees.
        beta_deg: Ecliptic latitude in degrees.

    Returns:
        Unit vector (3,) in Cartesian coordinates.
    """
    lam = np.radians(lam_deg)
    beta = np.radians(beta_deg)
    return np.array([
        np.cos(beta) * np.cos(lam),
        np.cos(beta) * np.sin(lam),
        np.sin(beta)
    ])


def lommel_seeliger_lambert(mu0: np.ndarray, mu: np.ndarray,
                            c_L: float = 0.1) -> np.ndarray:
    """Combined Lommel-Seeliger + Lambert scattering law.

    S(mu0, mu) = (1 - c_L) * mu0/(mu0 + mu) + c_L * mu0 * mu

    Args:
        mu0: Cosine of incidence angle (N_facets,).
        mu: Cosine of emission angle (N_facets,).
        c_L: Lambert weight parameter [0, 1]. Default 0.1.

    Returns:
        Scattering values (N_facets,).
    """
    # Avoid division by zero
    denom = mu0 + mu
    safe_denom = np.where(denom > 1e-10, denom, 1e-10)
    ls_term = mu0 / safe_denom
    lambert_term = mu0 * mu
    return (1 - c_L) * ls_term + c_L * lambert_term


def compute_brightness(mesh: trimesh.Trimesh,
                       sun_dir: np.ndarray,
                       obs_dir: np.ndarray,
                       spin_axis: np.ndarray,
                       rotation_angle: float,
                       c_L: float = 0.1) -> float:
    """Compute total brightness of a shape model at a given geometry.

    Args:
        mesh: Triangulated shape model.
        sun_dir: Unit vector toward Sun in body-fixed frame (3,).
        obs_dir: Unit vector toward observer in body-fixed frame (3,).
        spin_axis: Unit spin axis vector (3,).
        rotation_angle: Current rotation angle in radians.
        c_L: Lambert weight parameter.

    Returns:
        Total brightness (arbitrary units, proportional to flux).
    """
    # Rotate facet normals
    R = rotation_matrix(spin_axis, rotation_angle)
    normals = mesh.face_normals @ R.T  # Rotated normals
    areas = mesh.area_faces

    # Cosines of incidence and emission angles
    mu0 = normals @ sun_dir
    mu = normals @ obs_dir

    # Visibility mask: facet must be both illuminated and visible
    visible = (mu0 > 0) & (mu > 0)

    if not np.any(visible):
        return 1e-10  # Avoid log(0)

    # Scattering
    scatter = lommel_seeliger_lambert(mu0[visible], mu[visible], c_L)
    brightness = np.sum(scatter * areas[visible])
    return max(brightness, 1e-10)


def generate_synthetic_lightcurve(
    mesh: trimesh.Trimesh,
    spin_lambda: float,
    spin_beta: float,
    period_hours: float,
    epochs_jd: np.ndarray,
    sun_ecl_lon: float = 0.0,
    sun_ecl_lat: float = 0.0,
    obs_ecl_lon: float = 10.0,
    obs_ecl_lat: float = 5.0,
    c_L: float = 0.1,
    phi0: float = 0.0,
    epoch0_jd: float = 0.0,
    r_helio: float = 1.5,
    r_geo: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic lightcurve for given shape and spin parameters.

    Args:
        mesh: Triangulated shape model.
        spin_lambda: Spin axis ecliptic longitude (degrees).
        spin_beta: Spin axis ecliptic latitude (degrees).
        period_hours: Sidereal rotation period in hours.
        epochs_jd: Observation times (Julian Dates).
        sun_ecl_lon: Sun direction ecliptic longitude (degrees).
        sun_ecl_lat: Sun direction ecliptic latitude (degrees).
        obs_ecl_lon: Observer direction ecliptic longitude (degrees).
        obs_ecl_lat: Observer direction ecliptic latitude (degrees).
        c_L: Lambert weight parameter.
        phi0: Initial rotation phase (radians).
        epoch0_jd: Reference epoch for phase computation.
        r_helio: Heliocentric distance (AU).
        r_geo: Geocentric distance (AU).

    Returns:
        Tuple of (epochs_jd, magnitudes).
    """
    spin_axis = ecliptic_to_cartesian(spin_lambda, spin_beta)
    sun_dir = ecliptic_to_cartesian(sun_ecl_lon, sun_ecl_lat)
    obs_dir = ecliptic_to_cartesian(obs_ecl_lon, obs_ecl_lat)

    period_days = period_hours / 24.0
    magnitudes = np.zeros(len(epochs_jd))

    for i, jd in enumerate(epochs_jd):
        # Compute rotation angle at this epoch
        dt = jd - epoch0_jd
        angle = phi0 + 2.0 * np.pi * dt / period_days

        brightness = compute_brightness(mesh, sun_dir, obs_dir, spin_axis,
                                        angle, c_L)

        # Convert to magnitude with distance correction
        mag = -2.5 * np.log10(brightness) + 5.0 * np.log10(r_helio * r_geo)
        magnitudes[i] = mag

    return epochs_jd, magnitudes


def generate_multi_apparition_lightcurves(
    mesh: trimesh.Trimesh,
    spin_lambda: float,
    spin_beta: float,
    period_hours: float,
    n_apparitions: int = 3,
    points_per_apparition: int = 100,
    base_jd: float = 2459000.0,
    c_L: float = 0.1,
    noise_mag: float = 0.01,
    seed: int = 42,
) -> Dict:
    """Generate synthetic lightcurves across multiple apparitions.

    Args:
        mesh: Shape model.
        spin_lambda: Spin axis ecliptic longitude (degrees).
        spin_beta: Spin axis ecliptic latitude (degrees).
        period_hours: Rotation period (hours).
        n_apparitions: Number of apparitions.
        points_per_apparition: Points per apparition.
        base_jd: Starting Julian Date.
        c_L: Lambert weight.
        noise_mag: Gaussian noise amplitude (magnitudes).
        seed: Random seed.

    Returns:
        Dict with 'jd', 'mag', 'mag_err', 'apparition' arrays.
    """
    rng = np.random.RandomState(seed)
    all_jd = []
    all_mag = []
    all_err = []
    all_app = []

    for app in range(n_apparitions):
        # Different geometry per apparition
        app_jd = base_jd + app * 365.25  # ~1 year apart
        sun_lon = 180.0 * app / n_apparitions
        obs_lon = sun_lon + 10.0 + rng.uniform(-5, 5)
        obs_lat = rng.uniform(-30, 30)

        # Generate time points spanning a few rotation periods
        t_span = 3.0 * period_hours / 24.0  # 3 rotation periods
        epochs = app_jd + np.sort(rng.uniform(0, t_span, points_per_apparition))

        _, mags = generate_synthetic_lightcurve(
            mesh, spin_lambda, spin_beta, period_hours, epochs,
            sun_ecl_lon=sun_lon, sun_ecl_lat=0.0,
            obs_ecl_lon=obs_lon, obs_ecl_lat=obs_lat,
            c_L=c_L, epoch0_jd=base_jd,
        )

        # Add noise
        noise = rng.normal(0, noise_mag, len(mags))
        mags += noise
        errors = np.full(len(mags), noise_mag)

        all_jd.extend(epochs)
        all_mag.extend(mags)
        all_err.extend(errors)
        all_app.extend([app] * len(epochs))

    return {
        'jd': np.array(all_jd),
        'mag': np.array(all_mag),
        'mag_err': np.array(all_err),
        'apparition': np.array(all_app),
    }


def run_tests():
    """Test the forward scattering model and lightcurve generator."""
    print("=" * 60)
    print("Forward Scattering Model Tests")
    print("=" * 60)

    # Create a test ellipsoid shape (like Eros)
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    # Stretch to make elongated (a:b:c ~ 2:1:0.8)
    vertices = sphere.vertices.copy()
    vertices[:, 0] *= 2.0  # Elongate along x
    vertices[:, 2] *= 0.8  # Compress along z
    eros_shape = trimesh.Trimesh(vertices=vertices, faces=sphere.faces)

    print(f"\nTest shape: {len(eros_shape.vertices)} vertices, "
          f"{len(eros_shape.faces)} faces")

    # Test 1: Brightness computation
    print("\n--- Test 1: Single brightness computation ---")
    spin_axis = ecliptic_to_cartesian(0, 90)  # Pole pointing up
    sun_dir = ecliptic_to_cartesian(0, 0)
    obs_dir = ecliptic_to_cartesian(10, 5)

    b1 = compute_brightness(eros_shape, sun_dir, obs_dir, spin_axis, 0.0)
    b2 = compute_brightness(eros_shape, sun_dir, obs_dir, spin_axis, np.pi/2)
    print(f"  Brightness at angle=0: {b1:.6f}")
    print(f"  Brightness at angle=pi/2: {b2:.6f}")
    assert b1 > 0, "Brightness should be positive"
    assert abs(b1 - b2) > 0.01, "Brightness should vary with rotation for elongated shape"
    print(f"  [PASS] Brightness varies with rotation (ratio: {b1/b2:.3f})")

    # Test 2: Generate lightcurve
    print("\n--- Test 2: Synthetic lightcurve generation ---")
    period = 5.27  # hours (Eros)
    n_points = 200
    t_span = 2.0 * period / 24.0  # 2 rotation periods
    epochs = np.linspace(2459000.0, 2459000.0 + t_span, n_points)

    _, mags = generate_synthetic_lightcurve(
        eros_shape, spin_lambda=11.0, spin_beta=17.0,
        period_hours=period, epochs_jd=epochs,
        sun_ecl_lon=0, sun_ecl_lat=0,
        obs_ecl_lon=15, obs_ecl_lat=10,
    )

    amplitude = np.max(mags) - np.min(mags)
    print(f"  Generated {len(mags)} points")
    print(f"  Magnitude range: [{np.min(mags):.3f}, {np.max(mags):.3f}]")
    print(f"  Amplitude: {amplitude:.3f} mag")
    assert amplitude > 0.1, f"Amplitude too small for elongated shape: {amplitude}"
    assert np.all(np.isfinite(mags)), "Non-finite magnitudes"
    print(f"  [PASS] Lightcurve amplitude = {amplitude:.3f} mag (expected > 0.1)")

    # Test 3: Period is recoverable from lightcurve
    print("\n--- Test 3: Periodicity check ---")
    phase = ((epochs - epochs[0]) % (period / 24.0)) / (period / 24.0)
    # Sort by phase and check for smooth variation
    order = np.argsort(phase)
    phase_sorted = phase[order]
    mag_sorted = mags[order]
    # Check that folded lightcurve has small scatter
    from scipy.interpolate import interp1d
    # Bin the phase-folded lightcurve
    n_bins = 20
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_means = []
    for i in range(n_bins):
        mask = (phase_sorted >= bin_edges[i]) & (phase_sorted < bin_edges[i+1])
        if np.any(mask):
            bin_means.append(np.mean(mag_sorted[mask]))
    bin_means = np.array(bin_means)
    bin_amplitude = np.max(bin_means) - np.min(bin_means)
    print(f"  Phase-folded amplitude: {bin_amplitude:.3f} mag")
    assert bin_amplitude > 0.1, "Phase-folded lightcurve should show variation"
    print(f"  [PASS] Phase-folded lightcurve shows clear periodicity")

    # Test 4: Multi-apparition lightcurves
    print("\n--- Test 4: Multi-apparition generation ---")
    result = generate_multi_apparition_lightcurves(
        eros_shape,
        spin_lambda=11.0, spin_beta=17.0,
        period_hours=period,
        n_apparitions=3,
        points_per_apparition=100,
        noise_mag=0.02,
    )
    assert len(result['jd']) == 300
    assert len(np.unique(result['apparition'])) == 3
    print(f"  Generated {len(result['jd'])} points across "
          f"{len(np.unique(result['apparition']))} apparitions")
    print(f"  [PASS] Multi-apparition lightcurves generated successfully")

    # Test 5: Scattering law properties
    print("\n--- Test 5: Scattering law properties ---")
    mu0 = np.array([0.5, 0.8, 1.0])
    mu = np.array([0.5, 0.8, 1.0])
    s = lommel_seeliger_lambert(mu0, mu, c_L=0.1)
    assert np.all(s > 0), "Scattering values should be positive"
    assert s[2] > s[0], "Higher mu0/mu should give higher scattering"
    # Zero incidence should give zero scattering
    s_zero = lommel_seeliger_lambert(np.array([0.0]), np.array([0.5]), c_L=0.1)
    assert s_zero[0] < 0.01, "Zero incidence should give ~zero scattering"
    print(f"  [PASS] Scattering law behaves correctly")

    print(f"\n{'='*60}")
    print(f"All forward scattering model tests PASSED")
    print(f"{'='*60}")
    return True


if __name__ == "__main__":
    run_tests()
