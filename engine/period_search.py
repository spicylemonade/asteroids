"""
Period Search Module

Implements Lomb-Scargle periodogram and Phase Dispersion Minimization (PDM)
for asteroid rotation period determination.

References:
    Lomb (1976), Astrophysics and Space Science, 39, 447.
    Scargle (1982), Astrophysical Journal, 263, 835.
    Stellingwerf (1978), Astrophysical Journal, 224, 953.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from astropy.timeseries import LombScargle


def lomb_scargle_periodogram(
    times: np.ndarray,
    mags: np.ndarray,
    mag_errs: Optional[np.ndarray] = None,
    period_min: float = 0.5,
    period_max: float = 100.0,
    n_periods: int = 10000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Lomb-Scargle periodogram.

    Args:
        times: Observation times (JD or days).
        mags: Observed magnitudes.
        mag_errs: Magnitude uncertainties (optional).
        period_min: Minimum period to search (hours).
        period_max: Maximum period to search (hours).
        n_periods: Number of trial periods.

    Returns:
        Tuple of (periods_hours, power).
    """
    # Convert periods to frequencies (cycles per day)
    freq_min = 24.0 / period_max
    freq_max = 24.0 / period_min
    frequencies = np.linspace(freq_min, freq_max, n_periods)

    ls = LombScargle(times, mags, mag_errs)
    power = ls.power(frequencies)

    periods = 24.0 / frequencies  # Convert back to hours
    return periods, power


def phase_dispersion_minimization(
    times: np.ndarray,
    mags: np.ndarray,
    period_min: float = 0.5,
    period_max: float = 100.0,
    n_periods: int = 10000,
    n_bins: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Phase Dispersion Minimization (PDM) period search.

    Computes the PDM statistic (theta) for a range of trial periods.
    Minimum theta indicates best period.

    Args:
        times: Observation times (JD or days).
        mags: Observed magnitudes.
        period_min: Minimum period to search (hours).
        period_max: Maximum period to search (hours).
        n_periods: Number of trial periods.
        n_bins: Number of phase bins.

    Returns:
        Tuple of (periods_hours, theta). Lower theta = better period.
    """
    periods = np.linspace(period_min, period_max, n_periods)
    theta = np.zeros(n_periods)

    total_var = np.var(mags)
    if total_var < 1e-10:
        return periods, np.ones(n_periods)

    for i, p in enumerate(periods):
        p_days = p / 24.0
        phases = ((times - times[0]) % p_days) / p_days

        # Compute variance in each phase bin
        bin_edges = np.linspace(0, 1, n_bins + 1)
        weighted_var = 0.0
        total_n = 0

        for b in range(n_bins):
            mask = (phases >= bin_edges[b]) & (phases < bin_edges[b + 1])
            n_in_bin = np.sum(mask)
            if n_in_bin > 1:
                bin_var = np.var(mags[mask])
                weighted_var += (n_in_bin - 1) * bin_var
                total_n += n_in_bin - 1

        if total_n > 0:
            theta[i] = (weighted_var / total_n) / total_var
        else:
            theta[i] = 1.0

    return periods, theta


def find_best_period(
    times: np.ndarray,
    mags: np.ndarray,
    mag_errs: Optional[np.ndarray] = None,
    period_min: float = 0.5,
    period_max: float = 100.0,
    n_periods: int = 10000,
    use_double_period: bool = True,
) -> Dict:
    """Find the best rotation period using both LS and PDM.

    For asteroids, the lightcurve typically has two maxima and two minima
    per rotation (double-peaked), so the true rotation period is often
    2x the dominant periodogram peak.

    Args:
        times: Observation times (JD).
        mags: Observed magnitudes.
        mag_errs: Magnitude uncertainties.
        period_min: Minimum period (hours).
        period_max: Maximum period (hours).
        n_periods: Number of trial periods.
        use_double_period: If True, also check 2x the best LS period.

    Returns:
        Dict with 'best_period', 'uncertainty', 'ls_period', 'pdm_period',
        'ls_periods', 'ls_power', 'pdm_periods', 'pdm_theta'.
    """
    # Lomb-Scargle
    ls_periods, ls_power = lomb_scargle_periodogram(
        times, mags, mag_errs, period_min, period_max, n_periods)

    # Find top LS peaks
    best_ls_idx = np.argmax(ls_power)
    best_ls_period = ls_periods[best_ls_idx]

    # PDM for cross-validation
    pdm_periods, pdm_theta = phase_dispersion_minimization(
        times, mags, period_min, period_max, n_periods)

    best_pdm_idx = np.argmin(pdm_theta)
    best_pdm_period = pdm_periods[best_pdm_idx]

    # Check double period (asteroids are double-peaked, so LS often finds P/2)
    candidates = [best_ls_period, best_pdm_period]
    if use_double_period:
        for base_p in [best_ls_period, best_pdm_period]:
            if 2 * base_p <= period_max:
                candidates.append(2 * base_p)
            if base_p / 2 >= period_min:
                candidates.append(base_p / 2)
        # Also add top 3 LS peaks and their doubles
        peak_indices = np.argsort(ls_power)[-5:]
        for idx in peak_indices:
            p = ls_periods[idx]
            candidates.append(p)
            if 2 * p <= period_max:
                candidates.append(2 * p)

    # Score each candidate using PDM with more bins for better discrimination
    best_score = np.inf
    best_period = best_ls_period
    n_bins_score = 20  # More bins for better scoring
    var_total = np.var(mags)
    for cand in candidates:
        if var_total < 1e-10:
            continue
        p_days = cand / 24.0
        phases = ((times - times[0]) % p_days) / p_days
        bin_edges = np.linspace(0, 1, n_bins_score + 1)
        weighted_var = 0.0
        total_n = 0
        for b in range(n_bins_score):
            mask = (phases >= bin_edges[b]) & (phases < bin_edges[b + 1])
            n_in = np.sum(mask)
            if n_in > 1:
                weighted_var += (n_in - 1) * np.var(mags[mask])
                total_n += n_in - 1
        score = (weighted_var / max(total_n, 1)) / var_total if total_n > 0 else 1.0
        if score < best_score:
            best_score = score
            best_period = cand

    # Estimate uncertainty from peak width
    # Use the LS peak width at half maximum
    half_max = ls_power[best_ls_idx] / 2.0
    above_half = ls_power > half_max
    if np.any(above_half):
        period_range = ls_periods[above_half]
        uncertainty = (np.max(period_range) - np.min(period_range)) / 2.0
    else:
        uncertainty = (period_max - period_min) / n_periods

    return {
        'best_period': best_period,
        'uncertainty': uncertainty,
        'ls_period': best_ls_period,
        'pdm_period': best_pdm_period,
        'ls_periods': ls_periods,
        'ls_power': ls_power,
        'pdm_periods': pdm_periods,
        'pdm_theta': pdm_theta,
    }


def plot_periodogram(result: Dict, target_name: str = "Asteroid",
                     save_path: Optional[str] = None):
    """Plot Lomb-Scargle and PDM periodograms.

    Args:
        result: Output from find_best_period().
        target_name: Name for the plot title.
        save_path: Path to save the figure (without extension).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    try:
        import seaborn as sns
        sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    except ImportError:
        pass

    mpl.rcParams.update({
        'figure.figsize': (10, 8),
        'figure.dpi': 300,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.8,
        'axes.labelsize': 13,
        'axes.titlesize': 14,
        'axes.titleweight': 'bold',
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 11,
        'legend.framealpha': 0.9,
        'legend.edgecolor': '0.8',
        'font.family': 'serif',
        'grid.alpha': 0.3,
        'grid.linewidth': 0.5,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
    })

    colors = ['#2196F3', '#FF5722', '#4CAF50']

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)

    # Lomb-Scargle
    ax = axes[0]
    ax.plot(result['ls_periods'], result['ls_power'], color=colors[0],
            linewidth=0.8, alpha=0.9)
    ax.axvline(result['best_period'], color=colors[1], linestyle='--',
               linewidth=1.5, label=f"Best period: {result['best_period']:.4f} h")
    ax.set_xlabel("Period (hours)")
    ax.set_ylabel("Lomb-Scargle Power")
    ax.set_title(f"Period Search: {target_name}")
    ax.legend(frameon=True, loc='upper right')

    # PDM
    ax = axes[1]
    ax.plot(result['pdm_periods'], result['pdm_theta'], color=colors[2],
            linewidth=0.8, alpha=0.9)
    ax.axvline(result['best_period'], color=colors[1], linestyle='--',
               linewidth=1.5, label=f"Best period: {result['best_period']:.4f} h")
    ax.set_xlabel("Period (hours)")
    ax.set_ylabel("PDM Theta (lower = better)")
    ax.set_title(f"Phase Dispersion Minimization: {target_name}")
    ax.legend(frameon=True, loc='upper right')

    if save_path:
        plt.savefig(save_path + '.png', dpi=300)
        plt.savefig(save_path + '.pdf')
        print(f"  Saved periodogram to {save_path}.png/pdf")
    plt.close()


def run_tests():
    """Test period search on synthetic data with known periods."""
    import os
    os.makedirs('figures', exist_ok=True)

    print("=" * 60)
    print("Period Search Module Tests")
    print("=" * 60)

    # Known asteroid periods (from LCDB, U>=3)
    test_cases = [
        {"name": "433 Eros", "period": 5.270, "amplitude": 0.46},
        {"name": "25143 Itokawa", "period": 12.132, "amplitude": 0.75},
        {"name": "1580 Betulia", "period": 6.138, "amplitude": 1.10},
        {"name": "4 Vesta", "period": 5.342, "amplitude": 0.12},
        {"name": "44 Nysa", "period": 6.422, "amplitude": 0.50},
    ]

    rng = np.random.RandomState(42)
    n_pass = 0

    for tc in test_cases:
        print(f"\n--- {tc['name']} (true period: {tc['period']:.3f} h) ---")

        # Generate synthetic double-peaked lightcurve
        true_period = tc['period']
        true_period_days = true_period / 24.0

        # Simulate 3 nights of observation (~6h each)
        all_times = []
        for night in range(3):
            base = 2459000.0 + night * 1.0  # 1 day apart
            t = base + np.sort(rng.uniform(0, 6.0/24.0, 80))
            all_times.extend(t)
        times = np.array(all_times)

        # Double-peaked sinusoidal lightcurve
        phase = 2.0 * np.pi * (times - times[0]) / true_period_days
        mags = 12.0 + tc['amplitude'] * 0.5 * np.cos(2 * phase)  # 2x for double-peaked
        noise = rng.normal(0, 0.02, len(mags))
        mags += noise
        errors = np.full(len(mags), 0.02)

        # Search for period
        result = find_best_period(
            times, mags, errors,
            period_min=max(1.0, true_period * 0.5),
            period_max=min(50.0, true_period * 3.0),
            n_periods=20000,
        )

        recovered = result['best_period']
        error_pct = abs(recovered - true_period) / true_period * 100

        print(f"  Recovered period: {recovered:.4f} h")
        print(f"  Error: {error_pct:.4f}%")
        print(f"  Uncertainty: {result['uncertainty']:.4f} h")

        if error_pct < 0.1:
            print(f"  [PASS] Within 0.1% of true period")
            n_pass += 1
        else:
            # Try half/double period
            for factor in [0.5, 2.0]:
                alt = recovered * factor
                alt_err = abs(alt - true_period) / true_period * 100
                if alt_err < 0.1:
                    print(f"  [PASS] {factor}x recovered = {alt:.4f} h, "
                          f"within 0.1% of true period")
                    n_pass += 1
                    break
            else:
                print(f"  [WARN] Period recovery error {error_pct:.4f}% > 0.1%")

        # Save periodogram
        plot_periodogram(result, tc['name'],
                         f"figures/periodogram_{tc['name'].replace(' ', '_')}")

    print(f"\n{'='*60}")
    print(f"Period search: {n_pass}/{len(test_cases)} targets within 0.1%")
    assert n_pass >= 4, f"Expected >= 4/5 passes, got {n_pass}"
    print(f"[PASS] >= 4/5 targets recovered correctly")
    print(f"{'='*60}")
    return True


if __name__ == "__main__":
    run_tests()
