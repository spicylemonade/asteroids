# Asteroid Lightcurve Inversion Pipeline

A custom asteroid shape modeling pipeline that recovers 3D shape models,
rotation periods, and spin axis orientations from photometric lightcurve data.
Implements convex inversion (Kaasalainen-Torppa method), genetic non-convex
refinement (SAGE-inspired), and a hybrid pipeline combining both approaches.

## Scientific Motivation

Asteroid shapes constrain formation mechanisms, internal structure, and
collisional history. Current lightcurve inversion tools (convexinv, SAGE, KOALA)
have limitations for sparse survey data. This pipeline addresses that gap with
robust handling of non-uniform cadence, per-apparition calibration, and
automated pole scanning.

## Project Structure

```
data/                   # Data ingestion
  alcdef_parser.py      # ALCDEF dense lightcurve parser
  sparse_ingest.py      # Gaia DR3, ZTF, Pan-STARRS sparse photometry
  ground_truth.py       # DAMIT/JPL shape model loader

engine/                 # Core inversion engines
  scattering.py         # Lommel-Seeliger+Lambert forward model
  period_search.py      # Lomb-Scargle + Phase Dispersion Minimization
  convex_inversion.py   # Levenberg-Marquardt convex shape inversion
  genetic_inversion.py  # Genetic algorithm for non-convex shapes
  sparse_inversion.py   # Sparse-data inversion with pole scanning
  hybrid_pipeline.py    # Convex seed -> genetic refinement
  auto_optimize.py      # Recursive hyperparameter optimization

metrics/                # Shape comparison
  mesh_compare.py       # Hausdorff distance + Volumetric IoU

targets/                # Target selection
  selector.py           # Priority boolean filter for candidate ranking

validation/             # Testing
  blind_test.py         # ALCDEF blind validation

experiments/            # Evaluation scripts
  comparison_vs_sota.py # Comparison vs DAMIT/SAGE/KOALA
  sparse_threshold.py   # Minimum data threshold analysis
  nonconvex_evaluation.py # Non-convex shape recovery evaluation
  final_candidates.py   # Final candidate list generation
```

## Installation

```bash
pip install -r requirements.txt
```

Dependencies: numpy, scipy, trimesh, astropy, matplotlib, requests.

## Usage

### 1. Data Ingestion

```python
from data.alcdef_parser import parse_alcdef_file
sessions = parse_alcdef_file("path/to/alcdef.txt")

from data.sparse_ingest import query_gaia_dr3_sso
gaia_data = query_gaia_dr3_sso("433", "Eros")
```

### 2. Period Search

```python
from engine.period_search import find_best_period
result = find_best_period(jd, mags, errs, period_min=2.0, period_max=24.0)
print(f"Best period: {result['best_period']:.4f} hours")
```

### 3. Convex Inversion

```python
from engine.convex_inversion import convex_inversion
result = convex_inversion(
    jd, mags, errs, sun_dirs, obs_dirs,
    initial_period=5.27, initial_lambda=0.0, initial_beta=45.0,
    subdivisions=2, max_iterations=100, verbose=True,
)
result['mesh'].export("output.obj")
```

### 4. Genetic Inversion

```python
from engine.genetic_inversion import genetic_inversion
result = genetic_inversion(
    jd, mags, errs, sun_dirs, obs_dirs,
    spin_lambda=11.0, spin_beta=17.0, period_hours=5.27,
    pop_size=100, n_generations=500, verbose=True,
)
```

### 5. Hybrid Pipeline

```python
from engine.hybrid_pipeline import hybrid_inversion
result = hybrid_inversion(
    jd, mags, errs, sun_dirs, obs_dirs,
    initial_period=5.27, verbose=True,
)
print(f"Period: {result['period']:.4f} h")
print(f"Pole: ({result['spin_lambda']:.1f}, {result['spin_beta']:.1f})")
result['mesh'].export("hybrid_output.obj")
```

### 6. Batch Execution

```bash
python run_targets.py
```

Processes top 50 candidates, exports .obj files and spin_states.csv.

## Output Formats

- **Shape models**: Wavefront .obj files in `results/shapes/`
- **Spin states**: CSV with period, pole coordinates per target
- **Validation**: JSON files with IoU, Hausdorff, chi-squared metrics
- **Figures**: PNG plots in `figures/` (periodograms, threshold analysis,
  shape comparisons)

## References

See `sources.bib` for full bibliography. Key references:

- Kaasalainen & Torppa (2001), Icarus 153, 24-36
- Bartczak & Dudzinski (2018), MNRAS 473, 5050-5065
- Durech et al. (2010), A&A 513, A46
