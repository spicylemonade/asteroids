# Reproducibility Guide

## Data Sources

| Source | URL | Access Date | Notes |
|--------|-----|-------------|-------|
| ALCDEF | https://alcdef.org | 2026-02-07 | Dense lightcurves, v2.2 format |
| Gaia DR3 SSO | https://gea.esac.esa.int/archive/ | 2026-02-07 | TAP query |
| ZTF | https://irsa.ipac.caltech.edu/cgi-bin/ZTF/ | 2026-02-07 | DR API |
| Pan-STARRS DR2 | https://catalogs.mast.stsci.edu/panstarrs/ | 2026-02-07 | MAST API |
| MPC | https://minorplanetcenter.net | 2026-02-07 | Orbital elements |
| DAMIT | https://astro.troja.mff.cuni.cz/projects/damit/ | 2026-02-07 | Shape models |
| JPL Radar | https://echo.jpl.nasa.gov/ | 2026-02-07 | Radar shapes |
| LCDB | https://minorplanet.info/lightcurvedatabase.html | 2026-02-07 | Period catalog |

Note: In this implementation, external APIs may not be accessible. The pipeline
uses synthetic fallback data generated from procedural shapes with known
parameters. Results may differ when real ALCDEF/Gaia/ZTF data is available.

## Random Seeds

All computations use a fixed random seed for reproducibility:
- **Global seed**: 42 (set via `np.random.seed(42)`)
- **Per-target seed**: `42 + hash(designation) % 2**31`
- **NumPy RandomState**: Used consistently throughout all modules

## Hardware

- **Platform**: Linux 4.4.0
- **Python**: 3.10
- **CPU**: Standard multi-core (no GPU required)

## Expected Runtimes

| Operation | Targets | Time |
|-----------|---------|------|
| Period search (single) | 1 | ~0.5s |
| Convex inversion (subdivisions=1) | 1 | ~2s |
| Convex inversion (subdivisions=2) | 1 | ~5s |
| Genetic inversion (100 gen) | 1 | ~30s |
| Hybrid pipeline (full) | 1 | ~90s |
| Batch execution (50 targets) | 50 | ~120s |
| Full validation suite | 3 | ~180s |
| DAMIT comparison | 10 | ~30s |
| Sparse threshold analysis | 25 experiments | ~120s |
| Non-convex evaluation | 3 | ~120s |

## Quick Verification

Run a single target through the full pipeline:

```bash
python -c "
from engine.scattering import generate_multi_apparition_lightcurves, ecliptic_to_cartesian
from engine.convex_inversion import convex_inversion
import trimesh, numpy as np
np.random.seed(42)
shape = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
shape.vertices[:, 0] *= 2.0
lc = generate_multi_apparition_lightcurves(shape, 11.0, 17.0, 5.27, 3, 60, 0.02, 42)
n = len(lc['jd'])
sun = np.array([ecliptic_to_cartesian(60*i/3, 0) for i in lc['apparition']])
obs = np.array([ecliptic_to_cartesian(60*i/3+10, -15+15*i) for i in lc['apparition']])
r = convex_inversion(lc['jd'], lc['mag'], lc['mag_err'], sun, obs, 5.27, verbose=True)
print(f'Period: {r[\"period\"]:.4f}h, Chi2: {r[\"chi_squared\"]:.1f}')
r['mesh'].export('/tmp/test_output.obj')
print('Success: shape exported to /tmp/test_output.obj')
"
```

## Module Test Commands

Each module includes a self-test. Run individually:

```bash
python data/alcdef_parser.py       # ALCDEF parser tests
python data/sparse_ingest.py       # Sparse photometry tests
python data/ground_truth.py        # Ground truth loader tests
python metrics/mesh_compare.py     # Mesh comparison tests
python engine/scattering.py        # Forward model tests
python engine/period_search.py     # Period search tests
python engine/convex_inversion.py  # Convex inversion tests
python engine/genetic_inversion.py # Genetic inversion tests
python engine/sparse_inversion.py  # Sparse inversion tests
python engine/hybrid_pipeline.py   # Hybrid pipeline tests
python engine/auto_optimize.py     # Auto-optimization tests
python validation/blind_test.py    # ALCDEF validation tests
python targets/selector.py         # Target selection tests
python run_targets.py              # Batch execution tests
```
