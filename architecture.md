# Light Curve Inversion Pipeline — Architecture Document

## 1. Project Overview

A custom Light Curve Inversion (LCI) software pipeline for deriving 3D shape models and spin states of asteroids from photometric observations. The pipeline synthesizes convex inversion (Kaasalainen–Torppa), genetic/evolutionary non-convex modeling (SAGE-inspired), and sparse-data inversion techniques (Ďurech et al.) into a unified hybrid framework.

## 2. Python Package Layout

The project is organized into **8 top-level subpackages**:

```
asteroid_lci/
├── data/                  # Data ingestion layer
│   ├── __init__.py
│   ├── alcdef_parser.py   # ALCDEF dense lightcurve parser
│   ├── sparse_ingest.py   # Gaia DR3, ZTF, Pan-STARRS sparse data
│   ├── ground_truth.py    # DAMIT and JPL radar shape model loader
│   └── mpc_orbits.py      # MPC orbital elements fetcher
│
├── engine/                # Core inversion engine
│   ├── __init__.py
│   ├── scattering.py      # Forward scattering model (Lommel-Seeliger + Lambert)
│   ├── period_search.py   # Lomb-Scargle + PDM period determination
│   ├── convex_inversion.py    # Convex inversion (Kaasalainen–Torppa)
│   ├── genetic_inversion.py   # Genetic/evolutionary non-convex solver
│   ├── sparse_inversion.py    # Sparse-data inversion module
│   ├── hybrid_pipeline.py     # Hybrid convex→genetic pipeline
│   └── auto_optimize.py       # Recursive self-optimization loop
│
├── metrics/               # Mesh comparison toolkit
│   ├── __init__.py
│   └── mesh_compare.py    # Hausdorff distance + Volumetric IoU
│
├── targets/               # Target selection
│   ├── __init__.py
│   └── selector.py        # Priority boolean logic for candidate ranking
│
├── geometry/              # Viewing geometry computation
│   ├── __init__.py
│   └── ephemeris.py       # Phase angle, aspect angle, solar elongation
│
├── visualization/         # Rendering and plotting
│   ├── __init__.py
│   ├── shape_render.py    # 3D shape rendering for comparison figures
│   └── lightcurve_plot.py # Publication-quality lightcurve plots
│
├── validation/            # Validation pipeline
│   ├── __init__.py
│   └── blind_test.py      # Automated blind testing against ground truth
│
└── utils/                 # Shared utilities
    ├── __init__.py
    ├── mesh_ops.py        # Mesh I/O, normalization, OBJ export
    └── config.py          # Global configuration and hyperparameters
```

**Top-level subpackages (8):** `data`, `engine`, `metrics`, `targets`, `geometry`, `visualization`, `validation`, `utils`

## 3. Module Descriptions

### 3.1 Data Ingestion Layer (`data/`)
- **alcdef_parser.py**: Downloads and parses ALCDEF `.txt` format files. Handles multi-session files, extracts JD, magnitude, magnitude error, filter band, and metadata (asteroid designation, observer code).
- **sparse_ingest.py**: Queries Gaia DR3 SSO (via TAP), ZTF lightcurve service, and Pan-STARRS DR2. Returns standardized output with JD, calibrated magnitude, error, filter, distances, and phase angle.
- **ground_truth.py**: Downloads shape models from DAMIT (vertex-facet format) and JPL radar archives. Normalizes meshes to unit volume.
- **mpc_orbits.py**: Fetches orbital elements from MPC for computing viewing geometry.

### 3.2 Core Inversion Engine (`engine/`)
- **scattering.py**: Implements Lommel-Seeliger + Lambert BRDF. Computes predicted brightness for a given shape, spin state, and observer/sun geometry.
- **period_search.py**: Lomb-Scargle periodogram and Phase Dispersion Minimization (PDM). Returns best period with uncertainty.
- **convex_inversion.py**: Kaasalainen–Torppa convex inversion with spherical harmonics parameterization, Levenberg-Marquardt optimizer, convexity regularization.
- **genetic_inversion.py**: SAGE-inspired genetic/evolutionary solver with vertex displacement chromosome encoding, fitness = chi-squared + mesh quality penalty.
- **sparse_inversion.py**: Ďurech et al. (2010) methodology for sparse data: per-apparition calibration offsets, outlier rejection, pole-scanning grid search.
- **hybrid_pipeline.py**: Convex seed → genetic refinement with adaptive mutation rate.
- **auto_optimize.py**: Recursive hyperparameter optimization using Bayesian optimization or grid search.

### 3.3 Mesh Comparison Toolkit (`metrics/`)
- **mesh_compare.py**: Symmetric Hausdorff distance (with ICP alignment), Volumetric IoU via voxelization at configurable resolution.

### 3.4 Target Selection (`targets/`)
- **selector.py**: Queries MPC, LCDB, DAMIT to implement 4-priority boolean filter. Outputs ranked CSV of candidates.

### 3.5 Viewing Geometry (`geometry/`)
- **ephemeris.py**: Computes heliocentric/geocentric distances, phase angle, aspect angle, solar elongation from orbital elements and observation epochs.

### 3.6 Visualization (`visualization/`)
- **shape_render.py**: Renders 3D shape models for side-by-side comparison figures.
- **lightcurve_plot.py**: Publication-quality plots of observed vs. synthetic lightcurves.

### 3.7 Validation Pipeline (`validation/`)
- **blind_test.py**: Orchestrates blind testing: ingests raw data, runs inversion without ground truth, compares against known shapes, computes metrics.

### 3.8 Utilities (`utils/`)
- **mesh_ops.py**: Mesh I/O (OBJ/vertex-facet), normalization, convex hull computation, mesh export.
- **config.py**: Global hyperparameters, random seeds, file paths, timeout settings.

## 4. Dependency Graph

```
data/alcdef_parser ──┐
data/sparse_ingest ──┤
data/mpc_orbits ─────┤──► geometry/ephemeris ──► engine/scattering
data/ground_truth ───┘                          │
                                                ▼
                     engine/period_search ◄── engine/scattering
                          │
                          ▼
                     engine/convex_inversion
                          │
                          ├──► engine/sparse_inversion
                          │
                          ▼
                     engine/genetic_inversion
                          │
                          ▼
                     engine/hybrid_pipeline
                          │
                          ▼
                     engine/auto_optimize
                          │
                          ▼
           ┌──────── validation/blind_test ────────┐
           │                                        │
           ▼                                        ▼
    metrics/mesh_compare              visualization/shape_render
                                     visualization/lightcurve_plot
           │
           ▼
    targets/selector ──► results/target_list.csv
```

## 5. Data Flow Diagram

```
  ┌─────────────────────────────────────────────────────────┐
  │                   DATA INGESTION                         │
  │  ALCDEF ─┐    Gaia DR3 ─┐    MPC ─┐    DAMIT/JPL ─┐   │
  │          ▼              ▼        ▼                ▼     │
  │    dense LCs      sparse LCs  orbits     ground truth   │
  └──────┬──────────────┬────────┬──────────────┬───────────┘
         │              │        │              │
         ▼              ▼        ▼              │
  ┌──────────────────────────────────┐          │
  │     VIEWING GEOMETRY MODULE      │          │
  │  (phase angle, aspect, distance) │          │
  └──────────────┬───────────────────┘          │
                 ▼                              │
  ┌──────────────────────────────────┐          │
  │       PERIOD SEARCH              │          │
  │  (Lomb-Scargle + PDM)           │          │
  └──────────────┬───────────────────┘          │
                 ▼                              │
  ┌──────────────────────────────────┐          │
  │     CONVEX INVERSION (seed)     │          │
  │  Kaasalainen-Torppa method      │          │
  └──────────────┬───────────────────┘          │
                 ▼                              │
  ┌──────────────────────────────────┐          │
  │   GENETIC REFINEMENT            │          │
  │   SAGE-inspired non-convex      │          │
  └──────────────┬───────────────────┘          │
                 ▼                              ▼
  ┌──────────────────────────────────────────────┐
  │         VALIDATION & COMPARISON              │
  │  Hausdorff distance + Volumetric IoU         │
  │  against DAMIT/JPL ground truth              │
  └──────────────┬───────────────────────────────┘
                 ▼
  ┌──────────────────────────────────┐
  │     AUTO-OPTIMIZATION LOOP       │
  │  IF deviation > 5%: adjust       │
  │  hyperparameters and re-run      │
  └──────────────┬───────────────────┘
                 ▼
  ┌──────────────────────────────────┐
  │     TARGET SELECTION & BATCH     │
  │  50 NEA/MBA candidates           │
  │  .obj shapes + spin vectors      │
  └──────────────────────────────────┘
```

## 6. Key Design Decisions

1. **No external inversion libraries**: Core inversion logic (convex, genetic, sparse) is implemented from scratch using only numpy/scipy for linear algebra.
2. **Spherical harmonics parameterization**: Convex shapes represented as expansion up to degree/order 8, giving 81 shape coefficients per inversion.
3. **Hybrid two-stage approach**: Convex inversion provides a fast initial estimate; genetic refinement captures non-convex features.
4. **Modular data layer**: Each data source has its own parser/adapter returning a common `LightcurveData` format.
5. **Voxel-based IoU**: Shape comparison uses 128³ voxelization after ICP alignment for robust volumetric overlap computation.
6. **Reproducibility**: Fixed random seed (42), all hyperparameters in `utils/config.py`, timeout-protected computations.

## 7. External Dependencies

- **numpy** / **scipy**: Linear algebra, optimization primitives (not for inversion logic itself)
- **matplotlib** / **seaborn**: Publication-quality plotting
- **trimesh**: Mesh I/O, voxelization, convex hull utilities
- **astropy**: Time conversion, coordinate transforms, Lomb-Scargle
- **requests** / **beautifulsoup4**: Web scraping for ALCDEF, DAMIT, MPC
- **pandas**: Tabular data handling for target lists and results
- **scikit-learn**: ICP alignment (NearestNeighbors for point matching)
