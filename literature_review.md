# Literature Review: Asteroid Lightcurve Inversion Methods

## 1. Convex Inversion Methods

### 1.1 Kaasalainen & Torppa (2001) — Shape Determination
- **Authors:** Mikko Kaasalainen, Johanna Torppa
- **Year:** 2001
- **Journal:** Icarus, 153, 24–36
- **Key Contribution:** Developed the foundational convex inversion method for asteroid shape determination from disk-integrated photometry. Introduced the use of positive-definite surface density functions that effectively remove the ill-posedness of the inverse problem. Demonstrated that convex hulls can be reliably recovered even for strongly non-convex bodies.
- **Limitations:** Restricted to convex shapes; cannot capture concavities or bifurcated structures. Requires relatively dense lightcurve coverage across multiple apparitions and viewing geometries.

### 1.2 Kaasalainen, Torppa, & Muinonen (2001) — Complete Inverse Problem
- **Authors:** Mikko Kaasalainen, Johanna Torppa, Karri Muinonen
- **Year:** 2001
- **Journal:** Icarus, 153, 37–51
- **Key Contribution:** Extended the shape inversion to simultaneously solve for rotation period, pole direction, and scattering parameters alongside shape. Introduced a simple empirical scattering law that avoids the degeneracies of complex Hapke models when applied to disk-integrated data.
- **Limitations:** Scattering law parameters remain poorly constrained from lightcurves alone; the simplified law sacrifices physical fidelity for numerical stability.

### 1.3 Torppa, Kaasalainen, Michałowski et al. (2003) — Convex Shape Models
- **Authors:** J. Torppa, M. Kaasalainen, T. Michałowski, et al.
- **Year:** 2003
- **Journal:** Icarus, 164, 346–383
- **Key Contribution:** First large-scale application of the Kaasalainen–Torppa convex inversion to real dense photometric data. Produced convex shape models and spin states for dozens of asteroids, establishing the convex inversion as a standard tool.
- **Limitations:** All models are convex approximations; details of surface topography and large-scale concavities are lost. Validation limited to comparison with occultation silhouettes.

### 1.4 Ďurech, Sidorin, & Kaasalainen (2010) — DAMIT Database
- **Authors:** Josef Ďurech, Vojtěch Sidorin, Mikko Kaasalainen
- **Year:** 2010
- **Journal:** Astronomy & Astrophysics, 513, A46
- **Key Contribution:** Established the Database of Asteroid Models from Inversion Techniques (DAMIT), a publicly accessible repository of convex shape models and spin parameters derived by the lightcurve inversion method. Currently hosts >16,000 models.
- **Limitations:** Predominantly convex models only. Database completeness limited by observational biases (bright, high-amplitude targets are overrepresented).

## 2. Non-Convex and Genetic Algorithm Approaches

### 2.1 Bartczak & Dudziński (2018) — SAGE
- **Authors:** Przemysław Bartczak, Grzegorz Dudziński
- **Year:** 2018
- **Journal:** Monthly Notices of the Royal Astronomical Society, 473, 5050–5065
- **Key Contribution:** Introduced SAGE (Shaping Asteroids with Genetic Evolution), a genetic algorithm-based inversion method that produces non-convex shape models from lightcurve data alone. Uses random mutation of vertex positions on a subdivision mesh with fitness = lightcurve chi-squared + mesh quality penalty.
- **Limitations:** Computationally very expensive (requires large populations over many generations). Results sensitive to initial seed shape and mesh resolution. Non-uniqueness of non-convex solutions from disk-integrated photometry is a fundamental issue.

### 2.2 Viikinkoski, Kaasalainen, & Ďurech (2015) — ADAM
- **Authors:** Matti Viikinkoski, Mikko Kaasalainen, Josef Ďurech
- **Year:** 2015
- **Journal:** Astronomy & Astrophysics, 576, A8
- **Key Contribution:** Developed ADAM (All-Data Asteroid Modeling), a general multi-modal inversion algorithm that can combine photometry, adaptive optics images, occultation silhouettes, radar delay-Doppler images, and interferometry into a single inversion. Uses generalized 2D Fourier projections for uniform handling of diverse data types. Supports non-convex shapes via control-point surfaces.
- **Limitations:** Requires multiple data types for reliable non-convex reconstruction; photometry-only mode produces shapes that should be "taken as illustrative" only. Implemented primarily in MATLAB/C, limiting accessibility.

### 2.3 Carry et al. (2012) — KOALA
- **Authors:** Benoit Carry, Mikko Kaasalainen, W. J. Merline, et al.
- **Year:** 2012
- **Journal:** Planetary and Space Science, 66, 200–212
- **Key Contribution:** Presented KOALA (Knitted Occultation, Adaptive-optics, and Lightcurve Analysis), a multi-data technique combining AO imaging, stellar occultation timings, and optical lightcurves. Validated against ESA Rosetta flyby of (21) Lutetia: spin axis accuracy within 2°, diameter within 2%.
- **Limitations:** Requires high-quality AO images or occultation data in addition to lightcurves; cannot be applied to the vast majority of asteroids that lack these complementary observations.

## 3. Sparse-Data Inversion Techniques

### 3.1 Ďurech et al. (2009) — Combined Sparse and Dense Photometry
- **Authors:** Josef Ďurech, Mikko Kaasalainen, Brian D. Warner, et al.
- **Year:** 2009
- **Journal:** Astronomy & Astrophysics, 493, 291–296
- **Key Contribution:** First systematic demonstration that combining sparse survey photometry (e.g., USNO, CSS) with dense lightcurves enables shape and spin inversion for asteroids where neither data type alone would suffice. Established the methodology for multi-source data fusion with per-apparition calibration offsets.
- **Limitations:** Sparse data quality from ground-based surveys is highly variable; photometric zero-point uncertainties can bias results. Requires at least some dense lightcurve coverage for reliable period determination.

### 3.2 Cellino et al. (2009) — Genetic Inversion of Sparse Data (Gaia)
- **Authors:** Alberto Cellino, Daniel Hestroffer, Philippe Tanga, Stefano Mottola, Aldo Dell'Oro
- **Year:** 2009
- **Journal:** Astronomy & Astrophysics, 506, 935–954
- **Key Contribution:** Developed a genetic algorithm for inverting sparse disk-integrated photometry using a triaxial ellipsoid shape model, optimized for the Gaia mission data pipeline. Applied to Hipparcos data as a proof-of-concept; correctly recovered spin periods for ~50% of 48 targets despite limited and noisy data.
- **Limitations:** Triaxial ellipsoid model is a severe oversimplification for most asteroids. Period determination from sparse data alone has high false-positive rate. Requires ≥25 measurements minimum.

### 3.3 Hanuš et al. (2011) — New Models from Combined Data
- **Authors:** Josef Hanuš, Josef Ďurech, Marek Brož, et al.
- **Year:** 2011
- **Journal:** Astronomy & Astrophysics, 530, A134
- **Key Contribution:** Produced 80 new asteroid models from combined dense and sparse photometric data, expanding the DAMIT catalog. Demonstrated that sparse photometry from CSS alone can yield unique models for high-amplitude asteroids.
- **Limitations:** Models from sparse-only data are limited to asteroids with large lightcurve amplitudes (>0.3 mag). Period ambiguities remain for low-amplitude targets.

### 3.4 Hanuš et al. (2013) — YORP Scaling and Extended Models
- **Authors:** Josef Hanuš, Josef Ďurech, Marek Brož, et al.
- **Year:** 2013
- **Journal:** Astronomy & Astrophysics, 551, A67
- **Key Contribution:** Presented 119 new asteroid models from combined dense and sparse photometry. Used the enlarged sample (~330 models) to constrain the YORP effect scaling parameter. Confirmed bimodal pole-latitude distribution for small asteroids (D < 30 km), supporting YORP evolution theory.
- **Limitations:** Sample still biased toward high-amplitude, well-observed Main Belt asteroids. NEA coverage sparse due to rapid sky motion and faintness at discovery.

### 3.5 Ďurech et al. (2015) — Asteroids@home
- **Authors:** Josef Ďurech, Josef Hanuš, Radim Vančo
- **Year:** 2015
- **Journal:** Astronomy and Computing, 13, 80–84
- **Key Contribution:** Established the Asteroids@home BOINC distributed computing project for large-scale asteroid shape reconstruction from sparse photometry. Distributes the computationally intensive period-scanning problem across volunteer computers, enabling processing of thousands of asteroids.
- **Limitations:** Still constrained by convex-only inversion methodology. Quality depends on data input; no automatic quality control for individual asteroid solutions.

## 4. Multi-Modal Fusion and Complementary Data

### 4.1 Carry (2012) — Density of Asteroids
- **Authors:** Benoit Carry
- **Year:** 2012
- **Journal:** Planetary and Space Science, 73, 98–118
- **Key Contribution:** Comprehensive review of asteroid density determinations for 287 small bodies. Compiled mass and volume estimates from literature, discussed biases of each method, and showed that shape modeling (yielding volume) is a critical bottleneck for density determination. Established that macroporosity decreases with asteroid size.
- **Limitations:** Only ~1/3 of density estimates are better than 20% precision. Volume estimates from lightcurve-only models have large uncertainties compared to spacecraft or radar-derived shapes.

### 4.2 Warner, Harris, & Pravec (2009) — LCDB
- **Authors:** Brian D. Warner, Alan W. Harris, Petr Pravec
- **Year:** 2009
- **Journal:** Icarus, 202, 134–146
- **Key Contribution:** Described the Asteroid Lightcurve Database (LCDB), a curated compilation of rotation periods, amplitudes, and quality codes (U-parameter) for thousands of asteroids. Quality code U ranges from 1 (tentative) to 3 (unambiguous); widely used for target selection in inversion studies.
- **Limitations:** Periods compiled from heterogeneous sources with varying systematic biases. Some entries are outdated or superseded by more recent observations.

### 4.3 Muinonen et al. (2020) — Phase Curve Modeling
- **Authors:** Karri Muinonen, et al.
- **Year:** 2020
- **Journal:** Astronomy & Astrophysics
- **Key Contribution:** Developed the H,G1,G2 photometric phase curve system adopted by IAU, providing a standardized method to correct for phase angle effects in asteroid brightness. Essential pre-processing step before lightcurve inversion of sparse data spanning a wide range of phase angles.
- **Limitations:** Assumes single-scattering approximation; may not be accurate for very porous or irregular surfaces at extreme phase angles.

## 5. Comparison of Open-Source LCI Tools

| Tool | Language | Inversion Type | Sparse-Data Support | Public Availability | Key Algorithmic Limitations |
|------|----------|---------------|--------------------|--------------------|---------------------------|
| **convexinv** (DAMIT) | Fortran/C | Convex only | Yes (combined) | Source available via DAMIT | Limited to convex shapes; requires manual parameter tuning |
| **SAGE** | C/C++ | Non-convex (genetic) | No (dense only) | Available on request | Very computationally expensive; no sparse-data pipeline; non-unique solutions |
| **ADAM** | MATLAB/C | Non-convex (multi-modal) | Yes (with other data) | GitHub (matvii/ADAM) | Requires MATLAB; primarily designed for multi-modal data, photometry-only mode unreliable for non-convex shapes |
| **KOALA** | C/Fortran | Non-convex (multi-modal) | Limited | On request from authors | Requires AO images or occultation data; cannot do photometry-only non-convex inversion |
| **MPO LCInvert** | C/Windows | Convex (Kaasalainen) | Limited | Commercial software | Closed-source; limited batch processing capability; no genetic/non-convex mode |
| **Asteroids@home / PeriodSearch** | C | Convex (period scan) | Yes (sparse focus) | GitHub (AsteroidsAtHome/PeriodSearch) | Period scanning only; convex shapes; no interactive refinement; results require manual validation |

## 6. Identified Gap and Proposed Contribution

The existing tools have clear, complementary limitations:
- **convexinv/MPO LCInvert/Asteroids@home**: Limited to convex shapes
- **SAGE**: Handles non-convex shapes but requires dense photometry and is computationally prohibitive for large surveys
- **ADAM/KOALA**: Require complementary data (AO, radar, occultations) that most asteroids lack

**No existing tool combines:**
1. Non-convex shape recovery from photometry alone
2. Native handling of sparse survey data (Gaia, ZTF, Pan-STARRS)
3. Automated hybrid pipeline (convex seed → genetic refinement)
4. Scalable batch processing for survey-scale datasets

Our pipeline addresses this gap by implementing a hybrid convex→genetic inversion engine with built-in sparse-data support, designed to process the growing volume of survey photometry from Gaia DR3, ZTF, and the upcoming LSST.
