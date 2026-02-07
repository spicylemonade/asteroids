# Mathematical Framework for the Hybrid Light Curve Inversion Engine

## 1. Forward Scattering Model

We adopt the combined Lommel-Seeliger + Lambert scattering law as the surface reflectance model, following Kaasalainen et al. (2001) \cite{kaasalainen_etal_2001} and Kaasalainen & Torppa (2001) \cite{kaasalainen_torppa_2001}.

### 1.1 Lommel-Seeliger Law

For a surface element with incidence angle $i$ (cosine $\mu_0 = \cos i$) and emission angle $e$ (cosine $\mu = \cos e$):

$$S_{LS}(\mu_0, \mu) = \frac{\mu_0}{\mu_0 + \mu}$$

This models single scattering from a semi-infinite particulate medium and is the dominant term for dark asteroids.

### 1.2 Lambert Law

$$S_L(\mu_0, \mu) = \mu_0 \cdot \mu$$

### 1.3 Combined Scattering Law

The combined law with weight parameter $c_L \in [0, 1]$:

$$S(\mu_0, \mu) = (1 - c_L) \cdot S_{LS}(\mu_0, \mu) + c_L \cdot S_L(\mu_0, \mu)$$

$$S(\mu_0, \mu) = (1 - c_L) \frac{\mu_0}{\mu_0 + \mu} + c_L \cdot \mu_0 \cdot \mu$$

Following Kaasalainen et al. (2001) \cite{kaasalainen_etal_2001}, we typically use $c_L = 0.1$ as a default since lightcurve shape is largely insensitive to the scattering law parameters.

### 1.4 Total Brightness from a Triangulated Shape

For a shape model composed of $N_f$ triangular facets, the total brightness at epoch $t$ is:

$$L(t) = \sum_{k=1}^{N_f} S(\mu_{0,k}, \mu_k) \cdot A_k \cdot V_k(t)$$

where:
- $A_k$ is the area of facet $k$
- $\mu_{0,k} = \hat{n}_k \cdot \hat{s}$ (cosine of incidence angle, $\hat{s}$ = unit vector toward Sun)
- $\mu_k = \hat{n}_k \cdot \hat{e}$ (cosine of emission angle, $\hat{e}$ = unit vector toward observer)
- $V_k(t) = 1$ if facet $k$ is visible and illuminated ($\mu_{0,k} > 0$ AND $\mu_k > 0$), otherwise $V_k(t) = 0$

The facet normals $\hat{n}_k$ rotate with the asteroid spin:

$$\hat{n}_k(t) = R(\hat{\omega}, \phi(t)) \cdot \hat{n}_k^{body}$$

where $R(\hat{\omega}, \phi(t))$ is the rotation matrix about spin axis $\hat{\omega}$ by angle $\phi(t) = \phi_0 + 2\pi(t - t_0)/P$.

### 1.5 Phase Angle Correction

The observed magnitude includes a phase-angle-dependent term (Muinonen et al. 2010 \cite{muinonen_etal_2010_phase}):

$$m_{obs}(t) = -2.5 \log_{10}[L(t)] + f(\alpha) + C$$

where $f(\alpha)$ is the phase function and $C$ includes distance corrections:

$$C = 5 \log_{10}(r \cdot \Delta)$$

with $r$ = heliocentric distance (AU), $\Delta$ = geocentric distance (AU).

## 2. Convex Shape Parameterization

### 2.1 Gaussian Surface Density (Area Vector) Representation

Following Kaasalainen & Torppa (2001) \cite{kaasalainen_torppa_2001}, a convex shape is parameterized by its Gaussian surface density $G(\hat{n})$, which gives the projected area per unit solid angle as a function of surface normal direction $\hat{n}$.

For a convex body, $G(\hat{n}) \geq 0$ everywhere, and $L(t)$ can be written as:

$$L(t) = \oint G(\hat{n}) \cdot S(\hat{n} \cdot \hat{s}, \hat{n} \cdot \hat{e}) \, d\Omega$$

where the integral is over all directions where $\hat{n} \cdot \hat{s} > 0$ and $\hat{n} \cdot \hat{e} > 0$.

### 2.2 Spherical Harmonics Expansion

We expand $G(\hat{n})$ in real spherical harmonics up to degree $l_{max}$ and order $m$:

$$G(\theta, \varphi) = \sum_{l=0}^{l_{max}} \sum_{m=-l}^{l} a_{lm} \cdot Y_l^m(\theta, \varphi)$$

where $Y_l^m$ are the real spherical harmonics and $a_{lm}$ are the shape coefficients.

For $l_{max} = 8$: total number of shape parameters = $(l_{max} + 1)^2 = 81$.

**Convexity constraint**: $G(\theta, \varphi) > 0$ for all $(\theta, \varphi)$.

### 2.3 Vertex-Facet Representation

Alternatively, the shape is represented as a polyhedron with $N_v$ vertices on a subdivided icosahedron. Each vertex $\mathbf{v}_i$ is parameterized by its radial distance from the center of mass:

$$\mathbf{v}_i = r_i \cdot \hat{d}_i$$

where $\hat{d}_i$ are fixed directions (icosahedral grid) and $r_i > 0$ are free parameters.

**Convexity constraint (vertex form)**: All dihedral angles between adjacent facets must be $\leq \pi$.

## 3. Loss Function

### 3.1 Chi-Squared Data Fit

For $N$ observed data points with magnitudes $m_i^{obs}$ and uncertainties $\sigma_i$:

$$\chi^2 = \sum_{i=1}^{N} \frac{(m_i^{obs} - m_i^{model})^2}{\sigma_i^2}$$

### 3.2 Regularization Terms

We include three regularization terms following Kaasalainen & Torppa (2001) \cite{kaasalainen_torppa_2001} and Torppa et al. (2003) \cite{torppa_etal_2003}:

#### R1: Smoothness Regularization

Penalizes roughness of the shape surface:

$$R_{smooth} = \sum_{k=1}^{N_f} \sum_{j \in \mathcal{N}(k)} \|\hat{n}_k - \hat{n}_j\|^2$$

where $\mathcal{N}(k)$ is the set of facets adjacent to facet $k$.

#### R2: Convexity Penalty

Penalizes non-convex features (used in convex inversion):

$$R_{convex} = \sum_{k=1}^{N_f} \sum_{j \in \mathcal{N}(k)} \max(0, \hat{n}_k \cdot (\mathbf{c}_j - \mathbf{c}_k))^2$$

where $\mathbf{c}_k$ is the centroid of facet $k$. This is zero for convex shapes and positive for concavities.

#### R3: Area Weighting / Uniformity Penalty

Prevents extreme facet area variation:

$$R_{area} = \sum_{k=1}^{N_f} \left(\frac{A_k}{\bar{A}} - 1\right)^2$$

where $\bar{A} = \frac{1}{N_f}\sum_k A_k$ is the mean facet area.

### 3.3 Total Objective Function

$$\mathcal{L} = \chi^2 + \lambda_s R_{smooth} + \lambda_c R_{convex} + \lambda_a R_{area}$$

where $\lambda_s, \lambda_c, \lambda_a > 0$ are regularization weights. Typical initial values:
- $\lambda_s = 1.0$ (smoothness)
- $\lambda_c = 10.0$ (strong convexity enforcement for convex inversion; set to 0 for genetic non-convex stage)
- $\lambda_a = 0.1$ (mild area uniformity)

## 4. Optimization: Levenberg-Marquardt Method

### 4.1 Parameter Vector

The full parameter vector for convex inversion:

$$\mathbf{p} = [\lambda_{pole}, \beta_{pole}, P, \phi_0, a_{00}, a_{1,-1}, a_{1,0}, a_{1,1}, \ldots, a_{l_{max},l_{max}}]$$

Dimension: $4 + (l_{max}+1)^2 = 85$ for $l_{max} = 8$.

### 4.2 Levenberg-Marquardt Update

At iteration $k$, the parameter update $\delta\mathbf{p}$ solves:

$$(J^T J + \lambda_{LM} \text{diag}(J^T J)) \cdot \delta\mathbf{p} = J^T \mathbf{r}$$

where:
- $J_{ij} = \partial r_i / \partial p_j$ is the Jacobian of the residual vector $\mathbf{r}$
- $r_i = (m_i^{obs} - m_i^{model}) / \sigma_i$
- $\lambda_{LM}$ is the damping parameter

Following Kaasalainen & Torppa (2001) \cite{kaasalainen_torppa_2001}:
- If $\chi^2$ decreases: accept step, $\lambda_{LM} \leftarrow \lambda_{LM} / 10$
- If $\chi^2$ increases: reject step, $\lambda_{LM} \leftarrow \lambda_{LM} \times 10$

### 4.3 Jacobian Computation

The Jacobian is computed analytically. For the brightness integral:

$$\frac{\partial L}{\partial a_{lm}} = \oint \frac{\partial G}{\partial a_{lm}} \cdot S(\mu_0, \mu) \, d\Omega = \oint Y_l^m(\hat{n}) \cdot S(\hat{n} \cdot \hat{s}, \hat{n} \cdot \hat{e}) \, d\Omega$$

For spin parameters, the derivatives involve the rotation matrix:

$$\frac{\partial L}{\partial P} = \sum_k S'(\mu_{0,k}, \mu_k) \cdot A_k \cdot \frac{\partial \hat{n}_k}{\partial P}$$

where $\frac{\partial \hat{n}_k}{\partial P} = \frac{\partial R}{\partial \phi} \cdot \frac{\partial \phi}{\partial P} \cdot \hat{n}_k^{body}$ and $\frac{\partial \phi}{\partial P} = -2\pi(t - t_0)/P^2$.

### 4.4 Convergence Criteria

Iteration terminates when any of:
1. $|\Delta \chi^2 / \chi^2| < 10^{-6}$ (relative improvement threshold)
2. $\|\delta\mathbf{p}\| / \|\mathbf{p}\| < 10^{-8}$ (parameter convergence)
3. Maximum iterations reached (default: 200)

## 5. Genetic Algorithm for Non-Convex Shapes

### 5.1 Chromosome Encoding

Following the SAGE approach of Bartczak & Dudziński (2018) \cite{bartczak_dudzinski_2018}, each individual in the population encodes vertex displacements on a subdivision mesh:

$$\text{Chromosome} = [r_1, r_2, \ldots, r_{N_v}]$$

where $r_i$ is the radial distance of vertex $i$ from the shape center. The base mesh is a subdivided icosahedron (typically 2–3 subdivision levels giving 162–642 vertices).

### 5.2 Fitness Function

$$F = \chi^2_{LC} + w_{self} P_{self} + w_{aspect} P_{aspect}$$

where:
- $\chi^2_{LC}$ is the lightcurve chi-squared (same as Section 3.1)
- $P_{self}$ penalizes self-intersecting triangles
- $P_{aspect}$ penalizes extreme triangle aspect ratios (degenerate facets)
- $w_{self} = 100$, $w_{aspect} = 1$ (typical weights)

### 5.3 Genetic Operators

**Selection**: Tournament selection with tournament size 3.

**Crossover**: Uniform crossover applied per-vertex:
$$r_i^{child} = \begin{cases} r_i^{parent_1} & \text{with probability } 0.5 \\ r_i^{parent_2} & \text{with probability } 0.5 \end{cases}$$

**Mutation**: Gaussian perturbation:
$$r_i' = r_i + \mathcal{N}(0, \sigma_{mut})$$

with adaptive mutation rate $\sigma_{mut}$ that decreases over generations:
$$\sigma_{mut}(g) = \sigma_0 \cdot \exp(-g / \tau)$$

where $g$ is the generation number and $\tau$ is the decay constant.

### 5.4 Elitism

The top 5% of individuals are preserved unchanged into the next generation.

### 5.5 Population Parameters

- Population size: $N_{pop} \geq 100$
- Generations: $N_{gen} \geq 500$
- Crossover rate: $p_c = 0.8$
- Initial mutation amplitude: $\sigma_0 = 0.05$ (fraction of mean radius)
- Mutation decay: $\tau = N_{gen} / 3$

## 6. Hybrid Pipeline

### 6.1 Stage 1: Convex Seed

1. Period search via Lomb-Scargle + PDM
2. Pole scanning: grid search over $(\lambda, \beta)$ at 10° resolution
3. Convex inversion at each grid point → select minimum $\chi^2$
4. Refine best pole + shape with Levenberg-Marquardt

### 6.2 Stage 2: Genetic Refinement

1. Initialize population: convex seed shape + random perturbations
   - Individual 1 = convex result (elite)
   - Individuals 2–$N_{pop}$: convex result + Gaussian noise $\mathcal{N}(0, 0.03)$
2. Fix spin parameters from Stage 1 (or allow small perturbations)
3. Run genetic algorithm for $N_{gen}$ generations
4. Best individual = final non-convex shape model

### 6.3 Output

- Shape model: vertex-facet mesh (.obj format)
- Spin vector: $(\lambda_{pole}, \beta_{pole})$ in ecliptic coordinates
- Rotation period: $P$ in hours
- Epoch: $t_0$ (JD)
- Chi-squared: final fit residual

## References

All equations derive from the following sources in `sources.bib`:
- Forward scattering model: \cite{kaasalainen_etal_2001}, \cite{kaasalainen_torppa_2001}
- Convex parameterization: \cite{kaasalainen_torppa_2001}, \cite{torppa_etal_2003}
- Loss function and regularization: \cite{kaasalainen_torppa_2001}, \cite{torppa_etal_2003}
- Levenberg-Marquardt optimization: \cite{kaasalainen_etal_2001}
- Phase angle correction: \cite{muinonen_etal_2010_phase}
- Genetic algorithm: \cite{bartczak_dudzinski_2018}
- Sparse data methodology: \cite{durech_etal_2009}, \cite{cellino_etal_2009}
- Multi-modal fusion: \cite{viikinkoski_etal_2015}
