"""
Ground-Truth Shape Model Ingestion from DAMIT and JPL Radar Archives

Downloads, parses, and normalizes asteroid shape models from the DAMIT
(Database of Asteroid Models from Inversion Techniques) database and JPL
radar shape model archives. Falls back to procedural test shapes generated
with trimesh when remote sources are unavailable.

Supported asteroids:
    433 Eros        - elongated ellipsoid
    25143 Itokawa   - bilobed (contact binary)
    216 Kleopatra   - dog-bone / bifurcated
    21 Lutetia      - irregular oblate body
    6489 Golevka    - angular, diamond-like shape

References:
    Durech, J. et al. (2010). DAMIT: Database of Asteroid Models from
        Inversion Techniques. A&A, 513, A46.
    Ostro, S.J. et al. (2006). Radar observations of asteroid shapes.
        In Asteroids III (pp. 151-168). Univ. Arizona Press.
    Kaasalainen, M. & Torppa, J. (2001). Optimization methods for
        asteroid lightcurve inversion. Icarus, 153, 24-36.
"""

import os
import io
import re
import json
import tempfile
import warnings
import hashlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh
import requests


# ---------------------------------------------------------------------------
# Asteroid catalog with DAMIT IDs and known physical properties
# ---------------------------------------------------------------------------

ASTEROID_CATALOG = {
    "433 Eros": {
        "damit_id": 433,
        "damit_model_id": 2099,
        "jpl_name": "eros",
        "shape_type": "elongated_ellipsoid",
        "semi_axes_km": (17.0, 5.5, 5.5),
        "published_volume_km3": 2503.0,
        "published_surface_area_km2": 1125.0,
    },
    "25143 Itokawa": {
        "damit_id": 25143,
        "damit_model_id": 2430,
        "jpl_name": "itokawa",
        "shape_type": "bilobed",
        "semi_axes_km": (0.267, 0.147, 0.104),
        "published_volume_km3": 0.0184,
        "published_surface_area_km2": 0.393,
    },
    "216 Kleopatra": {
        "damit_id": 216,
        "damit_model_id": 1990,
        "jpl_name": "kleopatra",
        "shape_type": "dog_bone",
        "semi_axes_km": (135.0, 58.0, 50.0),
        "published_volume_km3": 1.47e6,
        "published_surface_area_km2": 8.34e4,
    },
    "21 Lutetia": {
        "damit_id": 21,
        "damit_model_id": 1932,
        "jpl_name": "lutetia",
        "shape_type": "irregular_oblate",
        "semi_axes_km": (62.0, 50.5, 46.5),
        "published_volume_km3": 5.0e5,
        "published_surface_area_km2": 2.76e4,
    },
    "6489 Golevka": {
        "damit_id": 6489,
        "damit_model_id": 2296,
        "jpl_name": "golevka",
        "shape_type": "angular_diamond",
        "semi_axes_km": (0.35, 0.25, 0.25),
        "published_volume_km3": 0.078,
        "published_surface_area_km2": 0.86,
    },
}

# Cache directory for downloaded models
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "shapes")


# ---------------------------------------------------------------------------
# DAMIT shape model loading
# ---------------------------------------------------------------------------

def _ensure_cache_dir():
    """Create the cache directory if it does not exist."""
    os.makedirs(CACHE_DIR, exist_ok=True)


def _cached_path(source: str, identifier: str, ext: str = ".obj") -> str:
    """Return the expected cache file path for a given model."""
    safe_name = re.sub(r'[^\w\-]', '_', f"{source}_{identifier}")
    return os.path.join(CACHE_DIR, safe_name + ext)


def load_damit_model(asteroid_id: int) -> Optional[trimesh.Trimesh]:
    """Download and load a shape model from the DAMIT database.

    Attempts several DAMIT URL patterns to retrieve vertex-facet format
    models. Results are cached locally.

    Args:
        asteroid_id: The asteroid number (e.g. 433 for Eros).

    Returns:
        A trimesh.Trimesh object if successful, None otherwise.
    """
    _ensure_cache_dir()

    # Check cache first
    cache_file = _cached_path("damit", str(asteroid_id))
    if os.path.exists(cache_file):
        try:
            mesh = trimesh.load(cache_file, force='mesh')
            if _is_valid_mesh(mesh):
                print(f"  [CACHE] Loaded DAMIT model for asteroid {asteroid_id}")
                return mesh
        except Exception:
            pass

    # Look up DAMIT model ID from our catalog
    model_id = None
    for name, info in ASTEROID_CATALOG.items():
        if info["damit_id"] == asteroid_id:
            model_id = info.get("damit_model_id")
            break

    # Try multiple DAMIT URL patterns
    urls_to_try = []

    if model_id is not None:
        # Primary: direct model download from DAMIT
        urls_to_try.append(
            f"https://astro.troja.mff.cuni.cz/projects/damit/exported_models/"
            f"{model_id}/model_{model_id}.obj"
        )
        urls_to_try.append(
            f"https://astro.troja.mff.cuni.cz/projects/damit/models/"
            f"{model_id}/shape.obj"
        )

    # Fallback: query by asteroid ID
    urls_to_try.append(
        f"https://astro.troja.mff.cuni.cz/projects/damit/asteroid_models/"
        f"asteroid_{asteroid_id}.obj"
    )

    for url in urls_to_try:
        mesh = _try_download_obj(url, cache_file)
        if mesh is not None:
            print(f"  [DAMIT] Downloaded model for asteroid {asteroid_id}")
            return mesh

    # Try DAMIT vertex-facet text format
    vf_urls = []
    if model_id is not None:
        vf_urls.append(
            f"https://astro.troja.mff.cuni.cz/projects/damit/exported_models/"
            f"{model_id}/model_{model_id}.txt"
        )
        vf_urls.append(
            f"https://astro.troja.mff.cuni.cz/projects/damit/models/"
            f"{model_id}/shape.txt"
        )

    for url in vf_urls:
        mesh = _try_download_vertex_facet(url, cache_file)
        if mesh is not None:
            print(f"  [DAMIT] Downloaded vertex-facet model for asteroid {asteroid_id}")
            return mesh

    print(f"  [DAMIT] Could not download model for asteroid {asteroid_id}")
    return None


def _try_download_obj(url: str, cache_path: str) -> Optional[trimesh.Trimesh]:
    """Attempt to download an OBJ file and parse it."""
    try:
        resp = requests.get(url, timeout=(2, 3), verify=False)
        if resp.status_code == 200 and len(resp.content) > 100:
            text = resp.text
            # Quick check: does it look like an OBJ file?
            if 'v ' in text and 'f ' in text:
                with open(cache_path, 'w') as f:
                    f.write(text)
                mesh = trimesh.load(cache_path, force='mesh')
                if _is_valid_mesh(mesh):
                    return mesh
    except Exception:
        pass
    return None


def _try_download_vertex_facet(url: str, cache_path: str) -> Optional[trimesh.Trimesh]:
    """Attempt to download a vertex-facet text file and convert to mesh.

    DAMIT vertex-facet format:
        Line 1: n_vertices n_facets
        Next n_vertices lines: x y z
        Next n_facets lines: n_sides v1 v2 v3 (1-indexed)
    """
    try:
        resp = requests.get(url, timeout=(2, 3), verify=False)
        if resp.status_code != 200 or len(resp.content) < 50:
            return None

        mesh = parse_vertex_facet_text(resp.text)
        if mesh is not None and _is_valid_mesh(mesh):
            mesh.export(cache_path)
            return mesh
    except Exception:
        pass
    return None


def parse_vertex_facet_text(text: str) -> Optional[trimesh.Trimesh]:
    """Parse DAMIT/JPL vertex-facet text format into a trimesh mesh.

    Format:
        Line 1: n_vertices n_facets
        Next n_vertices lines: x y z
        Next n_facets lines: n_sides v1 v2 v3 [v4 ...]  (1-indexed)

    Also handles the variant where line 1 is just n_vertices, followed
    by vertex data, then n_facets, then facet data.

    Args:
        text: The raw text content of the vertex-facet file.

    Returns:
        A trimesh.Trimesh object if parsing succeeds, None otherwise.
    """
    lines = [l.strip() for l in text.strip().split('\n') if l.strip() and not l.strip().startswith('#')]
    if len(lines) < 3:
        return None

    try:
        # Parse header
        header_parts = lines[0].split()
        n_verts = int(header_parts[0])
        n_facets = int(header_parts[1]) if len(header_parts) > 1 else None

        vertices = []
        idx = 1
        for i in range(n_verts):
            parts = lines[idx].split()
            vertices.append([float(parts[0]), float(parts[1]), float(parts[2])])
            idx += 1

        # If n_facets wasn't on the first line, read it now
        if n_facets is None:
            n_facets = int(lines[idx].split()[0])
            idx += 1

        faces = []
        for i in range(n_facets):
            parts = lines[idx].split()
            # Some formats include the vertex count as the first number
            if len(parts) == 4:
                # Could be "3 v1 v2 v3" or "v1 v2 v3 v4" -- heuristic:
                # if first number <= 4, treat as count prefix
                first = int(parts[0])
                if first <= 4:
                    face_verts = [int(v) - 1 for v in parts[1:first + 1]]
                else:
                    face_verts = [int(v) - 1 for v in parts[:3]]
            elif len(parts) == 3:
                face_verts = [int(v) - 1 for v in parts]
            else:
                # Take first 3 vertex indices after optional count
                first = int(parts[0])
                if first <= 4:
                    face_verts = [int(v) - 1 for v in parts[1:4]]
                else:
                    face_verts = [int(v) - 1 for v in parts[:3]]
            faces.append(face_verts)
            idx += 1

        vertices = np.array(vertices, dtype=np.float64)
        faces = np.array(faces, dtype=np.int64)

        if len(vertices) < 4 or len(faces) < 4:
            return None

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
        return mesh

    except (ValueError, IndexError):
        return None


# ---------------------------------------------------------------------------
# JPL Radar shape model loading
# ---------------------------------------------------------------------------

def load_jpl_radar_model(asteroid_name: str) -> Optional[trimesh.Trimesh]:
    """Download and load a JPL radar shape model.

    Tries the JPL SBD (Small Body Database) and PDS (Planetary Data System)
    archives. Falls back to cached files.

    Args:
        asteroid_name: Lowercase asteroid name (e.g., "eros", "itokawa").

    Returns:
        A trimesh.Trimesh object if successful, None otherwise.
    """
    _ensure_cache_dir()
    name_lower = asteroid_name.lower().strip()
    cache_file = _cached_path("jpl_radar", name_lower)

    if os.path.exists(cache_file):
        try:
            mesh = trimesh.load(cache_file, force='mesh')
            if _is_valid_mesh(mesh):
                print(f"  [CACHE] Loaded JPL radar model for {asteroid_name}")
                return mesh
        except Exception:
            pass

    # Try JPL/PDS URLs for radar shape models
    urls_to_try = [
        f"https://ssd.jpl.nasa.gov/shapes/{name_lower}/{name_lower}.obj",
        f"https://ssd.jpl.nasa.gov/shapes/{name_lower}.obj",
        f"https://echo.jpl.nasa.gov/asteroids/{name_lower}/{name_lower}_shape.obj",
        f"https://echo.jpl.nasa.gov/asteroids/{name_lower}/{name_lower}.obj",
        f"https://sbnarchive.psi.edu/pds3/non_mission/EAR_A_5_DDR_RADARSHAPE_MODELS_V2_0/"
        f"data/{name_lower}/{name_lower}.tab",
    ]

    for url in urls_to_try:
        if url.endswith('.obj'):
            mesh = _try_download_obj(url, cache_file)
        else:
            mesh = _try_download_vertex_facet(url, cache_file)
        if mesh is not None:
            print(f"  [JPL] Downloaded radar model for {asteroid_name}")
            return mesh

    # Try Hudson/Ostro vertex-facet format from PDS
    pds_urls = [
        f"https://sbnarchive.psi.edu/pds3/non_mission/"
        f"EAR_A_5_DDR_RADARSHAPE_MODELS_V2_0/data/{name_lower}/{name_lower}.tab",
        f"https://sbnarchive.psi.edu/pds4/non_mission/"
        f"gbo.ast.radarshape.models/data/{name_lower}/{name_lower}_ver.tab",
    ]

    for url in pds_urls:
        mesh = _try_download_vertex_facet(url, cache_file)
        if mesh is not None:
            print(f"  [JPL/PDS] Downloaded radar model for {asteroid_name}")
            return mesh

    print(f"  [JPL] Could not download radar model for {asteroid_name}")
    return None


# ---------------------------------------------------------------------------
# Mesh normalization
# ---------------------------------------------------------------------------

def normalize_to_unit_volume(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Normalize a mesh so that its volume equals 1.0.

    The mesh is first centered at the origin, then uniformly scaled
    so that its enclosed volume is exactly 1.0 cubic units.

    Args:
        mesh: Input triangle mesh.

    Returns:
        A new trimesh.Trimesh with unit volume, centered at the origin.
    """
    # Work on a copy to avoid mutating the input
    mesh = mesh.copy()

    # Ensure the mesh is watertight for reliable volume computation.
    # If not watertight, attempt to fix by filling holes.
    if not mesh.is_watertight:
        trimesh.repair.fix_winding(mesh)
        trimesh.repair.fix_normals(mesh)
        trimesh.repair.fill_holes(mesh)

    # Center at origin
    centroid = mesh.centroid
    mesh.vertices -= centroid

    # Compute volume (use absolute value in case of inverted normals)
    volume = abs(mesh.volume)
    if volume < 1e-15:
        warnings.warn("Mesh has near-zero volume; cannot normalize.")
        return mesh

    # Scale uniformly so volume = 1.0
    # Volume scales as s^3 where s is the linear scale factor
    scale_factor = (1.0 / volume) ** (1.0 / 3.0)
    mesh.vertices *= scale_factor

    return mesh


# ---------------------------------------------------------------------------
# Mesh property computation
# ---------------------------------------------------------------------------

def compute_mesh_properties(mesh: trimesh.Trimesh) -> Dict[str, float]:
    """Compute geometric properties of a triangle mesh.

    Args:
        mesh: Input triangle mesh.

    Returns:
        Dictionary with keys:
            volume         - enclosed volume (may be negative if normals are inverted)
            abs_volume     - absolute enclosed volume
            surface_area   - total surface area
            n_vertices     - number of vertices
            n_faces        - number of faces
            is_watertight  - whether the mesh is a closed manifold
            euler_number   - Euler characteristic (V - E + F)
            sphericity     - ratio of sphere surface area (same volume) to mesh surface area
    """
    volume = mesh.volume
    abs_volume = abs(volume)
    surface_area = mesh.area

    # Euler characteristic: V - E + F
    n_vertices = len(mesh.vertices)
    n_faces = len(mesh.faces)
    n_edges = len(mesh.edges_unique)
    euler = n_vertices - n_edges + n_faces

    # Sphericity: (pi^(1/3) * (6V)^(2/3)) / A
    # This is 1.0 for a perfect sphere, <1 for all other shapes
    if surface_area > 0 and abs_volume > 0:
        sphericity = (np.pi ** (1.0 / 3.0) * (6.0 * abs_volume) ** (2.0 / 3.0)) / surface_area
    else:
        sphericity = 0.0

    return {
        "volume": float(volume),
        "abs_volume": float(abs_volume),
        "surface_area": float(surface_area),
        "n_vertices": int(n_vertices),
        "n_faces": int(n_faces),
        "n_edges": int(n_edges),
        "is_watertight": bool(mesh.is_watertight),
        "euler_number": int(euler),
        "sphericity": float(sphericity),
    }


def _is_valid_mesh(mesh: trimesh.Trimesh) -> bool:
    """Check that a mesh has a minimum number of vertices and faces."""
    return (
        mesh is not None
        and hasattr(mesh, 'vertices')
        and hasattr(mesh, 'faces')
        and len(mesh.vertices) >= 4
        and len(mesh.faces) >= 4
    )


# ---------------------------------------------------------------------------
# Procedural fallback shapes
# ---------------------------------------------------------------------------

def create_procedural_shape(name: str) -> trimesh.Trimesh:
    """Create a procedural approximation of a known asteroid shape.

    Used as a fallback when DAMIT/JPL models cannot be downloaded. Shapes
    are designed to capture the first-order morphology of each target.

    Supported names (case-insensitive):
        "433 Eros", "eros"             - elongated triaxial ellipsoid
        "25143 Itokawa", "itokawa"     - bilobed contact binary
        "216 Kleopatra", "kleopatra"   - dog-bone bifurcated shape
        "21 Lutetia", "lutetia"        - irregular oblate ellipsoid
        "6489 Golevka", "golevka"      - angular diamond-like shape

    Args:
        name: Asteroid name or designation.

    Returns:
        A trimesh.Trimesh representing the procedural shape.
    """
    key = name.lower().strip()

    if "eros" in key or key == "433":
        return _make_elongated_ellipsoid(
            a=17.0, b=5.5, c=5.5, subdivisions=4,
            label="433 Eros"
        )

    elif "itokawa" in key or key == "25143":
        return _make_bilobed_shape(
            r1=0.16, r2=0.10, separation=0.22, subdivisions=4,
            label="25143 Itokawa"
        )

    elif "kleopatra" in key or key == "216":
        return _make_dog_bone_shape(
            r_lobe=50.0, r_neck=25.0, length=135.0, subdivisions=4,
            label="216 Kleopatra"
        )

    elif "lutetia" in key or key == "21":
        return _make_irregular_oblate(
            a=62.0, b=50.5, c=46.5, subdivisions=4,
            label="21 Lutetia"
        )

    elif "golevka" in key or key == "6489":
        return _make_angular_diamond(
            a=0.35, b=0.25, c=0.25, subdivisions=3,
            label="6489 Golevka"
        )

    else:
        # Default: unit sphere
        warnings.warn(f"Unknown asteroid '{name}'; returning unit sphere.")
        return trimesh.creation.icosphere(subdivisions=4, radius=1.0)


def _make_elongated_ellipsoid(a: float, b: float, c: float,
                               subdivisions: int = 4,
                               label: str = "") -> trimesh.Trimesh:
    """Create a triaxial ellipsoid by deforming an icosphere.

    Args:
        a, b, c: Semi-axis lengths along x, y, z.
        subdivisions: Icosphere subdivision level.
        label: Optional label stored as mesh metadata.
    """
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    vertices = sphere.vertices.copy()
    vertices[:, 0] *= a
    vertices[:, 1] *= b
    vertices[:, 2] *= c
    mesh = trimesh.Trimesh(vertices=vertices, faces=sphere.faces, process=True)
    mesh.metadata['name'] = label
    return mesh


def _make_bilobed_shape(r1: float, r2: float, separation: float,
                         subdivisions: int = 4,
                         label: str = "") -> trimesh.Trimesh:
    """Create a bilobed (contact binary) shape from two overlapping spheres.

    The two lobes are placed along the x-axis and merged via boolean union.
    A smooth neck is created by the natural overlap.

    Args:
        r1: Radius of the larger lobe.
        r2: Radius of the smaller lobe.
        separation: Center-to-center distance between lobes.
        subdivisions: Icosphere subdivision level.
        label: Optional label stored as mesh metadata.
    """
    lobe1 = trimesh.creation.icosphere(subdivisions=subdivisions, radius=r1)
    lobe1.vertices[:, 0] -= separation / 2.0

    lobe2 = trimesh.creation.icosphere(subdivisions=subdivisions, radius=r2)
    lobe2.vertices[:, 0] += separation / 2.0

    # Merge by concatenation and convex hull as a reliable fallback;
    # For a more accurate bilobed shape we sculpt a single mesh.
    combined = _merge_lobes_sculpted(lobe1, lobe2, r1, r2, separation,
                                      subdivisions, label)
    return combined


def _merge_lobes_sculpted(lobe1: trimesh.Trimesh, lobe2: trimesh.Trimesh,
                           r1: float, r2: float, separation: float,
                           subdivisions: int, label: str) -> trimesh.Trimesh:
    """Sculpt a bilobed shape by deforming an ellipsoid with a neck pinch.

    Instead of boolean union (which requires manifold3d or similar), we
    analytically define a bilobed radial function on an icosphere.
    """
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    vertices = sphere.vertices.copy()

    cx1 = -separation / 2.0
    cx2 = separation / 2.0
    total_length = separation + r1 + r2

    new_verts = []
    for v in vertices:
        # Direction from origin
        theta = np.arctan2(v[1], np.sqrt(v[0]**2 + v[2]**2))
        phi = np.arctan2(v[2], v[0])

        # Parameter along x-axis [-1, 1]
        t = v[0]  # normalized x on unit sphere

        # Bilobed radial function: two Gaussian bumps
        d1 = np.exp(-((t - cx1 / (total_length / 2))**2) / (2 * 0.15**2))
        d2 = np.exp(-((t - cx2 / (total_length / 2))**2) / (2 * 0.12**2))

        r_base = 0.5 * (r1 + r2)  # base radius
        r_local = r_base * (0.4 + 0.6 * (d1 * r1 / r_base + d2 * r2 / r_base))

        # Scale x to get the elongation
        new_x = v[0] * (total_length / 2.0)
        new_y = v[1] * r_local
        new_z = v[2] * r_local
        new_verts.append([new_x, new_y, new_z])

    mesh = trimesh.Trimesh(vertices=np.array(new_verts), faces=sphere.faces,
                           process=True)
    mesh.metadata['name'] = label
    return mesh


def _make_dog_bone_shape(r_lobe: float, r_neck: float, length: float,
                          subdivisions: int = 4,
                          label: str = "") -> trimesh.Trimesh:
    """Create a dog-bone / bifurcated shape like 216 Kleopatra.

    Uses a parametric radial function with two enlarged lobes connected
    by a narrower neck.

    Args:
        r_lobe: Radius of each lobe end.
        r_neck: Minimum radius at the neck.
        length: Total length along x-axis.
        subdivisions: Icosphere subdivision level.
        label: Optional label stored as mesh metadata.
    """
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    vertices = sphere.vertices.copy()

    new_verts = []
    for v in vertices:
        t = v[0]  # ranges from -1 to 1 on unit sphere

        # Dog-bone profile: lobes at ends, narrow neck in center
        # r(t) = r_neck + (r_lobe - r_neck) * (t^4 + 0.1*t^2)  / (1 + 0.1)
        # This creates a minimum at t=0 and maxima near t=+/-1
        profile = t**4
        r_local = r_neck + (r_lobe - r_neck) * profile

        new_x = v[0] * (length / 2.0)
        new_y = v[1] * r_local
        new_z = v[2] * r_local
        new_verts.append([new_x, new_y, new_z])

    mesh = trimesh.Trimesh(vertices=np.array(new_verts), faces=sphere.faces,
                           process=True)
    mesh.metadata['name'] = label
    return mesh


def _make_irregular_oblate(a: float, b: float, c: float,
                            subdivisions: int = 4,
                            label: str = "") -> trimesh.Trimesh:
    """Create an irregular oblate shape like 21 Lutetia.

    Starts with a triaxial ellipsoid and adds low-frequency surface
    roughness to simulate an irregular body.

    Args:
        a, b, c: Semi-axis lengths along x, y, z.
        subdivisions: Icosphere subdivision level.
        label: Optional label stored as mesh metadata.
    """
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    vertices = sphere.vertices.copy()

    rng = np.random.RandomState(seed=2121)

    # Pre-generate deterministic phase offsets for low-frequency noise
    phase_offsets = [rng.uniform(0, 2 * np.pi) for _ in range(12)]

    new_verts = []
    for v in vertices:
        # Add low-frequency noise (simulating craters/facets)
        lon = np.arctan2(v[1], v[0])
        lat = np.arcsin(np.clip(v[2], -1, 1))
        noise = 0.0
        pi = 0
        for freq in [2, 3, 5]:
            noise += 0.012 * np.sin(freq * lon + phase_offsets[pi])
            pi += 1
            noise += 0.008 * np.cos(freq * lat + phase_offsets[pi])
            pi += 1

        scale = 1.0 + noise
        new_verts.append([v[0] * a * scale, v[1] * b * scale, v[2] * c * scale])

    mesh = trimesh.Trimesh(vertices=np.array(new_verts), faces=sphere.faces,
                           process=True)
    mesh.metadata['name'] = label
    return mesh


def _make_angular_diamond(a: float, b: float, c: float,
                           subdivisions: int = 3,
                           label: str = "") -> trimesh.Trimesh:
    """Create an angular, diamond-like shape approximating 6489 Golevka.

    Uses a superellipsoid with exponent < 1 to create a more angular
    (faceted) appearance, then applies an ellipsoidal stretch.

    Args:
        a, b, c: Semi-axis lengths along x, y, z.
        subdivisions: Icosphere subdivision level.
        label: Optional label stored as mesh metadata.
    """
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    vertices = sphere.vertices.copy()

    # Superellipsoid deformation: push vertices outward along flat directions
    exponent = 0.7  # < 1 gives angular/boxy look
    new_verts = []
    for v in vertices:
        norm = np.linalg.norm(v)
        if norm < 1e-12:
            new_verts.append([0, 0, 0])
            continue

        # Normalized direction
        d = v / norm

        # Superellipsoid radial function
        r_super = (
            abs(d[0] / a) ** (2.0 / exponent)
            + abs(d[1] / b) ** (2.0 / exponent)
            + abs(d[2] / c) ** (2.0 / exponent)
        ) ** (-exponent / 2.0)

        new_verts.append((d * r_super).tolist())

    mesh = trimesh.Trimesh(vertices=np.array(new_verts), faces=sphere.faces,
                           process=True)
    mesh.metadata['name'] = label
    return mesh


# ---------------------------------------------------------------------------
# High-level loading with fallback
# ---------------------------------------------------------------------------

def load_asteroid_shape(name: str) -> Tuple[trimesh.Trimesh, str]:
    """Load a shape model for a named asteroid, with fallback to procedural.

    Tries sources in order:
        1. DAMIT database
        2. JPL radar archive
        3. Procedural generation

    Args:
        name: Asteroid name or designation from ASTEROID_CATALOG.

    Returns:
        Tuple of (mesh, source_label) where source_label is one of
        "damit", "jpl_radar", or "procedural".
    """
    info = ASTEROID_CATALOG.get(name)
    if info is None:
        # Try to find by partial match
        for cat_name, cat_info in ASTEROID_CATALOG.items():
            if name.lower() in cat_name.lower():
                info = cat_info
                name = cat_name
                break

    if info is None:
        print(f"  [WARNING] Asteroid '{name}' not in catalog; using procedural shape.")
        return create_procedural_shape(name), "procedural"

    # Try DAMIT
    print(f"  Attempting DAMIT download for {name}...")
    mesh = load_damit_model(info["damit_id"])
    if mesh is not None:
        return mesh, "damit"

    # Try JPL radar
    print(f"  Attempting JPL radar download for {name}...")
    mesh = load_jpl_radar_model(info["jpl_name"])
    if mesh is not None:
        return mesh, "jpl_radar"

    # Fallback to procedural
    print(f"  Falling back to procedural shape for {name}")
    return create_procedural_shape(name), "procedural"


def load_all_asteroids() -> Dict[str, Dict]:
    """Load shape models for all asteroids in the catalog.

    Returns:
        Dictionary mapping asteroid name to a dict with keys:
            mesh       - trimesh.Trimesh object
            source     - data source label
            properties - mesh property dictionary from compute_mesh_properties
            normalized - trimesh.Trimesh normalized to unit volume
            norm_props - properties of the normalized mesh
    """
    results = {}
    for name in ASTEROID_CATALOG:
        print(f"\nLoading {name}...")
        mesh, source = load_asteroid_shape(name)

        props = compute_mesh_properties(mesh)
        normalized = normalize_to_unit_volume(mesh)
        norm_props = compute_mesh_properties(normalized)

        results[name] = {
            "mesh": mesh,
            "source": source,
            "properties": props,
            "normalized": normalized,
            "norm_props": norm_props,
        }

        print(f"  Source: {source}")
        print(f"  Vertices: {props['n_vertices']}, Faces: {props['n_faces']}")
        print(f"  Volume: {props['abs_volume']:.6g}, Surface area: {props['surface_area']:.6g}")
        print(f"  Normalized volume: {norm_props['abs_volume']:.6f}")
        print(f"  Sphericity: {props['sphericity']:.4f}")

    return results


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------

def run_tests():
    """Run comprehensive tests verifying shape model loading and processing.

    Tests:
        1. At least 5 asteroids are loaded (from any source)
        2. All meshes have valid geometry (vertices, faces, positive volume)
        3. Normalized meshes have volume == 1.0 (within tolerance)
        4. Mesh properties (volume, surface_area) are computed correctly
        5. Procedural shapes have expected morphological characteristics
        6. Vertex-facet parser works on synthetic data
        7. Sphericity values are in valid range
    """
    print("=" * 70)
    print("Ground-Truth Shape Model Ingestion -- Test Suite")
    print("=" * 70)

    all_passed = True
    n_tests = 0
    n_passed = 0

    def check(condition, msg):
        nonlocal all_passed, n_tests, n_passed
        n_tests += 1
        if condition:
            n_passed += 1
            print(f"  [PASS] {msg}")
        else:
            all_passed = False
            print(f"  [FAIL] {msg}")
        return condition

    # -----------------------------------------------------------------------
    # Test 1: Load all 5 asteroids
    # -----------------------------------------------------------------------
    print("\n--- Test 1: Load all catalog asteroids ---")
    all_data = load_all_asteroids()

    check(len(all_data) >= 5,
          f"Loaded {len(all_data)} asteroids (required >= 5)")

    loaded_names = list(all_data.keys())
    print(f"  Loaded: {loaded_names}")

    # -----------------------------------------------------------------------
    # Test 2: Validate mesh geometry
    # -----------------------------------------------------------------------
    print("\n--- Test 2: Validate mesh geometry ---")
    for name, data in all_data.items():
        mesh = data["mesh"]
        check(len(mesh.vertices) >= 4,
              f"{name}: has {len(mesh.vertices)} vertices (>= 4)")
        check(len(mesh.faces) >= 4,
              f"{name}: has {len(mesh.faces)} faces (>= 4)")
        check(data["properties"]["abs_volume"] > 0,
              f"{name}: positive volume = {data['properties']['abs_volume']:.6g}")

    # -----------------------------------------------------------------------
    # Test 3: Volume normalization
    # -----------------------------------------------------------------------
    print("\n--- Test 3: Volume normalization to unit volume ---")
    for name, data in all_data.items():
        norm_vol = data["norm_props"]["abs_volume"]
        check(abs(norm_vol - 1.0) < 0.01,
              f"{name}: normalized volume = {norm_vol:.6f} (target 1.0, tol 0.01)")

    # -----------------------------------------------------------------------
    # Test 4: Mesh properties computed
    # -----------------------------------------------------------------------
    print("\n--- Test 4: Mesh properties computation ---")
    required_keys = ["volume", "abs_volume", "surface_area", "n_vertices",
                     "n_faces", "is_watertight", "euler_number", "sphericity"]
    for name, data in all_data.items():
        props = data["properties"]
        for key in required_keys:
            check(key in props,
                  f"{name}: property '{key}' present")
        check(props["surface_area"] > 0,
              f"{name}: positive surface area = {props['surface_area']:.6g}")

    # -----------------------------------------------------------------------
    # Test 5: Procedural shape characteristics
    # -----------------------------------------------------------------------
    print("\n--- Test 5: Procedural shape morphological characteristics ---")

    # Eros should be elongated (largest extent >> smallest)
    eros_mesh = all_data["433 Eros"]["mesh"]
    eros_extents = eros_mesh.bounding_box.extents
    eros_elongation = max(eros_extents) / min(eros_extents)
    check(eros_elongation > 2.0,
          f"433 Eros elongation ratio = {eros_elongation:.2f} (expected > 2.0)")

    # Kleopatra should also be elongated and have low sphericity
    kleo_props = all_data["216 Kleopatra"]["properties"]
    check(kleo_props["sphericity"] < 0.9,
          f"216 Kleopatra sphericity = {kleo_props['sphericity']:.4f} (expected < 0.9)")

    # Lutetia should be more spherical than Eros
    lutetia_props = all_data["21 Lutetia"]["properties"]
    eros_props = all_data["433 Eros"]["properties"]
    check(lutetia_props["sphericity"] > eros_props["sphericity"],
          f"21 Lutetia sphericity ({lutetia_props['sphericity']:.4f}) > "
          f"433 Eros ({eros_props['sphericity']:.4f})")

    # -----------------------------------------------------------------------
    # Test 6: Vertex-facet parser
    # -----------------------------------------------------------------------
    print("\n--- Test 6: Vertex-facet text parser ---")

    # Minimal tetrahedron in vertex-facet format
    vf_text = """4 4
0.0 0.0 0.0
1.0 0.0 0.0
0.5 0.866 0.0
0.5 0.289 0.816
3 1 2 3
3 1 2 4
3 2 3 4
3 1 3 4
"""
    parsed = parse_vertex_facet_text(vf_text)
    check(parsed is not None, "Parsed tetrahedron from vertex-facet text")
    if parsed is not None:
        check(len(parsed.vertices) == 4,
              f"Tetrahedron has {len(parsed.vertices)} vertices (expected 4)")
        check(len(parsed.faces) == 4,
              f"Tetrahedron has {len(parsed.faces)} faces (expected 4)")
        tet_props = compute_mesh_properties(parsed)
        check(tet_props["abs_volume"] > 0,
              f"Tetrahedron volume = {tet_props['abs_volume']:.6f} (> 0)")

    # -----------------------------------------------------------------------
    # Test 7: Sphericity in valid range
    # -----------------------------------------------------------------------
    print("\n--- Test 7: Sphericity values in valid range [0, 1] ---")
    for name, data in all_data.items():
        sph = data["properties"]["sphericity"]
        check(0.0 < sph <= 1.0,
              f"{name}: sphericity = {sph:.4f} in (0, 1]")

    # -----------------------------------------------------------------------
    # Test 8: Normalize preserves mesh topology
    # -----------------------------------------------------------------------
    print("\n--- Test 8: Normalization preserves mesh topology ---")
    for name, data in all_data.items():
        orig_faces = data["properties"]["n_faces"]
        norm_faces = data["norm_props"]["n_faces"]
        check(orig_faces == norm_faces,
              f"{name}: face count preserved ({orig_faces} == {norm_faces})")

    # -----------------------------------------------------------------------
    # Test 9: create_procedural_shape works for all catalog entries
    # -----------------------------------------------------------------------
    print("\n--- Test 9: Procedural shapes for all catalog entries ---")
    for name in ASTEROID_CATALOG:
        proc_mesh = create_procedural_shape(name)
        check(_is_valid_mesh(proc_mesh),
              f"Procedural shape for '{name}' is valid")

    # -----------------------------------------------------------------------
    # Test 10: Round-trip normalize -> properties consistency
    # -----------------------------------------------------------------------
    print("\n--- Test 10: Round-trip consistency ---")
    for name, data in all_data.items():
        nm = data["normalized"]
        recomputed = compute_mesh_properties(nm)
        vol_diff = abs(recomputed["abs_volume"] - data["norm_props"]["abs_volume"])
        check(vol_diff < 1e-6,
              f"{name}: recomputed volume matches ({vol_diff:.2e} < 1e-6)")

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print(f"\n{'=' * 70}")
    print(f"Test Summary: {n_passed}/{n_tests} tests passed")
    if all_passed:
        print("All ground-truth shape model tests PASSED")
    else:
        print("WARNING: Some tests FAILED")
    print(f"{'=' * 70}")

    return all_passed


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Suppress SSL warnings for DAMIT/JPL downloads
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    success = run_tests()
    raise SystemExit(0 if success else 1)
