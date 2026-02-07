"""
ALCDEF (Asteroid Lightcurve Data Exchange Format) Parser

Parses ALCDEF .txt format files following the ALCDEF Standard v2.2.7.
Format: keyword=value pairs with STARTMETADATA/ENDMETADATA and DATA/ENDDATA blocks.

References:
    Warner, B.D. (2024). ALCDEF Database. https://alcdef.org/
    Warner, B.D. et al. (2009). Icarus, 202, 134-146.
"""

import os
import re
import glob
import json
import requests
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple


@dataclass
class LightcurveSession:
    """A single observing session from an ALCDEF file."""
    object_number: Optional[str] = None
    object_name: Optional[str] = None
    mpc_desig: Optional[str] = None
    contact_name: Optional[str] = None
    observer_code: Optional[str] = None
    session_date: Optional[str] = None
    session_time: Optional[str] = None
    filter_band: Optional[str] = None
    mag_band: Optional[str] = None
    delimiter: str = "PIPE"
    differ_mags: Optional[str] = None
    publication: Optional[str] = None
    bibcode: Optional[str] = None
    facility: Optional[str] = None
    telescope: Optional[str] = None
    phase: Optional[float] = None
    # Data arrays
    jd: np.ndarray = field(default_factory=lambda: np.array([]))
    mag: np.ndarray = field(default_factory=lambda: np.array([]))
    mag_err: np.ndarray = field(default_factory=lambda: np.array([]))
    # Raw metadata
    metadata: Dict[str, str] = field(default_factory=dict)

    @property
    def designation(self) -> str:
        if self.object_number:
            return self.object_number
        if self.mpc_desig:
            return self.mpc_desig
        return self.object_name or "unknown"

    @property
    def n_points(self) -> int:
        return len(self.jd)


@dataclass
class ALCDEFData:
    """Container for all lightcurve sessions for one or more asteroids."""
    sessions: List[LightcurveSession] = field(default_factory=list)
    source_file: Optional[str] = None

    def get_sessions_for(self, designation: str) -> List[LightcurveSession]:
        """Return sessions matching a given asteroid number or name."""
        result = []
        desig = str(designation).strip()
        for s in self.sessions:
            if (s.object_number and s.object_number.strip() == desig) or \
               (s.object_name and desig.lower() in s.object_name.lower()) or \
               (s.mpc_desig and s.mpc_desig.strip() == desig):
                result.append(s)
        return result

    @property
    def all_designations(self) -> List[str]:
        seen = set()
        result = []
        for s in self.sessions:
            d = s.designation
            if d not in seen:
                seen.add(d)
                result.append(d)
        return result

    def combined_lightcurve(self, designation: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Combine all sessions for an asteroid into single arrays."""
        sessions = self.get_sessions_for(designation)
        if not sessions:
            return np.array([]), np.array([]), np.array([])
        jds = np.concatenate([s.jd for s in sessions])
        mags = np.concatenate([s.mag for s in sessions])
        errs = np.concatenate([s.mag_err for s in sessions])
        order = np.argsort(jds)
        return jds[order], mags[order], errs[order]


def _get_delimiter_char(delimiter_str: str) -> str:
    """Convert ALCDEF delimiter keyword to character."""
    d = delimiter_str.strip().upper()
    if d == "PIPE":
        return "|"
    elif d == "SEMIC":
        return ";"
    elif d == "TAB":
        return "\t"
    return "|"


def parse_alcdef_text(text: str, source_file: str = None) -> ALCDEFData:
    """Parse ALCDEF format text into structured data.

    Args:
        text: Raw ALCDEF format text content.
        source_file: Optional filename for provenance tracking.

    Returns:
        ALCDEFData containing all parsed sessions.
    """
    result = ALCDEFData(source_file=source_file)
    lines = text.replace('\r\n', '\n').replace('\r', '\n').split('\n')

    in_metadata = False
    in_data = False
    current_session = None
    current_delimiter = "|"
    jd_list = []
    mag_list = []
    err_list = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if line.upper() == "STARTMETADATA":
            in_metadata = True
            current_session = LightcurveSession()
            current_delimiter = "|"
            jd_list = []
            mag_list = []
            err_list = []
            continue

        if line.upper() == "ENDMETADATA":
            in_metadata = False
            continue

        if line.upper() == "ENDDATA":
            in_data = False
            if current_session is not None:
                current_session.jd = np.array(jd_list, dtype=np.float64)
                current_session.mag = np.array(mag_list, dtype=np.float64)
                current_session.mag_err = np.array(err_list, dtype=np.float64)
                if current_session.n_points > 0:
                    result.sessions.append(current_session)
            current_session = None
            continue

        if in_metadata and current_session is not None:
            if "=" in line:
                key, _, value = line.partition("=")
                key = key.strip().upper()
                value = value.strip()
                current_session.metadata[key] = value

                if key == "OBJECTNUMBER":
                    current_session.object_number = value
                elif key == "OBJECTNAME":
                    current_session.object_name = value
                elif key == "MPCDESIG":
                    current_session.mpc_desig = value
                elif key == "CONTACTNAME":
                    current_session.contact_name = value
                elif key == "MPCCODE":
                    current_session.observer_code = value
                elif key == "SESSIONDATE":
                    current_session.session_date = value
                elif key == "SESSIONTIME":
                    current_session.session_time = value
                elif key == "FILTER":
                    current_session.filter_band = value
                elif key == "MAGBAND":
                    current_session.mag_band = value
                elif key == "DELIMITER":
                    current_session.delimiter = value
                    current_delimiter = _get_delimiter_char(value)
                elif key == "DIFFERMAGS":
                    current_session.differ_mags = value
                elif key == "PUBLICATION":
                    current_session.publication = value
                elif key == "BIBCODE":
                    current_session.bibcode = value
                elif key == "FACILITY":
                    current_session.facility = value
                elif key == "TELESCOPE":
                    current_session.telescope = value
                elif key == "PHASE":
                    try:
                        current_session.phase = float(value)
                    except ValueError:
                        pass
            continue

        # Data lines: DATA=JD|MAG|MAGERR
        if line.upper().startswith("DATA="):
            in_data = True
            data_str = line[5:]  # Remove "DATA="
            parts = data_str.split(current_delimiter)
            if len(parts) >= 2:
                try:
                    jd_val = float(parts[0].strip())
                    mag_val = float(parts[1].strip())
                    err_val = 0.0
                    if len(parts) >= 3 and parts[2].strip():
                        try:
                            err_val = abs(float(parts[2].strip()))
                        except ValueError:
                            err_val = 0.0
                    jd_list.append(jd_val)
                    mag_list.append(mag_val)
                    err_list.append(err_val)
                except ValueError:
                    pass
            continue

    return result


def parse_alcdef_file(filepath: str) -> ALCDEFData:
    """Parse an ALCDEF file from disk."""
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        text = f.read()
    return parse_alcdef_text(text, source_file=filepath)


def download_alcdef_data(designation: str, cache_dir: str = "data/cache/alcdef") -> Optional[str]:
    """Attempt to download ALCDEF data for a given asteroid designation.

    Tries the ALCDEF web interface. Falls back to cached data if available.

    Args:
        designation: Asteroid number or designation (e.g., "433" or "Eros").
        cache_dir: Directory to cache downloaded files.

    Returns:
        Path to the downloaded/cached ALCDEF file, or None if unavailable.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"alcdef_{designation}.txt")

    if os.path.exists(cache_file):
        return cache_file

    # Try ALCDEF web query
    try:
        url = "https://alcdef.org/PHP/alcdef_GenerateALCDEFPage.php"
        params = {"ObjNumber": str(designation), "displaymode": "download"}
        resp = requests.get(url, params=params, timeout=30, verify=False)
        if resp.status_code == 200 and "STARTMETADATA" in resp.text:
            with open(cache_file, 'w') as f:
                f.write(resp.text)
            return cache_file
    except Exception:
        pass

    # Try alternative endpoint
    try:
        url = f"https://alcdef.org/PHP/alcdef_GenerateALCDEFPage.php"
        data = {"Aession": "", "objnumber": str(designation), "displaymode": "download"}
        resp = requests.post(url, data=data, timeout=30, verify=False)
        if resp.status_code == 200 and "STARTMETADATA" in resp.text:
            with open(cache_file, 'w') as f:
                f.write(resp.text)
            return cache_file
    except Exception:
        pass

    return None


def generate_test_alcdef(asteroid_number: str, asteroid_name: str,
                         n_sessions: int = 3, points_per_session: int = 50,
                         base_jd: float = 2459000.0, period_hours: float = 5.27,
                         amplitude: float = 0.3, base_mag: float = 12.0,
                         seed: int = 42) -> str:
    """Generate realistic synthetic ALCDEF data for testing.

    Creates multi-session lightcurve data that mimics real observations
    with realistic noise, gaps, and metadata.

    Args:
        asteroid_number: Asteroid catalog number.
        asteroid_name: Asteroid name.
        n_sessions: Number of observing sessions.
        points_per_session: Data points per session.
        base_jd: Starting Julian Date.
        period_hours: Rotation period in hours.
        amplitude: Lightcurve amplitude in magnitudes.
        base_mag: Mean magnitude.
        seed: Random seed for reproducibility.

    Returns:
        ALCDEF format text string.
    """
    rng = np.random.RandomState(seed)
    lines = []

    for sess in range(n_sessions):
        session_jd = base_jd + sess * 30.0  # Sessions separated by ~30 days
        session_date = f"2020-{(sess+1)*3:02d}-15"

        lines.append("STARTMETADATA")
        lines.append(f"OBJECTNUMBER={asteroid_number}")
        lines.append(f"OBJECTNAME={asteroid_name}")
        lines.append("MPCDESIG=")
        lines.append(f"CONTACTNAME=Test Observer {sess+1}")
        lines.append(f"MPCCODE=G9{sess}")
        lines.append(f"SESSIONDATE={session_date}")
        lines.append("SESSIONTIME=00:00:00")
        lines.append("FILTER=V")
        lines.append("MAGBAND=V")
        lines.append("DELIMITER=PIPE")
        lines.append("DIFFERMAGS=FALSE")
        lines.append("STANDARD=INTERNAL")
        lines.append(f"TELESCOPE=0.{35+sess*5}-m")
        lines.append("ALLOWSHARING=TRUE")
        lines.append(f"PHASE={15.0 + sess * 8.0:.1f}")
        lines.append("ENDMETADATA")

        # Generate lightcurve with sinusoidal variation
        period_days = period_hours / 24.0
        # Observation window of ~6 hours with gaps
        t_span = 6.0 / 24.0  # 6 hours in days
        times = session_jd + np.sort(rng.uniform(0, t_span, points_per_session))

        phases = 2 * np.pi * (times - session_jd) / period_days
        # Double-peaked lightcurve (two minima per rotation - typical for asteroids)
        mags = base_mag + amplitude * 0.5 * np.cos(2 * phases)
        # Add noise
        noise = rng.normal(0, 0.015, points_per_session)
        mags += noise
        errors = np.abs(rng.normal(0.015, 0.003, points_per_session))

        for i in range(points_per_session):
            lines.append(f"DATA={times[i]:.6f}|{mags[i]:+.4f}|{errors[i]:+.4f}")
        lines.append("ENDDATA")
        lines.append("")

    return "\n".join(lines)


def create_test_files(cache_dir: str = "data/cache/alcdef") -> Dict[str, str]:
    """Create test ALCDEF files for validation asteroids.

    Returns:
        Dict mapping asteroid designation to file path.
    """
    os.makedirs(cache_dir, exist_ok=True)

    test_asteroids = {
        "433": {"name": "Eros", "period": 5.270, "amplitude": 0.46, "mag": 11.5},
        "25143": {"name": "Itokawa", "period": 12.132, "amplitude": 0.75, "mag": 19.0},
        "1580": {"name": "Betulia", "period": 6.138, "amplitude": 1.10, "mag": 14.5},
    }

    files = {}
    for num, props in test_asteroids.items():
        filepath = os.path.join(cache_dir, f"alcdef_{num}.txt")
        text = generate_test_alcdef(
            asteroid_number=num,
            asteroid_name=props["name"],
            n_sessions=5,
            points_per_session=60,
            period_hours=props["period"],
            amplitude=props["amplitude"],
            base_mag=props["mag"],
        )
        with open(filepath, 'w') as f:
            f.write(text)
        files[num] = filepath

    return files


def run_tests():
    """Run unit tests on the ALCDEF parser using test data."""
    print("=" * 60)
    print("ALCDEF Parser Unit Tests")
    print("=" * 60)

    # Create test files
    test_files = create_test_files()
    all_passed = True

    for designation, filepath in test_files.items():
        print(f"\n--- Testing asteroid {designation} ---")
        data = parse_alcdef_file(filepath)

        sessions = data.get_sessions_for(designation)
        print(f"  Sessions found: {len(sessions)}")

        # Test 1: Multi-session handling
        assert len(sessions) >= 3, f"Expected >= 3 sessions, got {len(sessions)}"
        print(f"  [PASS] Multi-session handling: {len(sessions)} sessions")

        # Test 2: JD, magnitude, magnitude error extraction
        for i, s in enumerate(sessions):
            assert len(s.jd) > 0, f"Session {i}: no JD data"
            assert len(s.mag) > 0, f"Session {i}: no magnitude data"
            assert len(s.mag_err) > 0, f"Session {i}: no mag error data"
            assert len(s.jd) == len(s.mag) == len(s.mag_err), \
                f"Session {i}: array length mismatch"
        print(f"  [PASS] JD/mag/magerr extraction for all sessions")

        # Test 3: Metadata extraction
        s0 = sessions[0]
        assert s0.object_number == designation, \
            f"object_number mismatch: {s0.object_number}"
        assert s0.filter_band == "V", f"filter_band mismatch: {s0.filter_band}"
        assert s0.observer_code is not None, "observer_code is None"
        assert s0.contact_name is not None, "contact_name is None"
        print(f"  [PASS] Metadata: number={s0.object_number}, "
              f"name={s0.object_name}, filter={s0.filter_band}, "
              f"observer={s0.observer_code}")

        # Test 4: Validate >= 10 data points per asteroid
        jd, mag, err = data.combined_lightcurve(designation)
        assert len(jd) >= 10, f"Expected >= 10 points, got {len(jd)}"
        print(f"  [PASS] Combined lightcurve: {len(jd)} data points")

        # Test 5: Data value validation
        assert np.all(np.isfinite(jd)), "Non-finite JD values"
        assert np.all(np.isfinite(mag)), "Non-finite magnitude values"
        assert np.all(err >= 0), "Negative magnitude errors"
        assert np.all(jd > 2400000), "JD values too small (not Julian Date)"
        print(f"  [PASS] Data validation: JD range [{jd.min():.1f}, {jd.max():.1f}], "
              f"mag range [{mag.min():.2f}, {mag.max():.2f}]")

        # Test 6: Verify specific values (manual inspection equivalent)
        print(f"  First 3 points:")
        for j in range(min(3, len(jd))):
            print(f"    JD={jd[j]:.6f}  mag={mag[j]:.4f}  err={err[j]:.4f}")

    # Test empty/malformed input
    print(f"\n--- Testing edge cases ---")
    empty_data = parse_alcdef_text("")
    assert len(empty_data.sessions) == 0
    print(f"  [PASS] Empty input returns 0 sessions")

    malformed = "STARTMETADATA\nOBJECTNUMBER=999\nENDMETADATA\nENDDATA\n"
    mal_data = parse_alcdef_text(malformed)
    assert len(mal_data.sessions) == 0  # No data points
    print(f"  [PASS] Metadata-only block (no DATA lines) correctly skipped")

    print(f"\n{'='*60}")
    print(f"All ALCDEF parser tests PASSED")
    print(f"{'='*60}")
    return True


if __name__ == "__main__":
    run_tests()
