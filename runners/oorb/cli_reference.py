"""The OpenOrb CLI as a reference for the in-process runner: it is never the timed path.

The runner (run_oorb.py) calls the patched pyoorb module in process. This module holds what the
agreement check needs to run the same rows through the `oorb` CLI that setup.sh builds beside it:
the .des orbit file, the shipped conf with n-body and the BC430 asteroids on, the CLI call and the
parsers of what it prints. Used by the tests (tests/test_agreement.py) and the local timing
script; the runner imports none of it.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

# ── oorb .des file format ────────────────────────────────────────
# oorb dispatches between two input parsers based on the file
# extension: `.orb` triggers `readOpenOrbOrbitFile` (a fixed-width
# 4-header-line format with column markers like `-0008-` / `-0074-`),
# while `.des` triggers `readDESOrbitFile` (the simpler "Data Exchange
# Standard" format used by MOPS / LSST).
#
# We use .des because the layout is straightforward whitespace-
# separated:
#
#   !!OID FORMAT x y z xdot ydot zdot H t_0 INDEX N_PAR MOID COMPCODE
#   <id> CAR <x> <y> <z> <vx> <vy> <vz> <H> <mjd_tt> 1 6 -1.0 OPENORB
#
# `CAR` = ecliptic Cartesian (the basis the harness prepares for OpenOrb, which `CAREQ` would make
# equatorial). The epoch is interpreted as MJD **TT**: empyrean prepares it in TT
# (the harness's adapter for oorb), so nothing is converted or approximated here.
_DES_HEADER = (
    "!!OID FORMAT x y z xdot ydot zdot H t_0 INDEX N_PAR MOID COMPCODE\n"
)


def write_des_file(
    path: Path,
    object_id: str,
    epoch_mjd_tdb: float,
    pos_au,
    vel_au_d,
    h_mag: float = 20.0,
) -> None:
    """Write a single equatorial-Cartesian orbit to an oorb .des file."""
    safe_id = "".join(ch if ch.isalnum() else "_" for ch in object_id)
    line = (
        f"{safe_id} CAR "
        f"{pos_au[0]:.16e} {pos_au[1]:.16e} {pos_au[2]:.16e} "
        f"{vel_au_d[0]:.16e} {vel_au_d[1]:.16e} {vel_au_d[2]:.16e} "
        f"{h_mag:.3f} {epoch_mjd_tdb:.10f} 1 6 -1.0 OPENORB\n"
    )
    path.write_text(_DES_HEADER + line)


def parse_propagated_state(path: Path) -> tuple[float, float, float, float, float, float, float]:
    """Parse a single Cartesian orbit row out of oorb's propagation output.

    Output layout (4 header lines + 1+ data lines):
        # Number  Ecliptic x  Ecliptic y  Ecliptic z  Ecliptic dx/dt ...
        # ...
        # ...
        # -----0001-----<>--------0039-------- ... markers ...
        <id> <x> <y> <z> <vx> <vy> <vz> <mjd_tt> <H> <G>

    The output is **always ecliptic-J2000 Cartesian** — the caller has to
    rotate to ICRF / equatorial-J2000 before comparing against empyrean.
    """
    for raw in path.read_text().splitlines():
        if not raw or raw.startswith("#"):
            continue
        parts = raw.split()
        # 10 fields: id x y z vx vy vz mjd H G
        if len(parts) < 7:
            continue
        try:
            # The seventh value is oorb's own output epoch, MJD TT (column 8).
            return (
                float(parts[1]),
                float(parts[2]),
                float(parts[3]),
                float(parts[4]),
                float(parts[5]),
                float(parts[6]),
                float(parts[7]) if len(parts) > 7 else float("nan"),
            )
        except ValueError:
            continue
    raise ValueError(f"no propagated state in {path}")


def parse_eph_basic(text: str) -> dict:
    """Parse the first row out of an `oorb --task=ephemeris` text dump.

    `oorb --task=ephemeris --separately` emits a fixed-column table;
    the first non-comment row carries the topocentric RA / Dec / Δ
    fields the runner needs. Layout (whitespace-separated):
        designation code MJD ra_deg dec_deg <...> Δ_au <...>
    Column indices vary across oorb releases — we probe by scanning
    for an unambiguous decimal-degree pair (RA, Dec) followed by a
    decimal AU range.
    """
    for raw in text.splitlines():
        if not raw or raw.startswith("#") or raw.lstrip().startswith("Desig"):
            continue
        parts = raw.split()
        if len(parts) < 6:
            continue
        # Fixed layout per the task's own header:
        #   #Designation Code MJD_UTC/UT1 Delta RA Dec dDelta/dt ...
        # (Delta in AU BEFORE RA/Dec in degrees — a positional read; the
        # previous plausibility-probe heuristic silently locked onto Delta
        # as RA.)
        try:
            rho_au = float(parts[3])
            ra_deg = float(parts[4])
            dec_deg = float(parts[5])
        except ValueError:
            continue
        if 0.0 <= ra_deg <= 360.0 and -90.0 <= dec_deg <= 90.0 and rho_au > 0.0:
            # The epoch oorb printed for this row (column 3, MJD UTC, 10 decimals), as printed.
            return {"ra_deg": ra_deg, "dec_deg": dec_deg, "rho_au": rho_au, "mjd_utc": float(parts[2])}
    raise ValueError("no ephemeris row recognized")


def run_oorb(
    bin_path: Path, args: list[str], env: dict[str, str]
) -> tuple[str, str, int]:
    proc = subprocess.run(
        [str(bin_path), *args],
        env=env,
        check=False,
        text=True,
        capture_output=True,
        timeout=120,
    )
    return proc.stdout, proc.stderr, proc.returncode




def write_conf(shipped: Path, conf_dir: Path) -> Path:
    """The shipped oorb.conf with n-body dynamics and the asteroid perturbers on,
    the one force model every row runs. Refuses a conf whose lines it cannot
    find, naming them, rather than running a different model."""
    text = shipped.read_text()
    for key in ("dynamical_model", "perturber.asteroids"):
        if len(re.findall(rf"(?m)^{re.escape(key)}:", text)) != 1:
            raise ValueError(f"{shipped}: expected one '{key}:' line")
    nbody = re.sub(r"(?m)^dynamical_model:.*$", "dynamical_model:      n-body", text)
    full = re.sub(r"(?m)^perturber\.asteroids:.*$", "perturber.asteroids: T", nbody)
    conf_dir.mkdir(parents=True, exist_ok=True)
    (conf_dir / "oorb.conf").write_text(full)
    return conf_dir / "oorb.conf"


