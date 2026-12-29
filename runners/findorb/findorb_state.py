"""find_orb's propagation and ephemeris of a SUPPLIED state: no observations, no fit.

``fo`` starts from a state vector given on its command line, so find_orb takes the catalog state
every other tool in the suite takes, and its propagation and ephemeris rows compare with theirs:

    fo -o<name> -c -q -i -x <config>/ -D environ.dat -O . -e out.txt -C <site> \\
       -E 0,17 | -E 5,17   '-vJD <epoch>,<x>,<y>,<z>,<vx>,<vy>,<vz>,eq[,A1=..,A2=..,A3=..]'

* ``-v`` is the state: an epoch and six numbers, heliocentric; ``eq`` makes the axes equatorial
  J2000 instead of ecliptic; ``A1=``, ``A2=``, ``A3=`` add non-gravitational terms with an
  inverse-square g(r) (``extract_state_vect_from_text``, ``elem_out.cpp``).
* ``-o`` makes ``fo`` write one placeholder observation with reference ``Dummy``. With only that,
  ``fetch_previous_solution`` takes the supplied state and returns before any improvement. A run
  that did fit writes ``covar.json``; that file's presence is refused here.
* The name given to ``-o`` matters. find_orb leaves a numbered asteroid out of its own BC-405
  perturbers by the number in its name (``load_object``, ``elem_out.cpp``), so a numbered object is
  given its number. Under any other name a body that is one of the perturbers attracts itself (Eros,
  with find_orb's own 300: 84 km from Horizons after 30 days instead of 0.3 m).
* The asteroids are JPL's sixteen (``findorb_common.JPL_SIXTEEN``), the bodies Horizons integrates.

Time. find_orb labels its time TT and looks DE440 up with that number unconverted
(``planet_posn_raw``, ``pl_cache.cpp``), so the clock it integrates in is DE440's own, TDB. It is
handed TDB epochs under its label and nothing is converted. Converting them to TT moves both ends
of the arc by up to 1.7 ms of a motion of 30 km/s: Eros at 30 days, 17.4 m from Horizons against
0.3 m.

Light deflection. ``DISABLE_LIGHT_BENDING`` (``environ.def``) turns the Sun's bending off, which
Horizons' astrometric places do not have; what is left is an iterated light time.

Output. ``VECTOR_OPTS=0,1,1`` asks for equatorial axes, au and au/day, find_orb's defaults; it has to
be written out, because the vector writer reads an unset length when the key is absent and crashes
(``ephem0.cpp``). ``fo`` returns 255 after a complete vector ephemeris, so a run is judged by the
row it wrote and by whether a signal ended it.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections import Counter
from pathlib import Path

JD_MJD = 2400000.5
TIMES_FILE = "times.txt"
OUT_FILE = "out.txt"
# The name of an object that has no number, and so is none of find_orb's perturbers.
UNNUMBERED = "DUMMY"
# environ.dat lines this stage adds to the ones the fit uses (findorb_common.environ_lines).
ENVIRON_EXTRA = (
    f"EPHEM_STEPS=1 t{TIMES_FILE}",  # "t<file>": evaluate at the instants the file lists
    "VECTOR_OPTS=0,1,1",
    "DISABLE_LIGHT_BENDING=1",
)
# -E: 0 state vectors, 5 rates (an observables row is the default type), 17 full precision.
STATE_VECTORS, OBSERVABLES = "0,17", "5,17"
# The Sun as find_orb's rovers.txt names it: vectors relative to it are heliocentric.
SUN_CODE = "Sun"
# The largest gap between the UTC find_orb prints and the UTC of the TDB instant it was asked for:
# TDB minus TT (under 1.7 ms) plus the printed step of 1e-9 day, 2 ms in all, in days.
UTC_LABEL_TOLERANCE_DAYS = 2.3e-8
# find_orb prints a vector row's Julian date to five decimals.
VECTOR_DATE_TOLERANCE_DAYS = 1.0e-5
TIMEOUT_S = 300.0

WANT_INPUT = {"frame": "icrf", "origin": "sun", "time_scale": "tdb", "distance_unit": "au"}


class StateRunError(RuntimeError):
    """fo gave no usable row for a supplied state; names why."""


def fixture_number(psv_path: Path) -> int | None:
    """The asteroid number in the fixture's ADES permID column, or None (unnumbered, or a comet).
    A missing fixture is an error: read as "unnumbered", it would let a perturber attract itself."""
    if not psv_path.is_file():
        raise StateRunError(f"no fixture {psv_path.name} to read the object's number from")
    header = None
    for line in psv_path.read_text().splitlines():
        if not line.strip() or line.startswith(("#", "!")):
            continue
        cols = [c.strip() for c in line.split("|")]
        if header is None:
            header = cols
            if "permID" not in header:
                return None
            continue
        i = header.index("permID")
        return int(cols[i]) if len(cols) > i and cols[i].isdigit() else None
    return None


def fo_name(number: int | None) -> str:
    """The object name for ``-o``: its number when it has one, so find_orb leaves it out of its own
    perturbers."""
    return str(number) if number else UNNUMBERED


def state_input(row: dict) -> dict | None:
    """The input the harness prepared for find_orb: the catalog state heliocentric, equatorial
    J2000, au and au/day, epochs MJD TDB. None when the plan row carries none."""
    inp = (row.get("tool_inputs") or {}).get("findorb")
    if inp is None:
        return None
    got = {k: inp.get(k) for k in WANT_INPUT}
    if got != WANT_INPUT:
        raise ValueError(f"the plan row's find_orb input is not heliocentric equatorial au in TDB: {got}")
    return inp


def nongrav_terms(row: dict) -> tuple[float, float, float]:
    """JPL's A1, A2, A3 of the row, au/day^2 (0.0 where the solution has none)."""
    return tuple(float(row.get(k) or 0.0) for k in ("ic_a1", "ic_a2", "ic_a3"))


def force_model_refusal(row: dict) -> str | None:
    """Why find_orb cannot hold the row's JPL force model, or None. Its ``-v`` state takes A1 to A3
    under an inverse-square law; it has no delay and no way to name another g(r) there. Such a row is
    named and never run. The words lead with the harness's own ("force model not supported")."""
    if not any(nongrav_terms(row)):
        return None
    missing = []
    if row.get("ic_non_grav_dt"):
        missing.append("DT")
    r0, alpha = row.get("ic_g_r0"), row.get("ic_g_alpha")
    inverse_square = (
        row.get("ic_g_k") == 0.0 and row.get("ic_g_m") == 2.0
        and r0 is not None and alpha is not None and abs(alpha * r0 * r0 - 1.0) < 1e-12
    )
    if not inverse_square:
        missing.append("g(r)")
    return f"force model not supported: {', '.join(missing)}" if missing else None


def state_argument(inp: dict, ng: tuple[float, float, float]) -> str:
    """The ``-v`` argument. One attached word: find_orb reads a following argument that begins with
    a minus sign as an empty one. All three A terms are named when any is non-zero, because
    find_orb takes the number of terms from the last one it reads."""
    words = [f"JD {inp['epoch_mjd'] + JD_MJD!r}"]
    words += [repr(float(v)) for v in (*inp["pos"], *inp["vel"])]
    words.append("eq")
    if any(ng):
        words += [f"A{i}={a!r}" for i, a in enumerate(ng, start=1)]
    return "-v" + ",".join(words)


def command(fo_bin: Path, cfg_dir: Path, name: str, output: str, site: str, state: str) -> list[str]:
    """The argument list of one run (``-o`` has to come first)."""
    return [
        str(fo_bin), f"-o{name}", "-c", "-q", "-i",
        "-x", f"{cfg_dir}{os.sep}", "-D", "environ.dat", "-O", ".",
        "-e", OUT_FILE, "-E", output, "-C", site, state,
    ]


def _run(cmd: list[str], work: Path, target_mjd_tdb: float) -> tuple[str, float]:
    """One ``fo`` run at one instant: (its output's one data row, wall clock in ms). Only the
    program is inside the timer. Raises StateRunError, with the time spent, when a signal ended it,
    it timed out, or it fitted an orbit."""
    # "OPTION T": the listed instants are in find_orb's own dynamical time.
    (work / TIMES_FILE).write_text(f"OPTION T\nJD {target_mjd_tdb + JD_MJD:.12f}\n")
    for stale in (OUT_FILE, "covar.json"):
        (work / stale).unlink(missing_ok=True)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, cwd=work, capture_output=True, text=True, timeout=TIMEOUT_S, check=False
        )
    except subprocess.TimeoutExpired:
        raise _timed(StateRunError(f"fo ran past {TIMEOUT_S:.0f} s"), t0) from None
    ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode < 0:
        raise _timed(StateRunError(f"fo was ended by signal {-proc.returncode}"), t0, ms)
    if (work / "covar.json").exists():
        raise _timed(StateRunError("fo fitted an orbit instead of taking the supplied state"), t0, ms)
    out = work / OUT_FILE
    lines = out.read_text().splitlines() if out.is_file() else []
    rows = [ln for ln in lines[1:] if ln.strip() and not ln.startswith("#")]
    if len(rows) != 1:
        raise _timed(
            StateRunError(f"fo wrote {len(rows)} rows for one instant (exit code {proc.returncode})"), t0, ms
        )
    return rows[0], ms


def vector_columns(line: str) -> tuple[float, list[float]]:
    """``(Julian date, [x, y, z])`` of one vector row. The writer prints each coordinate in exactly
    21 characters (``%21.16f``, ``ephem0.cpp``) with no space of its own, so past 100 au two columns
    touch: the row is read by width, not by spaces."""
    date = line.split(" ", 1)[0]
    if "-" in date[1:]:
        date = date[: date.index("-", 1)]
    at = len(date)
    fields = [line[at + 21 * k: at + 21 * (k + 1)] for k in range(3)]
    return float(date), [float(v) for v in fields]


def _timed(err: StateRunError, t0: float, ms: float | None = None) -> StateRunError:
    err.ms = ms if ms is not None else (time.perf_counter() - t0) * 1000.0
    return err


def propagate(row: dict, fo_bin: Path, cfg_dir: Path, work: Path, name: str) -> dict:
    """One propagation row: find_orb's heliocentric state at the target instant, as it wrote it."""
    inp = state_input(row)
    if inp is None:
        return {"fo_unsupported": "the plan row carries no input for find_orb"}
    cmd = command(fo_bin, cfg_dir, name, STATE_VECTORS, SUN_CODE, state_argument(inp, nongrav_terms(row)))
    try:
        line, ms = _run(cmd, work, inp["target_mjd"])
        try:
            jd, pos = vector_columns(line)
        except ValueError:
            raise _timed(StateRunError(f"fo's state vector does not read: {line[:80]!r}"), 0.0, ms) from None
        date = jd - JD_MJD
        if abs(date - inp["target_mjd"]) > VECTOR_DATE_TOLERANCE_DAYS:
            raise _timed(StateRunError(f"fo's row is for MJD {date}, not {inp['target_mjd']}"), 0.0, ms)
    except StateRunError as e:
        return {"fo_unsupported": str(e), "fo_time_ms": e.ms}
    return {
        "fo_native": {
            "frame": "icrf", "origin": "sun", "time_scale": "tdb", "distance_unit": "au",
            # The instant asked for: find_orb prints a date to 0.9 s, checked above, and the
            # contract says it reports no epoch of its own.
            "epoch_mjd": inp["target_mjd"],
            "pos": pos,
        },
        "fo_time_ms": ms,
    }


def ephemeris(row: dict, fo_bin: Path, cfg_dir: Path, work: Path, name: str) -> dict:
    """One ephemeris row: find_orb's astrometric RA/Dec and range from the row's site."""
    inp = state_input(row)
    if inp is None:
        return {"fo_unsupported": "the plan row carries no input for find_orb"}
    cmd = command(fo_bin, cfg_dir, name, OBSERVABLES, row["observer"], state_argument(inp, nongrav_terms(row)))
    try:
        line, ms = _run(cmd, work, inp["target_mjd"])
        words = line.split()
        if len(words) < 5:
            raise _timed(StateRunError(f"fo wrote {len(words)} columns for a sky position"), 0.0, ms)
        utc = float(words[0]) - JD_MJD
        want = inp["target_mjd_utc"]
        if want is not None and abs(utc - want) > UTC_LABEL_TOLERANCE_DAYS:
            raise _timed(StateRunError(f"fo's row is for MJD {utc} UTC, not {want}"), 0.0, ms)
    except StateRunError as e:
        return {"fo_unsupported": str(e), "fo_time_ms": e.ms}
    return {
        "fo_native_sky": {
            "frame": "icrf", "angle_unit": "deg", "range_unit": "au",
            "ra": float(words[1]), "dec": float(words[2]), "range": float(words[3]),
            "epoch_mjd": inp["target_mjd"], "time_scale": "tdb",
        },
        "fo_time_ms": ms,
    }


def takes(row: dict) -> bool:
    """Whether find_orb is asked for this plan row: a propagation or ephemeris row of the
    covariance-free arm (its ``-v`` takes a state and no covariance)."""
    if row.get("test_type") not in ("propagation", "ephemeris"):
        return False
    u = row.get("propagation_uncertainty")
    return u is None or u == "none" or u.startswith("none_")


def run_rows(plan_rows: list[dict], fo_bin: Path, cfg_dir: Path, work: Path, psv_dir: Path) -> list[dict]:
    """Every propagation and ephemeris row find_orb is asked for, one at a time, in plan order.
    ``work`` holds ``environ.dat`` (with ENVIRON_EXTRA) and the planetary ephemeris link."""
    names: dict[str, str | StateRunError] = {}
    out = []
    for row in plan_rows:
        if not takes(row):
            continue
        obj = row["object"]
        if obj not in names:
            try:
                names[obj] = fo_name(fixture_number(psv_dir / f"{obj.replace('/', '_')}.psv"))
            except StateRunError as e:
                names[obj] = e
        run = propagate if row["test_type"] == "propagation" else ephemeris
        rec = {"object": obj, "test_type": row["test_type"], "dt_days": row.get("dt_days", 0.0)}
        if row["test_type"] == "ephemeris":
            rec["observer"] = row["observer"]
        refusal = force_model_refusal(row)
        if isinstance(names[obj], StateRunError):
            rec["fo_unsupported"] = str(names[obj])
        elif refusal is not None:
            rec["fo_unsupported"] = refusal
        else:
            rec.update(run(row, fo_bin, cfg_dir, work, names[obj]))
        if rec.get("fo_unsupported") and refusal is None:
            print(f"  {obj} dt={rec['dt_days']:+.0f} {rec.get('observer', '')} FAIL: {rec['fo_unsupported']}")
        out.append(rec)
    refused = Counter(r["fo_unsupported"] for r in out if r.get("fo_unsupported"))
    for why, n in refused.items():
        print(f"  {n} rows not run or failed: {why}")
    return out
