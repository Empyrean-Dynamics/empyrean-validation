"""GRSS external-reference runner for the empyrean validation suite.

Replays the canonical test plan (`results/validation_plan.json`) through
**GRSS** — the Gauss-Radau Small-body Simulator (Makadia et al.,
github.com/rahil-makadia/grss): a C++ small-body propagation / orbit-
determination core behind a Python interface. GPL-3.0, so — like ASSIST,
jorbit and OrbFit — it is never linked into empyrean: `setup.sh` installs it
from PyPI into this directory's `.venv` and it is driven only as a subprocess.

GRSS covers all three axes the suite measures, and it is one of only two
external references here that ingests **radar** astrometry — so it turns radar
OD from a single-witness find_orb comparison into a real cross-check.

    propagation                replay the plan's IC to `t_mjd_tdb`
    ephemeris                  + observed RA/Dec/range for `observer`
    orbit_determination        fit `fixtures/psv/<object>.psv`
    orbit_determination_radar  fit `fixtures/psv-radar/<object>.psv`
                               (optical table + ADES `<radar>` table)

Two invocations, mirroring the find_orb runner: the default pass is plan-driven
and covers propagation / ephemeris / optical OD; `--radar` walks the
`fixtures/psv-radar/` directory instead and emits `orbit_determination_radar`
rows. The radar rows cannot come from the plan — `strip-plan` removes them
(`plan::PLAN_RUST_ONLY_TEST_TYPES`, empyrean-s1ab) — so the radar pass is
driven by the fixtures and started from the sidecar's `od_start`, exactly as
find_orb's is driven by the fixture directory.

Fields emitted (all `None` when not computed — never 0, never a copied input):

    grss_native                propagated position as GRSS returned it, labelled
                               (frame, origin, time scale, unit, epoch); propagation
                               rows. The harness converts it and derives every
                               difference with Horizons.
    grss_native_sky            GRSS's RA/Dec (arcsec, ICRF) and one-way light time
                               (days); ephemeris rows
    grss_pos_au                fitted position (AU, ICRF, SSB)               OD rows
    grss_vel_au_d              velocity (AU/day)
    grss_cov                   the fit's 6x6 state covariance, same frame, epoch
                               and units (OD rows)
    grss_od_start              the start the fit was given: GRSS cannot start from
                               observations alone, so it is started from an IOD-sized
                               random offset of JPL's orbit the harness drew (seed,
                               draw index, achieved offsets)             OD rows
    grss_time_ms               wall clock for this row
    grss_epoch_mjd_tdb         fit epoch (MJD TDB)                  OD rows
    grss_rms_ra_arcsec         post-fit RA·cos(Dec) residual RMS    OD rows
    grss_rms_dec_arcsec        post-fit Dec residual RMS            OD rows
    grss_rms_arcsec            combined RA·cosδ+Dec RMS (find_orb / OrbFit
                               convention, comparable to
                               `od_rms_combined_arcsec`)            OD rows
    grss_weighted_rms          dimensionless weighted RMS ≈ √(χ²/n)  OD rows
    grss_chi2 / grss_reduced_chi2                                   OD rows
    grss_converged             LSQ reached GRSS's convergence test  OD rows
    grss_iterations            LSQ iterations run                   OD rows
    grss_n_obs_used            accepted OPTICAL observations        OD rows
    grss_n_obs_rejected        auto+force-rejected optical          OD rows
    grss_n_obs_unsupported     observations GRSS cannot ingest at
                               all (star catalog outside its ADES
                               table), excluded before the fit     OD rows
    grss_rms_delay_us          post-fit delay residual RMS (µs)   radar rows
    grss_rms_doppler_hz        post-fit Doppler residual RMS (Hz) radar rows
    grss_n_delay_used          accepted delay measurements       radar rows
    grss_n_doppler_used        accepted Doppler measurements     radar rows
    grss_sigma_pos_km          1σ position from the fitted 6×6      OD rows
    grss_model_note            a known, quantified difference between GRSS's
                               force model and the plan's — so no row can be
                               read in isolation as like-for-like
    grss_error                 why this row produced nothing
    grss_error_kind            what kind of failure it was, on an orbit-determination
                               fit: `no_start`, `no_input`, `crashed`, `timeout`,
                               `exception` or `not_converged` (absent on older data)
    grss_od_nongrav_gravity_only  true when the fit was told no A term (OD rows)
    grss_od_nongrav_a          A1, A2, A3 in au/day^2 the fit ended with: fitted for an
                               estimated term, 0.0 for a held one (OD rows with A terms)
    grss_od_nongrav_g          the g(r) constants [alpha, r0, m, n, k] of that model
    grss_od_nongrav_dt_modelled  false: GRSS has no delay term and never estimates DT

The radar residual columns are new to the suite: no other channel reports a
delay/Doppler post-fit RMS, and `grss_n_delay_used` / `grss_n_doppler_used`
pair directly with JPL's own `ref_od_n_del_obs_used` / `ref_od_n_dop_obs_used`
from the SBDB merge.

── What this runner does NOT hide ────────────────────────────────────────────

Every one of these is a real property of the comparison, stamped or logged
rather than smoothed over:

* **Planetary ephemeris.** GRSS's `PropSimulation` takes a DE kernel case.
  `--de-kernel 440` (default) is DE440 + the short-span SB441-N16, 1550-2650,
  ~235 MB; `--de-kernel 441` is DE441 + the long-span SB441-N16 and needs a
  tool-set folder carrying them (`GRSS_DE_KERNEL=441` at setup). The validation grid lies entirely inside
  DE440's span. Whichever is used is stamped into every row's
  `source_version`, and the required kernels are verified present and
  non-empty before a single row is computed.

* **Non-gravitational forces are the plan's, held fixed.** The Marsden
  A1/A2/A3 + g(r) parameters on the plan row are passed to GRSS verbatim, for
  propagation and as `nongrav_info` for the fit. GRSS *can* solve for
  A1/A2/A3, and does not here: the plan's `orbit_determination` axis is a
  6-parameter state fit, and solving non-grav would be answering a different
  question (that is the `non_grav_recovery` axis). Consequence, stated because
  it is visible in the numbers: an object whose plan IC carries A1=A2=A3=0
  while JPL's own solution fits a Yarkovsky term will show a real trend in its
  radar delay residuals. Bennu is the worked example.

* **The non-grav time delay DT cannot be modelled at all.** GRSS's
  `NongravParameters` exposes A1/A2/A3 + alpha/r0/m/n/k and no DT term, so the
  plan's `ic_non_grav_dt` has nowhere to go. Five catalog objects carry one —
  67P (+45.689 d), 103P/Hartley 2 (+12.234), 46P/Wirtanen (−14.148),
  2I/Borisov (−65.130), 3I/ATLAS (+9.479). The runner still runs them and
  every such row carries `grss_model_note`, with the object logged once and
  restated in the executive summary, so the offset (measured at 1377 / 3287 /
  24036 / 4668 km, propagation p50, against 4 m for the rest of the catalog)
  reads as a model difference. The harness does not score them: GRSS's
  contract holds A1, A2, A3 and g(r) and no delay, so these objects are
  excluded from its propagation and ephemeris cells as "force model not
  supported: DT".

* **Self-perturbers.** GRSS's default body set is the Sun, planets, Moon,
  Pluto and the SB441-N16 asteroids — four of which the suite propagates AS
  test objects (Vesta, Pallas, Hygiea, Iris). Left alone, the object would
  perturb itself through a 1/r² singularity: measured 1.0e12 km at ±15 yr for
  Vesta. GRSS has per-body removal, so the offending perturber is dropped
  with `remove_body` and the removal is logged per row. The removal set is
  the union of the plan's own `excluded_perturbers_naif` (authoritative,
  matched by SPICE id) and any default perturber whose name equals the object
  name (the plan populates the field on OD rows only).

* **Radar bounce point.** ADES `com=0` records are surface-bounce
  measurements; correcting them needs the body radius, which the plan does
  not carry, so GRSS integrates with `radius=0` (centre-of-mass geometry).
  Reported per object on stderr and on the row in `grss_model_note`. Only
  Eros's fixture has `com=0` records (2 of 6), and its delay residual RMS is
  correspondingly the set's largest at 11.95 µs.

* **Uncertainty axis.** Plan rows are emitted once per (object, test type,
  dt, observer): the `first_order` duplicates are skipped, because
  GRSS propagates state only here and a covariance-mode row would be the same
  computation twice. `merge-external` keys GRSS's propagation / ephemeris
  rows without the uncertainty tag, so one GRSS row attaches to both empyrean
  modes — the same convention the OpenOrb runner uses.

* **GRSS cannot start from observations alone, so its OD fits are started
  from an IOD-sized offset of JPL's orbit.** GRSS's LSQ needs an initial
  orbit and the engine returns none to give it. The start is never JPL's
  orbit and never a default: its size is kete's measured initial-orbit
  distance from JPL's orbit (`fixtures/od-start-scale.json`), its direction a
  seeded draw on JPL's covariance in its own element space (`src/od_start.rs`),
  drawn once by `strip-plan` into the tool-inputs sidecar (`od_start`) and the
  same for OrbFit. The start is propagated by GRSS to the fit epoch; an object
  with no start is refused by name (`grss_error`); every fit row carries
  `grss_od_start` (seed, draw index, achieved offsets). Unlike find_orb /
  layup, which run their own initial orbit determination.

* **Analytic partials.** GRSS can build the measurement partials from its
  propagated state-transition matrix instead of by finite-differencing 12
  extra trajectories. That is the default here (measured: 2.7 s vs 8.3 s on
  Apophis optical+radar, results equal to 6 significant figures);
  `--numeric-partials` selects the finite-difference path.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "toolinputs"))
import tool_inputs  # noqa: E402

# The observation times the harness prepared with the engine (`empyrean-validation obs-times`):
# `obsTime` without its trailing Z -> {mjd_utc, mjd_tdb}. This runner converts no time.
_OBS_TIMES: dict[str, dict[str, float]] | None = None


def _load_obs_times(path: Path) -> None:
    global _OBS_TIMES
    try:
        _OBS_TIMES = json.loads(path.read_text())
    except OSError as e:
        raise FileNotFoundError(
            f"observation times {path}: {e}. `empyrean-validation obs-times` writes it."
        ) from e


def _prepared_time(obs_time: str) -> dict[str, float]:
    """The harness's UTC and TDB MJD of one `obsTime`, or a refusal naming it."""
    if _OBS_TIMES is None:
        raise RuntimeError("no --obs-times file was given: the harness prepares every observation time")
    key = str(obs_time).strip().rstrip("Z")
    try:
        return _OBS_TIMES[key]
    except KeyError:
        raise KeyError(f"obsTime {key!r} is not in the harness's prepared observation times") from None

# Test types this runner replays from the plan. The narrower recovery axes
# (non_grav_recovery / dt_recovery / photometry_recovery / thrust_recovery) are
# deliberately absent: they ask for fitted non-grav / DT / H-G / thrust
# parameters, and this runner holds all of those fixed (see the module
# docstring). A row emitted for one of them would carry a state-only fit under
# a name that promises something else.
_PLAN_TEST_TYPES = ("propagation", "ephemeris", "orbit_determination")

# SPICE kernels GRSS opens, by `--de-kernel` case. setup.sh stages exactly
# these from the grss/ folder of the third-party tool set; a fit or propagation
# against a missing or truncated kernel is a hard stop, not a degraded run.
# (GRSS's get_kernels.py also downloads pck00011.tpc, which GRSS never opens.)
_KERNELS_COMMON = (
    "earth_latest.bpc",
    "earth_historic.bpc",
    "earth_predict.bpc",
    "moon_pa_de440.bpc",
)
# The other files GRSS opens under its package directory, which it would
# otherwise download: the low-resolution EFCC18 debiasing table every optical
# fit reads, and the observatory tables (`import grss` reads special_codes.json;
# fits and ephemerides read codes.json). setup.sh copies all three from the same
# folder.
_ASTROMETRY_TABLES = (
    "debias/lowres_data/bias.dat",
    "fit/codes.json",
    "fit/special_codes.json",
)
_KERNELS_BY_DE = {
    440: ("de440.bsp", "sb441-n16s.bsp"),
    441: ("de441.bsp", "sb441-n16.bsp"),
}


# ── grss import ─────────────────────────────────────────────


def _grss_package_dir() -> Path:
    """GRSS's package directory, found without importing it (the import runs
    `grss.utils.initialize()`)."""
    import importlib.util

    spec = importlib.util.find_spec("grss")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("ERROR: the grss package is not importable; run runners/grss/setup.sh first.")
    return Path(next(iter(spec.submodule_search_locations)))


def _check_astrometry_tables(grss_path: Path) -> None:
    """Fail, naming each one, when a table GRSS opens under its package
    directory is absent or empty: GRSS would download it, and a validation run
    downloads nothing."""
    missing = []
    for rel in _ASTROMETRY_TABLES:
        p = grss_path / rel
        if not p.is_file():
            missing.append(f"{p} (absent)")
        elif p.stat().st_size == 0:
            missing.append(f"{p} (zero bytes)")
    if missing:
        raise SystemExit(
            "ERROR: GRSS's astrometry tables are not staged:\n"
            + "".join(f"       - {m}\n" for m in missing)
            + "       runners/grss/setup.sh copies them from the grss/ folder of the\n"
            "       third-party tool set; the run never downloads them."
        )


def _freshen_observatory_codes() -> None:
    """Keep GRSS from re-fetching the MPC observatory codes at import time.

    `grss.utils.initialize()` re-downloads `fit/codes.json` from the MPC API
    whenever the file is more than a day old. `setup.sh` copied that file from
    the third-party tool set, which is the input of record for the run, and a
    validation run is sealed from the MPC, so the refresh can only fail and take
    the leg with it. Every table is checked first, by name; then codes.json's
    modification time is refreshed (on the copy, never the pooled bytes) so
    GRSS's age check passes, and the log says so.
    """
    grss_path = _grss_package_dir()
    _check_astrometry_tables(grss_path)
    codes = grss_path / "fit" / "codes.json"
    os.utime(codes, None)
    print(
        f"  observatory codes: {codes} from the third-party tool set; GRSS's daily "
        "refresh is suppressed, the run is sealed from the MPC",
        file=sys.stderr,
    )


def _import_grss():
    """Import `grss`, with its import-time kernel download suppressed.

    `grss.utils.initialize()` runs on import and shells out to the package's
    own `get_kernels.py`, which pulls the FULL 4.4 GB kernel set — including
    DE441 — regardless of what this run needs. `setup.sh` has already staged
    exactly the kernels for the requested `--de-kernel` case and verified
    their sizes, so the shell-outs are blocked here and what they would have
    provided is asserted instead by `_check_kernels`.

    The block is scoped to the import and reported, so a future grss release
    that shells out for something else shows up in the log rather than
    silently not happening.
    """
    _freshen_observatory_codes()

    real_system = os.system
    blocked: list[str] = []

    def _guard(cmd: str) -> int:
        blocked.append(cmd)
        return 0

    os.system = _guard
    try:
        import grss
    finally:
        os.system = real_system

    for cmd in blocked:
        script = cmd.split()[-1] if cmd.split() else cmd
        print(
            f"  note: suppressed grss's import-time shell-out to {script} "
            "(setup.sh stages the kernels and tables from the third-party tool set)",
            file=sys.stderr,
        )
    return grss


def _check_kernels(kernel_dir: Path, de_kernel: int) -> None:
    """Fail loudly when a kernel GRSS will open is absent or empty.

    GRSS opens its kernels lazily, so a missing DE file surfaces as a
    mid-integration SPICE error on some later row, or — worse — as a state
    that is merely wrong. Check up front and name the fix.
    """
    required = list(_KERNELS_COMMON) + list(_KERNELS_BY_DE[de_kernel])
    missing = []
    for name in required:
        p = kernel_dir / name
        if not p.is_file():
            missing.append(f"{name} (absent)")
        elif p.stat().st_size == 0:
            missing.append(f"{name} (zero bytes)")
    if missing:
        print(
            f"ERROR: GRSS kernel directory {kernel_dir} is not usable for "
            f"--de-kernel {de_kernel}:\n"
            + "".join(f"       - {m}\n" for m in missing)
            + "       Run runners/grss/setup.sh"
            + (f" with GRSS_DE_KERNEL={de_kernel}" if de_kernel != 440 else "")
            + " to stage and verify them.\n"
            "       Propagating against a missing kernel yields a wrong state, "
            "not an error, so this is a hard stop.",
            file=sys.stderr,
        )
        raise SystemExit(1)


# ── provenance ──────────────────────────────────────────────


def _source_version(grss, de_kernel: int, analytic: bool) -> str:
    """Provenance string stamped on every grss-channel row.

    Carries the DE kernel case and the partials mode as well as the version,
    because both change the numbers: they are properties of the comparison,
    not of the installation.
    """
    try:
        ver = grss.__version__
    except Exception as e:  # noqa: BLE001
        ver = f"unknown ({e})"
    partials = "STM partials" if analytic else "finite-difference partials"
    return f"grss {ver} (DE{de_kernel}+SB441-N16, {partials})"


def grss_settings(ctx: dict) -> dict:
    """GRSS's configuration for this run, stamped on every row."""
    return {
        "kernels": f"DE{ctx['de_kernel']} + SB441-N16",
        "self_perturbers": "the object's own perturber removed with remove_body "
        "(the plan's excluded_perturbers_naif, or a default perturber of the same name)",
        "partials": "STM" if ctx["analytic_partials"] else "finite difference",
        "od_max_iterations": str(ctx["n_iter_max"]),
        "radar_bounce": "centre of mass (radius 0) for com=0 records",
        "uncertainty": "state only (covariance rows are not replayed)",
    }


# ── force model ─────────────────────────────────────────────


def _nongrav_dict(row: dict) -> dict:
    """The plan row's Marsden parameters in GRSS's `nongrav_info` shape.

    GRSS's defaults for an un-fitted body are A1=A2=A3=0, alpha=1, r0=1 AU,
    m=2, n=0, k=0 — identical to the plan's defaults for an asteroid, so a row
    with no non-grav data maps to a pure-gravity force model either way.
    """
    return {
        "a1": row.get("ic_a1") or 0.0,
        "a2": row.get("ic_a2") or 0.0,
        "a3": row.get("ic_a3") or 0.0,
        "alpha": row.get("ic_g_alpha") or 1.0,
        "r0_au": row.get("ic_g_r0") or 1.0,
        "m": row.get("ic_g_m") or 2.0,
        "n": row.get("ic_g_n") or 0.0,
        "k": row.get("ic_g_k") or 0.0,
    }


# The Marsden water-sublimation g(r) law (Marsden, Sekanina & Yeomans 1973), the constants kete's
# `new_comet` and the engine use too; the law JPL's own solutions match at every rung the suite
# holds when a record names none (tests/nongrav_law_measurement.rs). They are the law's form, not
# a JPL fit result. The A terms start at 0.0: the fit estimates the ones it is told to.
OD_GR_LAW = {
    "alpha": 0.1112620426,
    "r0_au": 2.808,
    "m": 2.15,
    "n": 5.093,
    "k": 4.6142,
}

# `grss_error_kind` of an orbit-determination fit that has no result, one per way it can fail.
KIND_NO_START = "no_start"  # the harness drew no start for the object (or one that is JPL's orbit)
KIND_NO_INPUT = "no_input"  # a plan row, fixture or sidecar record the fit needs is missing
KIND_CRASHED = "crashed"  # the fit process died on a signal or exited without a result
KIND_TIMEOUT = "timeout"  # the fit process ran past GRSS_FIT_TIMEOUT_S
KIND_EXCEPTION = "exception"  # the fit raised
KIND_NOT_CONVERGED = "not_converged"  # the LSQ ended without converging (last iterate written)


class FitRaised(Exception):
    """A fit that raised, with the wall time the attempt cost. The worker carries the time to the
    parent and the row keeps it: a failed attempt is timed like a converged one."""

    def __init__(self, error: Exception, time_ms: float):
        super().__init__(str(error))
        self.error = error
        self.time_ms = time_ms


def _failure(msg: str, kind: str, **extra) -> dict:
    """An orbit-determination fit's failure: its reason and its kind, which the harness maps to
    a named category on the card. Never one phrase for every failure."""
    return {"grss_error": msg, "grss_error_kind": kind, **extra}


def _fitted_nongrav(est: list[str], it) -> dict:
    """The non-gravitational model the fit ended with, as `grss_od_nongrav_*` keys.

    A1 to A3 are in au/day^2 (GRSS's own unit, `fit_simulation.py` labels them `AU/day^2`): the
    fitted value `it.x_nom[key]` of an estimated term, 0.0 for a held term. g(r) is
    `OD_GR_LAW`, the law the fit was given. DT is not modelled. A fit that estimated a term whose
    value `x_nom` does not hold writes NONE of the keys (never inferred), and the harness refuses
    it by name.
    """
    if not est:
        return {"grss_od_nongrav_gravity_only": True, "grss_od_nongrav_dt_modelled": False}
    a = []
    for key in ("a1", "a2", "a3"):
        if key not in est:
            a.append(0.0)
            continue
        try:
            v = float(it.x_nom[key])
        except Exception:  # noqa: BLE001  (a term GRSS does not hold is not written)
            return {}
        if not math.isfinite(v):
            return {}
        a.append(v)
    return {
        "grss_od_nongrav_gravity_only": False,
        "grss_od_nongrav_a": a,
        "grss_od_nongrav_g": [OD_GR_LAW[k] for k in ("alpha", "r0_au", "m", "n", "k")],
        "grss_od_nongrav_dt_modelled": False,
    }


def _od_nongrav_dict() -> dict:
    """GRSS's `nongrav_info` for an orbit-determination fit: the law's form and A terms held at
    zero. The terms the fit is told to estimate are free parameters of the state vector
    (:func:`_od_x_init`), so no JPL value is held fixed."""
    return {"a1": 0.0, "a2": 0.0, "a3": 0.0, **OD_GR_LAW}


def _nongrav_params(libgrss, row: dict):
    """`libgrss.NongravParameters` built from the plan row."""
    ng = libgrss.NongravParameters()
    d = _nongrav_dict(row)
    ng.a1, ng.a2, ng.a3 = d["a1"], d["a2"], d["a3"]
    ng.alpha, ng.r0_au = d["alpha"], d["r0_au"]
    ng.m, ng.n, ng.k = d["m"], d["n"], d["k"]
    return ng


def _model_note(row: dict) -> str | None:
    """A known, quantified difference between GRSS's force model and the plan's.

    Right now there is exactly one, and it is not optional to report: GRSS
    4.5.7's `NongravParameters` exposes A1/A2/A3 + alpha/r0/m/n/k and **no
    time-delay term**, so the plan's Marsden `ic_non_grav_dt` cannot be applied.
    Five catalog objects carry one — 67P (+45.689 d), 103P/Hartley 2 (+12.234),
    46P/Wirtanen (−14.148), 2I/Borisov (−65.130), 3I/ATLAS (+9.479) — and for
    those the GRSS-vs-Horizons offset contains a real model difference on top of
    any numerical disagreement. Measured: their propagation p50 offsets are
    1377 / — / 3287 / 24036 / 4668 km against a 4 m p50 for the rest of the
    catalog. Silently dropping the delay would turn that into an unexplained
    four-orders-of-magnitude outlier in the report.

    Returned as text on the row (`grss_model_note`) rather than as
    `grss_error`: the row IS a valid GRSS measurement, it is just not a
    like-for-like one, and conflating the two would either hide a real number
    or invent a failure.
    """
    dt = row.get("ic_non_grav_dt")
    if dt:
        return (
            f"plan carries a Marsden non-grav time delay DT={dt:+.3f} d; GRSS's "
            "NongravParameters exposes A1/A2/A3 + alpha/r0/m/n/k and no DT term, "
            "so the delay is NOT modelled here and this comparison includes that "
            "model difference"
        )
    return None


class PerturberTrim:
    """Which default GRSS perturbers must be removed, per object.

    GRSS preloads the SB441-N16 asteroids as massive perturbers. When the test
    object IS one of them, leaving it in place makes the body perturb itself —
    a 1/r² singularity, measured at 1.0e12 km over ±15 yr for Vesta. Unlike
    some other runners' upstreams, GRSS exposes `remove_body`, so the fix is
    exact rather than "propagate planets-only".

    The set to remove is the union of two sources, because neither is complete:

    * the plan's `excluded_perturbers_naif` (SPICE ids, e.g. 2000004 = Vesta)
      — authoritative, and exactly what the reference channel excluded, but
      the plan populates it on OD rows only;
    * any default perturber whose name equals the object's — covers the
      propagation and ephemeris rows, where the field is empty.
    """

    def __init__(self, libgrss, kernel_path: str, de_kernel: int):
        probe = libgrss.PropSimulation(
            "perturber_probe", 60000.0, de_kernel, kernel_path
        )
        self._by_id = {b.spiceId: b.name for b in probe.spiceBodies}
        self._by_name = {b.name.lower(): b.name for b in probe.spiceBodies}

    def names_for(self, row: dict) -> list[str]:
        out: dict[str, None] = {}
        for naif in row.get("excluded_perturbers_naif") or []:
            name = self._by_id.get(int(naif))
            if name is not None:
                out[name] = None
        self_name = self._by_name.get(str(row.get("object", "")).lower())
        if self_name is not None:
            out[self_name] = None
        return list(out)


def _new_sim(libgrss, name, t0, de_kernel, kernel_path, trim, row):
    """A `PropSimulation` at `t0` with this object's self-perturbers removed."""
    sim = libgrss.PropSimulation(name, t0, de_kernel, kernel_path)
    removed = trim.names_for(row)
    for body in removed:
        sim.remove_body(body)
    return sim, removed


# ── ADES PSV → GRSS observation frame ───────────────────────
#
# GRSS's own file reader (`create_optical_obs_df`) takes ADES *XML*; its PSV
# entry point (`add_psv_obs`) appends to an existing frame. The suite's
# fixtures are standalone PSV, so the frame is assembled here — and then handed
# to GRSS's OWN debiasing (Eggl et al. 2020), weighting (Vereš et al. 2017) and
# nightly-deweighting functions, so the observation model stays GRSS's rather
# than becoming this runner's. Verified against GRSS's MPC path: for
# `fixtures/psv/Bennu.psv` every column of the assembled frame — times, RA/Dec,
# station, catalog, biases, sigmas — is identical to what
# `create_optical_obs_df('101955')` returns from the MPC's ADES XML.


def _psv_tables(path: Path) -> list[list[str]]:
    """Split an ADES PSV file into its pipe-header-delimited tables.

    The radar-augmented fixtures carry two: the optical table and a `<radar>`
    table (`trx`/`rcv`/`delay`|`doppler`/`rms*`/`com`/`frq`).
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    starts = [i for i, ln in enumerate(lines) if _is_psv_header(ln)]
    return [
        lines[s : (starts[k + 1] if k + 1 < len(starts) else len(lines))]
        for k, s in enumerate(starts)
    ]


# A PSV table header starts with one of ADES's identifier columns. It is NOT
# always `permID`: an unnumbered object has no permanent designation, so its
# fixture leads with `provID` (12 of the 50 optical fixtures do — 2008 TC3,
# 2014 AA, 2018 LA, 2020 CD3, 2023 CX1, 2024 BX1, 2024 PT5, 2026 DA/FO12/FQ12,
# 2005 TN53, 2008 LC18). Matching `permID|` alone silently found no header in
# those files and lost their whole OD row.
_PSV_HEADER_LEAD = ("permID", "provID", "trkSub")


def _is_psv_header(line: str) -> bool:
    """Is this line an ADES PSV pipe-header (rather than a data or comment row)?

    Requires both an identifier lead column and an `obsTime` column, so a data
    row whose first cell happens to read like a column name cannot match.
    """
    if "|" not in line or line.lstrip().startswith(("#", "!")):
        return False
    fields = [c.strip() for c in line.split("|")]
    return fields[0] in _PSV_HEADER_LEAD and "obsTime" in fields


def _psv_frame(table: list[str]) -> pd.DataFrame:
    """One PSV table → DataFrame of stripped strings (blank cells → NaN)."""
    header = [c.strip() for c in table[0].split("|")]
    records = []
    for ln in table[1:]:
        if not ln.strip():
            continue
        cells = [c.strip() for c in ln.split("|")]
        cells += [""] * (len(header) - len(cells))
        records.append(dict(zip(header, cells[: len(header)])))
    return pd.DataFrame(records).replace("", np.nan)


def build_obs_df(
    grss, path: Path, verbose: bool = False
) -> tuple[pd.DataFrame, int, int, int, int]:
    """Assemble a GRSS observation frame from one ADES PSV fixture.

    Returns `(obs_df, n_optical, n_radar, n_bounce_point, n_unsupported_cat)`.

    Order matters and is GRSS's own: debias → weight → deweight on the optical
    table, and only then append the radar rows. `apply_weighting_scheme`
    raises on an unknown observation mode, and `RAD` is unknown to it —
    radar weights come from the fixture's `rmsDelay` / `rmsDoppler`.
    """
    from grss.fit.fit_ades import ades_catalog_map, ades_column_types, special_codes
    from grss.fit.fit_optical import (
        _ades_ast_cat_check,
        _ades_mode_check,
        apply_debiasing_scheme,
        apply_weighting_scheme,
        deweight_obs,
    )

    tables = _psv_tables(path)
    if not tables:
        raise ValueError(f"{path} carries no ADES PSV header line (no 'permID|' row)")

    raw = _psv_frame(tables[0])
    keep = [c for c in raw.columns if c in ades_column_types]
    df = raw[keep].copy()
    for col in keep:
        kind = ades_column_types[col]
        if kind == "float":
            df[col] = pd.to_numeric(df[col])
        elif kind == "Int64":
            df[col] = pd.to_numeric(df[col]).astype("Int64")
    # GRSS's own convention for string columns it needs but the file omits.
    # NOT applied to columns the file DOES carry: `prog` must stay NaN rather
    # than becoming the string "nan", because GRSS's station-weight rules
    # unpack any str-valued prog id and abort on an unpackable one.
    for col in ("trx", "rcv", "sys", "selAst"):
        if col not in df:
            df[col] = str(np.nan)
    for col in ades_column_types:
        if col not in df:
            df[col] = np.nan
    df = df[list(ades_column_types.keys())]

    prepared = [_prepared_time(t) for t in df["obsTime"].to_list()]
    df["obsTimeMJD"] = [p["mjd_utc"] for p in prepared]
    df["obsTimeMJDTDB"] = [p["mjd_tdb"] for p in prepared]
    _ades_mode_check(df)
    df = _ades_ast_cat_check(df)

    # Observations GRSS structurally cannot ingest. Two kinds, both fatal to the
    # whole object's fit if left in the frame — GRSS indexes a lookup table
    # unconditionally and raises KeyError partway through:
    #
    #   1. A star catalog outside GRSS's ADES table. `_ades_ast_cat_check` above
    #      has ALREADY ruled these observations out of the fit (it sets
    #      selAst='d', force-rejected) but leaves them in the frame, and both
    #      `apply_debiasing_scheme` and `apply_station_weight_rules` then do
    #      `ades_catalog_map[cat]`. Removing them carries out GRSS's own
    #      decision. Measured over the fixture set: one value, AGK3R, 37
    #      observations across 6 of 50 optical fixtures (Eros, Pallas, Iris,
    #      Vesta, Chiron, 103P/Hartley 2).
    #
    #   2. A space-based / roving / occultation / Gaia observation whose
    #      observer position the fixture does not carry. There is no way to
    #      place such an observer — GRSS does `conv_to_au[sys]` on a missing
    #      `sys` and raises. Measured: only Toutatis, 33 WISE (C51) records per
    #      fixture file with `sys` / `pos1..3` all empty. Dropping them keeps
    #      Toutatis — the set's only bistatic-radar object — in the comparison
    #      instead of losing its entire OD row to a KeyError.
    #
    # Neither is a convenience drop. The count is printed per object with its
    # reason and travels on the row as `grss_n_obs_unsupported`, so a GRSS fit
    # that saw fewer observations than empyrean's or find_orb's says so in the
    # report rather than quietly looking like a cleaner fit.
    cats = df["astCat"].astype(str).str.lower()
    bad_cat = ~cats.isin(ades_catalog_map)
    off_earth = set(special_codes["gaia"]) | set(special_codes["occultation"])
    off_earth |= set(special_codes["spacecraft"]) | set(special_codes["roving"])
    no_position = df["stn"].isin(off_earth) & (
        df["sys"].isna()
        | df["sys"].astype(str).str.lower().isin(["nan", ""])
        | df[["pos1", "pos2", "pos3"]].isna().any(axis=1)
    )
    unsupported_mask = bad_cat | no_position
    n_unsupported = int(unsupported_mask.sum())
    if n_unsupported:
        if bad_cat.any():
            names = sorted({str(c) for c in df.loc[bad_cat, "astCat"]})
            print(
                f"  NOTE: {int(bad_cat.sum())} of {len(df)} optical observations cite a "
                f"star catalog GRSS has no ADES mapping for ({', '.join(names)}); GRSS "
                "force-rejects them.",
                file=sys.stderr,
            )
        if no_position.any():
            stns = sorted({str(s) for s in df.loc[no_position, "stn"]})
            print(
                f"  NOTE: {int(no_position.sum())} of {len(df)} optical observations are "
                f"off-Earth ({', '.join(stns)}) but the fixture carries no observer "
                "position (sys / pos1-3 empty), so GRSS cannot place the observer.",
                file=sys.stderr,
            )
        print(
            f"  NOTE: dropping those {n_unsupported} observation(s) from the frame — "
            "GRSS raises partway\n        through its debiasing / weighting passes "
            "otherwise. Reported as grss_n_obs_unsupported.",
            file=sys.stderr,
        )
        df = df.loc[~unsupported_mask].reset_index(drop=True)

    df["cosDec"] = np.cos(df["dec"] * np.pi / 180)
    df["biasRA"] = 0.0
    df["biasDec"] = 0.0
    df["sigCorr"] = 0.0
    df = apply_debiasing_scheme(df, True, verbose)
    df = apply_weighting_scheme(df, verbose)
    df = deweight_obs(df, 5, verbose)
    n_optical = len(df)

    n_radar = 0
    n_bounce = 0
    if len(tables) > 1:
        radar = _psv_frame(tables[1])
        perm_id = df.iloc[-1]["permID"]
        prov_id = df.iloc[-1]["provID"]
        # The fixture's radar obsTime carries a trailing 'Z'; the harness's prepared times are
        # keyed without it.
        r_times = [_prepared_time(str(s)) for s in radar["obsTime"]]
        for i, row in radar.iterrows():

            def _f(key, _row=row):
                v = _row.get(key)
                return float(v) if pd.notna(v) else np.nan

            j = len(df)
            df.loc[j, "permID"] = perm_id
            df.loc[j, "provID"] = prov_id
            df.loc[j, "obsTime"] = f"{str(row['obsTime']).strip().rstrip('Z')}Z"
            df.loc[j, "obsTimeMJD"] = r_times[i]["mjd_utc"]
            df.loc[j, "obsTimeMJDTDB"] = r_times[i]["mjd_tdb"]
            df.loc[j, "mode"] = "RAD"
            df.loc[j, "trx"] = str(row["trx"])
            df.loc[j, "rcv"] = str(row["rcv"])
            # ADES/GRSS units: delay in SECONDS, rmsDelay in µs, Doppler and
            # rmsDoppler in Hz, frq in MHz. Identical to what GRSS's own
            # `add_radar_obs` stores from the JPL sb_radar API — verified
            # against it on Bennu, where the per-record delay residuals agree
            # to under 1 µs (the remainder being MPC-vs-JPL station
            # coordinates).
            df.loc[j, "delay"] = _f("delay")
            df.loc[j, "rmsDelay"] = _f("rmsDelay")
            df.loc[j, "sigDelay"] = _f("rmsDelay")
            df.loc[j, "doppler"] = _f("doppler")
            df.loc[j, "rmsDoppler"] = _f("rmsDoppler")
            df.loc[j, "sigDoppler"] = _f("rmsDoppler")
            com = int(row["com"]) if pd.notna(row.get("com")) else 1
            df.loc[j, "com"] = com
            n_bounce += com == 0
            df.loc[j, "frq"] = _f("frq")
            df.loc[j, "selAst"] = "A"
            n_radar += 1
        df.sort_values("obsTimeMJD", inplace=True, kind="stable")
        df.reset_index(drop=True, inplace=True)

    return df, n_optical, n_radar, n_bounce, n_unsupported


# ── per-axis replay ─────────────────────────────────────────


def _warm_up_once(ctx, key, call) -> None:
    """Run `call` once, untimed, the first time `key` (a call kind) is seen in this process: the
    process's warm-up, on its first object (the timing protocol: one warm-up per process and kind,
    never per object)."""
    warmed = ctx.setdefault("warmed", set())
    if key not in warmed:
        warmed.add(key)
        call()


def propagate_row(ctx, row: dict) -> dict:
    """Replay one `propagation` plan row. Returns the `grss_*` update."""
    libgrss = ctx["libgrss"]
    ic_pos, ic_vel = row.get("ic_pos_au"), row.get("ic_vel_au_d")
    if not ic_pos or not ic_vel:
        return {"grss_error": "plan row carries no ic_pos_au / ic_vel_au_d"}

    def make():
        sim, removed = _new_sim(
            libgrss,
            str(row["object"]),
            row["epoch_mjd_tdb"],
            ctx["de_kernel"],
            ctx["kernel_path"],
            ctx["trim"],
            row,
        )
        sim.add_integ_body(
            libgrss.IntegBody(
                "target",
                row["epoch_mjd_tdb"],
                0.0,
                0.0,
                list(ic_pos),
                list(ic_vel),
                _nongrav_params(libgrss, row),
            )
        )
        sim.set_integration_parameters(row["t_mjd_tdb"])
        return sim, removed

    # The timer holds `sim.integrate()` and nothing else: the simulation is built and configured
    # before it, and the process's first propagation row is warmed up by one untimed integration
    # (the timing protocol: one warm-up per process and kind, then every call timed once).
    _warm_up_once(ctx, "propagation", lambda: make()[0].integrate())
    sim, removed = make()
    t0 = time.perf_counter()
    sim.integrate()
    ms = (time.perf_counter() - t0) * 1000.0
    state = list(sim.xInteg[:6])
    if not all(math.isfinite(v) for v in state):
        return {"grss_error": "GRSS integration produced a non-finite state"}
    ctx["removed"].update(removed)
    # GRSS integrates barycentric, equatorial (ICRF), au and au/day, in TDB.
    return {
        "grss_native": {
            "frame": "icrf",
            "origin": "ssb",
            "time_scale": "tdb",
            "distance_unit": "au",
            # The epoch GRSS reports: its simulation clock after the integration (MJD TDB), not
            # the epoch the plan asked for.
            "epoch_mjd": float(sim.t),
            "pos": state[:3],
        },
        "grss_vel_au_d": state[3:6],
        "grss_time_ms": ms,
    }


def ephemeris_row(ctx, row: dict) -> dict:
    """Replay one `ephemeris` plan row (observed RA/Dec/range for `observer`)."""
    libgrss = ctx["libgrss"]
    ic_pos, ic_vel = row.get("ic_pos_au"), row.get("ic_vel_au_d")
    code = row.get("observer")
    if not ic_pos or not ic_vel:
        return {"grss_error": "plan row carries no ic_pos_au / ic_vel_au_d"}
    if not code:
        return {"grss_error": "ephemeris row carries no observer code"}
    site = ctx["codes"].get(str(code))
    if site is None:
        return {
            "grss_error": (
                f"observatory code {code!r} is not in GRSS's MPC code table "
                "(runners/grss/.venv/.../grss/fit/codes.json, from the third-party "
                "tool set's grss/ folder)"
            )
        }
    lon, lat, rho_site = site

    def make():
        return _ephemeris_sim(ctx, libgrss, row, ic_pos, ic_vel, lon, lat, rho_site)

    # The timer holds `sim.integrate()` (the integration and its measurement evaluation) and
    # nothing else; the process's first ephemeris row is warmed up by one untimed run.
    _warm_up_once(ctx, "ephemeris", lambda: make()[0].integrate())
    sim, removed = make()
    t0 = time.perf_counter()
    sim.integrate()
    ms = (time.perf_counter() - t0) * 1000.0
    return _ephemeris_result(ctx, row, sim, removed, ms)


def _ephemeris_sim(ctx, libgrss, row, ic_pos, ic_vel, lon, lat, rho_site):
    """The configured, not yet integrated, simulation of one ephemeris row."""
    sim, removed = _new_sim(
        libgrss,
        str(row["object"]),
        row["epoch_mjd_tdb"],
        ctx["de_kernel"],
        ctx["kernel_path"],
        ctx["trim"],
        row,
    )
    sim.add_integ_body(
        libgrss.IntegBody(
            "target",
            row["epoch_mjd_tdb"],
            0.0,
            0.0,
            list(ic_pos),
            list(ic_vel),
            _nongrav_params(libgrss, row),
        )
    )
    sim.tEvalMargin = 1.0
    # GRSS rejects a zero-length integration when an evaluation time is
    # requested ("The initial and final times must be different"), which is
    # exactly the plan's dt=0 ephemeris rows. Extend the integration by one day
    # in those cases and still evaluate the measurement AT t_mjd_tdb: the
    # measurement comes from tEval, not from tf. Verified on a dt=+90 row —
    # tf=t and tf=t+1 give bit-identical RA, Dec and light time — so this
    # changes which rows GRSS can answer, not what it answers.
    t_eval = row["t_mjd_tdb"]
    tf = t_eval if t_eval != row["epoch_mjd_tdb"] else t_eval + 1.0
    # tEvalUTC=False — the plan's t_mjd_tdb is TDB. evalApparentState +
    # convergedLightTime give the astrometric (light-time-lagged) direction
    # that the plan's Horizons reference RA/Dec is.
    sim.set_integration_parameters(
        tf,
        [t_eval],
        False,
        True,
        True,
        [[399, lon, lat, rho_site]],
    )
    sim.evalMeasurements = True
    return sim, removed


def _ephemeris_result(ctx, row, sim, removed, ms):
    """The `grss_*` update of one integrated ephemeris simulation."""
    if not sim.opticalObs or not sim.lightTimeEval:
        return {"grss_error": "GRSS produced no optical measurement for this epoch"}
    ctx["removed"].update(removed)
    # opticalObs is [RA, Dec] in arcsec; opticalObsCorr is the additive
    # correction, whose RA component is already scaled by cos(Dec) (see
    # FitSimulation._get_computed_obs).
    obs = sim.opticalObs[0]
    corr = sim.opticalObsCorr[0] if sim.opticalObsCorr else (0.0, 0.0)
    dec_arcsec = obs[1] + corr[1]
    cos_dec = math.cos(math.radians(dec_arcsec / 3600.0))
    ra_arcsec = obs[0] + corr[0] / cos_dec
    # GRSS's own RA/Dec in arcsec and its one-way light time in days, and the apparent target
    # position it evaluated them from, written as GRSS holds it: `xIntegEval` is already
    # relative to the observer (GRSS interpolate.cpp:190-196 and 303-306 form
    # `xInterpApparent = xInterpApparentOneBody - xObserver`), so the vector is labelled
    # `range_origin: observer` and the harness takes its length as the range. The runner
    # subtracts and converts nothing (it once subtracted the barycentric observer a second
    # time, giving |r_t - 2 r_o|).
    try:
        xt = sim.xIntegEval[0]
        range_vector = [float(v) for v in xt[:3]]
    except Exception as e:  # noqa: BLE001
        return {"grss_error": f"GRSS gave no apparent target state for the range: {e}"}
    light_time_d = sim.lightTimeEval[0][0]
    # The harness checks the range it derives against this light time (the Shapiro delay apart)
    # and refuses the row by name if they disagree.
    return {
        "grss_time_ms": ms,
        "grss_native_sky": {
            "frame": "icrf",
            "angle_unit": "arcsec",
            "ra": ra_arcsec,
            "dec": dec_arcsec,
            "range_vector": range_vector,
            "range_origin": "observer",
            "range_unit": "au",
            # GRSS's own one-way light time, with the relativistic delay (labelled for the harness).
            "light_time_d": light_time_d,
            "light_time_includes": "relativistic_delay",
        },
    }


# The basis GRSS takes its start in (the catalog basis): ICRF about the barycentre, TDB, au.
GRSS_START_BASIS = {"frame": "icrf", "origin": "ssb", "time_scale": "tdb", "distance_unit": "au"}


def _od_start_row(ctx, obj: str, ic_row: dict) -> tuple[dict, dict]:
    """The row the fit's start is propagated from, and the record of the start used.

    GRSS cannot start from observations alone: its start is the IOD-sized random offset of JPL's
    orbit the harness drew (`od_start` in the tool-inputs sidecar, the same start as OrbFit), never
    JPL's orbit and never a default. The returned row is the plan's IC row (its force-model
    parameters) with `ic_pos_au` / `ic_vel_au_d` replaced by the start. An object with no start,
    or one equal to JPL's catalog state, raises `tool_inputs.OdStartError` naming the object.
    """
    start_in, used = tool_inputs.od_start_input(
        obj, ctx.get("od_starts", {}).get(obj), "grss", GRSS_START_BASIS,
        ic_row["epoch_mjd_tdb"], ic_row["ic_pos_au"], ic_row["ic_vel_au_d"],
    )
    return {**ic_row, "ic_pos_au": list(start_in["pos"]), "ic_vel_au_d": list(start_in["vel"])}, used


def _seed_state(ctx, ic_row: dict, t_fit: float) -> list[float]:
    """The fit's start state (`ic_pos_au`, `ic_vel_au_d` of the row given: the harness's IOD-sized
    offset of JPL's orbit, see `fit_object`), propagated by GRSS to the fit epoch."""
    libgrss = ctx["libgrss"]
    sim, _ = _new_sim(
        libgrss,
        f"{ic_row['object']}_seed",
        ic_row["epoch_mjd_tdb"],
        ctx["de_kernel"],
        ctx["kernel_path"],
        ctx["trim"],
        ic_row,
    )
    sim.add_integ_body(
        libgrss.IntegBody(
            "seed",
            ic_row["epoch_mjd_tdb"],
            0.0,
            0.0,
            list(ic_row["ic_pos_au"]),
            list(ic_row["ic_vel_au_d"]),
            # No JPL non-grav value anywhere in the start: the seed is carried gravity-only.
            libgrss.NongravParameters(),
        )
    )
    sim.set_integration_parameters(t_fit)
    sim.integrate()
    return list(sim.xInteg[:6])


def _fit_sim_class(ctx, remove: list[str]):
    """A `FitSimulation` subclass that trims self-perturbers from its own sims.

    `FitSimulation` builds its past/future `PropSimulation` objects internally,
    once per LSQ iteration, so the removal cannot be done from outside — but
    the two factory methods are the only place they are constructed, and
    overriding them covers every iteration and every perturbed trajectory.
    """
    from grss.fit.fit_simulation import FitSimulation

    class _TrimmedFitSimulation(FitSimulation):
        def _get_prop_sim_past(self, *a, **kw):
            sim = super()._get_prop_sim_past(*a, **kw)
            for body in remove:
                sim.remove_body(body)
            return sim

        def _get_prop_sim_future(self, *a, **kw):
            sim = super()._get_prop_sim_future(*a, **kw)
            for body in remove:
                sim.remove_body(body)
            return sim

    return _TrimmedFitSimulation


def _state_covariance(cov) -> list | None:
    """The leading 6x6 block of GRSS's fit covariance: the state's own covariance, in
    the frame, origin and units of `grss_pos_au` / `grss_vel_au_d` (SSB ICRF, au and
    au/day), ordered x, y, z, vx, vy, vz. Any further rows and columns (fitted
    non-gravitational parameters) are not part of it. `None` unless the matrix is at
    least 6x6 and every value of the block is finite."""
    a = np.asarray(cov, dtype=float)
    if a.ndim != 2 or a.shape[0] < 6 or a.shape[1] < 6:
        return None
    block = a[:6, :6]
    if not np.all(np.isfinite(block)):
        return None
    return [[float(v) for v in row] for row in block]


def _residual_rms(iteration, key: str) -> tuple[int, float | None]:
    """(count, RMS) of one accepted residual column, or (0, None) if empty."""
    vals = np.asarray(iteration.all_info[key], dtype=float)[iteration.accepted_idx]
    vals = vals[~np.isnan(vals)]
    if not len(vals):
        return 0, None
    return len(vals), float(np.sqrt(np.mean(vals**2)))


def fit_object(ctx, obj: str, psv_path: Path, ic_row: dict, t_fit: float) -> dict:
    """Fit one object's astrometry with GRSS. Returns the `grss_*` update.

    The timer holds the fit (`FitSimulation` construction through `filter_lsq`) and nothing else:
    the observation table, the start and the force-model setup are before it. A fit that raises is
    timed too (`FitRaised.time_ms`)."""
    obs_df, n_optical, n_radar, n_bounce, n_unsupported = build_obs_df(
        ctx["grss"], psv_path, ctx["verbose"]
    )
    print(f"  {n_optical} optical + {n_radar} radar observations", file=sys.stderr)
    # Force-model caveats that apply to THIS fit, collected so they travel on
    # the row rather than living only in a log line nobody re-reads.
    notes: list[str] = []
    if n_bounce:
        notes.append(
            f"{n_bounce} of {n_radar} radar records are surface-bounce (ADES "
            "com=0); the plan carries no body radius, so GRSS fits them with "
            "radius=0 (centre-of-mass geometry) and their delay residuals carry "
            "a bounce-point offset of order 2R/c"
        )
        print(f"  NOTE: {notes[-1]}", file=sys.stderr)

    # GRSS is told nothing of JPL's non-gravitational terms, not even their names: no a1/a2/a3
    # parameter is added to the state, so the fit is its default gravity-only one.
    est: list[str] = []
    try:
        start_row, start_used = _od_start_row(ctx, obj, ic_row)
    except tool_inputs.OdStartError as e:
        return _failure(str(e), KIND_NO_START)
    seed = _seed_state(ctx, start_row, t_fit)
    x_init = dict(zip(("t", "x", "y", "z", "vx", "vy", "vz"), [t_fit] + seed))
    # Diagonal a-priori on the seed. GRSS uses `cov_init` only to size the
    # solved parameter set (its LSQ is unconstrained unless `prior_est` /
    # `prior_sig` are set, which they are not here), so this is a shape, not a
    # weight on the answer.
    cov_init = np.diag([1e-8, 1e-8, 1e-8, 1e-10, 1e-10, 1e-10] + [1e-16] * len(est))

    remove = ctx["trim"].names_for(ic_row)
    cls = _fit_sim_class(ctx, remove)
    if remove:
        print(
            f"  removed self-perturber(s) from the fit: {', '.join(remove)}",
            file=sys.stderr,
        )
        ctx["removed"].update(remove)

    t0 = time.perf_counter()
    try:
        fs = cls(
            x_init,
            obs_df,
            cov_init=cov_init,
            n_iter_max=ctx["n_iter_max"],
            de_kernel=ctx["de_kernel"],
            nongrav_info=_od_nongrav_dict(),
        )
        fs.analytic_partials = ctx["analytic_partials"]
        fs.filter_lsq(verbose=ctx["verbose"])
    except Exception as e:  # noqa: BLE001 - re-raised with the time the failed attempt cost
        raise FitRaised(e, (time.perf_counter() - t0) * 1000.0) from e
    ms = (time.perf_counter() - t0) * 1000.0

    note = "; ".join(notes) or None
    if len(fs.iters) < 2:
        return {
            **_failure("GRSS LSQ recorded no iteration (see the log above)", KIND_EXCEPTION),
            "grss_time_ms": ms,
            "grss_model_note": note,
            "grss_od_start": start_used,
        }
    it = fs.iters[-1]
    n_ra, rms_ra = _residual_rms(it, "ra_res")
    n_dec, rms_dec = _residual_rms(it, "dec_res")
    n_del, rms_del = _residual_rms(it, "delay_res")
    n_dop, rms_dop = _residual_rms(it, "doppler_res")
    state = [it.x_nom[k] for k in ("x", "y", "z", "vx", "vy", "vz")]
    out: dict = {
        "grss_pos_au": [float(v) for v in state[:3]],
        # The frame and origin GRSS's fitted state is in (barycentric equatorial), labelled.
        "grss_state_frame": "icrf/ssb",
        "grss_vel_au_d": [float(v) for v in state[3:6]],
        "grss_epoch_mjd_tdb": t_fit,
        "grss_time_ms": ms,
        "grss_converged": bool(fs.converged),
        "grss_iterations": int(fs.n_iter),
        "grss_chi2": float(it.chi_squared),
        "grss_reduced_chi2": float(it.reduced_chi_squared),
        "grss_weighted_rms": float(it.weighted_rms),
        "grss_rms_ra_arcsec": rms_ra,
        "grss_rms_dec_arcsec": rms_dec,
        # Combined RA·cosδ + Dec RMS — the find_orb / OrbFit reporting
        # convention, directly comparable to `od_rms_combined_arcsec`. NOT
        # GRSS's own `unweighted_rms`, which mixes arcsec, µs and Hz into one
        # number whenever radar is in the fit and is therefore not an
        # angular RMS at all.
        "grss_rms_arcsec": (
            float(math.sqrt((rms_ra**2 * n_ra + rms_dec**2 * n_dec) / (n_ra + n_dec)))
            if n_ra + n_dec
            else None
        ),
        "grss_n_obs_used": int(n_ra),
        "grss_n_obs_rejected": int(n_optical - n_ra),
        "grss_n_obs_unsupported": int(n_unsupported),
        "grss_rms_delay_us": rms_del,
        "grss_rms_doppler_hz": rms_dop,
        "grss_n_delay_used": int(n_del) if n_radar else None,
        "grss_n_doppler_used": int(n_dop) if n_radar else None,
        # The start the fit was given (an IOD-sized offset of JPL's orbit), with its seed.
        "grss_od_start": start_used,
        **_fitted_nongrav(est, it),
    }
    state_cov = _state_covariance(it.covariance)
    if state_cov is not None:
        out["grss_cov"] = state_cov
    diag = np.diag(np.asarray(it.covariance, dtype=float))
    if np.all(np.isfinite(diag[:3])) and np.all(diag[:3] >= 0):
        out["grss_sigma_pos_au"] = float(math.sqrt(diag[:3].sum()))
    if note:
        out["grss_model_note"] = note
    if not fs.converged:
        out.update(
            _failure(
                f"GRSS LSQ did not converge in {fs.n_iter} iteration(s) "
                f"(max {ctx['n_iter_max']}); post-fit values are the last iterate",
                KIND_NOT_CONVERGED,
            )
        )
    return out


# ── plan-driven pass ────────────────────────────────────────


def _fit_epoch(od_row: dict | None, ic_row: dict) -> tuple[float, str]:
    """The epoch to solve at, and where it came from: the catalog epoch.

    GRSS fits the state it is handed at that state's own epoch (`x_init["t"]`), so the
    comparison asks it for its solution at the catalog epoch, the plan's IC epoch, where
    JPL publishes its own, and needs no carry. The plan's OD row carries only a
    placeholder epoch the rust runner replaces with the arc-weighted fit epoch; the
    runner never reads it. The value is reported on the row as `grss_epoch_mjd_tdb`.
    """
    return (
        float(ic_row["epoch_mjd_tdb"]),
        "catalog epoch (the plan's IC epoch): requested of GRSS, which fits at its initial epoch",
    )


def _ic_rows_by_object(plan: list[dict]) -> dict[str, dict]:
    """First plan row per object that carries an initial condition.

    Every row for an object carries the same IC (same epoch, same state, same
    non-grav parameters), so the first one found is the object's seed. OD rows
    carry none, which is why they are seeded from the object's propagation /
    ephemeris rows — the same lookup the OrbFit runner does.
    """
    out: dict[str, dict] = {}
    for row in plan:
        obj = row.get("object")
        if obj and obj not in out and row.get("ic_pos_au") and row.get("ic_vel_au_d"):
            out[obj] = row
    return out


def _note_once(ctx, obj: str, note: str) -> None:
    """Log a per-object model note the first time it comes up, and remember it.

    Once per object, not once per row: the delay note applies to all 187 of an
    object's rows, and 187 identical lines would bury the other output. The
    executive summary re-states every object noted, so the log cannot scroll it
    out of sight.
    """
    if obj in ctx["model_notes"]:
        return
    ctx["model_notes"][obj] = note
    print(f"  NOTE {obj}: {note}", file=sys.stderr)


# ── one fit per worker process ──────────────────────────────


def _fit_in_worker(ctx, obj: str, psv_path: Path, ic_row: dict, t_fit: float) -> dict:
    """Run `fit_object` for one object in a fresh worker process and return its update.

    GRSS's least-squares fit is C++ under Python, and a fit can kill the interpreter: hosted
    run 4 (2026-12-18) lost the whole GRSS leg, every finished fit with it, when the Apophis
    optical+radar fit, diverging from its IOD-sized start, died on SIGSEGV on Linux (the same
    fit raises `LinAlgError: SVD did not converge` on macOS). In a worker, a fit that kills its
    process is that object's named failure, and the other fits carry on.

    The worker is this script run again (`--fit-worker`) with the parent's arguments, so it
    builds the same context from the same files; it is a fresh process, never a fork, because
    GRSS links OpenMP (libgomp), which a forked child cannot use safely. `fit_object` times the
    fit itself, so the worker's start-up is not in the fit's wall clock.
    """
    with tempfile.TemporaryDirectory(prefix="grss-fit-") as d:
        out = Path(d) / "fit.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            *ctx["argv"],
            "--fit-worker",
            obj,
            "--fit-worker-fixture",
            str(psv_path),
            "--fit-worker-epoch",
            repr(t_fit),
            "--fit-worker-out",
            str(out),
        ]
        return _run_fit_worker(ctx, cmd, out)


# The most a fit's worker process may run. Run 5's slowest hosted fit took 12.4 s (Eros, optical
# plus radar); 600 s is fifty times that, so a fit that reaches it is hung, not slow.
GRSS_FIT_TIMEOUT_S = 600


def _run_fit_worker(ctx, cmd: list[str], out: Path) -> dict:
    """Run one worker and read what it left: its update, its exception, or its death.

    The result is read BEFORE the exit code: the worker writes it atomically (`_fit_worker_main`),
    so a result file that exists is complete, and it is used even when the process then exited
    nonzero or died on a signal (an interpreter that segfaults at shutdown); the exit status is
    recorded in the row's note, never dropped. An exception the fit raised is raised here again
    under its own type name, so the caller records it exactly as it would have in-process
    (`LinAlgError: SVD did not converge`). The self-perturbers the fit removed from GRSS's force
    model join the parent's list for the summary. With no result, a worker that ran past
    `GRSS_FIT_TIMEOUT_S` is a `timeout`, one that died on a signal or exited is `crashed`, each
    naming the signal or status.
    """
    try:
        proc = subprocess.run(cmd, check=False, timeout=GRSS_FIT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        msg = f"GRSS timed out: the fit process ran past {GRSS_FIT_TIMEOUT_S} s"
        print(f"  FAIL: {msg}", file=sys.stderr)
        # The attempt ran the whole cap: that is the time it cost.
        return _failure(msg, KIND_TIMEOUT, grss_time_ms=GRSS_FIT_TIMEOUT_S * 1000.0)
    rc = proc.returncode
    if rc < 0:
        try:
            how = f"died on {signal.Signals(-rc).name}"
        except ValueError:
            how = f"died on signal {-rc}"
    else:
        how = f"exited with status {rc}"
    if not out.is_file():
        msg = (
            f"GRSS crashed: the fit process {how}, so no fit was produced"
            if rc < 0
            else f"GRSS crashed: the fit process {how} and wrote no result"
        )
        print(f"  FAIL: {msg}", file=sys.stderr)
        return _failure(msg, KIND_CRASHED)
    result = json.loads(out.read_text())
    ctx["removed"].update(result["removed"])
    if "raised" in result:
        name, message = result["raised"]
        err = type(name, (Exception,), {})(message)
        if result.get("time_ms") is not None:
            raise FitRaised(err, float(result["time_ms"])) from None
        raise err
    update = result["update"]
    if rc != 0:
        note = f"the GRSS fit process {how} after writing its result; the result is used"
        print(f"  NOTE: {note}", file=sys.stderr)
        update["grss_model_note"] = "; ".join(
            n for n in (update.get("grss_model_note"), note) if n
        )
    return update


def _fit_worker_main(ctx, plan: list[dict], args) -> int:
    """The worker's side of `_fit_in_worker`: one fit, its outcome written as JSON.

    The result is written with `default=str`, as the runner writes its output, so a value
    reaches the output file exactly as it would have without the worker.
    """
    obj = args.fit_worker
    ic = _ic_rows_by_object(plan).get(obj)
    try:
        if ic is None:
            raise LookupError(f"the plan carries no initial condition for {obj}")
        result: dict = {
            "update": fit_object(ctx, obj, args.fit_worker_fixture, ic, args.fit_worker_epoch)
        }
    except FitRaised as e:  # carried to the parent with the time the attempt cost
        result = {"raised": [type(e.error).__name__, str(e.error)], "time_ms": e.time_ms}
    except Exception as e:  # noqa: BLE001 - carried to the parent, which raises it again
        result = {"raised": [type(e).__name__, str(e)]}
    result["removed"] = sorted(ctx["removed"])
    # Written to a file beside the result and moved over it, so a result file that exists is
    # complete: the parent reads it before it reads the exit code.
    tmp = args.fit_worker_out.with_name(args.fit_worker_out.name + ".part")
    tmp.write_text(json.dumps(result, default=str))
    os.replace(tmp, args.fit_worker_out)
    return 0


def run_plan_pass(ctx, plan: list[dict], fixtures_dir: Path) -> list[dict]:
    """Replay the plan's propagation / ephemeris / optical-OD rows."""
    ic_rows = _ic_rows_by_object(plan)
    rows: list[dict] = []
    n_error = 0
    for row in plan:
        tt = row.get("test_type")
        if tt not in _PLAN_TEST_TYPES:
            continue
        # One GRSS row per (object, test type, dt, observer): see the module
        # docstring on the uncertainty axis. The tag is a composite
        # `<method>_<arm>`, so the method is read off the prefix: a `None` tag
        # (OD rows) and every arm of `none` are covariance-free; skip the rest.
        _u = row.get("propagation_uncertainty")
        if _u is not None and not (_u == "none" or _u.startswith("none_")):
            continue
        # The plan carries each object's optical-OD row twice for GRSS (the plain row and the
        # `none_detection_on` method row). They differ only in that tag and GRSS's fit does not
        # depend on it, so it is fitted once, on the plain row, and the other row has no GRSS record
        # (a second fit would be a second, slightly different record for one fit).
        if tt == "orbit_determination" and _u is not None:
            continue
        # Sidecar inputs attached to the row are inputs, not results: they do not travel on.
        out = {k: v for k, v in row.items() if k not in tool_inputs.SIDECAR_ROW_KEYS}
        out["channel"] = "grss"
        out["timestamp"] = ctx["timestamp"]
        out["source_version"] = ctx["source_version"]
        out["grss_version"] = ctx["source_version"]
        out["grss_settings"] = grss_settings(ctx)
        # Known force-model difference for this object, if any — attached to
        # EVERY affected row (not just once) so no row can be read in isolation
        # as a like-for-like comparison, and logged once per object.
        note = _model_note(row)
        if note:
            out["grss_model_note"] = note
            _note_once(ctx, row["object"], note)
        try:
            if tt == "propagation":
                update = propagate_row(ctx, row)
            elif tt == "ephemeris":
                update = ephemeris_row(ctx, row)
            else:
                obj = row["object"]
                psv = fixtures_dir / f"{_safe_name(obj)}.psv"
                if not psv.is_file():
                    update = _failure(
                        f"no optical fixture {psv} — the OD fixtures come from "
                        "the GCS snapshot pinned by fixtures/manifest.json; "
                        "`make fixtures` fetches and verifies them",
                        KIND_NO_INPUT,
                    )
                elif obj not in ic_rows:
                    update = _failure(
                        "no initial condition in the plan for this object "
                        "(the plan's IC row carries the force-model parameters of GRSS's start); "
                        "the plan carries no propagation or "
                        "ephemeris row with ic_pos_au for it",
                        KIND_NO_INPUT,
                    )
                else:
                    t_fit, source = _fit_epoch(row, ic_rows[obj])
                    print(
                        f"{obj} — optical OD at MJD {t_fit:.5f} TDB ({source})",
                        file=sys.stderr,
                    )
                    update = _fit_in_worker(ctx, obj, psv, ic_rows[obj], t_fit)
        except Exception as e:  # noqa: BLE001
            # A row that blew up is a row with a reason, never an omission: an
            # omitted row is indistinguishable from a passing one downstream. A fit that raised
            # carries the time it cost.
            if isinstance(e, FitRaised):
                update = _failure(
                    f"{type(e.error).__name__}: {e.error}", KIND_EXCEPTION, grss_time_ms=e.time_ms
                )
            else:
                update = _failure(f"{type(e).__name__}: {e}", KIND_EXCEPTION)
            print(
                f"  {row.get('object')} {tt} dt={row.get('dt_days')} FAILED: "
                f"{type(e).__name__}: {e}",
                file=sys.stderr,
            )
        if update.get("grss_error"):
            n_error += 1
        out.update(update)
        rows.append(out)
    print(
        f"Replayed {len(rows)} plan rows ({n_error} with grss_error)", file=sys.stderr
    )
    return rows


# ── radar pass ──────────────────────────────────────────────


def _safe_name(obj: str) -> str:
    """Object name → fixture file stem (`2P/Encke` → `2P_Encke`)."""
    return obj.replace("/", "_")


def _unsafe_name(stem: str) -> str:
    """Fixture file stem → object name (`2P_Encke` → `2P/Encke`)."""
    return stem.replace("_", "/")


def run_radar_pass(
    ctx, plan: list[dict], fixtures_dir: Path, objects: set[str] | None
) -> list[dict]:
    """Fit every radar-augmented fixture, one `orbit_determination_radar` row each.

    Driven by the fixture directory rather than the plan because the plan
    carries no radar rows to replay (`plan::PLAN_RUST_ONLY_TEST_TYPES`) — the
    same reason the find_orb radar pass is fixture-driven. The plan is still
    required, for the seed orbit and the object's population / epoch.
    """
    psv_files = sorted(fixtures_dir.glob("*.psv"))
    if not psv_files:
        print(
            f"ERROR: no PSV files found in {fixtures_dir}\n"
            "       GRSS had nothing to fit. The radar-augmented fixtures come from "
            "the GCS snapshot\n"
            "       pinned by fixtures/manifest.json; `make fixtures` fetches and "
            "verifies them.\n"
            "       A directory that exists with zero .psv in it is the DEFAULT state "
            "of a fresh checkout.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if objects is not None:
        wanted = [p for p in psv_files if _unsafe_name(p.stem).lower() in objects]
        if not wanted:
            # A subset run whose objects carry no radar astrometry has no radar
            # rows to fit: the pass is empty, and says so. (find_orb's radar
            # pass behaves the same way on the same subset.) A full run never
            # reaches this branch — `objects` is None — so an empty radar
            # directory still stops above.
            print(
                f"NOTE: --objects matched none of the {len(psv_files)} radar fixtures "
                f"in {fixtures_dir}; the radar pass has no rows for this subset.\n"
                f"      Requested: {', '.join(sorted(objects))}\n"
                f"      Radar fixtures: {', '.join(_unsafe_name(p.stem) for p in psv_files)}",
                file=sys.stderr,
            )
            return []
        psv_files = wanted

    ic_rows = _ic_rows_by_object(plan)
    od_rows = {
        r["object"]: r for r in plan if r.get("test_type") == "orbit_determination"
    }
    force_model = next(
        (r["force_model"] for r in plan if r.get("force_model")), "standard"
    )

    rows: list[dict] = []
    n_fit = 0
    for psv in psv_files:
        obj = _unsafe_name(psv.stem)
        ic = ic_rows.get(obj)
        base = {
            "object": obj,
            "population": (ic or {}).get("population", ""),
            "test_type": "orbit_determination_radar",
            "channel": "grss",
            "dt_days": 0.0,
            "force_model": (ic or {}).get("force_model", force_model),
            "timestamp": ctx["timestamp"],
            "source_version": ctx["source_version"],
            "grss_version": ctx["source_version"],
            "grss_settings": grss_settings(ctx),
        }
        if ic is None:
            msg = (
                "no initial condition in the plan for this object (GRSS's LSQ is "
                "seeded from the plan's IC); the radar fixture cannot be fitted "
                "without it"
            )
            print(f"{obj} — optical+radar OD\n  FAIL: {msg}", file=sys.stderr)
            rows.append(
                {**base, "epoch_mjd_tdb": 0.0, "t_mjd_tdb": 0.0, **_failure(msg, KIND_NO_INPUT)}
            )
            continue
        t_fit, source = _fit_epoch(od_rows.get(obj), ic)
        print(
            f"{obj} — optical+radar OD at MJD {t_fit:.5f} TDB ({source})",
            file=sys.stderr,
        )
        note = _model_note(ic)
        if note:
            base["grss_model_note"] = note
            _note_once(ctx, obj, note)
        base["epoch_mjd_tdb"] = t_fit
        base["t_mjd_tdb"] = t_fit
        try:
            update = _fit_in_worker(ctx, obj, psv, ic, t_fit)
        except Exception as e:  # noqa: BLE001
            update = _failure(f"{type(e).__name__}: {e}", KIND_EXCEPTION)
            print(f"  FAIL: {type(e).__name__}: {e}", file=sys.stderr)
        if not update.get("grss_error"):
            n_fit += 1
        rows.append({**base, **update})

    if n_fit == 0:
        print(
            f"ERROR: GRSS fitted NONE of the {len(psv_files)} radar fixtures. The channel "
            "computed nothing;\n"
            "       every row carries grss_error. See the per-object output above.",
            file=sys.stderr,
        )
        # Rows are still written by the caller so the failures stay visible.
    return rows


# ── summary ─────────────────────────────────────────────────


def _pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    return s[min(len(s) - 1, int(len(s) * p))]


def _fmt_km(v: float | None) -> str:
    if v is None:
        return "—"
    if v < 1e-3:
        return f"{v * 1e6:.2f} mm"
    if v < 1.0:
        return f"{v * 1e3:.2f} m"
    if v < 1000.0:
        return f"{v:.3f} km"
    return f"{v:.0f} km"


def _fmt_asec(v: float | None) -> str:
    if v is None:
        return "—"
    if abs(v) < 1e-3:
        return f"{v * 1e6:.2f} µas"
    if abs(v) < 1.0:
        return f"{v * 1e3:.2f} mas"
    return f'{v:.3f}"'


def executive_summary(ctx, rows: list[dict]) -> str:
    def have(tt, field):
        return [
            r[field]
            for r in rows
            if r.get("test_type") == tt and r.get(field) is not None
        ]

    lines = ["\n──── GRSS external-reference summary ───────────────────"]
    lines.append(f"  {ctx['source_version']}")
    lines.append(f"  Total rows: {len(rows)}")
    n_err = sum(1 for r in rows if r.get("grss_error"))
    lines.append(f"  Rows carrying grss_error: {n_err}")

    prop = have("propagation", "grss_native")
    lines.append(f"  Propagation rows run: {len(prop)} (compared with Horizons by the harness)")
    if prop:
        t = have("propagation", "grss_time_ms")
        if t:
            lines.append(
                f"    Wall clock          p50={statistics.median(t):.1f} ms   max={max(t):.0f} ms"
            )

    eph = have("ephemeris", "grss_native_sky")
    lines.append(f"  Ephemeris rows run: {len(eph)} (compared with Horizons by the harness)")

    for tt, label in (
        ("orbit_determination", "OD (optical)"),
        ("orbit_determination_radar", "OD (optical+radar)"),
    ):
        fits = [
            r
            for r in rows
            if r.get("test_type") == tt and r.get("grss_rms_arcsec") is not None
        ]
        if not fits:
            continue
        lines.append(f"  {label} fits: {len(fits)}")
        conv = sum(1 for r in fits if r.get("grss_converged"))
        lines.append(f"    Converged           {conv}/{len(fits)}")
        rms = [r["grss_rms_arcsec"] for r in fits]
        lines.append(
            f"    Post-fit RMS        p50={_fmt_asec(_pct(rms, 0.5))}   max={_fmt_asec(_pct(rms, 1.0))}"
        )
        chi = [
            r["grss_reduced_chi2"]
            for r in fits
            if r.get("grss_reduced_chi2") is not None
        ]
        if chi:
            lines.append(
                f"    Reduced chi^2       p50={statistics.median(chi):.3f}   max={max(chi):.3f}"
            )
        dly = [
            r["grss_rms_delay_us"]
            for r in fits
            if r.get("grss_rms_delay_us") is not None
        ]
        if dly:
            lines.append(
                f"    Delay residual RMS  p50={statistics.median(dly):.3f} us   max={max(dly):.3f} us"
            )
        dop = [
            r["grss_rms_doppler_hz"]
            for r in fits
            if r.get("grss_rms_doppler_hz") is not None
        ]
        if dop:
            lines.append(
                f"    Doppler resid RMS   p50={statistics.median(dop):.3f} Hz   max={max(dop):.3f} Hz"
            )
        sig = [
            r["grss_sigma_pos_km"]
            for r in fits
            if r.get("grss_sigma_pos_km") is not None
        ]
        if sig:
            lines.append(
                f"    1-sigma position    p50={_fmt_km(_pct(sig, 0.5))}   max={_fmt_km(_pct(sig, 1.0))}"
            )
    if ctx["removed"]:
        lines.append(
            f"  Self-perturbers removed from GRSS's force model: "
            f"{', '.join(sorted(ctx['removed']))}"
        )
    # Re-stated here, in full, on every run. These rows carry real GRSS numbers
    # against a force model that differs from the plan's in a named way, and a
    # per-object log line 4000 rows up is not a place anyone will find that.
    if ctx["model_notes"]:
        lines.append(
            f"  Force-model differences on {len(ctx['model_notes'])} object(s) "
            "(also on every affected row as grss_model_note):"
        )
        for obj, note in sorted(ctx["model_notes"].items()):
            lines.append(f"    {obj}: {note}")
    lines.append("─" * 56)
    return "\n".join(lines)


# ── main ────────────────────────────────────────────────────


def main() -> int:
    here = Path(__file__).resolve().parent
    repo = here.parent.parent
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input", required=True, type=Path, help="validation plan JSON")
    p.add_argument("--output", type=Path, default=Path("results/validation_grss.json"))
    p.add_argument(
        "--fixtures-dir",
        type=Path,
        default=None,
        help="ADES PSV fixture directory. Default: fixtures/psv, or "
        "fixtures/psv-radar with --radar.",
    )
    p.add_argument(
        "--radar",
        action="store_true",
        help="Radar pass: walk the fixture directory and emit one "
        "orbit_determination_radar row per radar-augmented fixture instead of "
        "replaying the plan's propagation / ephemeris / optical-OD rows.",
    )
    p.add_argument(
        "--objects",
        default="",
        help="Comma-separated object subset (case-insensitive). Empty = all.",
    )
    p.add_argument(
        "--de-kernel",
        type=int,
        default=440,
        choices=sorted(_KERNELS_BY_DE),
        help="GRSS DE kernel case. 440 = DE440 + short-span SB441-N16 "
        "(1550-2650, ~235 MB, the default and what setup.sh stages); "
        "441 = DE441 + long-span SB441-N16 (~4.4 GB, needs "
        "GRSS_DE_KERNEL=441 at setup).",
    )
    p.add_argument(
        "--obs-times",
        type=Path,
        default=None,
        help="The observation times the harness prepared with the engine "
        "(`empyrean-validation obs-times`). Required: this runner converts no time.",
    )
    p.add_argument("--n-iter-max", type=int, default=10, help="LSQ iteration cap.")
    p.add_argument(
        "--tool-inputs",
        type=Path,
        default=None,
        help="the tool-inputs sidecar strip-plan writes beside the plan: the start each fit is "
        "given (an IOD-sized offset of JPL's orbit). No non-gravitational term, not even a name, "
        "is in it.",
    )
    p.add_argument(
        "--numeric-partials",
        action="store_true",
        help="Build the measurement partials by finite-differencing 12 extra "
        "trajectories instead of from GRSS's propagated STM (~3x slower; "
        "measured equal to 6 significant figures).",
    )
    p.add_argument(
        "--verbose", action="store_true", help="Print GRSS's own per-fit logs."
    )
    # One fit in a worker process (`_fit_in_worker` passes these; never typed by hand).
    p.add_argument("--fit-worker", default=None, help=argparse.SUPPRESS)
    p.add_argument("--fit-worker-fixture", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--fit-worker-epoch", type=float, default=None, help=argparse.SUPPRESS)
    p.add_argument("--fit-worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    argv = sys.argv[1:]
    args = p.parse_args(argv)
    worker = args.fit_worker is not None

    if args.obs_times is None:
        p.error("--obs-times is required: the harness prepares every observation time")
    _load_obs_times(args.obs_times)
    fixtures_dir = args.fixtures_dir or (
        repo / "fixtures" / ("psv-radar" if args.radar else "psv")
    )

    if not args.input.is_file():
        print(f"ERROR: plan {args.input} does not exist.", file=sys.stderr)
        return 1
    plan = json.loads(args.input.read_text())
    if args.tool_inputs is not None:
        tool_inputs.attach_od_start(plan, args.tool_inputs)
    if not plan:
        print(
            f"ERROR: plan {args.input} carries zero rows. GRSS has nothing to replay; "
            "a comparator\n       with nothing to compare is a failure, not an empty "
            "success. Regenerate it with\n       `make plan`.",
            file=sys.stderr,
        )
        return 1

    objects = None
    if worker:
        # The worker's object, matched exactly (a name may hold a comma).
        plan = [r for r in plan if r.get("object") == args.fit_worker]
    elif args.objects.strip():
        objects = {o.strip().lower() for o in args.objects.split(",") if o.strip()}
        present = {str(r.get("object", "")).lower() for r in plan}
        if not (objects & present):
            print(
                f"ERROR: --objects matched no object in {args.input}.\n"
                f"       Requested: {', '.join(sorted(objects))}\n"
                f"       Plan carries: {', '.join(sorted(x for x in present if x))}",
                file=sys.stderr,
            )
            return 1
        plan = [r for r in plan if str(r.get("object", "")).lower() in objects]

    grss = _import_grss()
    from grss import libgrss
    from grss.fit.fit_utils import get_codes_dict
    from grss.utils import default_kernel_path

    _check_kernels(Path(default_kernel_path), args.de_kernel)

    analytic = not args.numeric_partials
    trim = PerturberTrim(libgrss, default_kernel_path, args.de_kernel)
    ctx = {
        "grss": grss,
        "libgrss": libgrss,
        "codes": get_codes_dict(),
        "kernel_path": default_kernel_path,
        "de_kernel": args.de_kernel,
        "n_iter_max": args.n_iter_max,
        "analytic_partials": analytic,
        "verbose": args.verbose,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_version": _source_version(grss, args.de_kernel, analytic),
        "trim": trim,
        "removed": set(),
        "model_notes": {},
        # The start each object's fit is given (or why it has none): see `fit_object`.
        "od_starts": tool_inputs.od_starts_by_object(plan),
        # The arguments each fit's worker process is started with: this run's own.
        "argv": argv,
    }
    if worker:
        return _fit_worker_main(ctx, plan, args)
    print(f"{ctx['source_version']}", file=sys.stderr)
    print(f"Plan: {len(plan)} rows from {args.input}", file=sys.stderr)
    print(f"Fixtures: {fixtures_dir}", file=sys.stderr)

    if args.radar:
        rows = run_radar_pass(ctx, plan, fixtures_dir, objects)
    else:
        rows = run_plan_pass(ctx, plan, fixtures_dir)

    # The one legitimate empty result: a radar pass over an explicit object
    # subset that carries no radar astrometry (run_radar_pass said so above).
    # An empty full run, or an empty plan pass, is still a refusal.
    if not rows and not (args.radar and objects is not None):
        print(
            "ERROR: GRSS produced zero rows. Nothing was compared, and an empty "
            "result file reads\n       downstream as 'GRSS compared everything and "
            "agreed'. Check the plan's test types\n"
            f"       (this runner replays {', '.join(_PLAN_TEST_TYPES)}) and the log above.",
            file=sys.stderr,
        )
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=False: Python writes a bare `NaN` for a non-finite float, which
    # is not valid JSON. Rust's serde_json rejects it, so one such value makes
    # the whole channel unparseable and the failure surfaces in the reduce merge
    # two jobs later as a line number with no cause. Fail in the runner that
    # produced it. A quantity that could not be computed must be null.
    try:
        payload = json.dumps(rows, indent=2, default=str, allow_nan=False)
    except ValueError as e:
        print(
            f"ERROR: refusing to write non-finite values to {args.output}: {e}\n"
            "       Bare NaN/Infinity is invalid JSON — the reduce merge would reject\n"
            "       this whole channel. A quantity that could not be computed must be\n"
            "       null, and an observable that is not finite is a failed row.",
            file=sys.stderr,
        )
        return 1
    args.output.write_text(payload)
    print(f"Wrote {len(rows)} grss rows to {args.output}", file=sys.stderr)
    print(executive_summary(ctx, rows), file=sys.stderr)

    n_computed = sum(
        1
        for r in rows
        if any(
            r.get(k) is not None
            for k in (
                "grss_native",
                "grss_native_sky",
                "grss_rms_arcsec",
            )
        )
    )
    # An explicit radar subset with no radar astrometry measured nothing by design
    # (see run_radar_pass); every other empty measurement is a refusal.
    if n_computed == 0 and not (args.radar and objects is not None):
        print(
            f"ERROR: none of the {len(rows)} GRSS rows carries a computed comparison. "
            "Every row is a\n       failure row; the channel ran and measured nothing. "
            "See the per-row reasons above.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
