"""Kete external-reference runner for the empyrean validation suite.

Reads the canonical test plan (`validation_plan.json`) and replays each row
through `kete` — Dar Dahlen's open-source NEO toolkit (originally developed
at Caltech IPAC for NEO Surveyor mission simulation work; now an independent
personal project at github.com/dahlend/kete). Emits one row per input row
with kete-specific fields populated, plus an executive-summary print at the
end. Output JSON is opt-in for the validation report (not in the headline
ASSIST / OrbFit / OpenOrb / find_orb set) — kete is a sanity-check sibling
covering propagation, ephemeris, and OD in one tool.

Schema mirrors the ValidationResult shape used by every other channel.
Kete-specific fields:
    kete_native              — kete's own propagated position, exactly as kete returned
                               it, with its labels (frame, origin, time scale, unit,
                               epoch); propagation and OD rows
    kete_native_sky          — kete's own RA/Dec (degrees) and range (au), ICRF
                               equatorial; ephemeris rows
    The runner converts nothing and compares nothing with Horizons: the harness
    converts these with empyrean and derives every difference.
    kete_time_ms             — wall-clock per row
    kete_od_converged        — bool (OD rows)
    kete_od_rms_ra_arcsec    — post-fit RMS of dRA·cos(Dec), included obs (OD rows)
    kete_od_rms_dec_arcsec   — post-fit RMS of dDec, included obs (OD rows)
    kete_od_rms_weighted     — kete's reduced weighted RMS (OD rows)
    kete_od_n_records        — data rows in the pinned PSV (OD rows)
    kete_od_n_obs_ingested   — rows that became kete observations (OD rows)
    kete_od_dropped          — {reason: count} for rows that did not (OD rows)
    kete_od_n_obs_used       — observations kept after outlier rejection (OD rows)
    kete_od_fit_pos_au       — kete's fitted position at its fit epoch (au, in the
                               frame and about the origin named below; OD rows)
    kete_od_fit_vel_au_d     — its velocity there (au/day)
    kete_od_fit_cov          — NOT WRITTEN (see _fitted_state): the fit covariance, when
                               kete's result carries one
    kete_od_fit_frame        — `icrf` or `ecliptic_j2000`: the frame of the three above
    kete_od_fit_origin       — `ssb` or `sun`: their origin
    kete_od_fit_epoch_mjd_tdb — epoch kete fitted at, before propagation to
                               t_mjd_tdb (OD rows)
    kete_od_nongrav_gravity_only — true when the fit was told no A term (OD rows)
    kete_od_nongrav_a        — A1, A2, A3 (au/day^2) the fit ended with: fitted for a freed
                               term, 0.0 for a held one (OD rows with A terms)
    kete_od_nongrav_g        — the g(r) constants [alpha, r0, m, n, k] of that model
    kete_od_nongrav_dt_modelled — false: DT is not modelled (delay 0.0), never estimated
    kete_od_error            — why an OD row has no fit (OD failure rows)
    kete_unsupported         — why kete does not run this row at all: the object
                               is one of the sixteen masses kete integrates
                               (named unsupported, never run)

kete exposes no iteration count or chi-squared for a fit, so OD rows carry
neither.

Orbit determination fits the pinned ADES PSV fixture offline: `ades_psv`
turns its rows into kete observations under kete's own ADES ingestion rules
(observatory table, sigmas, EFCC18 debiasing from the data directory's
`bias.dat`), then kete's initial_orbit_determination seeds fit_orbit. The
fitted state is propagated to the row's epoch and reported SSB-centred in
the equatorial (ICRF) frame, like `emp_pos_au`. An OD row kete cannot fit is
emitted with `kete_od_error` naming the cause.

Propagation and ephemeris rows are best-effort: when kete cannot process
one, the row is emitted without `kete_*` fields and a note is logged to
stderr.

Data: everything kete reads comes from the kete/ folder of the third-party
tool set (`--data-dir`). kete's import loads (and, when one is missing,
downloads from NAIF, GitHub and JPL Horizons, retrying for about a minute
each) the files of `$KETE_CACHE_DIR/kernels/core`, so the runner links the
folder's kernels there in a private cache directory and sets KETE_CACHE_DIR
before kete is imported; a missing file is a hard stop that names it. The
folder's `bias.dat` is the EFCC18 table OD debiases with. kete embeds its
observatory codes in the binary.

Force model: the sixteen SB441-N16 asteroid masses, as the engine and every
other reference integrate. kete's include_asteroids set carries five of them
(Ceres, Pallas, Vesta, Hygiea, Interamnia) on the folder's Horizons SPKs; the
runner registers the other eleven with register_custom_mass under the NAIF ids
the folder's sb441-n16.bsp carries (2000000+n), each with kete's own mass and
radius from its built-in table, and checks that kete then integrates exactly
sixteen. Every propagation runs with suppress_errors=False, so a body without a
state is an error rather than a NaN. An object that is itself one of the
sixteen (the plan names it in `excluded_perturbers_naif`) would perturb itself
and kete cannot leave a body out, so each of its rows is a named unsupported
row carrying the reason in `kete_unsupported`, never run.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import ades_psv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "toolinputs"))
import tool_inputs  # noqa: E402

# Bound by _load_kete(): importing kete runs its kernel loader, which downloads
# whatever its cache lacks, so kete is imported only after the cache is staged.
kete = None
_HAVE_KETE = False

RUNNER_DIR = Path(__file__).resolve().parent
# The runner-private kete cache (gitignored); its kernels/core links the folder.
KETE_CACHE_DIR = RUNNER_DIR / ".kete-cache"
# Every file kete's loader looks for in kernels/core (kete/spice.py
# _download_core_files): DE440s, the Earth orientation PCK (any *combined.bpc),
# its five massive-asteroid SPKs (Horizons products, NAIF 20000000+n) and the
# three spacecraft SPKs, whose absence changes no result but costs a retried
# download each; plus sb441-n16.bsp, the states of the eleven SB441-N16 bodies
# kete's five lack (kete loads every SPK in kernels/core).
KETE_CORE_FILES = (
    "de440s.bsp",
    "20000001.bsp", "20000002.bsp", "20000004.bsp", "20000010.bsp", "20000704.bsp",
    "spherex.bsp", "spitzer.bsp", "wise.bsp",
    "sb441-n16.bsp",
)
# SB441-N16, the sixteen asteroid perturbers the engine and every reference
# integrate, by asteroid number.
SB441_N16 = (1, 2, 3, 4, 7, 10, 15, 16, 31, 52, 65, 87, 88, 107, 511, 704)
# kete's include_asteroids five, registered by kete under their Horizons ids
# (20000000+n) and served by the folder's Horizons SPKs.
KETE_OWN_FIVE = (1, 2, 4, 10, 704)
# The other eleven, registered under the ids sb441-n16.bsp carries (2000000+n).
KETE_REGISTERED = tuple(n for n in SB441_N16 if n not in KETE_OWN_FIVE)
# The NAIF ids of the sixteen as kete integrates them.
KETE_MASS_IDS = frozenset(
    [20_000_000 + n for n in KETE_OWN_FIVE] + [2_000_000 + n for n in KETE_REGISTERED]
)
# The plan names a self-perturber by 2000000+n in excluded_perturbers_naif.
SELF_PERTURBER_NAIF = frozenset(2_000_000 + n for n in SB441_N16)
SELF_PERTURBER_UNSUPPORTED = (
    "self-perturber: kete integrates the sixteen SB441-N16 masses and has no "
    "per-body exclusion, so the object would perturb itself"
)
KETE_PCK_GLOB = "*combined.bpc"


class KeteDataError(RuntimeError):
    """The kete folder cannot stand in for kete's own downloads; names the gap."""


def stage_kete_cache(data_dir: Path, cache_dir: Path) -> list[str]:
    """Link every kernel kete loads from the kete folder into ``cache_dir``'s
    kernels/core. Returns the staged names; raises naming what is missing."""
    missing = [n for n in KETE_CORE_FILES if not (data_dir / n).is_file()]
    pcks = sorted(data_dir.glob(KETE_PCK_GLOB))
    if len(pcks) != 1:
        missing.append(f"exactly one {KETE_PCK_GLOB} (found {len(pcks)})")
    if not (data_dir / "bias.dat").is_file():
        missing.append("bias.dat")
    if missing:
        raise KeteDataError(f"the kete folder {data_dir} lacks: {', '.join(missing)}")
    core = cache_dir / "kernels" / "core"
    core.mkdir(parents=True, exist_ok=True)
    for old in core.iterdir():  # only this folder's kernels: kete loads every file here
        old.unlink()
    names = [*KETE_CORE_FILES, pcks[0].name]
    for n in names:
        (core / n).symlink_to((data_dir / n).resolve())
    return names


def _load_kete(data_dir: Path) -> None:
    """Stage kete's cache from the kete folder, import kete, register the masses."""
    global kete, _HAVE_KETE
    import os

    if "kete" in sys.modules:
        # kete loads its kernels when first imported; one imported before the
        # cache was staged read some other cache, and nothing here would know.
        raise KeteDataError("kete was imported before the runner staged its cache")
    try:
        installed = version("kete")
    except PackageNotFoundError:
        installed = None
    check_kete_version(installed)
    names = stage_kete_cache(data_dir, KETE_CACHE_DIR)
    os.environ["KETE_CACHE_DIR"] = str(KETE_CACHE_DIR)
    import kete as _kete

    kete = _kete
    _HAVE_KETE = True
    print(f"kete: {len(names)} kernels from {data_dir} via {KETE_CACHE_DIR}", file=sys.stderr)
    ids = register_sb441_n16(kete)
    KETE_SETTINGS["asteroid_masses"] = (
        f"{len(ids)} (SB441-N16): NAIF {', '.join(str(i) for i in ids)}"
    )
    print(f"kete: {len(ids)} asteroid masses registered (SB441-N16)", file=sys.stderr)


def register_sb441_n16(kete_mod) -> list[int]:
    """Register the eleven SB441-N16 bodies kete's include_asteroids five lack,
    each with kete's own mass and radius, and return the asteroid ids kete then
    integrates. Raises, naming the gap, unless they are exactly the sixteen."""
    table = {naif: (mass, radius) for _name, naif, mass, radius in kete_mod._core.known_masses()}
    missing = [20_000_000 + n for n in KETE_REGISTERED if 20_000_000 + n not in table]
    if missing:
        raise KeteDataError(f"kete's built-in mass table lacks SB441-N16 bodies {missing}")
    for n in KETE_REGISTERED:
        mass, radius = table[20_000_000 + n]
        kete_mod.propagation.register_custom_mass(2_000_000 + n, mass, radius)
    ids = sorted(naif for _name, naif, _m, _r in kete_mod._core.registered_masses() if naif > 1000)
    if set(ids) != KETE_MASS_IDS:
        raise KeteDataError(
            f"kete integrates asteroid ids {ids}, not the sixteen SB441-N16 masses "
            f"{sorted(KETE_MASS_IDS)}"
        )
    return ids


def kete_skips_row(r: dict) -> bool:
    """Whether kete leaves a plan row to another comparator.

    Uncertainty axis: covariance-bearing rows are skipped. The kete runner propagates state only
    (no covariance); the tag is a composite `<method>_<arm>`, so the method is read off the
    prefix: a `None` tag (OD rows) and every arm of `none` are covariance-free.

    The plan carries each object's orbit-determination row twice for kete: the untagged row and
    the `none_detection_on` method row. They differ only in that tag (kete's fit does not depend
    on it and is computed once), so the second copy was the same fit under another name. kete
    emits the untagged row only, one fit per object.
    """
    u = r.get("propagation_uncertainty")
    if u is not None and not (u == "none" or u.startswith("none_")):
        return True
    return r.get("test_type") == "orbit_determination" and u is not None


def kete_unsupported_reason(row: dict) -> str | None:
    """Why kete does not run this row, or None: an object the plan names as one
    of the sixteen perturbers would perturb itself in kete."""
    if SELF_PERTURBER_NAIF & set(row.get("excluded_perturbers_naif") or ()):
        return SELF_PERTURBER_UNSUPPORTED
    return None


# The one kete release this runner's semantics were validated on (JPL-held non-grav terms, the
# initial-orbit and fit calls). Any other version is refused by name.
KETE_PINNED_VERSION = "3.3.0"


def check_kete_version(installed: str | None) -> None:
    """Refuse a kete other than the pinned release, naming both versions."""
    if installed != KETE_PINNED_VERSION:
        raise KeteDataError(
            f"kete {installed} is installed but this runner is validated on kete "
            f"{KETE_PINNED_VERSION}: rebuild the venv at the pin (make setup-kete)"
        )


def _kete_source_version() -> str:
    """Provenance string stamped on every kete-channel row.

    Reports the installed ``kete`` distribution version. No-hidden-fallbacks:
    when kete is absent or its version can't be read, stamp an explicit
    ``kete unknown (<reason>)`` rather than a silent blank.
    """
    try:
        return f"kete {version('kete')}"
    except PackageNotFoundError:
        return "kete unknown (distribution not found)"
    except Exception as e:  # noqa: BLE001
        return f"kete unknown ({e})"


_FRAME_LABELS = {"equatorial": "icrf", "ecliptic": "ecliptic_j2000"}
_ORIGIN_LABELS = {0: "ssb", 10: "sun"}


def _native_state(state) -> dict:
    """A kete State's position as kete holds it, with every label read off the State:
    its frame, its centre (NAIF 0 the barycentre, 10 the Sun), TDB, au."""
    frame = _FRAME_LABELS.get(_frame_name(getattr(state, "frame", None)))
    origin = _ORIGIN_LABELS.get(int(state.center_id))
    if frame is None or origin is None:
        raise RuntimeError(f"kete state in frame {state.frame} about NAIF {state.center_id}")
    return {
        "frame": frame,
        "origin": origin,
        "time_scale": "tdb",
        "distance_unit": "au",
        "epoch_mjd": float(state.jd) - 2_400_000.5,
        "pos": [float(v) for v in state.pos],
    }


def _kete_state(epoch_mjd_tdb: float, pos_au, vel_au_d):
    """Build a kete State for a Cartesian SSB-centered IC in AU/AU·d⁻¹.

    Empyrean's plan stores ic_pos_au / ic_vel_au_d in the ICRF frame
    relative to the Solar System Barycenter (NAIF id 0). Kete defaults
    to Sun-centered (id 10); we explicitly pass center_id=0 and the
    Equatorial frame.
    """
    jd_tdb = epoch_mjd_tdb + 2_400_000.5
    return kete.State(
        desig="empyrean_test",
        jd=jd_tdb,
        pos=kete.Vector(list(pos_au), kete.Frames.Equatorial),
        vel=kete.Vector(list(vel_au_d), kete.Frames.Equatorial),
        frame=kete.Frames.Equatorial,
        center_id=0,
    )


# kete's configuration, stamped on every row (merge-external carries it to the
# report's Configurations appendix).
KETE_SETTINGS = {
    "force_model": "planets from kete's DE440s plus the sixteen SB441-N16 asteroid "
    "masses, every row: kete's include_asteroids five (Ceres, Pallas, Vesta, Hygiea, "
    "Interamnia) on the folder's Horizons SPKs, the other eleven registered from kete's "
    "own mass table with their states from sb441-n16.bsp; suppress_errors=False",
    "self_perturbers": "an object that is one of the sixteen (Iris, Vesta, Pallas, "
    "Hygiea) is a named unsupported row: kete has no per-body exclusion",
    "non_grav": "the plan's Marsden A1/A2/A3, g(r) and delay through "
    "NonGravModel.new_comet",
    "ephemeris": "light time iterated against the observer from kete's MPC code table",
    "od": "kete initial_orbit_determination then fit_orbit, the propagation force "
    "model, EFCC18 debiasing (bias.dat) in kete's ADES ingestion",
    "uncertainty": "state only (covariance rows are not replayed)",
}


def _kete_prop_opts(row: dict) -> dict:
    """propagate_n_body options for one plan row: the sixteen asteroid masses on
    every row, errors raised rather than returned as NaN, and the row's non-grav.

    Non-grav: the plan's Marsden A1/A2/A3 + g(r) (alpha, r0, m, n, k) + dt
    delay map 1:1 onto kete's NonGravModel.new_comet — without this, comets
    propagate gravity-only while Empyrean models the full non-grav term
    (1e3–1e5 km of apples-to-oranges over ±15 yr).
    """
    opts: dict = {"include_asteroids": True, "suppress_errors": False}
    a1 = row.get("ic_a1") or 0.0
    a2 = row.get("ic_a2") or 0.0
    a3 = row.get("ic_a3") or 0.0
    if a1 != 0.0 or a2 != 0.0 or a3 != 0.0:
        opts["non_gravs"] = [
            kete.propagation.NonGravModel.new_comet(
                a1=a1,
                a2=a2,
                a3=a3,
                alpha=row.get("ic_g_alpha") or 1.0,
                r_0=row.get("ic_g_r0") or 1.0,
                m=row.get("ic_g_m") or 2.0,
                n=row.get("ic_g_n") or 0.0,
                k=row.get("ic_g_k") or 0.0,
                dt=row.get("ic_non_grav_dt") or 0.0,
            )
        ]
    return opts


def _propagate_with_kete(row: dict) -> dict | None:
    if not _HAVE_KETE:
        return None
    ic_pos = row.get("ic_pos_au")
    ic_vel = row.get("ic_vel_au_d")
    if ic_pos is None or ic_vel is None:
        return None
    target_jd = row["t_mjd_tdb"] + 2_400_000.5
    t0 = time.perf_counter()
    try:
        state = _kete_state(row["epoch_mjd_tdb"], ic_pos, ic_vel)
        out = kete.propagate_n_body([state], target_jd, **_kete_prop_opts(row))
    except Exception as e:
        print(f"  {row['object']} dt={row.get('dt_days', 0):+.0f} prop FAIL: {e}", file=sys.stderr)
        return None
    ms = (time.perf_counter() - t0) * 1000.0
    if not out:
        return None
    final = out[0]
    if not final.is_finite:
        return None
    # kete's own result, labelled as kete holds it (it normalizes a State to the ecliptic
    # frame internally); the harness converts it.
    return {"kete_native": _native_state(final), "kete_time_ms": ms}


def _ephemeris_with_kete(row: dict) -> dict | None:
    if not _HAVE_KETE:
        return None
    ic_pos = row.get("ic_pos_au")
    ic_vel = row.get("ic_vel_au_d")
    obs_code = row.get("observer")
    if ic_pos is None or ic_vel is None or not obs_code:
        return None
    target_jd = row["t_mjd_tdb"] + 2_400_000.5
    t0 = time.perf_counter()
    try:
        state = _kete_state(row["epoch_mjd_tdb"], ic_pos, ic_vel)
        prop = kete.propagate_n_body([state], target_jd, **_kete_prop_opts(row))
        if not prop or not prop[0].is_finite:
            return None
        # Observer state at the target epoch — re-center to SSB (NAIF 0)
        # so the line-of-sight subtraction below is in one frame. Note
        # that State.change_center returns a NEW state (it does not
        # mutate). mpc_code_to_ecliptic defaults to Sun-centered (NAIF 10).
        obs_state = kete.spice.mpc_code_to_ecliptic(obs_code, target_jd)
        obs_state = obs_state.change_center(0)
        obs_state_eq = obs_state.as_equatorial
        ox, oy, oz = obs_state_eq.pos.x, obs_state_eq.pos.y, obs_state_eq.pos.z
        # Astrometric direction: iterate the light-time correction (the
        # object is seen where it WAS τ = ρ/c ago). A same-instant geometric
        # subtraction is off by v·τ ≈ 15-20″ at 1-2 AU — measured as a
        # uniform ~19″ offset vs the Horizons astrometric reference before
        # this fix. The τ back-step uses two-body propagation from the
        # n-body state, which is exact to far below a µas over ~15 min.
        # kete's own speed of light (au/day), not a literal of this runner.
        c_au_per_day = kete.constants.SPEED_OF_LIGHT_AUDAY
        tau = 0.0
        vec = None
        for _ in range(3):
            lagged = kete.propagate_two_body([prop[0]], target_jd - tau)[0].as_equatorial
            tx, ty, tz = lagged.pos.x, lagged.pos.y, lagged.pos.z
            vec = kete.Vector([tx - ox, ty - oy, tz - oz], kete.Frames.Equatorial)
            tau = vec.r / c_au_per_day
        # Vector.ra / .dec are degrees; convert to radians to match
        # empyrean's ref_ra_rad / ref_dec_rad units.
        ra_rad = math.radians(vec.ra)
        dec_rad = math.radians(vec.dec)
        rho_au = vec.r
    except Exception as e:
        print(f"  {row['object']} dt={row.get('dt_days', 0):+.0f} eph FAIL: {e}", file=sys.stderr)
        return None
    # kete can return a non-finite position without raising — the light-time
    # loop above diverges rather than throwing. Propagating that onward turned
    # every derived comparison NaN (separation, dRA, dDec, dRho) and, because
    # Python's json.dump writes a bare `NaN` that is not valid JSON, the failure
    # surfaced two jobs later as `Error("expected value", line: 4790)` when the
    # Rust merger parsed the channel file. A position that is not finite is a
    # FAILED row with a cause, handled the same way as a raised exception.
    if not all(math.isfinite(v) for v in (ra_rad, dec_rad, rho_au)):
        print(
            f"  {row['object']} dt={row.get('dt_days', 0):+.0f} eph FAIL: "
            f"kete returned a non-finite position (ra={ra_rad}, dec={dec_rad}, rho={rho_au}); "
            "refusing to emit NaN comparisons",
            file=sys.stderr,
        )
        return None
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "kete_time_ms": ms,
        # kete's own astrometric direction and range (Vector.ra / .dec are degrees),
        # equatorial J2000; the harness derives every difference.
        "kete_native_sky": {
            "frame": "icrf",
            "angle_unit": "deg",
            "ra": math.degrees(ra_rad),
            "dec": math.degrees(dec_rad),
            "range": rho_au,
            "range_unit": "au",
        },
    }


def _load_debias(data_dir: Path):
    """kete's EFCC18 debias table from the data directory, or why it is missing.

    Loaded once per run. A failure is returned as a message that every OD row
    then carries as its `kete_od_error`: kete's ADES ingestion debiases every
    record, so a fit without the table would be a different fit, not a
    degraded one.
    """
    try:
        return ades_psv.load_debias_table(data_dir)
    except Exception as e:  # noqa: BLE001
        return f"EFCC18 debias table unavailable: {type(e).__name__}: {e}"


def _od_failure(row: dict, msg: str, extra: dict | None = None) -> dict:
    print(f"  {row['object']} OD FAIL: {msg}", file=sys.stderr)
    return {**(extra or {}), "kete_od_error": msg}


# The g(r) constants of kete's `NonGravModel.new_comet`, as that function's defaults read in
# kete 3.3.0's source (kete/rust/nongrav.rs, the `new_comet` signature): the Marsden
# water-sublimation law, g(r) = alpha (r/r0)^-m (1 + (r/r0)^n)^-k, the form kete documents. They
# are passed to `new_comet` explicitly so the row records what the runner told kete, and
# `_fitted_nongrav` reads back what kete holds, which must equal them.
KETE_COMET_G = {"alpha": 0.1112620426, "r_0": 2.808, "m": 2.15, "n": 5.093, "k": 4.6142}


def _od_nongrav_model(terms):
    """The NonGravModel an orbit-determination fit is told: the A terms among the NAMES JPL
    estimated are FREE (NaN: kete fits them from zero), every other A term is held at 0.0, with
    kete's own default g(r) law (`KETE_COMET_G`, `new_comet`'s defaults, passed explicitly).
    `None` (gravity-only) when none of A1-A3 is named. DT, AMRAT and RHO cannot be estimated by
    kete (its NonGravModel frees only the A terms) and are not used; the model's delay is 0.0.
    No JPL value is in the model."""
    free = {name: name in terms for name in ("A1", "A2", "A3")}
    if not any(free.values()):
        return None
    nan = math.nan
    return kete.propagation.NonGravModel.new_comet(
        a1=nan if free["A1"] else 0.0,
        a2=nan if free["A2"] else 0.0,
        a3=nan if free["A3"] else 0.0,
        dt=0.0,
        **KETE_COMET_G,
    )


def _fitted_nongrav(told, result) -> dict:
    """The non-gravitational model the fit ended with, as `kete_od_nongrav_*` keys.

    - `kete_od_nongrav_gravity_only`: true when the fit was told no A term (the model is `None`).
    - `kete_od_nongrav_a`: A1, A2, A3 in au/day^2, as `result.non_grav.items` holds them: the
      fitted value of a freed term, 0.0 for a held term.
    - `kete_od_nongrav_g`: the g(r) constants `[alpha, r0, m, n, k]` kete holds.
    - `kete_od_nongrav_dt_modelled`: false. kete's delay is 0.0 and the runner never estimates DT.

    A fit that was told A terms and whose result exposes no finite A1 to A3 writes NONE of the
    keys (never inferred): the harness refuses such a fit by name.
    """
    if told is None:
        return {"kete_od_nongrav_gravity_only": True, "kete_od_nongrav_dt_modelled": False}
    try:
        items = result.non_grav.items
        a = [float(items[k]) for k in ("a1", "a2", "a3")]
        g = [float(items[k]) for k in ("alpha", "r_0", "m", "n", "k")]
    except Exception:  # noqa: BLE001  (a model kete does not expose is not written)
        return {}
    if not all(math.isfinite(v) for v in (*a, *g)):
        return {}
    return {
        "kete_od_nongrav_gravity_only": False,
        "kete_od_nongrav_a": a,
        "kete_od_nongrav_g": g,
        "kete_od_nongrav_dt_modelled": False,
    }


def _od_with_kete(row: dict, fixtures_dir: Path, debias) -> dict | None:
    if not _HAVE_KETE:
        return None
    if isinstance(debias, str):
        return _od_failure(row, debias)
    # Fixture files replace the "/" of comet and interstellar designations.
    psv_path = fixtures_dir / f"{row['object'].replace('/', '_')}.psv"
    if not psv_path.is_file():
        return _od_failure(row, f"no pinned PSV fixture at {psv_path}")
    t0 = time.perf_counter()
    try:
        records = ades_psv.parse_psv(psv_path.read_text())
        ing = ades_psv.to_observations(records, debias)
    except Exception as e:  # noqa: BLE001  (any cause becomes the row's kete_od_error)
        return _od_failure(row, f"PSV ingestion failed: {type(e).__name__}: {e}")
    counts: dict = {
        "kete_od_n_records": ing.n_records,
        "kete_od_n_obs_ingested": len(ing.observations),
    }
    if ing.dropped:
        counts["kete_od_dropped"] = dict(ing.dropped)
        print(
            f"  {row['object']} OD: {sum(ing.dropped.values())} of {ing.n_records} "
            f"PSV rows not ingested: {dict(ing.dropped)}",
            file=sys.stderr,
        )
    # The fit is told nothing of JPL's answer: no state, no non-gravitational value. It is told
    # the NAMES of the terms JPL estimated for the object (the tool-inputs sidecar, attached as
    # `od_estimate_terms`), and kete estimates those of A1, A2, A3 itself: a NaN in the
    # NonGravModel frees the term, a 0.0 holds it out. kete cannot estimate DT, AMRAT or RHO (its
    # NonGravModel frees only the A terms), so those names are not used. With no name of A1-A3
    # the fit is gravity-only. The g(r) law is kete's own default (the Marsden water-sublimation
    # constants, `new_comet`'s defaults); the sixteen asteroid masses are the force model. A row
    # with no estimate record is refused by name, never run gravity-only by default.
    terms = row.get("od_estimate_terms")
    if terms is None:
        return _od_failure(
            row,
            "the plan row carries no od_estimate_terms: run with --tool-inputs "
            "(strip-plan writes the NAMES JPL estimated, beside the plan)",
        )
    fit_opts: dict = {"include_asteroids": True}
    model = _od_nongrav_model(terms)
    if model is not None:
        fit_opts["non_grav"] = model
    target_jd = row["t_mjd_tdb"] + 2_400_000.5
    try:
        iod = kete.orbit_fitting.initial_orbit_determination(ing.observations)
        if not iod:
            raise RuntimeError("initial_orbit_determination returned no candidate orbit")
        # kete fits where it converges: at its own initial-orbit epoch. Asking it for the catalog
        # epoch made Bennu stop converging, so its fit is carried to the catalog epoch by the
        # harness instead (the comparison's carried-fit treatment).
        result = kete.orbit_fitting.fit_orbit(iod[0][1], ing.observations, **fit_opts)
        carry: dict = {"include_asteroids": True, "suppress_errors": False}
        fitted_model = getattr(result, "non_grav", None)
        if fitted_model is not None:
            carry["non_gravs"] = [fitted_model]
        at_epoch = kete.propagate_n_body([result.state], target_jd, **carry)[0]
    except Exception as e:  # noqa: BLE001  (any cause becomes the row's kete_od_error)
        return _od_failure(row, f"{type(e).__name__}: {e}", counts)
    ms = (time.perf_counter() - t0) * 1000.0
    native = _native_state(at_epoch)
    pos = native["pos"]
    residuals = result.residuals
    if not residuals:
        return _od_failure(row, "fit kept no observations", counts)
    rms_ra = math.sqrt(sum(r[0] ** 2 for r in residuals) / len(residuals))
    rms_dec = math.sqrt(sum(r[1] ** 2 for r in residuals) / len(residuals))
    if not all(math.isfinite(v) for v in (*pos, rms_ra, rms_dec, result.rms)):
        return _od_failure(row, f"kete returned a non-finite fit (pos={pos})", counts)
    return {
        **counts,
        "kete_native": native,
        "kete_time_ms": ms,
        "kete_od_converged": bool(result.converged),
        "kete_od_rms_ra_arcsec": rms_ra,
        "kete_od_rms_dec_arcsec": rms_dec,
        "kete_od_rms_weighted": float(result.rms),
        "kete_od_n_obs_used": len(residuals),
        "kete_od_fit_epoch_mjd_tdb": result.state.jd - 2_400_000.5,
        **_fitted_state(result),
        **_fitted_nongrav(model, result),
    }


def _frame_name(frame) -> str | None:
    """`equatorial` or `ecliptic` from a kete frame (enum, string or None)."""
    name = str(getattr(frame, "name", frame)).lower()
    if "ecliptic" in name:
        return "ecliptic"
    if "equatorial" in name:
        return "equatorial"
    return None


def _fitted_state(result) -> dict:
    """kete's fitted state at its own fit epoch exactly as kete holds it: position
    (`kete_od_fit_pos_au`), velocity (`kete_od_fit_vel_au_d`), au and au/day, with the frame
    and origin it is in (`kete_od_fit_frame`, `kete_od_fit_origin`), and the fit's covariance
    nothing is written for a quantity kete did not provide (no covariance: see below). Nothing is
    rotated or re-centred here; the harness converts the state."""
    out: dict = {}
    try:
        st = result.state
        label = _native_state(st)
        pos, vel = label["pos"], [float(v) for v in st.vel]
        if all(math.isfinite(v) for v in (*pos, *vel)):
            out["kete_od_fit_pos_au"] = pos
            out["kete_od_fit_vel_au_d"] = vel
            out["kete_od_fit_frame"] = label["frame"]
            out["kete_od_fit_origin"] = label["origin"]
    except Exception:  # noqa: BLE001  (a state kete cannot express is not written)
        return out
    # No covariance is written. kete 3.3.0 carries it on `uncertain_state.cov_matrix`, in
    # equinoctial elements (p, f, g, h, k, L), which this runner does not convert; the card says
    # "kete wrote no covariance". (The `result.covariance` this runner once read does not exist.)
    return out


def _executive_summary(rows: list[dict]) -> str:
    prop = [r for r in rows if r["test_type"] == "propagation" and r.get("kete_native") is not None]
    eph = [r for r in rows if r["test_type"] == "ephemeris" and r.get("kete_native_sky") is not None]
    od = [r for r in rows if r["test_type"] == "orbit_determination" and r.get("kete_native") is not None]
    od_failed = [r for r in rows if r.get("kete_od_error") is not None]
    od_conv = [r for r in od if r.get("kete_od_converged")]

    lines = []
    lines.append("\n──── Kete external-reference summary ───────────────────")
    lines.append(f"  Total rows: {len(rows)}")
    lines.append(f"  Propagation rows run: {len(prop)} (compared with Horizons by the harness)")
    if prop:
        times = [r["kete_time_ms"] for r in prop if r.get("kete_time_ms")]
        if times:
            lines.append(f"    Wall clock          p50={statistics.median(times):.1f} ms   max={max(times):.0f} ms")
    lines.append(f"  Ephemeris rows run: {len(eph)} (compared with Horizons by the harness)")
    lines.append(f"  OD rows compared: {len(od)}   failed: {len(od_failed)}")
    if od:
        lines.append(f"    Converged           {len(od_conv)} of {len(od)}")
        rms = [r["kete_od_rms_ra_arcsec"] for r in od_conv]
        if rms:
            lines.append(f"    Post-fit RMS RA     p50={statistics.median(rms):.3f}″   max={max(rms):.3f}″ (converged)")
    for r in od:
        if not r.get("kete_od_converged"):
            lines.append(f"    NOT CONVERGED {r['object']} ({r.get('propagation_uncertainty')})")
    for r in od_failed:
        lines.append(f"    FAIL {r['object']} ({r.get('propagation_uncertainty')}): {r['kete_od_error']}")
    if not _HAVE_KETE:
        lines.append("  NOTE: kete is not installed; all rows skipped. Run `make setup-kete` first.")
    lines.append("─" * 56)
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path, help="validation plan JSON")
    p.add_argument(
        "--output",
        type=Path,
        default=Path("results/validation_kete.json"),
        help="output JSON",
    )
    p.add_argument(
        "--fixtures-dir",
        type=Path,
        default=Path(__file__).parent.parent.parent / "fixtures" / "psv",
        help="PSV fixture directory for OD rows",
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / ".empyrean" / "data" / "third-party" / "kete",
        help="the kete folder of the third-party tool set: every kernel kete loads, "
        "and the EFCC18 bias.dat OD debiases with",
    )
    p.add_argument(
        "--tool-inputs",
        type=Path,
        default=None,
        help="the tool-inputs sidecar strip-plan writes beside the plan: the NAMES of the "
        "non-gravitational terms JPL estimated per object (no JPL value), which the fit "
        "is told to estimate",
    )
    p.add_argument(
        "--only",
        help="comma-separated objects: replay only their rows (one object leg of "
        "the external schedule). No kete result depends on another object's rows, "
        "so the merged legs are the unchunked run's rows.",
    )
    args = p.parse_args()

    plan = json.loads(args.input.read_text())
    if not plan:
        print("input plan empty", file=sys.stderr)
        return 1
    if args.tool_inputs is not None:
        tool_inputs.attach_od_terms(plan, args.tool_inputs)
    if args.only is not None:
        # Refused before kete is imported: a leg given the wrong objects fails
        # in a second, not after its kernels load.
        only = {s.strip() for s in args.only.split(",") if s.strip()}
        unknown = sorted(only - {r.get("object") for r in plan})
        if not only or unknown:
            print(
                f"ERROR: --only names {'no object' if not only else unknown} "
                f"{'' if not only else 'that the plan does not hold'}; refusing to replay "
                "a different object set than the leg was given",
                file=sys.stderr,
            )
            return 2
        n_plan = len(plan)
        plan = [r for r in plan if r.get("object") in only]
        print(f"Leg objects: {len(only)} of the plan's, {len(plan)} of its {n_plan} rows", file=sys.stderr)

    try:
        _load_kete(args.data_dir)
    except KeteDataError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(f"Loaded {len(plan)} plan rows; running through kete...", file=sys.stderr)

    timestamp = datetime.now(timezone.utc).isoformat()
    source_version = _kete_source_version()
    out_rows: list[dict] = []
    n_skipped = 0
    n_od_failed = 0
    debias = None
    if _HAVE_KETE and any(r.get("test_type") == "orbit_determination" for r in plan):
        debias = _load_debias(args.data_dir)
    # kete has no uncertainty method, so an object's OD rows (the untagged one
    # and each `none_*` arm) are one fit: it runs once per object and epoch.
    od_fits: dict = {}
    for r in plan:
        if kete_skips_row(r):
            n_skipped += 1
            continue
        # Sidecar inputs attached to the row are inputs, not results: they do not travel on
        # (as in run_grss.py and run_orbfit.py; hosted run 4's merge refused the echoed
        # `od_estimate_terms` as a field it does not carry).
        new = {k: v for k, v in r.items() if k not in tool_inputs.SIDECAR_ROW_KEYS}
        new["channel"] = "kete"
        new["timestamp"] = timestamp
        new["source_version"] = source_version
        new["kete_version"] = source_version
        new["kete_settings"] = KETE_SETTINGS
        tt = r.get("test_type")
        unsupported = kete_unsupported_reason(r)
        if unsupported is not None and tt in ("propagation", "ephemeris", "orbit_determination"):
            # A named unsupported row: emitted with its reason, never run.
            new["kete_unsupported"] = unsupported
            out_rows.append(new)
            continue
        if tt == "propagation":
            update = _propagate_with_kete(r)
        elif tt == "ephemeris":
            update = _ephemeris_with_kete(r)
        elif tt == "orbit_determination":
            key = (r["object"], r["t_mjd_tdb"])
            if key not in od_fits:
                od_fits[key] = _od_with_kete(r, args.fixtures_dir, debias)
            update = od_fits[key]
        else:
            update = None
        if update is None:
            n_skipped += 1
        else:
            new.update(update)
            if "kete_od_error" in update:
                n_od_failed += 1
        out_rows.append(new)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=False: Python's json writes bare `NaN` / `Infinity` by default,
    # which are NOT valid JSON. Rust's serde_json rejects them, so a single
    # non-finite float here produced a file that parsed fine in Python and blew
    # up two jobs later in the reduce merge, pointing at a line number instead of
    # a cause. Failing at the point of production names the runner that did it.
    try:
        payload = json.dumps(out_rows, indent=2, default=str, allow_nan=False)
    except ValueError as e:
        print(
            f"ERROR: refusing to write non-finite values to {args.output}: {e}\n"
            "       Bare NaN/Infinity is invalid JSON; the Rust merger would reject the\n"
            "       whole channel. A quantity that could not be computed must be null,\n"
            "       and a row whose observable is not finite is a failure with a cause.",
            file=sys.stderr,
        )
        return 1
    args.output.write_text(payload)
    print(
        f"Wrote {len(out_rows)} kete rows to {args.output} "
        f"({n_skipped} skipped, {n_od_failed} OD failures)",
        file=sys.stderr,
    )

    print(_executive_summary(out_rows), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
