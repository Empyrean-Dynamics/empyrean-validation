"""Shared helpers for the adam-core external-reference runner (one channel).

ONE channel, tool id ``adam-core``: **adam-core as it ships publicly** — the
released PyPI packages ``adam-core==0.8.0`` and ``adam-assist==0.7.0``, run
through the public ``CORE_OD_V1`` orbit-determination profile. That profile's
observation pipeline is

    Efcc18CatalogBiasCorrection -> NightlyBatchDeweighting(cap=4)

and its only resource is the **public** EFCC18 star-catalog bias table that ships
as the ``jpl-debias-2018`` PyPI package (bound by
``core_od_v1_resource_bindings()``). There is no SigmaFill and no empirical-
covariance stage, and no private Asteroid-Institute table is installed, imported
or referenced anywhere. The proprietary ``ASTEROID_INSTITUTE_OD_V1`` profile (the
one that adds ``FillMissingAstrometricUncertainty`` on the private ``v2_sigma_fill``
table plus the ``v2_full`` residual-covariance table) is NOT used.

``CORE_OD_V1`` has no sigma-fill stage and requires finite, positive input
variances, so observations with no reported uncertainty are filled BEFORE the fit
from the suite's shared PUBLIC Vereš et al. (2017) model (``runners/sigmafill``) —
never adam-core's private table — with a reported sigma never overwritten and every
filled observation labelled by level (station / catalog / global) on the OD row.
The owner ruled this shared fill in (2026-11-08); it is the same fill the suite
applies to every tool that refuses missing sigma (layup next).

Shared by the entry points (run_adam_core.py, run_adam_core_walk.py, tests/).

Plan conventions (shared with every other runner, see runners/kete):
    ic_pos_au / ic_vel_au_d   ICRF (= J2000 equatorial), SSB-centred (NAIF 0), au / au d^-1
    epoch_mjd_tdb             initial-condition epoch, MJD TDB
    t_mjd_tdb                 target epoch, MJD TDB
    ref_pos_au                Horizons Cartesian reference at t (propagation rows)
    ref_ra_rad / ref_dec_rad  Horizons astrometric reference (ephemeris rows)
    ref_rho_au                Horizons range (ephemeris rows)
    observer                  MPC observatory code (ephemeris rows)
    ic_a1..ic_a3, ic_g_*      Marsden non-grav A-terms + g(r) (alpha, r0, m, n, k), ic_non_grav_dt

No-hidden-fallbacks discipline (brief + lang): every missing reported sigma,
dropped space-based observation, refused/failed fit and unsupported non-grav term
is COUNTED and carried on the output row with its reason — never silently dropped
or substituted, and no default sigma is ever injected.
"""

from __future__ import annotations

import json
import math
import os
import sys
from importlib import metadata
from pathlib import Path

MJD_TO_JD = 2_400_000.5

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # runners/ -> the shared sigmafill package
VERSIONS_JSON = HERE / ".venv" / "adam-core-versions.json"


# ── provenance ───────────────────────────────────────────────


def source_version() -> str:
    """Compact provenance string stamped on every row's ``source_version``."""
    try:
        v = metadata.version("adam-core")
    except metadata.PackageNotFoundError:
        return "adam-core unknown (adam-core not installed)"
    try:
        va = metadata.version("adam-assist")
    except metadata.PackageNotFoundError:
        va = "absent"
    return f"adam-core {v} + adam-assist {va}"


def load_versions() -> dict:
    """The full versions stamp written by setup.sh, or a marker dict if absent."""
    if VERSIONS_JSON.exists():
        try:
            return json.loads(VERSIONS_JSON.read_text())
        except Exception as e:  # noqa: BLE001
            return {"error": f"versions.json unreadable: {e}"}
    return {"error": f"versions.json absent at {VERSIONS_JSON}"}


# ── angles / numerics ────────────────────────────────────────


def resolve_fixture(fixtures_dir: Path, name: str, mpc_designation: str | None = None):
    """The three-candidate stem convention every runner uses (see layup's
    _resolve_fixture): the object name, the name with '/' -> '_' (comets/ISOs like
    '103P/Hartley 2' -> '103P_Hartley 2.psv'), then the MPC designation. Returns the
    Path or None, and the candidate list tried (so a miss is a loud, specific error)."""
    cands = [fixtures_dir / f"{name}.psv", fixtures_dir / f"{name.replace('/', '_')}.psv"]
    if mpc_designation:
        cands.append(fixtures_dir / f"{mpc_designation}.psv")
    for c in cands:
        if c.exists():
            return c, [str(x) for x in cands]
    return None, [str(x) for x in cands]


def finite(*vals) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)


# ── self-perturbers (planets-only force model) ───────────────

# Four catalog objects — Iris, Vesta, Pallas, Hygiea — are themselves in ASSIST's
# SB441-n16 massive-asteroid perturber set, so the full force model makes the object
# perturb ITSELF (a 1/r^2 self-singularity: ~1e9 km error at 1 yr). The suite's own
# ASSIST runner names these rows unsupported too.
#
# adam-assist 0.7.0 (public release) exposes NO planets-only switch:
#   * its new ``adam_assist.perturbers`` module only DETECTS self-perturbers so a
#     caller can attach a warning — it does not change the force model;
#   * ``ASSISTPropagator(asteroids_path=None)`` resolves the DEFAULT SB441-n16
#     (still full model);
#   * a non-existent ``asteroids_path`` now RAISES (strict DAF binding in 0.6.0 —
#     the October runner's missing-file trick is dead);
#   * pointing ``asteroids_path`` at a planets kernel constructs but integrates
#     garbage (~1e9 km).
# So a self-perturber cannot be given a planets-only force model through the public
# wrapper. These rows are emitted as a NAMED unsupported row carrying that reason,
# never a self-singular state. (Owner decision pending; see the runner README.)
SELF_PERTURBERS = {"Iris", "Vesta", "Pallas", "Hygiea"}
_FORCE_MODEL_FULL = "planets+SB441-n16"
_FORCE_MODEL_SELF = (
    "self-perturber (SB441-n16 includes the object); adam-assist 0.7.0 has no "
    "planets-only switch — full model is self-singular, so this row is unsupported"
)
SELF_PERTURBER_UNSUPPORTED = (
    "self-perturber: adam-assist 0.7.0 offers no planets-only force model "
    "(asteroids_path=None -> full SB441-n16; missing file -> RuntimeError; "
    "planets kernel -> ~1e9 km garbage); full model perturbs the object with itself"
)


def is_self_perturber(obj) -> bool:
    return str(obj) in SELF_PERTURBERS


def force_model_label(obj) -> str:
    return _FORCE_MODEL_SELF if is_self_perturber(obj) else _FORCE_MODEL_FULL


# adam-assist 0.7.0 shipped integrator defaults. These are EXPLICIT runner settings
# (recorded on every row as adam_core_epsilon / adam_core_adaptive_mode), not hidden:
# lang notes epsilon 1e-6 is loose and bead app3v records min_dt collapsing on
# encounter arcs under adaptive_mode 1 (layup moved to adaptive_mode 2). The smoke
# compares the shipped 1e-6/mode-1 against 1e-9/mode-2.
SHIPPED_EPSILON = 1e-6
SHIPPED_ADAPTIVE_MODE = 1
SHIPPED_MIN_DT = 1e-9
SHIPPED_INITIAL_DT = 1e-6


# ── registered kernels (the third-party set's adam-core/ folder) ─────────

# adam-assist's constructor accepts planets_path / asteroids_path. The suite feeds
# every tool the same registered data products (owner ruling D4), so the runner
# hands adam-assist the third-party set's adam-core/ folder explicitly and NEVER
# falls back to the install-time PyPI kernel packages: a missing file is a refusal
# to start, naming the file.
KERNEL_FILES = {"planets": "de440.bsp", "asteroids": "sb441-n16.bsp"}
_KERNELS: dict | None = None
_SHA_CACHE: dict = {}


def sha256_file(path) -> str:
    path = str(path)
    if path not in _SHA_CACHE:
        import hashlib

        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        _SHA_CACHE[path] = h.hexdigest()
    return _SHA_CACHE[path]


def configure_kernels(data_dir) -> dict:
    """Bind the registered kernels from ``data_dir`` (the ``adam-core/`` folder of the
    third-party tool set). Raises SystemExit naming every missing file; there is no
    fallback to the PyPI data packages."""
    global _KERNELS
    if data_dir is None:
        raise SystemExit(
            "ERROR: no adam-core data directory. Pass --data-dir <third-party>/adam-core "
            "or set ADAM_CORE_DATA_DIR; the runner reads DE440 and SB441-N16 only from "
            "the registered set (make run-adam-core stages it)."
        )
    d = Path(data_dir)
    paths = {k: d / name for k, name in KERNEL_FILES.items()}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise SystemExit(
            "ERROR: registered kernel(s) missing: " + ", ".join(missing)
            + ". Refusing to fall back to the install-time PyPI kernels."
        )
    _KERNELS = paths
    return paths


def kernels() -> dict:
    if _KERNELS is None:
        raise RuntimeError("configure_kernels() was not called before building a propagator")
    return _KERNELS


def default_propagator(epsilon: float = SHIPPED_EPSILON,
                       adaptive_mode: int = SHIPPED_ADAPTIVE_MODE):
    """An ASSISTPropagator on the REGISTERED kernels with explicit integrator
    settings (never propagator=None, which would silently select adam_core's
    built-in two-body provider)."""
    from adam_assist import ASSISTPropagator

    k = kernels()
    prop = ASSISTPropagator(
        planets_path=str(k["planets"]), asteroids_path=str(k["asteroids"]),
        epsilon=epsilon, adaptive_mode=adaptive_mode,
        min_dt=SHIPPED_MIN_DT, initial_dt=SHIPPED_INITIAL_DT,
    )
    # The paths the propagator holds are the registered ones, not the PyPI default.
    assert prop.planets_path == str(k["planets"]), (prop.planets_path, k["planets"])
    assert prop.asteroids_path == str(k["asteroids"]), (prop.asteroids_path, k["asteroids"])
    return prop


def propagator_label(prop) -> str:
    """Assert which propagator a row was computed with (point 3: run_od(propagator=None)
    silently falls back to two-body, so we never pass None and we record the backend)."""
    try:
        nb = prop.native_backend
        return f"{nb.name} {nb.version} (eps={prop.epsilon}, adaptive_mode={prop.adaptive_mode})"
    except Exception:  # noqa: BLE001
        return "unknown"


def missing_asteroid_path_raises(path: str = "/nonexistent-sb441-self-perturber.bsp") -> str:
    """Prove (don't assume) that the October planets-only trick is dead in
    adam-assist 0.7.0: constructing an ``ASSISTPropagator`` with a non-existent
    ``asteroids_path`` must now RAISE. Returns the exception's text; raises
    RuntimeError if construction unexpectedly SUCCEEDS (which would mean a
    planets-only route exists after all and the self-perturber policy should
    be revisited)."""
    from adam_assist import ASSISTPropagator

    try:
        ASSISTPropagator(asteroids_path=path)
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    raise RuntimeError(
        "ASSISTPropagator(asteroids_path=<non-existent>) did NOT raise in this "
        "adam-assist build — a planets-only route may exist; revisit the "
        "self-perturber policy."
    )


# ── adam_core state construction (propagation / ephemeris) ────

# Standard Marsden asteroid g(r) = 1/r^2 (alpha=1, r0=1, m=2, n=0, k=0). Used
# when a row carries A-terms but no explicit g(r) — this is the DEFINITION of the
# standard non-grav law, not a substitution; comet rows carry their own g(r).
_STD_GR = {"ALN": 1.0, "R0": 1.0, "NM": 2.0, "NN": 0.0, "NK": 0.0}


def nongrav_for(row: dict):
    """(NonGravitationalParameters | None, unsupported_reason | None) for a plan row.

    adam_core's ``NonGravitationalParameters`` carries A1/A2/A3 and the g(r) terms
    (ALN, R0, NM, NN, NK) but has NO Marsden time-delay (DT) term, so a row with a
    non-zero ``ic_non_grav_dt`` is modelled WITHOUT its DT — surfaced (never hidden)
    as the unsupported reason "nongrav dt".
    """
    a1 = row.get("ic_a1") or 0.0
    a2 = row.get("ic_a2") or 0.0
    a3 = row.get("ic_a3") or 0.0
    if not (a1 or a2 or a3):
        return None, None
    from adam_core.orbits import NonGravitationalParameters

    gr = {
        "ALN": row.get("ic_g_alpha"),
        "R0": row.get("ic_g_r0"),
        "NM": row.get("ic_g_m"),
        "NN": row.get("ic_g_n"),
        "NK": row.get("ic_g_k"),
    }
    if all(v is None for v in gr.values()):
        gr = dict(_STD_GR)
    ng = NonGravitationalParameters.from_kwargs(
        A1=[a1], A2=[a2], A3=[a3],
        ALN=[gr["ALN"]], R0=[gr["R0"]], NM=[gr["NM"]], NN=[gr["NN"]], NK=[gr["NK"]],
    )
    dt = row.get("ic_non_grav_dt")
    reason = "nongrav dt" if dt not in (None, 0, 0.0) else None
    return ng, reason


def plan_orbit(row: dict):
    """Build an adam_core Orbits from a plan IC. Returns (orbits, unsupported_reason).

    SSB-centred ICRF Cartesian (au / au d^-1) at epoch_mjd_tdb -> CartesianCoordinates
    with origin SOLAR_SYSTEM_BARYCENTER, frame equatorial, scale tdb. Marsden
    non-grav A1/A2/A3 + g(r) are attached when present.
    """
    from adam_core.coordinates import CartesianCoordinates, Origin
    from adam_core.orbits import Orbits
    from adam_core.time import Timestamp

    pos = row["ic_pos_au"]
    vel = row["ic_vel_au_d"]
    time = Timestamp.from_mjd([row["epoch_mjd_tdb"]], scale="tdb")
    coords = CartesianCoordinates.from_kwargs(
        x=[pos[0]], y=[pos[1]], z=[pos[2]],
        vx=[vel[0]], vy=[vel[1]], vz=[vel[2]],
        time=time, origin=Origin.from_kwargs(code=["SOLAR_SYSTEM_BARYCENTER"]),
        frame="equatorial",
    )
    name = str(row.get("object", "empyrean_test"))
    kw = dict(orbit_id=[name], object_id=[name], coordinates=coords)
    ng, reason = nongrav_for(row)
    if ng is not None:
        kw["non_gravitational_parameters"] = ng
    return Orbits.from_kwargs(**kw), reason


def fitted_epoch(coords) -> tuple[float, str]:
    """The epoch of a fitted state as adam-core holds it: its MJD in the scale the coordinates
    carry, and that scale's name. A fit's coordinates carry the observations' scale (UTC), so
    the bare MJD is a UTC MJD; the harness converts it to TDB with the engine."""
    return float(coords.time.mjd()[0].as_py()), str(coords.time.scale)


def to_bary_equatorial(coords):
    """Transform a CartesianCoordinates to SSB-centred equatorial (for output state/cov)."""
    from adam_core.coordinates import CartesianCoordinates, OriginCodes, transform_coordinates

    return transform_coordinates(
        coords,
        representation_out=CartesianCoordinates,
        frame_out="equatorial",
        origin_out=OriginCodes.SOLAR_SYSTEM_BARYCENTER,
    )


def prepared_ecliptic_orbit(row: dict, orbit):
    """An Orbits holding the harness-prepared state: the plan row's
    ``tool_inputs["adam-core"]``, the catalog state already rotated by empyrean to the
    ecliptic Cartesian basis adam_core's typed ephemeris requires (SSB, au, au/day, TDB).
    The runner rotates nothing; non-grav parameters and ids ride along from ``orbit``."""
    from adam_core.coordinates import CartesianCoordinates, Origin
    from adam_core.orbits import Orbits
    from adam_core.time import Timestamp

    inp = (row.get("tool_inputs") or {}).get("adam-core")
    want = {"frame": "ecliptic_j2000", "origin": "ssb", "time_scale": "tdb", "distance_unit": "au"}
    if inp is None or {k: inp.get(k) for k in want} != want:
        raise ValueError(f"the plan row carries no ecliptic SSB input for adam-core: {inp}")
    pos, vel = inp["pos"], inp["vel"]
    coords = CartesianCoordinates.from_kwargs(
        x=[pos[0]], y=[pos[1]], z=[pos[2]],
        vx=[vel[0]], vy=[vel[1]], vz=[vel[2]],
        time=Timestamp.from_mjd([inp["epoch_mjd"]], scale="tdb"),
        origin=Origin.from_kwargs(code=["SOLAR_SYSTEM_BARYCENTER"]),
        frame="ecliptic",
    )
    kw = dict(orbit_id=orbit.orbit_id, object_id=orbit.object_id, coordinates=coords)
    ng = orbit.non_gravitational_parameters
    if ng is not None and len(ng) and not ng.A1.null_count == len(ng):
        kw["non_gravitational_parameters"] = ng
    return Orbits.from_kwargs(**kw)


_FRAME_LABELS = {"equatorial": "icrf", "ecliptic": "ecliptic_j2000"}
_ORIGIN_LABELS = {"SOLAR_SYSTEM_BARYCENTER": "ssb", "SUN": "sun"}


def native_state(coords, pos) -> dict:
    """A propagated position as adam_core returned it, every label read off the
    coordinates: frame, origin, the time scale and epoch the coordinates carry, au."""
    frame = _FRAME_LABELS.get(str(coords.frame))
    code = coords.origin.code[0].as_py()
    origin = _ORIGIN_LABELS.get(str(getattr(code, "name", code)))
    if frame is None or origin is None:
        raise RuntimeError(f"adam_core state in frame {coords.frame} about {code}")
    return {
        "frame": frame,
        "origin": origin,
        "time_scale": str(coords.time.scale),
        "distance_unit": "au",
        "epoch_mjd": float(coords.time.mjd()[0].as_py()),
        "pos": pos,
    }


def native_sky(coords, ra_deg: float, dec_deg: float, rho_au: float) -> dict:
    """An ephemeris position as adam_core returned it: longitude and latitude in
    degrees in the coordinates' own frame (required to be equatorial), range in au."""
    if _FRAME_LABELS.get(str(coords.frame)) != "icrf":
        raise RuntimeError(f"adam_core ephemeris in frame {coords.frame}, not equatorial")
    return {
        "frame": "icrf",
        "angle_unit": "deg",
        "ra": ra_deg,
        "dec": dec_deg,
        "range": rho_au,
        "range_unit": "au",
        # The epoch and scale of the ephemeris coordinates adam-core returned.
        "epoch_mjd": float(coords.time.mjd()[0].as_py()),
        "time_scale": str(coords.time.scale),
    }


# ── OD observation ingestion (ADES PSV -> SourceCatalog) ──────


def normalize_psv(text: str) -> str:
    """Strip ADES fixed-width padding (adam_core's parser is cleaner on trimmed fields)."""
    out = []
    for line in text.splitlines():
        if line.startswith(("#", "!")) or not line.strip():
            out.append(line)
            continue
        out.append("|".join(c.strip() for c in line.split("|")))
    return "\n".join(out) + "\n"


def od_config():
    """The bound public ``CORE_OD_V1`` OdConfig (EFCC18 debias + nightly-batch
    deweighting on the public jpl-debias-2018 table). No private resource."""
    from adam_core.orbit_determination import CORE_OD_V1, core_od_v1_resource_bindings

    return CORE_OD_V1.bind(core_od_v1_resource_bindings())


def od_profile_models() -> list[str]:
    """The model-stack NAMES of the bound CORE_OD_V1 pipeline, for the row metadata."""
    from adam_core.orbit_determination import CORE_OD_V1

    return [type(t).__name__ for t in CORE_OD_V1.observation_pipeline.transforms]


def sigma_model():
    """The shared public Vereš et al. (2017) sigma-fill model (loaded from the CSV
    beside the shared helper under ``runners/sigmafill``)."""
    sys.path.insert(0, str(HERE.parent))  # runners/ -> import sigmafill
    from sigmafill.veres2017 import Veres2017SigmaModel

    return Veres2017SigmaModel.from_csv()


OBSERVATION_COVARIANCE = (
    "adam-core's ADES route (OrbitDeterminationObservations.from_ades, "
    "ades_angular_covariance_flat): lon sigma rmsRA/cos(dec), lat sigma rmsDec, null rmsCorr 0"
)


def ades_radec_sigma(dec_deg, rms_ra_cos_dec, rms_corr):
    """The RA-axis sigma (arcsec) and RA/Dec correlation adam-core's ADES route
    derives from ADES uncertainties, for a ``SourceCatalog``.

    ADES ``rmsRA`` is the uncertainty of RA times cos(Dec). adam-core 0.8.0 ships
    one ADES-to-OD route, ``OrbitDeterminationObservations.from_ades``
    (``adam_core/orbit_determination/evaluate.py:66-169``), whose covariance is the
    Rust kernel ``ades_angular_covariance_flat``
    (``adam_core_rs_coords-0.8.0/src/ades_io.rs:907-948``): lon sigma
    ``rmsRACosDec / 3600 / cos(dec)`` (NaN when cos(dec) is zero), lat sigma
    ``rmsDec / 3600``, and a null or non-finite ``rmsCorr`` a zero correlation.
    ``run_od`` takes a ``SourceCatalog``, not that table, and
    ``SourceCatalog.coordinates`` reads ``ra_sigma`` as the RA-axis sigma with no
    cos(Dec) and a null correlation as NaN, so the catalog is handed the same
    values here: ``ra_sigma = rmsRACosDec / cos(dec)`` and the zero correlation.
    The test pins this against ``from_ades`` itself.
    """
    import numpy as np

    dec = np.asarray(dec_deg, dtype=np.float64)
    rra = np.asarray([np.nan if v is None else v for v in rms_ra_cos_dec], dtype=np.float64)
    corr = np.asarray([np.nan if v is None else v for v in rms_corr], dtype=np.float64)
    cos_dec = np.cos(np.radians(dec))
    with np.errstate(divide="ignore", invalid="ignore"):
        ra_sigma = np.where(cos_dec != 0.0, rra / cos_dec, np.nan)
    return ra_sigma.tolist(), np.where(np.isfinite(corr), corr, 0.0).tolist()


def build_source_catalog(psv_text: str, object_id: str, ok, model=None):
    """Parse an ADES PSV into a (SourceCatalog, Associations) for ``run_od``.

    Space-based / unplaceable stations (satellites, geocentric occultation) cannot
    be placed as ground observers, so their rows are dropped and COUNTED — a
    capability gap shared with every other runner, never a silent skip.

    CORE_OD_V1 has no sigma-fill stage and requires finite positive input variances,
    so observations with no reported uncertainty are filled from the suite's shared
    PUBLIC Vereš et al. (2017) model (``runners/sigmafill``) BEFORE the catalog is
    built — never adam-core's private table, and a REPORTED sigma is never
    overwritten. Returns ``(catalog | None, associations | None, n_dropped,
    dropped_stations, n_parsed, sigma_report)`` where ``sigma_report`` carries the
    fill model, ``reported``, ``filled``, ``partially_reported`` (one of the two
    sigmas reported and kept, the other filled) and ``filled_by_level`` (station /
    catalog / no_catalog / catalog_unrecognized) counts.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    from adam_core.observations import SourceCatalog
    from adam_core.observations.ades import ADES_string_to_tables

    sys.path.insert(0, str(HERE.parent))
    from sigmafill.veres2017 import LEVELS, MODEL_NAME, fill_missing

    _ctx, ades = ADES_string_to_tables(normalize_psv(psv_text))
    stns = ades.stn.to_pylist()
    n_parsed = len(stns)
    droppable = sorted({s for s in set(stns) if not ok(s)})
    n_dropped = sum(1 for s in stns if s in set(droppable))
    if droppable:
        # Typed like the column: an object whose every station drops would otherwise
        # build a null-typed empty array, and is_in raises ArrowTypeError on it.
        keep = pa.array(sorted(s for s in set(stns) if ok(s)), type=ades.stn.type)
        ades = ades.apply_mask(pc.is_in(ades.stn, value_set=keep))
    n = len(ades)
    if n == 0:
        # The same keys fill_missing reports, so an all-dropped object reads alike.
        return None, None, n_dropped, droppable, n_parsed, {
            "model": MODEL_NAME, "reported": 0, "filled": 0, "partially_reported": 0,
            "filled_by_level": {lvl: 0 for lvl in LEVELS}, "total": 0,
        }

    obs_codes = ades.stn.to_pylist()
    astcat = ades.astCat.to_pylist()
    rra = ades.rmsRACosDec.to_pylist()
    rdec = ades.rmsDec.to_pylist()
    if model is None:
        model = sigma_model()
    filled_ra, filled_dec, sigma_report = fill_missing(obs_codes, astcat, rra, rdec, model)
    # The fill works in ADES units (RA sigma times cos(Dec)); the catalog takes the
    # RA-axis sigma and a finite correlation, as adam-core's ADES route builds them.
    ra_sigma, radec_corr = ades_radec_sigma(ades.dec.to_pylist(), filled_ra, ades.rmsCorr.to_pylist())

    catalog_id = [a if a not in (None, "") else "UNK" for a in astcat]
    catalog = SourceCatalog.from_kwargs(
        id=[f"{object_id}#{i}" for i in range(n)],
        time=ades.obsTime,
        ra=ades.ra,
        dec=ades.dec,
        ra_sigma=ra_sigma,
        dec_sigma=filled_dec,
        radec_corr=radec_corr,
        observatory_code=ades.stn,
        object_id=[object_id] * n,
        catalog_id=catalog_id,
        astcat=astcat,
    )
    return catalog, catalog.associations(), n_dropped, droppable, n_parsed, sigma_report


# ── settings + versions stamped on every row ─────────────────

def describe_package_file(path) -> str:
    """``name package version (sha256 ...)`` for a file a PyPI data package ships,
    the format the adam-core-rust channel records its pinned files in."""
    p = Path(path)
    dists = metadata.packages_distributions().get(p.parent.name)
    if not dists:
        raise SystemExit(f"ERROR: {p} is not a file of an installed package; cannot record its version.")
    return f"{p.name} {dists[0].replace('_', '-')} {metadata.version(dists[0])} (sha256 {sha256_file(p)})"


# adam-core's SPICE setup furnishes adam_core.utils.spice.DEFAULT_KERNELS, the files
# of its PyPI data packages, and accepts no path. Each package maps to the settings
# field the adam-core-rust channel records its pinned copy under, in that order.
_KERNEL_FIELDS = {
    "naif_eop_high_prec": "earth_orientation",
    "naif_eop_historical": "earth_orientation",
    "naif_eop_predict": "earth_orientation",
    "naif_earth_itrf93": "earth_orientation",
    "naif_leapseconds": "leapseconds",
    "naif_de440": "spice_planets_kernel",
}


def resolved_files_record() -> dict[str, str]:
    """The version and sha256 of every Earth-orientation file, the leap-second
    kernel, the SPICE planetary kernel and the observatory table this install
    resolved, under the fields and in the format the adam-core-rust channel records
    its pinned files. The channel runs these as shipped (pip resolves the newest data
    packages at setup), so the record is what explains the topocentric difference
    between the two channels on the Configurations page. A default kernel from a
    package this map does not name is refused, never left unrecorded."""
    from adam_core.utils.spice import DEFAULT_KERNELS
    from mpc_obscodes import mpc_obscodes

    by_field: dict[str, list[tuple[int, str]]] = {}
    order = list(_KERNEL_FIELDS)
    for k in DEFAULT_KERNELS:
        pkg = Path(k).parent.name
        if pkg not in _KERNEL_FIELDS:
            raise SystemExit(f"ERROR: adam-core furnishes {k} from {pkg}, which the settings record does not name.")
        by_field.setdefault(_KERNEL_FIELDS[pkg], []).append((order.index(pkg), describe_package_file(k)))
    rec = {f: "; ".join(d for _, d in sorted(v)) for f, v in by_field.items()}
    rec["obscodes"] = describe_package_file(mpc_obscodes)
    return rec


def obscodes_record(registered_obscodes: Path | None = None) -> dict:
    """adam_core reads the observatory table of its ``mpc-obscodes`` PyPI dependency
    and accepts no path (recorded as ``obscodes``), so its difference from the
    registered ``obscodes_extended.json`` is STATED (hashes + identical flag), not
    patched."""
    from mpc_obscodes import mpc_obscodes

    installed = sha256_file(Path(mpc_obscodes))
    rec = {}
    if registered_obscodes is not None and Path(registered_obscodes).is_file():
        reg = sha256_file(registered_obscodes)
        rec["obscodes_registered_sha256"] = reg
        rec["obscodes_identical_to_registered"] = str(reg == installed).lower()
    else:
        rec["obscodes_registered_sha256"] = "registered obscodes_extended.json not found"
        rec["obscodes_identical_to_registered"] = "unknown"
    return rec


def od_timeout_record(timeout_min: float) -> str:
    """The per-object wall cap, worded as the adam-core-rust channel records it."""
    return (
        f"{timeout_min:g}: each object is fit in its own child process and killed at this wall cap; "
        "a capped object is a named row (timed_out, its reason), never dropped"
    )


def timed_out_reason(timeout_min: float) -> str:
    """The reason a capped object's row carries (the adam-core-rust channel's wording)."""
    return f"timed out after {timeout_min:g} min"


def settings_record(epsilon: float, adaptive_mode: int, fill_table_sha256: str,
                    registered_obscodes: Path | None = None,
                    timeout_min: float = 30.0) -> dict[str, str]:
    """Every setting that shaped this run, as strings, read from the bound profile and
    the installed packages (nothing hand-typed that the tool can report)."""
    from adam_core.orbit_determination import CORE_OD_V1, core_od_v1_resource_bindings

    k = kernels()
    iod = CORE_OD_V1.iod.search_correction_ranging
    ref = CORE_OD_V1.refinement.refinement
    bias_path = dict(core_od_v1_resource_bindings().paths)["efcc18_catalog_bias_table"]
    rec = {
        "profile": f"{CORE_OD_V1.name} v{CORE_OD_V1.version} (sha256 {CORE_OD_V1.definition_sha256})",
        "observation_pipeline": " -> ".join(
            f"{type(t).__name__}" for t in CORE_OD_V1.observation_pipeline.transforms
        ),
        "nightly_batch_cap": str(next(
            (t.effective_observation_cap for t in CORE_OD_V1.observation_pipeline.transforms
             if hasattr(t, "effective_observation_cap")), "none")),
        "debias_table": f"jpl-debias-2018 {metadata.version('jpl-debias-2018')} (sha256 {sha256_file(bias_path)})",
        "iod": f"Gauss spans IOD, min_obs={iod.min_obs}, min_arc_length={iod.min_arc_length} d, rchi2_threshold={iod.rchi2_threshold}",
        "refinement": f"{ref.method}, chi2_reject={ref.chi2_reject}, chi2_recover={ref.chi2_recover}, max_iterations={ref.max_iterations}",
        "propagator": f"adam-assist {metadata.version('adam-assist')} (ASSIST IAS15)",
        "epsilon": repr(epsilon),
        "adaptive_mode": str(adaptive_mode),
        "min_dt": repr(SHIPPED_MIN_DT),
        "initial_dt": repr(SHIPPED_INITIAL_DT),
        "planets_kernel": f"{k['planets'].name} (sha256 {sha256_file(k['planets'])})",
        "asteroid_kernel": f"{k['asteroids'].name} (sha256 {sha256_file(k['asteroids'])})",
        "kernel_source": "registered third-party set, adam-core/ folder, passed as planets_path/asteroids_path; "
                         "SPICE (observers, Earth orientation) and the observatory table come from adam-core's "
                         "PyPI data packages as pip resolved them at setup (adam_core accepts no path)",
        "sigma_fill": f"{SIGMA_FILL_NAME} (sha256 {fill_table_sha256}); CORE_OD_V1 has no fill stage",
        "observation_covariance": OBSERVATION_COVARIANCE,
        "od_input": "ADES PSV through adam_core.observations.ades.ADES_string_to_tables, "
                    "handed to run_od as a SourceCatalog",
        "od_timeout_min": od_timeout_record(timeout_min),
        "self_perturbers": "Iris, Vesta, Pallas, Hygiea: named unsupported (adam-assist 0.7.0 cannot exclude a body)",
        "non_grav": "A1/A2/A3 + g(r); no Marsden DT term",
        "space_based_observers": "dropped and counted (adam_core cannot place them)",
    }
    rec.update(resolved_files_record())
    rec.update(obscodes_record(registered_obscodes))
    return rec


SIGMA_FILL_NAME = "Veres2017SigmaFill"


# ── writing JSON (no bare NaN) ───────────────────────────────


def dump_rows(rows: list[dict], output: Path) -> None:
    """Write a JSON array, refusing non-finite floats (invalid JSON for serde_json)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        payload = json.dumps(rows, indent=2, default=str, allow_nan=False)
    except ValueError as e:
        raise SystemExit(
            f"ERROR: refusing to write non-finite values to {output}: {e}\n"
            "       Bare NaN/Infinity is invalid JSON; the Rust merger would reject the "
            "whole channel."
        )
    output.write_text(payload)
