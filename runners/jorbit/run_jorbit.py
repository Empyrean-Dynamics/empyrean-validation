"""jorbit external-reference runner for the empyrean validation suite.

Reads the canonical test plan (`validation_plan.json`) and replays each
row through jorbit (Ben Cassese's JAX-based N-body integrator). Emits
one row per replayed plan row with jorbit-specific fields populated.
Output JSON is consumed by the empyrean-validation report renderer
alongside ASSIST, find_orb, kete, and pyoorb.

jorbit is GPL-licensed and never linked into empyrean. This script
runs independently in its own virtual environment.

Runs with no network access. jorbit's two SPICE kernels (DE440 and
SB441-N16) come from the `jorbit/` folder of the third-party tool set
(`--data-dir`; the engine set's own bytes), staged into a runner-private
astropy cache under jorbit's own URL keys, with astropy's internet
access off; a missing kernel is a hard stop, never a download (see
`jorbit_offline.py`).

Bounded memory: each object's rows replay in a worker process of their
own (this script with `--worker-job`), and the parent never imports
jorbit. A single process keeps what JAX compiles as it integrates the
rows and grew without bound (measured on eight objects: 1.2 GB to 6.4 GB
of RSS over 17 minutes, still rising), which is how the full catalog
ended on hosted runners in "LLVM ERROR: Unable to allocate section
memory". A worker frees all of it when its object is done, so the leg's
peak is the largest single object's, whatever the catalog size (the same
eight objects: 2.6 GB at most, the parent 44 MB); the summary prints it.
The rows are unchanged, field for field. A worker that crashes or times
out turns that object's rows into rows carrying `jorbit_unsupported`; every
other object is unaffected.

Schema mirrors the ValidationResult shape used by every other channel.
jorbit-specific fields:
    jorbit_native              — jorbit's propagated position at t_mjd_tdb as jorbit
                                 returned it, with its labels (propagation rows)
    jorbit_native_sky          — jorbit's RA/Dec (radians, ICRS), range when it has
                                 one (ephemeris rows)
    The runner converts nothing and compares nothing with Horizons; the harness
    converts these with empyrean and derives every difference.
    jorbit_time_ms             — wall-clock per row
    jorbit_unsupported         — why jorbit does not run this row, or why a run of it
                                 failed (the failure carries its time; a worker's crash names every
                                 row it left undone): "force model not
                                 supported: DT / g(r)" for an object whose JPL solution needs a
                                 delay or a g(r) other than 1/r^2, or the error jorbit raised

Cap. One call may run CALL_CAP_S seconds; past it the row is a named failure at the cap and the
longer spans of its direction are named not run, while the object's other rows still run.

Force model. jorbit's own "default solar system": DE440 and the sixteen SB441-N16 asteroids.
JPL's A1, A2 and A3 go in through jorbit's own `nongrav_acceleration` (inverse-square, measured from
the barycentre, not the Sun: jorbit's positions are barycentric) added to its default ephemeris
acceleration, for an object whose g(r) is inverse-square and that has no delay; any other g(r), and
a delay, are named unsupported rows. An object that is itself one of the sixteen is left out of its
own forces through jorbit's own `Ephemeris` options: a perturber list of fifteen, with the default
postprocessing written for fifteen. Left in, jorbit integrates the object against itself and returns
a position hundreds of millions of km off without an error, so the list is checked by name.

Ephemeris rows run for every site. jorbit takes a barycentric observer position for
`Particle.ephemeris(observer=...)`; the harness hands it the engine's, from the tool-inputs sidecar
(`observer_ssb_au`, ICRF about the SSB, au, at the target epoch), and the runner computes no
observer. jorbit's own DE440 Earth and the engine's geocentre agree to 2e-6 m (measured at MJD
60030), so the one prepared position serves the geocentre too.

OD rows are skipped: jorbit's fit (`Particle.max_likelihood`) is not replayed here.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# jorbit's native input object (a labelled astropy Time) lives beside this runner.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jorbit_input import jorbit_time  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "toolinputs"))
import tool_inputs  # noqa: E402
import warm_up  # noqa: E402

# Bound by _load_jorbit_offline(); importing jorbit any earlier would run its
# import-time initializer, which downloads kernels when they are not cached.
jnp = None
np = None
jorbit = None

_MJD_TO_JD = 2_400_000.5

RUNNER_DIR = Path(__file__).resolve().parent
# Runner-private astropy download cache holding the registered set's kernels
# under jorbit's URL keys (gitignored; restaged and byte-verified every run).
ASTROPY_CACHE_DIR = RUNNER_DIR / ".astropy-cache"
# The jorbit folder of the third-party tool set, synced under the suite's
# DATA_DIR (the Makefile's JORBIT_DATA_DIR).
DEFAULT_DATA_DIR = Path.home() / ".empyrean" / "data" / "third-party" / "jorbit"
# Exit code of a worker (or --check) whose offline kernel setup failed: the whole
# run stops, because every other object would fail the same way.
OFFLINE_SETUP_EXIT = 3
# One object's worker; the largest object replays in minutes.
OBJECT_TIMEOUT_S = 3600.0

# jorbit's configuration, stamped on every replayed row (merge-external carries
# it to the report's Configurations appendix).
JORBIT_SETTINGS = {
    "gravity": "'default solar system': DE440 + SB441-N16 (the jorbit folder)",
    "self_perturbers": "an object that is one of the SB441-N16 perturbers (Iris, Vesta, "
    "Pallas, Hygiea) is integrated with a fifteen-body perturber list: jorbit's own "
    "Ephemeris(ssos=...) without it, and the default postprocessing written for fifteen",
    "non_grav": "A1, A2, A3 through jorbit's nongrav_acceleration, added to the default "
    "ephemeris acceleration (Particle(gravity=<Partial>)); g(r) is 1/r^2 about the "
    "barycentre, not the Sun; an object whose g(r) is not 1/r^2 or that has a delay is a "
    "named unsupported row",
    "observers": "every site: the engine's barycentric observer position, handed to "
    "Particle.ephemeris(observer=...); the runner computes no observer",
    "processes": "one worker process per object",
    "uncertainty": "state only (covariance rows are not replayed)",
}


def _dist_version(name: str) -> str:
    """Installed distribution version, or an explicit ``unknown (<reason>)``."""
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown (distribution not found)"
    except Exception as e:  # noqa: BLE001
        return f"unknown ({e})"


def _jorbit_source_version() -> str:
    """Provenance string stamped on every jorbit-channel row.

    Carries the installed jorbit, JAX and jaxlib versions (JAX changes the
    numbers jorbit produces as much as jorbit does) and the kernel case, which
    is always DE440 + SB441-N16 from the registered set. No-hidden-fallbacks:
    a version that can't be read is stamped ``unknown (<reason>)``, never left
    blank.
    """
    return (
        f"jorbit {_dist_version('jorbit')} (jax {_dist_version('jax')}, "
        f"jaxlib {_dist_version('jaxlib')}; DE440+SB441-N16)"
    )


def _load_jorbit_offline(data_dir: Path) -> None:
    """Stage the registered kernels, cut astropy off the network, import jorbit.

    Exits with ``OFFLINE_SETUP_EXIT`` and the reason when jorbit cannot run
    from local files alone.
    """
    global jnp, np, jorbit
    sys.path.insert(0, str(RUNNER_DIR))
    from jorbit_offline import OfflineSetupError, import_jorbit_offline

    print(f"jorbit: kernels from {data_dir}", file=sys.stderr)
    try:
        jorbit, lines, suppressed = import_jorbit_offline(data_dir, ASTROPY_CACHE_DIR)
    except OfflineSetupError as e:
        print(f"ERROR: jorbit cannot run offline: {e}", file=sys.stderr)
        raise SystemExit(OFFLINE_SETUP_EXIT) from e
    for line in lines:
        print(f"  {line}", file=sys.stderr)
    if suppressed:
        names = ", ".join(sorted({u.rsplit("/", 1)[-1] for u in suppressed}))
        print(
            f"  jorbit's import-time download of its mpchecker bundle ({names}) was "
            "suppressed: no code path this runner uses reads it, and astropy's "
            "internet access is off, so any read of it fails loudly",
            file=sys.stderr,
        )
    import jax.numpy as _jnp
    import numpy as _np

    jnp, np = _jnp, _np


def _block(result):
    """Wait for a JAX result (it dispatches asynchronously), so a timer around the call that made
    it measures the computation and not the dispatch."""
    import jax

    return jax.block_until_ready(result)


# The plan names an object that is itself one of the SB441-N16 perturbers by NAIF id 2000000+n in
# excluded_perturbers_naif; jorbit's perturber list holds the same ids (C.LARGE_ASTEROID_IDS).
SB441_N16 = (1, 2, 3, 4, 7, 10, 15, 16, 31, 52, 65, 87, 88, 107, 511, 704)
SELF_PERTURBER_NAIF = frozenset(2_000_000 + n for n in SB441_N16)
# The asteroids of jorbit's default list, as the default postprocessing counts them; the
# fifteen-body list counts one fewer.
N_ASTEROIDS = 16
# The window Particle and Ephemeris default to (their own signature defaults; a test pins them).
EPHEMERIS_EARLIEST = "1980-01-01"
EPHEMERIS_LATEST = "2050-01-01"

FORCE_MODEL_NOT_SUPPORTED = "force model not supported"


def left_out_ids(row: dict) -> tuple[int, ...]:
    """The NAIF ids to leave out of this row's forces: the object's own, when the plan names it
    among the sixteen. An id outside the sixteen is not in jorbit's model and is not its to leave out."""
    return tuple(sorted(i for i in (row.get("excluded_perturbers_naif") or ()) if i in SELF_PERTURBER_NAIF))


def nongrav_terms(row: dict) -> tuple[float, float, float]:
    """JPL's A1, A2, A3 of the row, au/day^2 (0.0 where the solution has none)."""
    return tuple(float(row.get(k) or 0.0) for k in ("ic_a1", "ic_a2", "ic_a3"))


def force_model_refusal(row: dict) -> str | None:
    """Why jorbit cannot hold the row's JPL force model, or None. jorbit's `nongrav_acceleration`
    is A1, A2 and A3 under g = 1/r^2 with no delay; a row that needs a delay or another g(r) is
    named and never run (words lead with the harness's own, "force model not supported")."""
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
    return f"{FORCE_MODEL_NOT_SUPPORTED}: {', '.join(missing)}" if missing else None


def jorbit_unsupported_reason(row: dict) -> str | None:
    """Why jorbit does not run this row, or None."""
    return force_model_refusal(row)


def _post_fifteen(x, v):
    """jorbit's default solar-system postprocessing (ephemeris.py `_default_solar_system_postprocessing`)
    for a list of fifteen asteroids instead of sixteen: the Earth and Moon are relative to the
    Earth-Moon barycentre, the asteroids relative to the Sun."""
    x = x.at[4:6].set(x[4:6] + x[3])
    v = v.at[4:6].set(v[4:6] + v[3])
    x = jnp.delete(x, 3, axis=0)
    v = jnp.delete(v, 3, axis=0)
    x = x.at[-(N_ASTEROIDS - 1):].set(x[-(N_ASTEROIDS - 1):] + x[0])
    v = v.at[-(N_ASTEROIDS - 1):].set(v[-(N_ASTEROIDS - 1):] + v[0])
    return x, v


def _acc_with_nongrav(processor, inputs):
    """jorbit's default ephemeris acceleration plus its own non-gravitational acceleration (A1, A2,
    A3 from the state's acceleration_func_kwargs). Module level so every Partial of it shares one
    function object and jitted consumers do not recompile."""
    from jorbit.accelerations import nongrav_acceleration
    from jorbit.accelerations.create_acc_funcs import _default_ephemeris_acc

    return _default_ephemeris_acc(processor, inputs) + nongrav_acceleration(inputs)


def _acc_default(processor, inputs):
    """jorbit's default ephemeris acceleration (module level, as above)."""
    from jorbit.accelerations.create_acc_funcs import _default_ephemeris_acc

    return _default_ephemeris_acc(processor, inputs)


_EPHEMERIS_CACHE: dict = {}


def _ephemeris_without(left_out: tuple[int, ...]):
    """jorbit's `Ephemeris` with the DE440 planets and the SB441-N16 asteroids minus ``left_out``
    (one id), built from jorbit's own options. Raises, naming the id, unless jorbit's list then
    holds exactly the fifteen others: a body left in would perturb itself without an error."""
    from astropy.time import Time
    from jorbit.data import constants as C

    if len(left_out) != 1:
        raise RuntimeError(f"jorbit leaves exactly one body out of its list per row, not {list(left_out)}")
    if left_out in _EPHEMERIS_CACHE:
        return _EPHEMERIS_CACHE[left_out]
    names = [n for n in C.LARGE_ASTEROID_NAMES if C.LARGE_ASTEROID_IDS[n] != left_out[0]]
    if len(names) != N_ASTEROIDS - 1:
        raise RuntimeError(
            f"jorbit's asteroid list has no body with NAIF id {left_out[0]} to leave out "
            f"(it holds {sorted(C.LARGE_ASTEROID_IDS.values())})"
        )
    ssos = [
        {"ephem_file": C.DEFAULT_PLANET_EPHEMERIS_URL, "names": C.ALL_PLANET_NAMES,
         "targets": [C.ALL_PLANET_IDS[n] for n in C.ALL_PLANET_NAMES],
         "centers": [0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0], "log_gms": C.ALL_PLANET_LOG_GMS},
        {"ephem_file": C.DEFAULT_ASTEROID_EPHEMERIS_URL, "names": names,
         "targets": [C.LARGE_ASTEROID_IDS[n] for n in names], "centers": [10] * len(names),
         "log_gms": C.LARGE_ASTEROID_LOG_GMS},
    ]
    import jax

    eph = jorbit.Ephemeris(
        ssos=ssos, earliest_time=Time(EPHEMERIS_EARLIEST), latest_time=Time(EPHEMERIS_LATEST),
        de_ephemeris_version="440", postprocessing_func=jax.tree_util.Partial(_post_fifteen),
    )
    held = [n for n in eph._combined_names if n in C.LARGE_ASTEROID_NAMES]
    own = [n for n in C.LARGE_ASTEROID_NAMES if C.LARGE_ASTEROID_IDS[n] == left_out[0]]
    if own[0] in eph._combined_names or len(held) != N_ASTEROIDS - 1:
        raise RuntimeError(f"jorbit's perturber list still holds {own[0]} (NAIF {left_out[0]}): {held}")
    _EPHEMERIS_CACHE[left_out] = eph
    return eph


def _default_ephemeris():
    """jorbit's own default solar-system ephemeris, as `Particle(gravity="default solar system")` builds it."""
    from astropy.time import Time

    if () not in _EPHEMERIS_CACHE:
        _EPHEMERIS_CACHE[()] = jorbit.Ephemeris(
            ssos="default solar system", earliest_time=Time(EPHEMERIS_EARLIEST),
            latest_time=Time(EPHEMERIS_LATEST), de_ephemeris_version="440",
        )
    return _EPHEMERIS_CACHE[()]


def _build_particle(row: dict) -> "jorbit.Particle":
    """Construct a jorbit Particle for a Cartesian SSB-ICRF IC.

    Times given as a bare jnp array are interpreted as TDB JD (the scale empyrean's MJD TDB is on,
    shifted by 2_400_000.5). The integration frame is barycentric (DE440 + the asteroid list).

    A row with no A term and no body to leave out runs jorbit's own preset, untouched. Otherwise
    the particle is built from a `CartesianState` and a gravity Partial: the default ephemeris
    acceleration over the ephemeris with the object's own body left out, plus `nongrav_acceleration`
    when the row has A terms (A1 to A3 handed to it in `acceleration_func_kwargs`).
    """
    name = row["object"]
    pos, vel = row["ic_pos_au"], row["ic_vel_au_d"]
    left_out = left_out_ids(row)
    ng = nongrav_terms(row)
    epoch_jd = row["epoch_mjd_tdb"] + _MJD_TO_JD
    if not left_out and not any(ng):
        return jorbit.Particle(
            x=jnp.asarray([float(v) for v in pos]),
            v=jnp.asarray([float(v) for v in vel]),
            time=jnp.asarray(epoch_jd),
            name=name,
            gravity="default solar system",
        )
    import jax
    from jorbit.data import constants as C
    from jorbit.utils.states import CartesianState

    eph = _ephemeris_without(left_out) if left_out else _default_ephemeris()
    acc = _acc_with_nongrav if any(ng) else _acc_default
    kwargs = {"c2": C.SPEED_OF_LIGHT ** 2}
    if any(ng):
        kwargs.update({k: jnp.array([a]) for k, a in zip(("a1", "a2", "a3"), ng)})
    state = CartesianState(
        x=jnp.array([[float(v) for v in pos]]),
        v=jnp.array([[float(v) for v in vel]]),
        acceleration_func_kwargs=kwargs,
        time_reference=jnp.array(epoch_jd),
        relative_time=jnp.array(0.0),
    )
    return jorbit.Particle(state=state, name=name, gravity=jax.tree_util.Partial(acc, eph.processor))


def _failure(row: dict, kind: str, e: Exception, ms: float | None) -> dict:
    """A run that failed is a named row with the time it took, never a row without a cause."""
    print(f"  {row['object']} dt={row.get('dt_days', 0):+.0f} {kind} FAIL: {e}", file=sys.stderr)
    out = {"jorbit_unsupported": f"{type(e).__name__}: {e}"[:300]}
    if ms is not None:
        out["jorbit_time_ms"] = ms
    return out


def _propagate_with_jorbit(row: dict) -> dict | None:
    ic_pos = row.get("ic_pos_au")
    ic_vel = row.get("ic_vel_au_d")
    if ic_pos is None or ic_vel is None:
        return None

    # The timer holds `Particle.integrate` and nothing else. The particle is built before it, and
    # the process's first propagation runs one untimed integration (the warm-up that takes JAX's
    # tracing and compilation out of the timed call: one per process and kind, never per object);
    # every call is then timed once and waited for (`block_until_ready`: JAX dispatches
    # asynchronously).
    t0 = None
    try:
        particle = _build_particle(row)
        target_jd = jnp.asarray([float(row["t_mjd_tdb"]) + _MJD_TO_JD])
        warm_up.once("propagation", lambda: _block(particle.integrate(times=target_jd)))
        t0 = time.perf_counter()
        positions, _velocities = _block(particle.integrate(times=target_jd))
        ms = (time.perf_counter() - t0) * 1000.0
    except Exception as e:  # noqa: BLE001
        return _failure(row, "prop", e, None if t0 is None else (time.perf_counter() - t0) * 1000.0)

    # `integrate` returns positions of shape (n_times, 3) in AU.
    arr = np.asarray(positions)
    if arr.ndim == 2 and arr.shape[1] >= 3:
        pos = [float(arr[-1, 0]), float(arr[-1, 1]), float(arr[-1, 2])]
    elif arr.ndim == 1 and arr.shape[0] >= 3:
        pos = [float(arr[0]), float(arr[1]), float(arr[2])]
    else:
        return _failure(row, "prop", RuntimeError(f"unexpected output shape {arr.shape}"), ms)

    # jorbit integrates in the barycentric ICRF frame (DE440 + the sixteen asteroids) and
    # `integrate` returns au at the requested TDB Julian date.
    return {
        "jorbit_native": {
            "frame": "icrf",
            "origin": "ssb",
            "time_scale": "tdb",
            "distance_unit": "au",
            # The epoch jorbit was handed and landed on: the Julian date as its own array holds
            # it (a jnp array of its working precision), not the plan's number.
            "epoch_mjd": float(np.asarray(target_jd)[0]) - _MJD_TO_JD,
            "pos": pos,
        },
        "jorbit_time_ms": ms,
    }


def _ephemeris_with_jorbit(row: dict) -> dict | None:
    """Astrometric RA/Dec through jorbit for the row's site, from the barycentric observer position
    the harness prepared for it."""
    ic_pos = row.get("ic_pos_au")
    ic_vel = row.get("ic_vel_au_d")
    if ic_pos is None or ic_vel is None or not row.get("observer"):
        return None
    inp = (row.get("tool_inputs") or {}).get("jorbit") or {}
    observer = inp.get("observer_ssb_au")
    if observer is None:
        # Never computed here: the harness owns the observer position.
        return {"jorbit_unsupported": "the plan row's jorbit input carries no observer position"}

    t0 = None
    try:
        particle = _build_particle(row)
        # `Particle.ephemeris(times, observer)` returns an astropy `SkyCoord` in ICRS, including
        # light-time correction. The docstring accepts a bare jnp array (TDB JD), but the
        # implementation dereferences `.jd` - pass an astropy Time explicitly (upstream array
        # path is broken). The observer is a barycentric position vector, so jorbit's
        # string-observer path (a live Horizons query) is never taken.
        target_t = jorbit_time([float(row["t_mjd_tdb"]) + _MJD_TO_JD])
        obs_pos = jnp.asarray([[float(v) for v in observer]])
        # The timer holds `Particle.ephemeris` and nothing else (the particle, the time and the
        # observer position are built before it); the process's first ephemeris call runs once
        # untimed first, the warm-up that takes JAX's tracing and compilation out of the timed call.
        warm_up.once("ephemeris", lambda: particle.ephemeris(times=target_t, observer=obs_pos))
        t0 = time.perf_counter()
        sky = particle.ephemeris(times=target_t, observer=obs_pos)
        ms = (time.perf_counter() - t0) * 1000.0
        # SkyCoord.ra / .dec are astropy Longitude / Latitude objects;
        # `.rad` extracts the radian-scaled float. Use the first (and only) entry.
        ra_rad = float(sky.ra.rad[0]) if sky.ra.shape else float(sky.ra.rad)
        dec_rad = float(sky.dec.rad[0]) if sky.dec.shape else float(sky.dec.rad)
        # jorbit's ephemeris SkyCoord carries RA/Dec only: its distance is a
        # dimensionless placeholder, and .to("au") on it raises. Range is
        # simply not available from this API; emit angles only.
        rho_au = None
        try:
            if sky.distance.unit.physical_type == "length":
                rho_obj = sky.distance
                rho_au = float(rho_obj.to("au").value[0]) if rho_obj.shape else float(
                    rho_obj.to("au").value
                )
        except Exception:
            rho_au = None
    except Exception as e:  # noqa: BLE001
        return _failure(row, "eph", e, None if t0 is None else (time.perf_counter() - t0) * 1000.0)

    out_sky: dict = {
        "frame": "icrf",
        "angle_unit": "rad",
        "ra": ra_rad,
        "dec": dec_rad,
    }
    if rho_au is not None:
        out_sky["range"] = rho_au
        out_sky["range_unit"] = "au"
    return {"jorbit_time_ms": ms, "jorbit_native_sky": out_sky}


def _peak_rss_mb(who: int) -> float:
    """Peak resident set size in MB (``ru_maxrss`` is bytes on macOS, KiB on Linux)."""
    rss = resource.getrusage(who).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def _replay_object(items: list, emit=None) -> dict[str, dict | None]:
    """Worker body: replay one object's ``[index, row]`` pairs in this process, in order. ``emit``
    (when given) is called with each ``(index, update)`` as it is done, so the parent sees progress."""
    updates: dict[str, dict | None] = {}
    for idx, r in items:
        if r.get("test_type") == "propagation":
            update = _propagate_with_jorbit(r)
        else:
            update = _ephemeris_with_jorbit(r)
        updates[str(idx)] = update
        if emit is not None:
            emit(idx, update)
    return updates


def _worker(job: Path, result: Path, data_dir: Path) -> int:
    """``--worker-job``: replay the job's rows, appending one JSON line per row to the result file
    (and a first line when jorbit is set up and a last one with the peak memory)."""
    spec = json.loads(job.read_text())
    _load_jorbit_offline(data_dir)
    with result.open("a", buffering=1) as f:
        def put(obj: dict) -> None:
            f.write(json.dumps(obj, allow_nan=False) + "\n")
            f.flush()

        put({"ready": True})
        _replay_object(spec["rows"], emit=lambda i, u: put({"idx": i, "update": u}))
        put({"done": True, "peak_rss_mb": _peak_rss_mb(resource.RUSAGE_SELF)})
    return 0


class OfflineSetupFailed(RuntimeError):
    """A worker could not set jorbit up offline; the run cannot continue."""


# One call of jorbit (an integration, or an ephemeris) may take this long before it is a named
# failure at its cap, as ASSIST's runner caps its calls. JAX cannot be interrupted inside a call, so
# the parent watches the worker's progress and stops it. The first call of a process includes jorbit's
# own compile, and 2024 PT5, which stayed near the Earth for months, takes 43 to 81 s a call on the
# hosted runners, which is why the cap is not ASSIST's 10 s.
CALL_CAP_S = 120.0
CAPPED = "call cap exceeded: no result after {cap:g} s"
SHORTER_CAPPED = "not run: a shorter span already ran past the cap"
SAME_CAPPED = "not run: this span already ran past the cap"


def _chain(row: dict) -> int:
    """The direction of a row. A capped call ends its direction, for the state and the sky alike: a
    sky position is the same integration again, from every site."""
    return 1 if float(row.get("dt_days") or 0.0) >= 0 else -1


def order_for_cap(items: list) -> list:
    """The rows from the shortest |dt| outward in each direction, a span's propagation before its
    ephemerides (stable inside those)."""
    return sorted(
        items,
        key=lambda it: (
            _chain(it[1]),
            abs(float(it[1].get("dt_days") or 0.0)),
            it[1].get("test_type") != "propagation",
        ),
    )


def _cap_skips(items: list, capped_row: dict, done: set) -> dict[str, dict]:
    """The named rows a capped call ends: every other row of its chain with a span as long or longer."""
    key, span = _chain(capped_row), abs(float(capped_row.get("dt_days") or 0.0))
    out = {}
    for idx, r in items:
        if idx in done or _chain(r) != key or r is capped_row:
            continue
        d = abs(float(r.get("dt_days") or 0.0))
        if d > span:
            out[str(idx)] = {"jorbit_unsupported": SHORTER_CAPPED}
        elif d == span:
            out[str(idx)] = {"jorbit_unsupported": SAME_CAPPED}
    return out


def _exit_reason(name: str, code: int, stderr: str) -> str:
    """Why a worker ended early: its exit code, and the last lines it wrote that are not the set-up
    lines every worker prints (they name local files)."""
    said = [
        ln.strip() for ln in stderr.splitlines()
        if ln.strip() and not ln.strip().startswith(("ok ", "jorbit: kernels from", "jorbit's import-time"))
    ]
    tail = " | ".join(said[-2:])
    return (f"jorbit worker for {name} exited {code}" + (f": {tail}" if tail else ""))[:500]


def _run_object(
    name: str, items: list, data_dir: Path, timeout_s: float, call_cap_s: float = CALL_CAP_S
) -> tuple[dict[str, dict | None], float | None, str | None]:
    """Replay one object's rows in worker processes, from the shortest span outward.

    Returns ``(updates by row index, worker peak RSS in MB, failure)``. A call that passes
    ``call_cap_s`` is a named row at its cap and ends only its own chain (its direction);
    the worker is stopped and a new one runs what is left. A crash or the object's time limit keeps
    every row already done; the rows after it have no update and the failure names the cause."""
    updates: dict[str, dict | None] = {}
    peak: float | None = None
    todo = order_for_cap(items)
    deadline = time.monotonic() + timeout_s
    while todo:
        with tempfile.TemporaryDirectory(prefix="jorbit_") as td:
            job, result = Path(td) / "job.json", Path(td) / "result.jsonl"
            job.write_text(json.dumps({"rows": todo}))
            result.write_text("")
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--worker-job", str(job), "--worker-result", str(result),
                "--data-dir", str(data_dir),
            ]
            errp = Path(td) / "stderr.txt"
            with errp.open("w") as err:
                proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err, text=True)
                seen, ready, last = 0, False, time.monotonic()
                capped = False
                while proc.poll() is None:
                    lines = result.read_text().splitlines()
                    if len(lines) > seen:
                        for ln in lines[seen:]:
                            rec = json.loads(ln)
                            if rec.get("ready"):
                                ready = True
                            elif "idx" in rec:
                                updates[str(rec["idx"])] = rec["update"]
                            elif rec.get("done"):
                                peak = rec["peak_rss_mb"]
                        seen, last = len(lines), time.monotonic()
                    now = time.monotonic()
                    if now > deadline:
                        proc.kill()
                        proc.wait()
                        return updates, peak, f"jorbit worker for {name} passed its time limit of {timeout_s:.0f}s"
                    if ready and now - last > call_cap_s:
                        capped = True
                        proc.kill()
                        break
                    time.sleep(0.2)
                proc.wait()
            stderr = errp.read_text()
            sys.stderr.write(stderr)
            # Take what the worker wrote after the last look.
            for ln in result.read_text().splitlines()[seen:]:
                rec = json.loads(ln)
                if "idx" in rec:
                    updates[str(rec["idx"])] = rec["update"]
                elif rec.get("done"):
                    peak = rec["peak_rss_mb"]
            if not capped and proc.returncode == OFFLINE_SETUP_EXIT:
                raise OfflineSetupFailed(stderr.strip().splitlines()[-1] if stderr else "")
            rest = [it for it in todo if str(it[0]) not in updates]
            if capped:
                row_idx, row = rest[0]
                updates[str(row_idx)] = {
                    "jorbit_unsupported": CAPPED.format(cap=call_cap_s),
                    "jorbit_time_ms": call_cap_s * 1000.0,
                }
                done = {i for i, _ in items if str(i) in updates}
                updates.update(_cap_skips(rest, row, done))
                todo = [it for it in rest if str(it[0]) not in updates]
                continue
            if proc.returncode != 0:
                return updates, peak, _exit_reason(name, proc.returncode, stderr)
            todo = rest
    return updates, peak, None


def _executive_summary(rows: list[dict]) -> str:
    prop = [
        r
        for r in rows
        if r["test_type"] == "propagation"
        and r.get("jorbit_native") is not None
    ]
    eph = [
        r
        for r in rows
        if r["test_type"] == "ephemeris"
        and r.get("jorbit_native_sky") is not None
    ]

    lines = []
    lines.append("\n──── jorbit external-reference summary ─────────────────")
    lines.append(f"  Total rows: {len(rows)}")
    lines.append(f"  Propagation rows run: {len(prop)} (compared with Horizons by the harness)")
    if prop:
        times = [r["jorbit_time_ms"] for r in prop if r.get("jorbit_time_ms")]
        if times:
            lines.append(
                f"    Wall clock          p50={statistics.median(times):.1f} ms   max={max(times):.0f} ms"
            )
    lines.append(f"  Ephemeris rows run: {len(eph)} (compared with Horizons by the harness)")
    named = [r for r in rows if r.get("jorbit_unsupported")]
    if named:
        lines.append(f"  Rows named unsupported or failed: {len(named)}")
    lines.append("─" * 56)
    return "\n".join(lines)


def _check(data_dir: Path) -> int:
    """Setup smoke test: stage the kernels, import jorbit offline, read DE440."""
    _load_jorbit_offline(data_dir)
    j2000 = 51544.5
    eph = jorbit.Ephemeris(
        ssos="default planets",
        earliest_time=jorbit_time([j2000 + _MJD_TO_JD - 1.0])[0],
        latest_time=jorbit_time([j2000 + _MJD_TO_JD + 1.0])[0],
        de_ephemeris_version="440",
    )
    earth = jnp.asarray(eph.state(jorbit_time([j2000 + _MJD_TO_JD]))["earth"]["x"].to_value("au"))
    r = float(np.linalg.norm(np.asarray(earth)[0]))
    print(
        f"{_jorbit_source_version()} offline OK: geocentre |r| = {r:.6f} au at J2000 "
        "from the staged DE440",
        file=sys.stderr,
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, help="validation plan JSON")
    p.add_argument(
        "--output",
        type=Path,
        default=Path("results/validation_jorbit.json"),
        help="output JSON",
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="the jorbit folder of the third-party tool set; jorbit's DE440 and "
        "SB441-N16 are read from here, never downloaded",
    )
    p.add_argument(
        "--object-timeout",
        type=float,
        default=OBJECT_TIMEOUT_S,
        help="seconds one object's worker may run before its rows carry jorbit_unsupported",
    )
    p.add_argument(
        "--call-cap",
        type=float,
        default=CALL_CAP_S,
        help="seconds one jorbit call may run before its row is a named failure at the cap",
    )
    p.add_argument(
        "--tool-inputs",
        type=Path,
        help="the sidecar `empyrean-validation strip-plan` writes beside the plan: the observer "
        "position the harness prepared for each ephemeris row (required with --input)",
    )
    p.add_argument("--worker-job", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    p.add_argument(
        "--check",
        action="store_true",
        help="stage the kernels, import jorbit offline and read DE440, then exit",
    )
    p.add_argument(
        "--only",
        help="comma-separated objects: replay only their rows (one object leg of "
        "the external schedule). The whole plan is still read, so the geocentre "
        "ephemeris spans every geocentric row as an unchunked run's does.",
    )
    args = p.parse_args()

    if args.check:
        return _check(args.data_dir)
    if args.worker_job is not None:
        return _worker(args.worker_job, args.worker_result, args.data_dir)
    if args.input is None:
        p.error("--input is required (unless --check)")
    if args.tool_inputs is None:
        p.error("--tool-inputs is required with --input")

    plan = json.loads(args.input.read_text())
    if not plan:
        print("input plan empty", file=sys.stderr)
        return 1
    n_inputs = tool_inputs.attach(plan, args.tool_inputs)
    print(f"{n_inputs} plan rows carry the harness's prepared inputs", file=sys.stderr)
    only: set[str] | None = None
    if args.only is not None:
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

    print(
        f"Loaded {len(plan)} plan rows; running through jorbit, one process per object...",
        file=sys.stderr,
    )

    timestamp = datetime.now(timezone.utc).isoformat()
    source_version = _jorbit_source_version()
    out_rows: list[dict] = []
    n_skipped = 0

    def replayed(r: dict) -> bool:
        # Uncertainty axis: skip covariance-bearing rows. jorbit can produce
        # STMs via JAX autodiff (`jax.jacfwd` over `Particle.integrate`), but
        # cross-tool Jet1 parity needs a separate handshake on the covariance
        # representation — out of scope for the propagation / ephemeris-only
        # pass here. The tag is a composite `<method>_<arm>`, so the method is
        # read off the prefix: a `None` tag (OD rows) and every arm of `none`
        # are covariance-free.
        u = r.get("propagation_uncertainty")
        return u is None or u == "none" or u.startswith("none_")

    # Rows in plan order; each object's propagation and ephemeris rows
    # go to that object's worker, keyed by their place in out_rows.
    jobs: dict[str, list] = {}
    for r in plan:
        if only is not None and r.get("object") not in only:
            continue
        if not replayed(r):
            n_skipped += 1
            continue
        tt = r.get("test_type")
        # The row without the sidecar's prepared inputs, which are inputs and not results.
        new = {k: v for k, v in r.items() if k not in ("tool_inputs", *tool_inputs.SIDECAR_ROW_KEYS)}
        new["channel"] = "jorbit"
        new["timestamp"] = timestamp
        new["source_version"] = source_version
        new["jorbit_version"] = source_version
        new["jorbit_settings"] = JORBIT_SETTINGS
        unsupported = jorbit_unsupported_reason(r)
        if unsupported is not None and tt in ("propagation", "ephemeris"):
            # A named unsupported row: emitted with its reason, never run.
            new["jorbit_unsupported"] = unsupported
            out_rows.append(new)
            continue
        out_rows.append(new)
        if tt in ("propagation", "ephemeris"):
            # Only the jorbit input travels to the worker: the other tools' are not its to read.
            job_row = {**r, "tool_inputs": {"jorbit": (r.get("tool_inputs") or {}).get("jorbit")}}
            jobs.setdefault(r["object"], []).append([len(out_rows) - 1, job_row])
        else:
            # OD rows: jorbit's gradient-based fitting needs a custom
            # likelihood per fit (different state representation,
            # observation Jacobian). Cross-tool OD comparison is covered
            # by find_orb. Mark skipped.
            n_skipped += 1

    peaks: list[float] = []
    n_failed_objects = 0
    for name, items in jobs.items():
        print(f"{name}: {len(items)} rows", file=sys.stderr)
        try:
            updates, peak, failure = _run_object(
                name, items, args.data_dir, args.object_timeout, args.call_cap
            )
        except OfflineSetupFailed as e:
            print(f"ERROR: jorbit cannot run offline, so no object can: {e}", file=sys.stderr)
            return 1
        if peak is not None:
            peaks.append(peak)
        if failure is not None:
            n_failed_objects += 1
            print(f"  {failure}", file=sys.stderr)
        for idx, _r in items:
            update = updates.get(str(idx))
            if update is None:
                n_skipped += 1
                if failure is not None:
                    out_rows[idx]["jorbit_unsupported"] = failure
            else:
                out_rows[idx].update(update)
    if peaks:
        print(
            f"jorbit workers: {len(jobs)} objects, peak RSS max {max(peaks):.0f} MB, "
            f"median {statistics.median(peaks):.0f} MB; {n_failed_objects} objects failed",
            file=sys.stderr,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        _payload = json.dumps(out_rows, indent=2, default=str, allow_nan=False)
    except ValueError as _e:
        print(
            f"ERROR: refusing to write non-finite values to {args.output}: {_e}\n"
            "       Bare NaN/Infinity is invalid JSON — Rust's serde_json rejects it, so this\n"
            "       whole channel would fail the reduce merge with a line number and no cause.\n"
            "       A quantity that could not be computed must be null.",
            file=sys.stderr,
        )
        raise
    args.output.write_text(_payload)
    print(
        f"Wrote {len(out_rows)} jorbit rows to {args.output} ({n_skipped} skipped)",
        file=sys.stderr,
    )

    print(_executive_summary(out_rows), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
