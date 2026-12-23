"""OpenOrb external-reference runner for the empyrean validation suite.

Reads the canonical test plan (`validation_plan.json`) and replays each propagation and ephemeris
row through OpenOrb's Python module (pyoorb), IN PROCESS, built by `setup.sh` at a pinned commit
with a build-time patch (`pyoorb_patch.py`). Emits one row per input row with oorb-specific fields
populated. Output JSON is consumed by the empyrean-validation report renderer alongside ASSIST,
find_orb, kete, and jorbit.

Schema mirrors the ValidationResult shape used by every other channel.
oorb-specific fields:
    oorb_native             - oorb's propagated state as the module returned it (heliocentric,
                              ecliptic J2000, au, epoch MJD TT), with its labels
                              (propagation rows)
    oorb_native_sky         - oorb's RA/Dec (degrees, equatorial J2000) and range (au)
                              (ephemeris rows)
    The runner converts nothing and compares nothing with Horizons: the plan row carries oorb's
    input already prepared by the harness (heliocentric ECLIPTIC J2000, epochs in TT and UTC: the
    basis pyoorb takes and the one the OrbFit input already uses), and the harness converts the
    native result with empyrean and derives every difference.
    oorb_time_ms            - wall-clock of the propagate call, or of the ephemeris call, alone

OD rows are skipped - oorb's orbit-fitting workflow (Ranging / LSL) is a multi-stage pipeline that
doesn't fit the per-row replay model. find_orb covers cross-tool OD comparison.

Timing protocol. The module loads the planetary ephemeris once per process (`oorb_init`). Each call
kind (propagation, ephemeris) is warmed up once per process, untimed, on the process's first row
(`warm_up.once`); every row's timed call is then ONE `oorb_propagation` or `oorb_ephemeris_basic`
call, and nothing else (the arrays are built outside the timer). Rows run one at a time in this
process (`--jobs 1`, the default), so no timed call competes with another for a core. More jobs
run in worker processes, each with its own ephemeris and warm-ups: the same states, contended times.

Force model. Stock pyoorb never sets `asteroid_perturbers` and hard-codes `integration_step = 5.0`,
while the OpenOrb CLI the suite specifies runs the BC430 asteroids on at step 1.0. `setup.sh`
builds pyoorb from a COPY of the pinned source with that two-line change applied
(`pyoorb_patch.py`), and FAILS by name if the patch does not apply: there is no fallback to stock
pyoorb. The CLI built beside it is the reference of the agreement check (tests/test_agreement.py,
`cli_reference.py`): both run the same rows at the same force model and agree to about 0.1 m.

Data and model (each tool at its own best practice on the suite's data products). Everything oorb
reads comes from the oorb/ folder of the third-party tool set (`--data-dir`), linked into a private
OORB_DATA directory: de440.dat (OpenOrb's binary form of DE440), OBSCODE.dat, ET-UT.dat,
TAI-UTC.dat, and the BC430 asteroid files asteroid_indices.txt, asteroid_ephemeris.txt and
asteroid_masses.txt (Baer & Chesley 2017, "BC430 Asteroid Ephemerides",
doi:10.5281/zenodo.3558850, CC-BY-4.0). The force model is n-body: planets, Moon, Pluto,
relativity, and every BC430 asteroid the indices file lists (all 300).
An object that is itself a BC430 perturber (its number, the fixture's permID, is in the indices
file: Eros, Lutetia, Nysa, Iris, Vesta, Pallas and Hygiea in this catalog) would perturb itself,
and OpenOrb cannot leave one out of its force model, so each of its rows is a named unsupported
row carrying the reason in `oorb_unsupported` and is never run: the rule the adam-core and layup
runners follow, and no row runs a different force model.
OpenOrb models no non-gravitational acceleration; rows whose plan carries A1/A2/A3 say so.

oorb is GPL-3.0 licensed and never linked into empyrean. The runner loads the upstream module
built by `setup.sh` at a pinned commit.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "toolinputs"))
import tool_inputs  # noqa: E402
import warm_up  # noqa: E402

# Every file oorb opens from OORB_DATA, as the oorb/ folder of the third-party
# tool set names it.
OORB_DATA_FILES = (
    "de440.dat",
    "OBSCODE.dat",
    "ET-UT.dat",
    "TAI-UTC.dat",
    "asteroid_indices.txt",
    "asteroid_ephemeris.txt",
    "asteroid_masses.txt",
)
# A BC430 body integrated with the BC430 perturbers on is pulled toward its own
# ephemeris (a 1/r^2 self-singularity: Eros 1.8e8 km from Horizons at p50), and
# OpenOrb's conf switches the asteroids for every body at once. Such an object's
# rows are named unsupported rows, never run, the rule the adam-core and layup
# runners follow (owner ruling 2026-11-10: no per-object switch of force model).
SELF_PERTURBER_UNSUPPORTED = (
    "self-perturber: BC430 includes the object and OpenOrb's n-body force model "
    "cannot leave a body out, so the object would perturb itself"
)
# OpenOrb's force model is gravity only (classes/Orbit_class.f90 has no non-gravitational term).
# A row whose plan IC carries any A term would run under another force model than JPL's, so it
# is named unsupported and never run: no term is dropped silently. The words lead with the
# harness's own ("force model not supported").
NONGRAV_UNSUPPORTED = (
    "force model not supported: A1/A2/A3: OpenOrb models gravity only and the object's JPL "
    "solution carries a non-gravitational acceleration"
)


def has_nongrav(row: dict) -> bool:
    """Whether the plan row's JPL solution carries a non-gravitational acceleration."""
    return any(row.get(k) for k in ("ic_a1", "ic_a2", "ic_a3"))


def bc430_numbers(data_dir: Path) -> set[int]:
    """The asteroid numbers OpenOrb integrates as perturbers: the active
    (uncommented) lines of the folder's asteroid_indices.txt."""
    nums = set()
    for line in (data_dir / "asteroid_indices.txt").read_text().splitlines():
        tok = line.split()
        if tok and not line.lstrip().startswith("#") and tok[0].isdigit():
            nums.add(int(tok[0]))
    return nums


def fixture_number(fixtures_dir: Path, name: str) -> int | None:
    """The object's asteroid number from its fixture's permID, or None (unnumbered)."""
    psv = fixtures_dir / f"{name.replace('/', '_')}.psv"
    if not psv.is_file():
        return None
    header = None
    for line in psv.read_text().splitlines():
        if line.startswith(("#", "!")) or not line.strip():
            continue
        cols = [c.strip() for c in line.split("|")]
        if header is None:
            header = cols
            if "permID" not in header:
                return None
            continue
        perm = cols[header.index("permID")] if len(cols) > header.index("permID") else ""
        return int(perm) if perm.isdigit() else None
    return None


def self_perturbers(objects, fixtures_dir: Path, data_dir: Path) -> set[str]:
    """The objects that are themselves BC430 perturbers: the fixture's permID is
    an active number of the folder's asteroid_indices.txt."""
    perturbers = bc430_numbers(data_dir)
    return {o for o in objects if fixture_number(fixtures_dir, o) in perturbers}



# pyoorb's own codes (python/pyoorb/pyoorb.f90): orbit element type CART, time scales TT and UTC.
ELEMENTS_CART = 1.0
SCALE_UTC = 1.0
SCALE_TT = 3.0
DYNMODEL_NBODY = "N"
# H and G of the input orbit: pyoorb needs them, the dynamics does not read them.
H_MAG = 20.0
G_SLOPE = 0.15

_PYOORB = None  # the module, loaded once per process by `init_process`


def init_process(data_dir: str) -> None:
    """Load pyoorb and its planetary ephemeris, once per process. `data_dir` is the staged
    OORB_DATA directory (every file linked from the oorb/ folder of the tool set)."""
    global _PYOORB
    os.environ["OORB_DATA"] = data_dir
    import pyoorb  # noqa: PLC0415

    rc = pyoorb.pyoorb.oorb_init(str(Path(data_dir) / "de440.dat"))
    if rc != 0:
        raise RuntimeError(f"pyoorb oorb_init failed with error code {rc}")
    _PYOORB = pyoorb.pyoorb


def _oorb_input(row: dict) -> dict | None:
    """The input the harness prepared for oorb: the catalog state heliocentric, ECLIPTIC J2000
    (pyoorb's own basis), au and au/day, with the IC and target epochs as MJD in TT and the target
    as MJD in UTC. None when the plan row carries none (no initial condition)."""
    inp = (row.get("tool_inputs") or {}).get("oorb")
    if inp is None:
        return None
    want = {"frame": "ecliptic_j2000", "origin": "sun", "time_scale": "tt", "distance_unit": "au"}
    got = {k: inp.get(k) for k in want}
    if got != want:
        raise ValueError(f"the plan row's oorb input is not heliocentric ecliptic au in TT: {got}")
    return inp


def _orbit_array(inp: dict) -> list:
    """The one-orbit input pyoorb takes (12 columns): id, the six Cartesian elements, the element
    type, the epoch and its scale (TT), H and G. A plain nested list (f2py makes the Fortran array
    from it); built outside the timer."""
    return [[1.0, *inp["pos"], *inp["vel"], ELEMENTS_CART, inp["epoch_mjd"], SCALE_TT, H_MAG, G_SLOPE]]


def _propagate(row: dict) -> dict | None:
    inp = _oorb_input(row)
    if inp is None:
        return None
    orb = _orbit_array(inp)
    when = [inp["target_mjd"], SCALE_TT]

    def call():
        return _PYOORB.oorb_propagation(in_orbits=orb, in_epoch=when, in_dynmodel=DYNMODEL_NBODY)

    # One untimed warm-up per process and kind, on the process's first row; then ONE timed call.
    warm_up.once("propagation", call)
    t0 = time.perf_counter()
    out, err = call()
    ms = (time.perf_counter() - t0) * 1000.0
    if err != 0:
        print(
            f"  {row['object']} dt={row.get('dt_days', 0):+.0f} prop FAIL error_code={err}",
            file=sys.stderr,
        )
        return None
    # What oorb returned, labelled: heliocentric, ecliptic J2000, au, at the MJD TT the module
    # reports for its output orbit. The harness rotates it, moves it to the barycentre and
    # compares it.
    return {
        "oorb_native": {
            "frame": "ecliptic_j2000",
            "origin": "sun",
            "time_scale": "tt",
            "distance_unit": "au",
            # The epoch the module wrote, never the one asked for: the harness refuses a result
            # whose own epoch is not the reference epoch.
            "epoch_mjd": float(out[0, 8]),
            "pos": [float(v) for v in out[0, 1:4]],
        },
        "oorb_time_ms": ms,
    }


def _ephemeris(row: dict) -> dict | None:
    obs_code = row.get("observer")
    if not obs_code:
        return None
    inp = _oorb_input(row)
    if inp is None:
        return None
    orb = _orbit_array(inp)
    when = [[inp["target_mjd_utc"], SCALE_UTC]]

    def call():
        return _PYOORB.oorb_ephemeris_basic(
            in_orbits=orb, in_obscode=obs_code, in_date_ephems=when, in_dynmodel=DYNMODEL_NBODY
        )

    warm_up.once("ephemeris", call)
    t0 = time.perf_counter()
    out, err = call()
    ms = (time.perf_counter() - t0) * 1000.0
    if err != 0:
        print(
            f"  {row['object']} dt={row.get('dt_days', 0):+.0f} eph FAIL error_code={err}",
            file=sys.stderr,
        )
        return None
    e = out[0, 0]
    # oorb's own RA/Dec in degrees (equatorial J2000) and its range in au.
    return {
        "oorb_time_ms": ms,
        "oorb_native_sky": {
            "frame": "icrf",
            "angle_unit": "deg",
            "ra": float(e[1]),
            "dec": float(e[2]),
            "range": float(e[EPH_RANGE_COLUMN]),
            "range_unit": "au",
            # The epoch the module wrote for the row (MJD UTC), never the one asked for.
            "epoch_mjd": float(e[0]),
            "time_scale": "utc",
        },
    }


# pyoorb's `oorb_ephemeris_basic` output columns (python/pyoorb/pyoorb.f90): (1) mjd, (2) ra,
# (3) dec, ..., (9) the distance from the observer. Index 8 is the topocentric range the CLI
# prints as Delta; tests/test_agreement.py proves they are the same number.
EPH_RANGE_COLUMN = 8


def compute(job: tuple) -> dict | None:
    """One row's timed call, in whatever process runs it (a worker's, or this one)."""
    kind, row = job
    if kind == "propagation":
        return _propagate(row)
    if kind == "ephemeris":
        return _ephemeris(row)
    return None

def _executive_summary(rows: list[dict]) -> str:
    prop = [
        r for r in rows if r["test_type"] == "propagation" and r.get("oorb_native") is not None
    ]
    eph = [
        r for r in rows if r["test_type"] == "ephemeris" and r.get("oorb_native_sky") is not None
    ]
    lines = []
    lines.append("\n──── oorb external-reference summary ───────────────────")
    lines.append(f"  Total rows: {len(rows)}")
    lines.append(f"  Propagation rows run: {len(prop)} (compared with Horizons by the harness)")
    times = [r["oorb_time_ms"] for r in prop if r.get("oorb_time_ms")]
    if times:
        lines.append(
            f"    Wall clock          p50={statistics.median(times):.1f} ms   max={max(times):.0f} ms"
        )
    lines.append(f"  Ephemeris rows run: {len(eph)} (compared with Horizons by the harness)")
    lines.append("─" * 56)
    return "\n".join(lines)



# OpenOrb's configuration, stamped on every row (merge-external carries it to
# the report's Configurations appendix).
OORB_SETTINGS = {
    "commit": "",  # filled from the build (setup.sh's pin) in main()
    "timer": "the pyoorb propagate call or ephemeris call, in process; the ephemeris is loaded "
    "once and each call kind is warmed up once per process, untimed",
    "patch": "pyoorb.f90 patched at build time: BC430 asteroid perturbers on, integration step 1.0 d",
    "dynamical_model": "n-body, Bulirsch-Stoer as shipped",
    "perturbers": "planets, Moon, Pluto and every BC430 asteroid the indices file "
    "lists (300; Baer & Chesley 2017)",
    "self_perturbers": "",  # the plan's BC430 bodies, named unsupported; set in main()
    "non_grav": "none: gravity only; an object with a non-gravitational term is a named unsupported row",
    "relativity": "on (as shipped)",
    "planetary_ephemeris": "de440.dat from the oorb/ folder",
    "frame": "the catalog state made heliocentric ecliptic (epochs in TT) by empyrean "
    "before the run; oorb's ecliptic heliocentric result converted back by empyrean",
    "uncertainty": "state only (covariance rows are not replayed)",
}

def stage_data(data_dir: Path, dest: Path) -> list[str]:
    """Link every file oorb opens from the oorb/ folder into ``dest`` (its
    OORB_DATA). Returns the files the folder lacks (empty: ready)."""
    missing = [n for n in OORB_DATA_FILES if not (data_dir / n).is_file()
               or (data_dir / n).stat().st_size == 0]
    if missing:
        return missing
    dest.mkdir(parents=True, exist_ok=True)
    for n in OORB_DATA_FILES:
        link = dest / n
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to((data_dir / n).resolve())
    return []


def _oorb_source_version(prefix: Path) -> str:
    """Provenance string stamped on every oorb-channel row: the pinned commit setup.sh wrote
    (`COMMIT`), with the patched module's own version. No-hidden-fallbacks: when neither
    resolves, stamp an explicit ``oorb unknown (<reason>)`` rather than a silent blank."""
    commit_file = prefix / "COMMIT"
    if not commit_file.is_file():
        return "oorb unknown (no COMMIT from setup.sh)"
    return f"oorb {commit_file.read_text().strip()[:7]}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path, help="validation plan JSON")
    p.add_argument(
        "--output",
        type=Path,
        default=Path("results/validation_oorb.json"),
        help="output JSON",
    )
    p.add_argument(
        "--prefix",
        type=Path,
        default=Path(__file__).parent / "install",
        help="oorb install prefix (defaults to setup.sh's output dir); holds COMMIT",
    )
    p.add_argument(
        "--fixtures-dir",
        type=Path,
        required=True,
        help="ADES PSV fixtures: each object's permID says whether it is itself a BC430 perturber",
    )
    p.add_argument(
        "--tool-inputs",
        type=Path,
        required=True,
        help="the sidecar `empyrean-validation strip-plan` writes beside the plan: the "
        "catalog state prepared for oorb by empyrean (heliocentric, epochs in TT and UTC)",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="worker processes (default 1: this process, one row at a time, so no timed call competes "
        "with another for a core, as for every tool). More than 1 is for states only: its times are "
        "contended. Results keep plan order",
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="the oorb/ folder of the third-party tool set: every file oorb reads",
    )
    args = p.parse_args()

    if not (args.prefix / "COMMIT").is_file():
        print(
            f"ERROR: no COMMIT under {args.prefix}: the patched pyoorb is not built there. "
            "Run ./setup.sh first.",
            file=sys.stderr,
        )
        return 1
    work = Path(tempfile.mkdtemp(prefix="oorb_data_"))
    missing = stage_data(args.data_dir, work / "data")
    if missing:
        print(
            f"ERROR: the oorb folder {args.data_dir} lacks {', '.join(missing)}; "
            "oorb would read another file or none.",
            file=sys.stderr,
        )
        return 1
    plan_objects = {r.get("object") for r in json.loads(args.input.read_text()) if r.get("object")}
    unsupported = self_perturbers(plan_objects, args.fixtures_dir, args.data_dir)
    OORB_SETTINGS["self_perturbers"] = (
        f"{', '.join(sorted(unsupported)) or 'none'}: named unsupported (BC430 includes "
        "each; OpenOrb cannot leave a body out of its force model)"
    )
    commit_file = args.prefix / "COMMIT"
    OORB_SETTINGS["commit"] = (
        commit_file.read_text().strip() if commit_file.exists() else "unknown (no COMMIT from setup.sh)"
    )
    staged = str(work / "data")
    print(f"oorb data: {args.data_dir} -> {staged}", file=sys.stderr)
    print("oorb dynamics (in process, patched pyoorb): n-body, planets + Moon + Pluto + BC430 "
          "asteroids, relativity on; "
          f"named unsupported (self-perturbers): {', '.join(sorted(unsupported)) or 'none'}",
          file=sys.stderr)

    plan = json.loads(args.input.read_text())
    if not plan:
        print("input plan empty", file=sys.stderr)
        return 1
    n_inputs = tool_inputs.attach(plan, args.tool_inputs)

    print(
        f"Loaded {len(plan)} plan rows ({n_inputs} with the harness's prepared oorb input); "
        "running through oorb...",
        file=sys.stderr,
    )

    timestamp = datetime.now(timezone.utc).isoformat()
    source_version = _oorb_source_version(args.prefix)
    out_rows: list[dict] = []
    n_skipped = 0
    # Rows oorb actually computed something for. Counted explicitly rather
    # than derived from len(out_rows) - n_skipped: the Jet1-axis skip
    # `continue`s WITHOUT appending a row while the compute-failure skip
    # appends a pass-through, so the two are not a single arithmetic
    # relationship.
    n_computed = 0
    # Rows of a self-perturber: emitted with their reason, never run.
    n_unsupported = 0
    jobs: list[tuple] = []

    for r in plan:
        # Uncertainty axis: skip covariance-bearing rows. oorb supports
        # propagating a full 6×6 covariance via `--cov-format` but cross-tool
        # Jet1 parity needs a separate handshake on the covariance
        # representation. Out of scope for this propagation-only pass. The tag
        # is a composite `<method>_<arm>`, so the method is read off the
        # prefix: a `None` tag (OD rows) and every arm of `none` are
        # covariance-free.
        _u = r.get("propagation_uncertainty")
        if _u is not None and not (_u == "none" or _u.startswith("none_")):
            n_skipped += 1
            continue
        new = dict(r)
        new["channel"] = "oorb"
        new["timestamp"] = timestamp
        new["source_version"] = source_version
        new["oorb_version"] = source_version
        new["oorb_settings"] = OORB_SETTINGS
        out_rows.append(new)
        if r.get("object") in unsupported:
            # A named unsupported row: never run, never dropped.
            new["oorb_unsupported"] = SELF_PERTURBER_UNSUPPORTED
            n_unsupported += 1
            continue
        if has_nongrav(r):
            # A named unsupported row: never run under a gravity-only model, never dropped.
            new["oorb_unsupported"] = NONGRAV_UNSUPPORTED
            n_unsupported += 1
            continue
        jobs.append((r, new))
    for reason, n in Counter(r["oorb_unsupported"] for r in out_rows if r.get("oorb_unsupported")).items():
        print(f"{n} rows named unsupported: {reason}", file=sys.stderr)

    work_items = [(r.get("test_type"), r) for r, _new in jobs]
    if args.jobs <= 1:
        # In this process: one ephemeris load, one warm-up per call kind.
        init_process(staged)
        updates = [compute(item) for item in work_items]
    else:
        # Worker processes, each loading the ephemeris once and warming each kind up once. Spawned,
        # never forked: pyoorb's Fortran state is not fork-safe once loaded.
        import multiprocessing  # noqa: PLC0415

        with ProcessPoolExecutor(
            max_workers=args.jobs,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_process,
            initargs=(staged,),
        ) as pool:
            updates = list(pool.map(compute, work_items))
    for (_r, new), update in zip(jobs, updates):
        if update is None:
            n_skipped += 1
        else:
            new.update(update)
            n_computed += 1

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
        f"Wrote {len(out_rows)} oorb rows to {args.output} ({n_skipped} skipped, "
        f"{n_unsupported} named unsupported)",
        file=sys.stderr,
    )
    print(_executive_summary(out_rows), file=sys.stderr)

    # A run in which every row skipped computed nothing: a pass-through of
    # untouched plan rows must never look like a successful channel.
    if n_computed == 0:
        print(
            f"ERROR: oorb computed ZERO rows ({n_skipped} skipped, {n_unsupported} "
            "named unsupported).\n"
            "       The output is a pass-through of untouched plan rows; nothing "
            "in it came from OpenOrb.\n"
            "       See the per-row FAIL lines above for the reason.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
