#!/usr/bin/env python3
"""Run find_orb for the validation suite: orbit determination, propagation and ephemeris.

Orbit determination fits the registered ADES fixtures, one `fo` process per object. With
`--plan`, the optical pass also runs `fo` on the plan's propagation and ephemeris rows, each
from the catalog state every other tool starts from and with no fit (`findorb_state.py`).
The result is one JSON file `empyrean-validation merge-external --findorb` reads.

find_orb is GPL-licensed and never linked into empyrean. This script runs
it as an external tool.

Usage:
    python run_findorb.py --output findorb_results.json
    python run_findorb.py --objects Apophis,Bennu --output findorb_results.json
    python run_findorb.py --populations NEO,MBA --output findorb_results.json

Setup:
    ./setup.sh  # builds find_orb from source

Fitted state (`fo_state_vector`, `fo_covariance_6x6`, `fo_epoch_jd_tt`): find_orb's
own covar.json `state_vect` and `covar`, passed through unconverted: Cartesian,
HELIOCENTRIC ECLIPTIC J2000, au and au/day, with the covariance in the same
frame and units, at the epoch `fo_epoch_jd_tt` (JD TT, the covariance epoch, not
the elements' epoch). Every row that carries the state also carries it stated in
`fo_state_frame`. The 6-parameter fit carries no non-gravitational terms.
`fo_residuals`, the per-observation residual table, stays in this file and is
not copied onto merged rows.

References:
    Based on B612 Asteroid Institute's adam_fo wrapper:
    https://github.com/B612-Asteroid-Institute/adam_fo
"""

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

# Local: ADES radar table -> MPC 80-column R/r records. find_orb reads 80-column
# radar natively but cannot parse the ADES <radar> table at all.
from radar_mpc80 import RadarConversionError, convert_radar_psv

# Settings and staged data shared with the walk runner, so the two cannot drift.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import findorb_common as FC  # noqa: E402
import findorb_state as FS  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "toolinputs"))
import tool_inputs  # noqa: E402

# ── Constants ───────────────────────────────────────────

MJD_TO_JD = 2_400_000.5
SCRIPT_DIR = pathlib.Path(__file__).parent
FO_BINARY = SCRIPT_DIR / "install" / "bin" / "fo"
# find_orb's config/support files live directly in build/find_orb (the
# previous build/find_orb/find_orb path never existed, so populate_fo_directory
# silently copied nothing and fo fell back to ~/.find_orb).
FO_FILES_DIR = SCRIPT_DIR / "build" / "find_orb"

# Required find_orb support files
REQUIRED_FILES = [
    "ObsCodes.htm",
    "jpl_eph.txt",
    "orbitdef.sof",
    "rovers.txt",
    "xdesig.txt",
    "cospar.txt",
    "efindorb.txt",
    "odd_name.txt",
    "sigma.txt",
    "mu1.txt",
    "link_def.json",
]


# ── Object catalog ──────────────────────────────────────

class ODObject:
    """Object for OD validation."""
    def __init__(self, name: str, mpc_query: str, population: str, notes: str = ""):
        self.name = name
        self.mpc_query = mpc_query
        self.population = population
        self.notes = notes


ALL_OBJECTS = [
    # Well-observed MBAs
    ODObject("Eros", "433", "MBA", "NEAR target, hundreds of obs"),
    ODObject("Lutetia", "21", "MBA", "Rosetta flyby target"),
    ODObject("Holman", "3666", "MBA", "ASSIST test object"),

    # Well-observed NEOs
    ODObject("Apophis", "99942", "NEO", "2029 Earth CA"),
    ODObject("Bennu", "101955", "NEO", "OSIRIS-REx target"),
    ODObject("Didymos", "65803", "NEO", "DART target"),

    # More NEOs
    ODObject("Farnocchia", "84100", "NEO", "Multi-opposition"),
    ODObject("Duende", "367943", "NEO", "2013 close approach"),

    # Self-perturbers
    ODObject("Vesta", "4", "Self-Perturber", "Dawn target"),
    ODObject("Pallas", "2", "Self-Perturber", "2nd most massive"),
    ODObject("Iris", "7", "Self-Perturber", "SB441-N16 perturber"),

    # Comets (non-grav)
    ODObject("67P", "67P", "Comet", "Rosetta target, non-grav"),
    ODObject("2P/Encke", "2P", "Comet", "Shortest period comet"),
]


# ── Provenance ──────────────────────────────────────────


def resolve_source_version() -> str:
    """Provenance string stamped on every find_orb-channel record.

    find_orb is built from a git checkout under ``build/find_orb`` (see
    setup.sh); report the checked-out commit so the merged report records
    exactly which find_orb build produced the fit. No-hidden-fallbacks: when
    the sha cannot be resolved (build tree absent, git missing), stamp an
    explicit ``find_orb unknown (<reason>)`` rather than a silent blank.
    """
    try:
        proc = subprocess.run(
            ["git", "-C", str(FO_FILES_DIR), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception as e:
        return f"find_orb unknown ({e})"
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()
        reason = tail[-1] if tail else f"git rev-parse rc={proc.returncode}"
        return f"find_orb unknown ({reason})"
    sha = proc.stdout.strip()
    return f"find_orb {sha}" if sha else "find_orb unknown (empty git sha)"


# ── find_orb Execution ──────────────────────────────────


def populate_fo_directory(working_dir: str, data_dir: Optional[pathlib.Path] = None):
    """Copy required find_orb support files into the working directory."""
    os.makedirs(working_dir, exist_ok=True)

    for fname in REQUIRED_FILES:
        src = FO_FILES_DIR / fname
        if src.exists():
            shutil.copy2(src, os.path.join(working_dir, fname))

    # Write environ.dat
    # Based on: https://github.com/B612-Asteroid-Institute/adam_fo/blob/main/src/adam_fo/environ.dat.tpl
    lines = []

    # JPL ephemeris. Linked into the working directory and named RELATIVELY,
    # never by absolute path: find_orb copies this string into a 94-byte buffer,
    # and CI's workspace nests the checkout three deep, so the absolute path is
    # 103 characters, 9 over. On Linux (_FORTIFY_SOURCE) that overflow ABORTS fo
    # (SIGABRT, rc=134) on every object. A symlink rather than a copy: the file
    # is ~100 MB and this runs once per object. A missing file is a refusal
    # (stage_cfg_dir checks it first), never a silent skip.
    if data_dir is None:
        raise SystemExit("ERROR: populate_fo_directory needs the find_orb data directory")
    link = os.path.join(working_dir, "jpl_de.440")
    if not os.path.lexists(link):
        os.symlink((data_dir / FC.JPL_DE_FILE).absolute(), link)

    # Every setting, with find_orb's own reason for it, lives in findorb_common:
    # Cowell integrator, EFCC18 debiasing on, BC-405 asteroids with find_orb's own
    # proximity culling (empty ASTEROID_PERT_LIST), 3-sigma rejection.
    lines = FC.environ_lines(debiasing=True)

    with open(os.path.join(working_dir, "environ.dat"), "w") as f:
        f.write('\n'.join(lines) + '\n')


class FixtureError(ValueError):
    """An optical fixture find_orb cannot fit as the suite runs it; names why."""


NO_AST_CAT = (
    "fixture has no astCat column: find_orb looks each debias correction up by the "
    "observation's catalog and would fit undebiased without a word"
)


def sanitize_psv(psv: str) -> str:
    """Prepare one optical ADES PSV table for find_orb's ADES reader.

    * Integer-valued pos1-3 gain a decimal point. Space-based / roving
      observations (TESS C57, WISE C51, rover 247/250/270) legally report
      integer observer positions (e.g. ``pos2=356814`` km), but find_orb's ADES
      converter (``ades2mpc.cpp``) asserts on a position value with no decimal
      point and aborts the whole fit. Appending ``.0`` is numerically identical.
    * Each astCat that find_orb's reader misses takes find_orb's spelling
      (``findorb_common.ADES_CATALOG_SPELLING``: ``Tyc2`` becomes ``Tycho-2``
      and so on), so its EFCC18 debiasing finds the catalog instead of leaving
      the observation undebiased without a word, as the walk runner does.

    The OD runner debiases every fit, so a table without an astCat column is
    refused by name (``FixtureError``), never fitted undebiased.
    """
    lines = psv.strip().split("\n")
    if len(lines) < 2:
        raise FixtureError("fixture has no ADES header and data lines")
    hdr = [h.strip() for h in lines[1].split("|")]
    if "astCat" not in hdr:
        raise FixtureError(NO_AST_CAT)
    ast_cat = hdr.index("astCat")
    idx = [hdr.index(k) for k in ("pos1", "pos2", "pos3") if k in hdr]
    out = lines[:2]
    for ln in lines[2:]:
        cols = ln.split("|")
        for i in idx:
            if i < len(cols):
                v = cols[i].strip()
                if v and "." not in v and "e" not in v.lower():
                    cols[i] = cols[i].replace(v, v + ".0", 1)
        out.append(FC.findorb_catalog_spelling("|".join(cols), ast_cat))
    return "\n".join(out) + "\n"


def run_findorb(
    psv_string: str,
    data_dir: Optional[pathlib.Path] = None,
    fo_binary: Optional[pathlib.Path] = None,
    cfg_dir: Optional[pathlib.Path] = None,
) -> Optional[Dict[str, Any]]:
    """Run find_orb on ADES PSV observations.

    Returns dict with elements, covariance, residuals, or None on failure.
    Based on adam_fo's approach.
    """
    fo_bin = fo_binary or FO_BINARY
    if not fo_bin.exists():
        raise FileNotFoundError(
            f"find_orb binary not found at {fo_bin}. Run ./setup.sh first."
        )

    # Create temporary working directory
    tmp_dir = tempfile.mkdtemp(prefix="fo_empyrean_")
    try:
        populate_fo_directory(tmp_dir, data_dir)

        # Write observations
        obs_file = os.path.join(tmp_dir, "observations.ades")
        with open(obs_file, "w") as f:
            f.write(psv_string)

        # Run find_orb: -c = command line mode
        if cfg_dir is None:
            raise ValueError("run_findorb needs the staged private config dir (findorb_common.stage_cfg_dir)")
        # -x: private config dir (registered bc405.dat and bias.dat); the trailing
        # separator is required because fopen_ext concatenates with no separator.
        # -i: never start from an orbit stored in an orbits.sof, which fopen_ext would also find in
        # a home config directory.
        cmd = f"{fo_bin} {obs_file} -c -i -x {cfg_dir}{os.sep} -D {tmp_dir}/environ.dat -O {tmp_dir}"
        t_fit0 = time.perf_counter()
        result = subprocess.run(
            cmd, shell=True, cwd=tmp_dir,
            text=True, capture_output=True, timeout=120,
        )
        fit_ms = (time.perf_counter() - t_fit0) * 1000.0

        if result.returncode != 0:
            # Surface find_orb's OWN diagnostics. Printing only the return code
            # made a channel that failed on all 50 objects undiagnosable from
            # CI: `capture_output=True` swallowed everything fo said about why,
            # leaving `rc=134` and nothing else, which is not a cause. Signal
            # deaths are decoded because 134 is the common one here (SIGABRT)
            # and "rc=134" does not read as "the process was killed".
            rc = result.returncode
            how = f"rc={rc}"
            if rc < 0:
                how = f"killed by signal {-rc}"
            elif rc > 128:
                how = f"rc={rc} (killed by signal {rc - 128})"
            print(f"    find_orb failed ({how})")
            for stream, text in (("stdout", result.stdout), ("stderr", result.stderr)):
                text = (text or "").strip()
                if not text:
                    continue
                lines = text.splitlines()
                shown = lines[-25:]
                if len(lines) > len(shown):
                    print(f"      [{stream}: last {len(shown)} of {len(lines)} lines]")
                else:
                    print(f"      [{stream}]")
                for line in shown:
                    print(f"        {line}")
            return None

        # Parse output files
        total_path = os.path.join(tmp_dir, "total.json")
        covar_path = os.path.join(tmp_dir, "covar.json")

        if not os.path.exists(total_path) or not os.path.exists(covar_path):
            print("    find_orb failed: output files not found")
            return None

        with open(total_path) as f:
            total_json = json.load(f)
        with open(covar_path) as f:
            covar_json = json.load(f)

        # Extract elements for first object
        objects = total_json.get("objects", {})
        if not objects:
            return None

        obj_id = next(iter(objects))
        elements = objects[obj_id].get("elements", {})
        residuals = objects[obj_id].get("observations", {}).get("residuals", [])

        return {
            "fo_time_ms": fit_ms,
            "elements": elements,
            "covariance_6x6": covar_json.get("covar"),
            "state_vector": covar_json.get("state_vect"),
            "epoch_jd_tt": covar_json.get("epoch"),
            "residuals": residuals,
            "n_obs_total": len(residuals),
            "n_obs_used": sum(1 for r in residuals if r.get("incl", 1) == 1),
            "n_obs_rejected": sum(1 for r in residuals if r.get("incl", 1) == 0),
            "rms_residual": elements.get("rms_residual"),
            "weighted_rms_residual": elements.get("weighted_rms_residual"),
        }

    except subprocess.TimeoutExpired:
        print("    find_orb timed out")
        return None
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ── Main ────────────────────────────────────────────────


# The frame, origin and units find_orb's covar.json state and covariance are in.
FO_STATE_FRAME = "ecliptic_j2000/sun"  # the frame and origin, as the harness's contract spells them


def state_records(plan_rows: list, fo_bin, cfg_dir, data_dir, psv_dir) -> tuple:
    """``(rows computed, records)`` of the plan's propagation and ephemeris rows, each run by
    find_orb from the row's own starting state (``findorb_state``), under the settings of the fit
    but with JPL's sixteen asteroids (``findorb_common.JPL_SIXTEEN``)."""
    with tempfile.TemporaryDirectory(prefix="fo_state_") as tmp:
        work = pathlib.Path(tmp)
        os.symlink((data_dir / FC.JPL_DE_FILE).absolute(), work / "jpl_de.440")
        lines = FC.environ_lines(debiasing=True, pert_list=FC.JPL_SIXTEEN, extra=FS.ENVIRON_EXTRA)
        (work / "environ.dat").write_text("\n".join(lines) + "\n")
        records = FS.run_rows(plan_rows, pathlib.Path(fo_bin).absolute(), cfg_dir, work, psv_dir)
    return sum(1 for r in records if not r.get("fo_unsupported")), records


def fixtures_the_plan_asks_for(psv_files: list, plan_rows: list, test_type: str) -> list:
    """The fixtures of the objects the plan has a ``test_type`` row for, in the given order: a run
    over a few objects fits those and nothing else (a fit no plan row takes fails the gate by name)."""
    wanted = {r.get("object") for r in plan_rows if r.get("test_type") == test_type}
    return [p for p in psv_files if p.stem.replace("_", "/") in wanted]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run find_orb OD on PSV observation files"
    )
    parser.add_argument(
        "psv_dir", type=str,
        help="Directory containing PSV observation files",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="findorb_results.json",
        help="Output JSON file path",
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="The registered find_orb data folder (third-party set, findorb/): "
             "bc405.dat, bias.dat and linux_p1550p2650.440. Required.",
    )
    parser.add_argument(
        "--fo-binary", type=str, default=None,
        help="Path to fo binary. Default: scripts/findorb/install/bin/fo",
    )
    parser.add_argument(
        "--test-type", type=str, default="orbit_determination",
        help="Stamp each record's test_type so the merge can route it. Use "
             "'orbit_determination_radar' when fitting the optical+radar "
             "fixtures/psv-radar/ files (find_orb ingests the ADES <radar> table).",
    )
    parser.add_argument(
        "--plan", type=str, default=None,
        help="Validation plan JSON. When given, only the objects the plan has a "
             "--test-type row for are fitted. The optical pass also runs find_orb on "
             "the plan's propagation and ephemeris rows, from the catalog state each "
             "row starts from and with no fit (findorb_state.py).",
    )
    parser.add_argument(
        "--tool-inputs", type=str, default=None,
        help="The sidecar `empyrean-validation strip-plan` writes beside the plan: the "
             "catalog state prepared for find_orb by empyrean (heliocentric equatorial, "
             "TDB). Required with --plan in the optical pass.",
    )
    args = parser.parse_args()

    plan_rows: list = []
    # The optical pass also answers the plan's propagation and ephemeris rows.
    states = bool(args.plan) and args.test_type == "orbit_determination"
    if args.plan:
        with open(args.plan) as f:
            plan_rows = json.load(f)
        print(f"  Plan: {len(plan_rows)} rows")
    if states:
        if not args.tool_inputs:
            print("ERROR: --plan needs --tool-inputs: find_orb's propagation and ephemeris start from "
                  "the catalog state empyrean prepared.", file=sys.stderr)
            return 1
        tool_inputs.attach(plan_rows, args.tool_inputs)

    data_dir = pathlib.Path(args.data_dir) if args.data_dir else None
    # Refuse to start without the registered bc405.dat and bias.dat (and the DE
    # file): find_orb would otherwise fall back to ~/.find_orb or run undebiased,
    # a quietly different model. One private config dir for this process.
    cfg_dir = FC.stage_cfg_dir(pathlib.Path(tempfile.mkdtemp(prefix="fo_cfg_")), data_dir, debiasing=True)
    tool_meta = {
        "fo_version": None,  # filled below once source_version is known
        "fo_settings": FC.settings_record(data_dir, debiasing=True),
    }
    # Absolute: every `fo` runs in a working directory of its own.
    fo_binary = (pathlib.Path(args.fo_binary) if args.fo_binary else FO_BINARY).absolute()
    psv_dir = pathlib.Path(args.psv_dir)

    # Find all PSV files in the directory
    psv_files = sorted(psv_dir.glob("*.psv"))
    if not psv_files:
        # This used to print and `return` — exit status 0, no output file
        # written. reduce then reported "skip --findorb — not staged (leg
        # failed or was disabled)", which was false on both counts: the leg
        # ran, succeeded, and was enabled. A comparator with nothing to
        # compare is a failure with a cause, and the cause is named here.
        print(
            f"ERROR: no PSV files found in {psv_dir}\n"
            "       find_orb had nothing to fit. The fixtures come from the GCS "
            "snapshot pinned by fixtures/manifest.json;\n"
            "       `make fixtures` fetches + verifies them.",
            file=sys.stderr,
        )
        return 1

    if args.plan:
        n_all = len(psv_files)
        psv_files = fixtures_the_plan_asks_for(psv_files, plan_rows, args.test_type)
        print(f"  {len(psv_files)} of {n_all} fixtures have a planned {args.test_type} row")
        # A run over objects without radar astrometry has no radar fit to make; an optical pass
        # with nothing to fit is a failure.
        if not psv_files and args.test_type == "orbit_determination":
            print(f"ERROR: no fixture in {psv_dir} is of an object the plan fits.", file=sys.stderr)
            return 1

    print(f"find_orb OD Validation")
    print(f"  Binary: {fo_binary}")
    print(f"  PSV dir: {psv_dir}")
    print(f"  Files: {len(psv_files)}")
    print()

    timestamp = datetime.now(timezone.utc).isoformat()
    source_version = resolve_source_version()
    tool_meta["fo_version"] = source_version
    results = []
    n_failed = 0

    for psv_path in psv_files:
        name = psv_path.stem  # filename without .psv
        print(f"{name}")

        # Split the fixture's optical and radar tables, converting the radar
        # rows to MPC 80-column R/r records. find_orb's ADES reader cannot take
        # our radar table at all — it aborts in _format_without_decimal even on
        # fixtures our sanitizer never touches — but it reads 80-column radar
        # natively, so the conversion is what makes this comparator possible.
        try:
            optical_psv, radar_lines = convert_radar_psv(name, psv_path.read_text())
        except RadarConversionError as e:
            print(f"  FAIL: radar conversion refused this fixture: {e}")
            n_failed += 1
            results.append(
                {
                    "object": name.replace("_", "/"),
                    "test_type": args.test_type,
                    "timestamp": timestamp,
                    "source_version": source_version,
                    "fo_error": f"radar conversion failed: {e}",
                }
            )
            continue

        # ORDER IS LOAD-BEARING. sanitize_psv is only correct on a SINGLE table:
        # it takes the pos1/pos2/pos3 column indices from the optical header and
        # applies them to every following line, so on a two-table fixture it
        # rewrote the radar header's `com`/`frq` tags to `com.0`/`frq.0`,
        # find_tag returned -1, and find_orb died on
        #   ades2mpc.cpp:1252 check_for_psv_header: assert(psv_tags[n] > 0)
        # — 51 mutated lines on Apophis alone. Sanitize the optical table FIRST,
        # then append the 80-column radar records, which have no `|` and so are
        # out of the sanitizer's reach entirely.
        n_radar = len(radar_lines) // 2
        try:
            psv = sanitize_psv(optical_psv)
        except FixtureError as e:
            print(f"  FAIL: {e}")
            n_failed += 1
            results.append(
                {
                    "object": name.replace("_", "/"),
                    "test_type": args.test_type,
                    "timestamp": timestamp,
                    "source_version": source_version,
                    "fo_error": str(e),
                    **tool_meta,
                }
            )
            continue
        if radar_lines:
            psv = psv.rstrip("\n") + "\n" + "".join(ln + "\n" for ln in radar_lines)
        n_optical = len(optical_psv.strip().split("\n")) - 2  # subtract header lines
        n_obs = n_optical + n_radar
        if n_radar:
            print(f"  {n_optical} observations + {n_radar} radar")
        else:
            print(f"  {n_obs} observations")

        # Run find_orb
        print("  Running find_orb...")
        fo_result = run_findorb(psv, data_dir, fo_binary, cfg_dir)

        if fo_result is None:
            # Failure ROW, following the OrbFit runner's pattern: the reason
            # travels in a dedicated error field alongside the object's
            # identity, so the merge sees an object that find_orb could not
            # fit rather than an object find_orb was never asked about. The
            # merge reads fo_* with `.as_f64()`, so a row without them folds
            # as all-None — no fabricated numbers.
            print("  FAIL: find_orb produced no solution — emitting failure row")
            print()
            n_failed += 1
            results.append({
                "object": name.replace("_", "/"),
                "test_type": args.test_type,
                "timestamp": timestamp,
                "source_version": source_version,
                "fo_error": "find_orb produced no solution (see log above)",
                "fo_n_obs_total": n_obs,
                **tool_meta,
            })
            continue

        elements = fo_result["elements"]
        print(f"  find_orb: q={elements.get('q', '?')}, e={elements.get('e', '?')}, "
              f"i={elements.get('i', '?')}, rms={fo_result.get('weighted_rms_residual', '?')}\"")
        print(f"  obs: {fo_result['n_obs_used']} used, {fo_result['n_obs_rejected']} rejected")

        result = {
            "object": name.replace("_", "/"),  # undo safe_name encoding
            "test_type": args.test_type,
            "timestamp": timestamp,
            "source_version": source_version,

            # find_orb results
            "fo_elements": elements,
            "fo_covariance_6x6": fo_result["covariance_6x6"],
            "fo_state_vector": fo_result["state_vector"],
            "fo_state_frame": FO_STATE_FRAME,
            "fo_epoch_jd_tt": fo_result["epoch_jd_tt"],
            "fo_rms_residual": fo_result["rms_residual"],
            "fo_weighted_rms_residual": fo_result["weighted_rms_residual"],
            "fo_n_obs_total": fo_result["n_obs_total"],
            "fo_n_obs_used": fo_result["n_obs_used"],
            "fo_n_obs_rejected": fo_result["n_obs_rejected"],
            "fo_time_ms": fo_result.get("fo_time_ms"),
            "fo_residuals": fo_result["residuals"],
            **tool_meta,
        }
        results.append(result)

        print()

    # ── Propagation and ephemeris: the catalog state every other tool starts from, no fit ──
    n_states = 0
    if states:
        n_states, records = state_records(plan_rows, fo_binary, cfg_dir, data_dir, psv_dir)
        for rec in records:
            results.append({**rec, "timestamp": timestamp, "source_version": source_version, **tool_meta})
        print(f"  from the catalog state: {n_states} of {len(records)} propagation and ephemeris rows computed")
        if records and n_states == 0:
            print("ERROR: find_orb computed NONE of the plan's propagation and ephemeris rows; "
                  "every one carries fo_unsupported (see above).", file=sys.stderr)
            return 1

    # Save
    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        try:
            _payload = json.dumps(results, indent=2, default=str, allow_nan=False)
        except ValueError as _e:
            print(
                f"ERROR: refusing to write non-finite values to {args.output}: {_e}\n"
                "       Bare NaN/Infinity is invalid JSON — Rust's serde_json rejects it, so this\n"
                "       whole channel would fail the reduce merge with a line number and no cause.\n"
                "       A quantity that could not be computed must be null.",
                file=sys.stderr,
            )
            raise
        f.write(_payload)

    n_fits = len(psv_files) - n_failed
    print(f"{'=' * 80}")
    print(f"  Results: {output_path}")
    print(f"  {len(results)} rows from {len(psv_files)} fixtures "
          f"({n_fits} fits, {n_failed} failures)")
    print(f"{'=' * 80}")

    # Non-zero only when EVERY object failed — a partial failure set is still
    # useful output and is surfaced per-row via fo_error. Same rule the OrbFit
    # runner applies.
    if psv_files and n_fits == 0:
        print(
            f"ERROR: find_orb fitted NONE of the {len(psv_files)} fixtures. "
            "The channel computed nothing;\n"
            "       every row carries fo_error. See the per-object output above.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
