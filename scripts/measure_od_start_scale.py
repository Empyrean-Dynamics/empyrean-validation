#!/usr/bin/env python3
"""Measure how far a real initial orbit determination lands from JPL's orbit, once, and seal it.

GRSS and OrbFit cannot start a fit from observations alone, and the 0.11.0 engine cannot hand
out the initial orbit empyrean starts from (bead empyrean-g5w9c; `tests/od_iod_route.rs`). They are
started from an IOD-sized random offset of JPL's orbit instead (`src/od_start.rs`). This script
measures the size.

For every optical OD fixture, on the SAME observations the suite gives the OD tools: the pinned
snapshot's files cut to JPL's arc and the observation floor (`results/od-inputs/psv`, made by
`make od-fixtures`), never the whole history in `fixtures/psv`, read by kete's own ADES ingestion
rules with EFCC18 debiasing (`runners/kete`):

1. kete's `initial_orbit_determination` (kete 3.3.0, offline) makes an initial orbit;
2. the engine (`empyrean-validation od-start-scale`, offline) propagates JPL's catalog state to the
   IOD's epoch and records the position (km) and velocity (km/s) distance of the IOD state from it.

An object where kete's IOD fails is written with its failure. The result is the sealed fixture
`fixtures/od-start-scale.json`, with the kete version, the snapshot id and the date; a test
(`scripts/tests/test_od_start_scale.py`, `src/od_start.rs`) checks its provenance against the pinned
snapshot.

Run it with the kete venv's Python, offline, after `cargo build` and `make od-fixtures`:

    EMPYREAN_OFFLINE=1 runners/kete/.venv/bin/python scripts/measure_od_start_scale.py \\
        --data-dir <registered data dir>/third-party/kete
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runners" / "kete"))


def iod_of_fixture(rk, psv_path: Path, debias) -> dict:
    """kete's initial orbit for one fixture, as a record the engine step reads: the state in the
    labels kete gives it, or the failure."""
    t0 = time.perf_counter()
    try:
        records = rk.ades_psv.parse_psv(psv_path.read_text())
        ing = rk.ades_psv.to_observations(records, debias)
    except Exception as e:  # noqa: BLE001  (any cause becomes the object's recorded failure)
        return {"status": "failed", "failure": f"PSV ingestion failed: {type(e).__name__}: {e}"}
    n = len(ing.observations)
    try:
        iod = rk.kete.orbit_fitting.initial_orbit_determination(ing.observations)
        if not iod:
            raise RuntimeError("initial_orbit_determination returned no candidate orbit")
        state = iod[0][1]
        native = rk._native_state(state)
        vel = [float(v) for v in state.vel]
    except Exception as e:  # noqa: BLE001
        return {
            "status": "failed",
            "n_observations": n,
            "failure": f"{type(e).__name__}: {e}",
        }
    print(f"  {psv_path.stem}: IOD from {n} observations in {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    return {"status": "ok", "n_observations": n, "state": native, "vel": vel}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True, help="the kete folder of the registered data (kernels and bias.dat)")
    p.add_argument("--fixtures-dir", type=Path, default=ROOT / "results" / "od-inputs" / "psv", help="the cut fixtures the OD tools read (`make od-fixtures`)")
    p.add_argument("--output", type=Path, default=ROOT / "fixtures" / "od-start-scale.json")
    p.add_argument("--kete-iod", type=Path, default=ROOT / "results" / "od-start-kete-iod.json", help="the intermediate file the engine step reads")
    p.add_argument("--bin", type=Path, default=ROOT / "target" / "debug" / "empyrean-validation", help="the built empyrean-validation binary")
    p.add_argument("--only", help="comma-separated fixture names (file stems): measure only these")
    p.add_argument("--skip-engine", action="store_true", help="write only the intermediate kete IOD file")
    args = p.parse_args()

    if os.environ.get("EMPYREAN_OFFLINE") != "1":
        print("ERROR: EMPYREAN_OFFLINE=1 is not set; the measurement is offline.", file=sys.stderr)
        return 2
    if not any(args.fixtures_dir.glob("*.psv")):
        print(f"ERROR: no cut fixtures in {args.fixtures_dir}; run `make od-fixtures` first.", file=sys.stderr)
        return 2
    import run_kete as rk  # kete's runner: its ingestion rules and its cache staging

    rk._load_kete(args.data_dir)
    debias = rk._load_debias(args.data_dir)
    if isinstance(debias, str):
        print(f"ERROR: {debias}", file=sys.stderr)
        return 1
    only = {s.strip() for s in args.only.split(",")} if args.only else None
    objects: dict[str, dict] = {}
    for psv in sorted(args.fixtures_dir.glob("*.psv")):
        if only is not None and psv.stem not in only:
            continue
        objects[psv.stem] = iod_of_fixture(rk, psv, debias)
    args.kete_iod.parent.mkdir(parents=True, exist_ok=True)
    args.kete_iod.write_text(json.dumps({"kete_version": rk.version("kete"), "objects": objects}, indent=1))
    n_ok = sum(1 for o in objects.values() if o["status"] == "ok")
    print(f"kete IOD: {n_ok} of {len(objects)} objects; wrote {args.kete_iod}", file=sys.stderr)
    if args.skip_engine:
        return 0
    cmd = [str(args.bin), "od-start-scale", "--kete-iod", str(args.kete_iod), "--output", str(args.output)]
    print("engine step:", " ".join(cmd), file=sys.stderr)
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
