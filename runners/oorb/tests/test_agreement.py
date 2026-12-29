"""The CLI and the in-process module agree: the same rows, the same force model, the same answers.

The runner runs the patched pyoorb in process; the OpenOrb CLI built beside it is the reference.
Stock pyoorb integrates another force model (no BC430 asteroids, step 5.0): 4 to 12 km apart at
15 years on these rows, measured 2026-12-21. The patched module is within 0.1 m. These rows are
four propagations (15 years back) and three ephemerides (10 years back), states the harness
prepared (heliocentric ecliptic J2000, TT), run through both.

Needs the registered oorb/ folder (OORB_DATA_DIR), the CLI (`make setup-oorb`) and the patched
pyoorb (the same setup). The oorb leg of the hosted run has all three and a skip there fails the leg.

    OORB_DATA_DIR=<third-party>/oorb install/venv/bin/python -m pytest runners/oorb/tests -q
"""

import importlib.metadata
import importlib.util
import json
import math
import os
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
DATA = os.environ.get("OORB_DATA_DIR")
BIN = HERE / "install" / "bin" / "oorb"
CONF = HERE / "install" / "oorb.conf"
AU_M = 149_597_870_700.0

# The stated tolerances. Positions: the measured worst case is 0.10 m; 1 m is ten times that and
# a thousand times under the 4 km the stock module's other force model gives. Sky: the CLI prints
# RA and Dec to 1e-10 degree (0.36 microarcsec); the measured worst case is 0.0002 mas, and 0.01 mas
# is fifty times that and far below any force-model difference.
POSITION_TOLERANCE_M = 1.0
SKY_TOLERANCE_MAS = 0.01
RANGE_TOLERANCE_AU = 1e-9

pytestmark = pytest.mark.skipif(
    not (DATA and BIN.exists() and CONF.exists() and importlib.util.find_spec("pyoorb")),
    reason="set OORB_DATA_DIR; build the CLI and the patched pyoorb (make setup-oorb)",
)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def both(tmp_path_factory):
    runner = _load("run_oorb_agreement", HERE / "run_oorb.py")
    cli = _load("cli_reference_agreement", HERE / "cli_reference.py")
    work = tmp_path_factory.mktemp("agree")
    assert runner.stage_data(pathlib.Path(DATA), work / "data") == []
    runner.init_process(str(work / "data"))
    conf = cli.write_conf(CONF, work / "conf")
    env = os.environ.copy()
    env["OORB_DATA"] = str(work / "data")
    env["OORB_CONF"] = str(conf)
    return runner, cli, work, env


def _rows():
    return json.loads((pathlib.Path(__file__).parent / "agreement_rows.json").read_text())


def _plan_row(r):
    inp = {"frame": "ecliptic_j2000", "origin": "sun", "time_scale": "tdb", "distance_unit": "au", **r["input"]}
    return {"object": r["object"], "dt_days": r["dt_days"], "observer": r.get("observer"),
            "tool_inputs": {"oorb": inp}}


def test_propagated_states_agree_to_a_metre(both):
    runner, cli, work, env = both
    worst = 0.0
    n = 0
    for i, r in enumerate(x for x in _rows() if x["kind"] == "propagation"):
        inp = r["input"]
        d = work / f"p{i}"
        d.mkdir()
        cli.write_des_file(d / "in.des", "x", inp["epoch_mjd"], inp["pos"], inp["vel"])
        _out, err, rc = cli.run_oorb(
            BIN, ["--task=propagation", f"--orb-in={d / 'in.des'}", f"--orb-out={d / 'out.des'}",
                  f"--epoch-mjd-tt={inp['target_mjd']:.10f}"], env)
        assert rc == 0, err
        state = cli.parse_propagated_state(d / "out.des")
        cli_pos, cli_epoch = list(state[:3]), state[6]
        got = runner._propagate(_plan_row(r))
        pos = got["oorb_native"]["pos"]
        dist_m = math.dist(pos, cli_pos) * AU_M
        worst = max(worst, dist_m)
        n += 1
        assert dist_m < POSITION_TOLERANCE_M, (r["object"], dist_m)
        # The epoch the module wrote is the target, to the CLI's own printed digits.
        assert abs(got["oorb_native"]["epoch_mjd"] - cli_epoch) < 1e-7, (got["oorb_native"]["epoch_mjd"], cli_epoch)
        assert got["oorb_time_ms"] > 0
    assert n == 4
    print(f"max position difference {worst:.4f} m")


def test_ephemerides_agree_to_a_hundredth_of_a_milliarcsecond(both):
    runner, cli, work, env = both
    n = 0
    for i, r in enumerate(x for x in _rows() if x["kind"] == "ephemeris"):
        inp = r["input"]
        d = work / f"e{i}"
        d.mkdir()
        cli.write_des_file(d / "in.des", "x", inp["epoch_mjd"], inp["pos"], inp["vel"])
        out, err, rc = cli.run_oorb(
            BIN, ["--task=ephemeris", f"--orb-in={d / 'in.des'}", f"--code={r['observer']}",
                  f"--start-mjd-utc={inp['target_mjd_utc']:.10f}", "--timespan=0"], env)
        assert rc == 0 and out, err
        ref = cli.parse_eph_basic(out)
        got = runner._ephemeris(_plan_row(r))["oorb_native_sky"]
        dra = (got["ra"] - ref["ra_deg"]) * 3.6e6 * math.cos(math.radians(ref["dec_deg"]))
        ddec = (got["dec"] - ref["dec_deg"]) * 3.6e6
        assert math.hypot(dra, ddec) < SKY_TOLERANCE_MAS, (r["object"], dra, ddec)
        assert abs(got["range"] - ref["rho_au"]) < RANGE_TOLERANCE_AU, (r["object"], got["range"], ref["rho_au"])
        assert abs(got["epoch_mjd"] - ref["mjd_utc"]) < 1e-9
        n += 1
        print(f"{r['object']} {r['observer']}: dRA {dra:.4f} dDec {ddec:.4f} mas, dRange {got['range'] - ref['rho_au']:.2e} au")
    assert n == 3


def test_the_module_in_use_is_the_patched_build():
    """The patch is what makes the two agree (a stock module is kilometres off these rows, so a
    build that fell back to it fails the position test above). This names it: the version the
    build stamped carries `.patched`."""
    assert ".patched" in importlib.metadata.version("pyoorb")
