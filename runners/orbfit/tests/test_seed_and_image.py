"""run_orbfit: the seed is the heliocentric state empyrean prepared, the image is pinned,
and the container has no network."""

import importlib.util
import os
import pathlib
import sys

import pytest

RUNNER = pathlib.Path(__file__).resolve().parents[1] / "run_orbfit.py"


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_orbfit_seed", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_image_is_pinned_by_digest(runner):
    assert runner.DEFAULT_IMAGE.startswith("minorplanetcenter/orbfit@sha256:")
    assert len(runner.DEFAULT_IMAGE.split("@sha256:")[1]) == 64


def _od_case(runner, tmp_path, monkeypatch):
    """Run process_od_row with the container replaced by a spy."""
    psv = tmp_path / "psv"
    psv.mkdir()
    (psv / "Eros.psv").write_text("# version=2017\npermID|stn|obsTime|ra|dec\n433|500|2020-01-01T00:00:00Z|1|1\n")
    seen = {}

    def spy(desig, obs_psv, seed_eq0, is_ngr, image, platform, timeout_s, leave_out=None):
        seen["seed"] = seed_eq0
        return None, "spy: not run"

    monkeypatch.setattr(runner, "run_neofit_container", spy)
    ic_row = {"object": "Eros", "test_type": "propagation", "epoch_mjd_tdb": 60000.0,
              "ic_pos_au": [1.0, 0.5, 0.1], "ic_vel_au_d": [-0.005, 0.015, 0.001],
              "tool_inputs": {"orbfit": {"frame": "ecliptic_j2000", "origin": "sun", "time_scale": "tt", "distance_unit": "au", "epoch_mjd": 59999.9992, "pos": [0.995, 0.498, 0.099], "vel": [-0.0051, 0.0149, 0.00099]}}}
    od = {"object": "Eros", "test_type": "orbit_determination"}
    return seen, ic_row, od, psv


def test_the_seed_is_the_prepared_heliocentric_state_passed_through(runner, tmp_path, monkeypatch):
    seen, ic_row, od, psv = _od_case(runner, tmp_path, monkeypatch)
    out = runner.process_od_row(od, {"Eros": [ic_row]}, psv, image="img", platform="p",
                                timeout_s=1.0, source_version="v", massive=[])
    assert out["orbfit_seed_origin"].startswith("heliocentric")
    inp = ic_row["tool_inputs"]["orbfit"]
    desig = runner._orbfit_designation("Eros")
    want = runner.write_eq0_seed(desig, inp["pos"], inp["vel"], inp["epoch_mjd"])
    assert seen["seed"] == want  # exactly the prepared state, its epoch in TT
    raw = runner.write_eq0_seed(desig, ic_row["ic_pos_au"], ic_row["ic_vel_au_d"], 60000.0)
    assert seen["seed"] != raw  # never the raw barycentric state


def test_a_row_without_the_prepared_seed_is_refused_by_name(runner, tmp_path, monkeypatch):
    seen, ic_row, od, psv = _od_case(runner, tmp_path, monkeypatch)
    del ic_row["tool_inputs"]
    out = runner.process_od_row(od, {"Eros": [ic_row]}, psv, image="img", platform="p",
                                timeout_s=1.0, source_version="v", massive=[])
    assert "no heliocentric seed prepared" in out["orbfit_error"]
    assert "seed" not in seen


def test_the_runner_no_longer_reads_a_sun_state(runner):
    for gone in ("SunEphemeris", "SpkError"):
        assert not hasattr(runner, gone), gone


def test_the_container_runs_without_a_network(runner, tmp_path, monkeypatch):
    seen = {}

    class Done(Exception):
        pass

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        raise Done

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    with pytest.raises(Done):
        runner.run_neofit_container("433", "", "", False, "img", "linux/amd64", 1.0)
    cmd = seen["cmd"]
    assert cmd[cmd.index("--network") + 1] == "none"
