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

    def spy(desig, obs_psv, seed_eq0, is_ngr, image, platform, timeout_s, leave_out=None, timing=None):
        seen["seed"] = seed_eq0
        return None, "spy: not run"

    monkeypatch.setattr(runner, "run_neofit_container", spy)
    ic_row = {"object": "Eros", "test_type": "propagation", "epoch_mjd_tdb": 60000.0,
              "ic_pos_au": [1.0, 0.5, 0.1], "ic_vel_au_d": [-0.005, 0.015, 0.001],
              "tool_inputs": {"orbfit": {"frame": "ecliptic_j2000", "origin": "sun", "time_scale": "tt", "distance_unit": "au", "epoch_mjd": 59999.9992, "pos": [0.995, 0.498, 0.099], "vel": [-0.0051, 0.0149, 0.00099]}}}
    # The start the harness drew: an IOD-sized offset of JPL's orbit, in OrbFit's basis, with the
    # JPL-prepared seed (`ic_row`) a different state.
    od = {"object": "Eros", "test_type": "orbit_determination", "od_start": {
              "used": {"seed": 77, "draw_index": 2, "n_rejected": 2, "position_offset_km": 4321.0,
                       "velocity_offset_km_s": 0.02, "target_position_offset_km": 4321.0},
              "tool_inputs": {"orbfit": {"frame": "ecliptic_j2000", "origin": "sun", "time_scale": "tt",
                                         "distance_unit": "au", "epoch_mjd": 59999.9992,
                                         "pos": [0.9951, 0.4983, 0.0991], "vel": [-0.00509, 0.01491, 0.00099]}}}}
    return seen, ic_row, od, psv


def test_the_seed_is_the_prepared_heliocentric_state_passed_through(runner, tmp_path, monkeypatch):
    seen, ic_row, od, psv = _od_case(runner, tmp_path, monkeypatch)
    out = runner.process_od_row(od, {"Eros": [ic_row, od]}, psv, image="img", platform="p",
                                timeout_s=1.0, source_version="v", massive=[])
    assert out["orbfit_seed_origin"].startswith("heliocentric")
    inp = od["od_start"]["tool_inputs"]["orbfit"]
    desig = runner._orbfit_designation("Eros")
    want = runner.write_eq0_seed(desig, inp["pos"], inp["vel"], inp["epoch_mjd"])
    assert seen["seed"] == want  # exactly the drawn start, its epoch in TT
    raw = runner.write_eq0_seed(desig, ic_row["ic_pos_au"], ic_row["ic_vel_au_d"], 60000.0)
    assert seen["seed"] != raw  # never the raw barycentric state
    # And never JPL's orbit: the JPL-prepared heliocentric seed is not the seed the fit got.
    jpl = ic_row["tool_inputs"]["orbfit"]
    assert seen["seed"] != runner.write_eq0_seed(desig, jpl["pos"], jpl["vel"], jpl["epoch_mjd"])
    # The row says what start the fit was given.
    assert out["orbfit_od_start"]["seed"] == 77 and out["orbfit_od_start"]["position_offset_km"] == 4321.0
    # The sidecar inputs on the plan row are inputs: the result row does not carry them on.
    assert not {"od_start", "od_start_error", "od_estimate_terms"} & set(out)
    # The settings text says what the od_start ruling does, not "the catalog state".
    seed = runner.ORBFIT_SETTINGS["seed"]
    assert "IOD-sized" in seed and "needed help to start" in seed and "catalog state" not in seed


def test_an_object_with_no_start_is_refused_by_name_and_never_started_from_jpls_orbit(
    runner, tmp_path, monkeypatch
):
    seen, ic_row, od, psv = _od_case(runner, tmp_path, monkeypatch)
    del od["od_start"]
    out = runner.process_od_row(od, {"Eros": [ic_row, od]}, psv, image="img", platform="p",
                                timeout_s=1.0, source_version="v", massive=[])
    # The reason begins with what it is (the card groups by that), never with the object's name.
    assert out["orbfit_error"].startswith("the tool-inputs sidecar carries no start")
    assert "seed" not in seen  # the container never ran
    # OrbFit never ran, so the arc is not attempted: the kind says so (the report reads it).
    assert out["orbfit_error_kind"] == "no_start"
    od["od_start_error"] = "kete's IOD failed (RuntimeError: no candidate orbit)"
    out = runner.process_od_row(od, {"Eros": [ic_row, od]}, psv, image="img", platform="p",
                                timeout_s=1.0, source_version="v", massive=[])
    assert "no candidate orbit" in out["orbfit_error"] and "seed" not in seen
    assert out["orbfit_error"].startswith("no start: ") and out["orbfit_error_kind"] == "no_start"


def test_a_start_that_is_jpls_orbit_is_refused(runner, tmp_path, monkeypatch):
    seen, ic_row, od, psv = _od_case(runner, tmp_path, monkeypatch)
    od["od_start"]["used"]["position_offset_km"] = 0.0
    out = runner.process_od_row(od, {"Eros": [ic_row, od]}, psv, image="img", platform="p",
                                timeout_s=1.0, source_version="v", massive=[])
    assert "JPL's orbit" in out["orbfit_error"] and "seed" not in seen


def test_a_row_without_the_prepared_seed_is_refused_by_name(runner, tmp_path, monkeypatch):
    seen, ic_row, od, psv = _od_case(runner, tmp_path, monkeypatch)
    del ic_row["tool_inputs"]
    out = runner.process_od_row(od, {"Eros": [ic_row, od]}, psv, image="img", platform="p",
                                timeout_s=1.0, source_version="v", massive=[])
    assert "no heliocentric seed prepared" in out["orbfit_error"]
    assert "seed" not in seen
    # Not a missing start: no kind is named (the report reads any other error as a fit that ran).
    assert "orbfit_error_kind" not in out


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


def test_the_orbfit_timer_is_neofit2s_own_clock_inside_the_container_and_a_failure_is_timed(runner, monkeypatch):
    """The timer is the two `date` reads around `./neofit2.x < input` inside the container, not the
    docker process spawn. A failed attempt keeps the time. Mutation: drop the marker from the
    container command and the first assertion fails; parse the wrong line and the second fails."""
    import subprocess

    assert runner.neofit_ms_from_stderr("noise\nNEOFIT2_WALL_NS=2500000\n") == 2.5
    assert runner.neofit_ms_from_stderr("no marker") is None
    assert runner.neofit_ms_from_stderr("NEOFIT2_WALL_NS=oops") is None
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="NEOFIT2_WALL_NS=7000000\n")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    timing = {}
    res, err = runner.run_neofit_container("4", "", "", False, "img", "linux/amd64", 1.0, timing=timing)
    assert res is None and err  # no post-fit orbit: a failed attempt
    assert timing["neofit_ms"] == 7.0  # ... and it is timed
    inner = seen["cmd"][-1]
    assert "date +%s%N" in inner and inner.index("date +%s%N") < inner.index("./neofit2.x < input")


def test_a_timed_out_fit_stops_its_container(runner, tmp_path, monkeypatch):
    """The docker client's death leaves the container running, on a core, after the row is recorded.
    Mutation: drop the kill and this fails."""
    calls = []

    def run(cmd, **_kw):
        calls.append(cmd)
        if cmd[1] == "run":
            raise runner.subprocess.TimeoutExpired(cmd, 1.0)
        return runner.subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(runner.subprocess, "run", run)
    parsed, error = runner.run_neofit_container("433", "psv", "eq0", False, "img", "linux/amd64", 1.0)
    assert parsed is None and "timed out after 1s" in error
    assert calls[1] == ["docker", "kill", calls[0][calls[0].index("--name") + 1]]


def test_the_settings_say_what_orbfit_runs(runner):
    s = runner.ORBFIT_SETTINGS
    assert s["planetary_ephemeris"].startswith("DE431")
    # The image can start a fit and propagate: the words are "are not run", never "cannot".
    assert "neocp_prelim.x" in s["seed"] and "are not run" in s["not_run"]
    assert not [k for k, v in s.items() if "cannot" in v]
