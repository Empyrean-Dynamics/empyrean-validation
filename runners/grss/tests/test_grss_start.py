"""run_grss: GRSS cannot start from observations alone, so its fit is started from the
IOD-sized random offset of JPL's orbit the harness drew (never JPL's orbit, never a default)."""

import importlib.util
import pathlib

import pytest

RUNNER = pathlib.Path(__file__).resolve().parents[1] / "run_grss.py"

IC = {"object": "Eros", "epoch_mjd_tdb": 60000.0, "ic_pos_au": [1.0, 0.5, 0.1],
      "ic_vel_au_d": [-0.005, 0.015, 0.001], "ic_a1": 0.0}


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_grss_start", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _entry(pos=(1.0001, 0.5002, 0.1003), vel=(-0.00501, 0.01502, 0.00103), km=4321.0):
    return {"od_start": {
        "used": {"seed": 77, "draw_index": 2, "n_rejected": 2, "position_offset_km": km,
                 "velocity_offset_km_s": 0.02, "target_position_offset_km": km},
        "tool_inputs": {"grss": {"frame": "icrf", "origin": "ssb", "time_scale": "tdb",
                                 "distance_unit": "au", "epoch_mjd": 60000.0,
                                 "pos": list(pos), "vel": list(vel)}}}}


def test_the_fit_starts_from_the_drawn_offset_and_not_from_jpls_state(runner):
    row, used = runner._od_start_row({"od_starts": {"Eros": _entry()}}, "Eros", IC)
    assert row["ic_pos_au"] == [1.0001, 0.5002, 0.1003]
    assert row["ic_vel_au_d"] == [-0.00501, 0.01502, 0.00103]
    assert row["ic_pos_au"] != IC["ic_pos_au"] and row["ic_vel_au_d"] != IC["ic_vel_au_d"]
    assert row["ic_a1"] == 0.0 and row["epoch_mjd_tdb"] == 60000.0  # the rest of the plan row
    assert used["seed"] == 77 and used["position_offset_km"] == 4321.0


def test_an_object_with_no_start_is_refused_by_name(runner):
    import tool_inputs

    with pytest.raises(tool_inputs.OdStartError, match="^no start"):
        runner._od_start_row({"od_starts": {"Eros": {"od_start_error": "no measured IOD scale"}}}, "Eros", IC)
    with pytest.raises(tool_inputs.OdStartError, match="^the tool-inputs sidecar carries no start"):
        runner._od_start_row({"od_starts": {}}, "Eros", IC)


def test_a_start_equal_to_jpls_state_or_at_zero_offset_is_refused(runner):
    import tool_inputs

    same = _entry(pos=IC["ic_pos_au"], vel=IC["ic_vel_au_d"])
    with pytest.raises(tool_inputs.OdStartError, match="JPL"):
        runner._od_start_row({"od_starts": {"Eros": same}}, "Eros", IC)
    with pytest.raises(tool_inputs.OdStartError, match="JPL's orbit"):
        runner._od_start_row({"od_starts": {"Eros": _entry(km=0.0)}}, "Eros", IC)


def test_the_seed_the_fit_integrates_is_the_start(runner, monkeypatch):
    """`fit_object` hands `_seed_state` the start row, so the integrated seed is the start."""
    seen = {}

    def spy(ctx, ic_row, t_fit):
        seen["pos"] = ic_row["ic_pos_au"]
        raise RuntimeError("stop after the seed")

    monkeypatch.setattr(runner, "_seed_state", spy)
    monkeypatch.setattr(runner, "build_obs_df", lambda *a, **k: (None, 0, 0, 0, 0))
    ctx = {"grss": None, "verbose": False, "od_starts": {"Eros": _entry()}}
    with pytest.raises(RuntimeError, match="stop after the seed"):
        runner.fit_object(ctx, "Eros", pathlib.Path("x.psv"), IC, 60000.0)
    assert seen["pos"] == [1.0001, 0.5002, 0.1003]
    # No start: refused before any seed is made.
    seen.clear()
    ctx["od_starts"] = {}
    out = runner.fit_object(ctx, "Eros", pathlib.Path("x.psv"), IC, 60000.0)
    # The reason begins with what it is (the card groups by that) and the kind says so.
    assert out["grss_error"].startswith("the tool-inputs sidecar carries no start")
    assert out["grss_error_kind"] == "no_start" and "pos" not in seen


def test_a_fit_that_raises_carries_the_time_it_cost_and_the_row_keeps_it(runner, monkeypatch):
    """A failed attempt is timed like a converged one: the exception carries the wall time from the
    worker to the row. Mutation: raise the bare exception in `fit_object` and `grss_time_ms` is
    missing from the failure row."""
    class Boom(Exception):
        pass

    err = runner.FitRaised(Boom("SVD did not converge"), 123.5)
    assert err.time_ms == 123.5 and isinstance(err.error, Boom)
    src = open(runner.__file__).read()
    assert src.count("raise FitRaised(e, (time.perf_counter() - t0) * 1000.0)") == 1
    assert "grss_time_ms=e.time_ms" in src and "grss_time_ms=GRSS_FIT_TIMEOUT_S * 1000.0" in src
    # The timer starts after the observation table and the start are built: nothing before it.
    body = src.split("def fit_object")[1].split("def ")[0]
    assert body.index("t0 = time.perf_counter()") > body.index("_seed_state(ctx") > body.index("build_obs_df")


def test_the_propagation_timer_holds_only_the_integrate_call_after_one_warm_up_per_process(runner):
    """The timing protocol on GRSS: the simulation is built before the timer; the timer wraps
    `sim.integrate()` alone; the process's first call of the kind is warmed up by one untimed
    integration, keyed by the kind and never by the object. Mutation: move `t0 = ...` back above
    `make()` and the order assertion fails; drop the warm-up call and the count fails; key it by
    object again and the key assertion fails."""
    src = open(runner.__file__).read()
    for fn, kind in (("def propagate_row", "propagation"), ("def ephemeris_row", "ephemeris")):
        body = src.split(fn)[1].split("\ndef ")[0]
        assert body.count("_warm_up_once(") == 1, fn
        assert f'_warm_up_once(ctx, "{kind}", lambda:' in body, fn
        assert body.index("sim, removed = make()") < body.index("t0 = time.perf_counter()") < body.index("sim.integrate()\n    ms"), fn


def test_a_kind_is_warmed_up_once_per_process_whatever_the_object(runner):
    """Behaviour: the second object of a kind makes no warm-up call. Mutation: put the object back
    in the key and the second call runs."""
    ctx: dict = {}
    calls = []
    runner._warm_up_once(ctx, "propagation", lambda: calls.append("A"))
    runner._warm_up_once(ctx, "propagation", lambda: calls.append("B"))
    runner._warm_up_once(ctx, "ephemeris", lambda: calls.append("E"))
    assert calls == ["A", "E"]