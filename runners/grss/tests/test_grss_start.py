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
    ctx = {"grss": None, "verbose": False, "od_terms": {"Eros": []}, "od_starts": {"Eros": _entry()}}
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
