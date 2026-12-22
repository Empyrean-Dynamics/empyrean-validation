"""select_od_rows: one orbit-determination row per object, the untagged fit."""

import importlib.util
import pathlib

import pytest

RUNNER = pathlib.Path(__file__).resolve().parents[1] / "run_orbfit.py"


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_orbfit", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def od(obj, tag):
    return {"object": obj, "test_type": "orbit_determination", "propagation_uncertainty": tag}


def test_one_untagged_row_per_object(runner):
    rows = [
        od("A", None), od("A", "first_order_detection_on"), od("A", "second_order_detection_on"),
        {"object": "A", "test_type": "propagation", "propagation_uncertainty": None},
        od("B", "auto_detection_on"), od("B", None),
    ]
    sel = runner.select_od_rows(rows)
    assert [(r["object"], r["propagation_uncertainty"]) for r in sel] == [("A", None), ("B", None)]


def test_object_without_an_untagged_row_keeps_its_first_fit(runner):
    rows = [od("C", "sigma_point_detection_on"), od("C", "first_order_detection_on")]
    sel = runner.select_od_rows(rows)
    assert len(sel) == 1 and sel[0]["propagation_uncertainty"] == "sigma_point_detection_on"


def test_no_od_rows_selects_nothing(runner):
    assert runner.select_od_rows([{"object": "D", "test_type": "ephemeris"}]) == []


def test_every_row_carries_the_version_and_settings_even_a_failed_one(runner, tmp_path):
    row = od("Eros", None)
    out = runner.process_od_row(row, {}, tmp_path, image="img", platform="p", timeout_s=1.0,
                                source_version="orbfit abc123",
                                massive=[])  # fails before the seed
    assert out["orbfit_error"]  # no fixture: a named failure
    assert out["orbfit_version"] == "orbfit abc123"
    assert out["orbfit_settings"] is runner.ORBFIT_SETTINGS
    for key in ("program", "options", "rejection", "seed", "perturbers"):
        assert out["orbfit_settings"][key]


def test_orbfit_is_told_nothing_of_jpls_terms_and_runs_the_gravity_option_file(runner):
    """No fitter is told which terms JPL estimated: the helpers that chose the `.ngr` file from the
    names are gone, and the option file is always `neofit.nop.std`. Mutation: bring `_estimate_terms`
    back, or let `is_ngr` be True, and this fails."""
    assert not hasattr(runner, "_estimate_terms") and not hasattr(runner, "_is_ngr")
    src = open(runner.__file__).read()
    assert "is_ngr = False" in src and "od_estimate_terms" not in src.replace("`od_estimate_terms`", "")
    assert "neofit.nop.ngr" in src and src.count("is_ngr = True") == 0
    # No JPL A value is carried on the initial condition any more.
    ic = runner._lookup_ic("X", {"X": [{"object": "X", "ic_pos_au": [1, 0, 0], "ic_vel_au_d": [0, 1, 0],
                                         "epoch_mjd_tdb": 1.0, "ic_a1": 5e-9, "ic_a2": 1e-9}]})
    assert not any(k.startswith("ic_a") for k in ic)
