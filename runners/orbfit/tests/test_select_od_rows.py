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


def test_the_ngr_option_file_is_chosen_by_term_names_never_by_jpls_values(runner):
    assert runner._is_ngr(["A1", "A2"]) and runner._is_ngr(["A3"])
    assert not runner._is_ngr([]) and not runner._is_ngr(["DT", "AMRAT", "RHO"])
    rows = {"X": [{"object": "X", "test_type": "propagation"},
                  {"object": "X", "test_type": "orbit_determination", "od_estimate_terms": ["A2"]}]}
    assert runner._estimate_terms("X", rows) == ["A2"]
    # An object with no record is None (the runner refuses it by name), never "no terms".
    assert runner._estimate_terms("Y", {"Y": [{"object": "Y", "test_type": "orbit_determination"}]}) is None
    # No JPL A value is carried on the initial condition any more.
    ic = runner._lookup_ic("X", {"X": [{"object": "X", "ic_pos_au": [1, 0, 0], "ic_vel_au_d": [0, 1, 0],
                                         "epoch_mjd_tdb": 1.0, "ic_a1": 5e-9, "ic_a2": 1e-9}]})
    assert not any(k.startswith("ic_a") for k in ic)
