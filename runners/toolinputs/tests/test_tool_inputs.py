import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tool_inputs as T  # noqa: E402


def _sidecar(tmp_path, records):
    p = tmp_path / "validation_tool_inputs.json"
    p.write_text(json.dumps(records))
    return p


def test_attach_sets_the_prepared_input_on_the_row_with_the_same_identity(tmp_path):
    inp = {"oorb": {"frame": "icrf", "origin": "sun"}}
    p = _sidecar(tmp_path, [
        {"object": "Eros", "test_type": "propagation", "dt_days": 30.0, "observer": None, "tool_inputs": inp},
        {"object": "Eros", "test_type": "ephemeris", "dt_days": 30.0, "observer": "W84", "tool_inputs": {"oorb": 2}},
    ])
    rows = [
        {"object": "Eros", "test_type": "propagation", "dt_days": 30.0, "propagation_uncertainty": "a"},
        {"object": "Eros", "test_type": "propagation", "dt_days": 30.0, "propagation_uncertainty": "b"},
        {"object": "Eros", "test_type": "ephemeris", "dt_days": 30.0, "observer": "W84"},
        {"object": "Eros", "test_type": "ephemeris", "dt_days": 30.0, "observer": "I41"},
        {"object": "Eros", "test_type": "orbit_determination"},
    ]
    assert T.attach(rows, p) == 3
    assert rows[0]["tool_inputs"] == inp and rows[1]["tool_inputs"] == inp
    assert rows[2]["tool_inputs"] == {"oorb": 2}
    assert "tool_inputs" not in rows[3], "another observer is another row"
    assert "tool_inputs" not in rows[4]


def test_a_missing_sidecar_is_an_error_naming_the_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="validation_tool_inputs.json"):
        T.attach([], tmp_path / "validation_tool_inputs.json")


def test_no_non_grav_term_is_attached_to_any_row_not_even_a_name(tmp_path):
    """No fitter is told which terms JPL estimated: the helper that attached the names is gone,
    an od record carries no terms key, and the prepared-input attach ignores od records.
    Mutation: bring `attach_od_terms` back and the first assertion fails."""
    assert not hasattr(T, "attach_od_terms")
    assert "od_estimate_terms" not in T.SIDECAR_ROW_KEYS
    p = _sidecar(tmp_path, [
        {"object": "Apophis", "test_type": "orbit_determination", "dt_days": 0.0, "observer": None,
         "tool_inputs": {}},
    ])
    rows = [{"object": "Apophis", "test_type": "orbit_determination"},
            {"object": "Apophis", "test_type": "propagation", "dt_days": 0.0}]
    assert T.attach(rows, p) == 0
    assert all("od_estimate_terms" not in r for r in rows)


BASIS = {"frame": "icrf", "origin": "ssb", "time_scale": "tdb", "distance_unit": "au"}


def _start(km=1234.0, pos=(1.001, 0.5, 0.1), vel=(0.0, 0.015, 0.001)):
    return {
        "used": {"seed": 5, "draw_index": 1, "n_rejected": 1, "position_offset_km": km,
                 "velocity_offset_km_s": 0.1, "target_position_offset_km": km},
        "tool_inputs": {"grss": {**BASIS, "epoch_mjd": 60000.0, "pos": list(pos), "vel": list(vel)}},
    }


def test_attach_od_start_sets_the_start_or_the_reason_on_od_rows_only(tmp_path):
    p = _sidecar(tmp_path, [
        {"object": "Eros", "test_type": "orbit_determination", "dt_days": 0.0, "observer": None,
         "od_start": _start()},
        {"object": "Bennu", "test_type": "orbit_determination", "dt_days": 0.0, "observer": None,
         "od_start_error": "no measured IOD scale"},
    ])
    rows = [
        {"object": "Eros", "test_type": "orbit_determination"},
        {"object": "Eros", "test_type": "propagation", "dt_days": 1.0},
        {"object": "Bennu", "test_type": "orbit_determination"},
        {"object": "Apophis", "test_type": "orbit_determination"},
    ]
    assert T.attach_od_start(rows, p) == 2
    assert rows[0]["od_start"]["used"]["seed"] == 5 and "od_start" not in rows[1]
    assert rows[2]["od_start_error"] == "no measured IOD scale"
    assert T.od_start_entry(rows[3]) is None
    assert set(T.od_starts_by_object(rows)) == {"Eros", "Bennu"}


def test_od_start_input_refuses_a_missing_a_failed_and_a_jpl_exact_start():
    ok, used = T.od_start_input("Eros", {"od_start": _start()}, "grss", BASIS, 60000.0, [1.0, 0.5, 0.1], [0.0, 0.015, 0.001])
    assert ok["pos"] == [1.001, 0.5, 0.1] and used["seed"] == 5
    with pytest.raises(T.OdStartError, match="^the tool-inputs sidecar carries no start"):
        T.od_start_input("Eros", None, "grss", BASIS, 60000.0, None, None)
    with pytest.raises(T.OdStartError, match="^no start: no measured IOD scale"):
        T.od_start_input("Bennu", {"od_start_error": "no measured IOD scale"}, "grss", BASIS, 60000.0, None, None)
    # JPL's own state is refused, and so is an offset under the minimum.
    with pytest.raises(T.OdStartError, match="equals JPL"):
        T.od_start_input("Eros", {"od_start": _start(pos=(1.0, 0.5, 0.1), vel=(0.0, 0.015, 0.001))}, "grss", BASIS, 60000.0, [1.0, 0.5, 0.1], [0.0, 0.015, 0.001])
    with pytest.raises(T.OdStartError, match="JPL's orbit"):
        T.od_start_input("Eros", {"od_start": _start(km=0.0)}, "grss", BASIS, 60000.0, None, None)
    # A start in another basis, or at another epoch, is refused too.
    with pytest.raises(T.OdStartError, match="not"):
        T.od_start_input("Eros", {"od_start": _start()}, "grss", {**BASIS, "frame": "ecliptic_j2000"}, 60000.0, None, None)
    with pytest.raises(T.OdStartError, match="catalog epoch"):
        T.od_start_input("Eros", {"od_start": _start()}, "grss", BASIS, 60001.0, None, None)
