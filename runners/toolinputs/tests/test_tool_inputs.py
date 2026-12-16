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
