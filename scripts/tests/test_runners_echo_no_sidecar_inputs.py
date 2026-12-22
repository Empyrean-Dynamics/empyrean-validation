"""A runner that attaches the tool-inputs sidecar to its plan rows strips it again before it
writes a row.

The sidecar (`od_estimate_terms`, `od_start`, `od_start_error`) is the harness's input to the
tool, not the tool's result, and `merge-external` refuses a field the schema does not carry.
Hosted run 4 (2026-12-18) failed its reduce on exactly this: kete copied each plan row whole
(`dict(r)`) and so echoed `od_estimate_terms` on every orbit-determination row.
"""

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
ATTACH = re.compile(r"tool_inputs\.attach_od_\w+\(")
STRIP = "tool_inputs.SIDECAR_ROW_KEYS"
# A whole-row copy: `dict(r)`, `dict(row)`, `r.copy()`, `{**row, ...}`.
WHOLE_ROW_COPY = re.compile(r"\bdict\((r|row)\)|\b(r|row)\.copy\(\)|\{\s*\*\*(r|row)\b")


def runners_that_attach():
    out = []
    for p in sorted((ROOT / "runners").glob("*/run_*.py")):
        if ATTACH.search(p.read_text()):
            out.append(p)
    return out


def test_the_runners_that_attach_the_sidecar_are_found():
    names = {p.parent.name for p in runners_that_attach()}
    # kete no longer attaches the sidecar: it is told no non-grav term (OD ruling 2026-12-21).
    assert {"grss", "orbfit"} <= names and "kete" not in names, names


@pytest.mark.parametrize("path", runners_that_attach(), ids=lambda p: p.parent.name)
def test_a_runner_that_attaches_the_sidecar_strips_it_and_never_copies_a_row_whole(path):
    src = path.read_text()
    assert STRIP in src, f"{path.relative_to(ROOT)} attaches the sidecar and never strips it"
    hit = WHOLE_ROW_COPY.search(src)
    assert hit is None, (
        f"{path.relative_to(ROOT)} copies a plan row whole ({hit.group(0)!r}), which echoes "
        "the attached sidecar: copy it through tool_inputs.SIDECAR_ROW_KEYS instead"
    )


def test_the_copy_pattern_catches_what_it_is_for():
    for leak in ("new = dict(r)\n", "out = dict(row)\n", "x = row.copy()\n", "y = {**row, 'a': 1}\n"):
        assert WHOLE_ROW_COPY.search(leak), leak
    for fine in ("d = dict(rows)\n", "cfg = dict(r_cfg)\n", "z = {**base, **update}\n"):
        assert not WHOLE_ROW_COPY.search(fine), fine


def test_the_sidecar_keys_are_the_records_own():
    """The strip list names what strip-plan writes on an orbit-determination record."""
    text = (ROOT / "runners" / "toolinputs" / "tool_inputs.py").read_text()
    keys = re.search(r"^SIDECAR_ROW_KEYS = \(([^)]*)\)", text, re.MULTILINE).group(1)
    names = set(re.findall(r'"(\w+)"', keys))
    convert = (ROOT / "src" / "convert.rs").read_text()
    record = convert.split("pub struct ToolInputsRecord {", 1)[1].split("\n}\n", 1)[0]
    fields = set(re.findall(r"^\s*pub (\w+):", record, re.MULTILINE))
    identity = {"object", "test_type", "dt_days", "observer", "tool_inputs"}
    assert names == fields - identity, (names, fields - identity)
