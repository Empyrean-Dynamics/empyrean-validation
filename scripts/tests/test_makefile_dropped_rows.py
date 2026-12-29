"""The local `make report` reads the dropped-row file the rust runner writes.

`validate run --output X` writes `X.dropped.json` beside its output; `validate od` writes none,
and the unified `validation_rust.json` is only the merge of the two, so `validation_rust.json.dropped.json`
never exists. The report's `--dropped` is required and every file must exist, so pointing it at
the unified file's sibling failed every local report (found 2026-12-17). The variable the recipes
pass must name the file the propagation and ephemeris run writes, and `walk-report` must pass it
too (the flag is required).
"""

import pathlib
import re
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def make_var(name, *extra, tmp):
    """The expanded value of a Makefile variable (`make --eval` needs GNU make 3.82; macOS ships 3.81)."""
    helper = tmp / "print.mk"
    helper.write_text("print-%:\n\t@echo $($*)\n")
    out = subprocess.run(
        ["make", "-s", "-f", str(ROOT / "Makefile"), "-f", str(helper), f"print-{name}", *extra],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_a_local_run_reads_the_file_the_propagation_and_ephemeris_run_writes(tmp_path):
    got = make_var("NO_REFERENCE_DROPPED", "RESULTS_DIR=/r", tmp=tmp_path)
    assert got == "/r/validation_rust_propeph.json.dropped.json", got
    # ... which is what `validate run --output $(RUST_PROPEPH)` writes (rows::dropped_path), and the
    # unified file's sibling is not.
    assert got != "/r/validation_rust.json.dropped.json"
    rows_rs = (ROOT / "runners/rust/src/rows.rs").read_text()
    assert 'name.push(".dropped.json")' in rows_rs
    mk = (ROOT / "Makefile").read_text()
    assert "--output $(RUST_PROPEPH)" in mk and "$(RUST_BIN) od" in mk


def test_a_prebuilt_plan_still_reads_the_two_assembled_lists(tmp_path):
    got = make_var("NO_REFERENCE_DROPPED", "RESULTS_DIR=/r", "PLAN_PREBUILT=1", tmp=tmp_path)
    assert got == "/r/validation_rust_dropped.json,/r/validation_rust_heavy_dropped.json", got


@pytest.mark.parametrize("target", ["report", "walk-report"])
def test_every_recipe_that_runs_report_passes_dropped(target):
    mk = (ROOT / "Makefile").read_text()
    m = re.search(rf"^{target}:.*?(?=^\S)", mk, re.MULTILINE | re.DOTALL)
    assert m, target
    assert "--dropped $(NO_REFERENCE_DROPPED)" in m.group(0), f"{target} runs `report` without --dropped"
