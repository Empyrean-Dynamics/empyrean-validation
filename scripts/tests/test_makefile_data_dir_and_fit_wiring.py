"""The Makefile flow's data directory and the fitted-orbit wiring.

- `check-data-dir` fails loudly when EMPYREAN_DATA_DIR is unset, when DATA_DIR
  differs from it, or when it is not a directory; every channel and the reduce
  carry it. A channel that read another kernel set once failed binding parity.
- `reduce` passes merge-external the fitted-orbit inputs (--od-orbits,
  --od-fit-rows, --od-compare-out) and `report` the catalog comparison
  (--od-compare), so the Orbit determination and Uncertainty cards are scored.
"""

import os
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def make(*args, env=None):
    e = {k: v for k, v in os.environ.items() if k not in ("EMPYREAN_DATA_DIR", "DATA_DIR")}
    e.update(env or {})
    return subprocess.run(
        ["make", "-C", str(ROOT), *args], capture_output=True, text=True, env=e
    )


def test_an_unset_data_dir_fails_loudly():
    r = make("check-data-dir")
    assert r.returncode != 0
    assert "EMPYREAN_DATA_DIR is not set" in r.stdout + r.stderr


def test_a_data_dir_that_differs_from_the_engines_is_refused(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    r = make("check-data-dir", f"DATA_DIR={other}", env={"EMPYREAN_DATA_DIR": str(tmp_path)})
    assert r.returncode != 0
    assert "differs from EMPYREAN_DATA_DIR" in r.stdout + r.stderr


def test_a_set_data_dir_passes(tmp_path):
    r = make("check-data-dir", env={"EMPYREAN_DATA_DIR": str(tmp_path)})
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.needs_build  # the rust reference rules name the built runner binary as a prerequisite
def test_every_channel_and_the_reduce_carry_the_guard(tmp_path):
    for target in ("run-python", "run-c", "run-cli", "reduce", "list-reference-rows"):
        r = make("-n", target, env={})
        # The target's plan (a dry run, which prints the recipes) carries the guard that names the
        # missing variable: a nonzero exit for any other reason does not count.
        assert "EMPYREAN_DATA_DIR is not set" in r.stdout + r.stderr, target
    # the core replay and the rust reference files are guarded through their rules
    text = (ROOT / "Makefile").read_text()
    external = ("$(OORB_OUT):", "$(ORBFIT_OUT):", "$(KETE_OUT):", "$(GRSS_OUT):", "$(JORBIT_OUT):",
                "$(ADAM_CORE_OUT):", "$(ADAM_CORE_RUST_OUT):", "run-assist:", "run-findorb:")
    for rule in ("$(CORE_OUT):", "$(RUST_PROPEPH):", "$(RUST_OD):", "shard-reference:", *external):
        line = next(ln for ln in text.splitlines() if ln.startswith(rule))
        assert "check-data-dir" in line, rule


def test_reduce_and_report_carry_the_fitted_orbit_flags(tmp_path):
    r = make("-n", "reduce", env={"EMPYREAN_DATA_DIR": str(tmp_path)})
    out = r.stdout
    for flag in ("--od-orbits", "--od-fit-rows", "--od-compare-out", "--od-compare "):
        assert flag in out, f"{flag} missing from reduce:\n{out[-1500:]}"
    text = (ROOT / "Makefile").read_text()
    for head in ("\nreport:", "\nwalk-report:", "\nreduce:"):
        block = text[text.index(head) :].split("\n\n")[0]
        assert "--od-compare " in block or head == "\nreduce:", head
    reduce_block = text[text.index("\nreduce:") :].split("\n# ── Cleanup")[0]
    assert reduce_block.count("--od-compare $(CATALOG_OD_COMPARE)") == 1
