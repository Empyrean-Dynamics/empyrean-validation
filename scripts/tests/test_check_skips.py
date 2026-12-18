"""`scripts/check_skips.py` fails on any pytest skip CONTRACT.md does not name (review E14)."""

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("check_skips", ROOT / "scripts" / "check_skips.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

NAMED = cs.named_skips((ROOT / "CONTRACT.md").read_text())


def test_the_contract_names_the_skips_the_tool_free_suites_have():
    paths = {p for p, _ in NAMED}
    assert "runners/sunstate/tests/test_de440_sun.py" in paths and "runners/kete/tests/test_run_kete.py" in paths


def test_a_named_skip_passes():
    out = "SKIPPED [2] runners/sunstate/tests/test_de440_sun.py:30: set DE440_BSP to a de440.bsp\n"
    assert cs.unnamed(out, NAMED) == []


@pytest.mark.parametrize(
    "line",
    [
        # a new skip in a listed file with another reason
        "SKIPPED [1] runners/sunstate/tests/test_de440_sun.py:90: not implemented yet",
        # a listed reason in an unlisted file
        "SKIPPED [1] runners/layup/tests/test_other.py:5: could not import 'pandas'",
        # an unlisted suite entirely
        "SKIPPED [3] runners/orbfit/tests/test_seed_and_image.py:12: flaky on macOS",
    ],
)
def test_any_other_skip_fails_by_name(line):
    bad = cs.unnamed(line + "\n", NAMED)
    assert len(bad) == 1 and line.split("] ")[1].split(":")[0] in bad[0]


def test_output_without_skips_passes_and_non_skip_lines_are_ignored():
    assert cs.unnamed("13 passed in 0.04s\nFAILED x - y\n", NAMED) == []


def test_every_skip_the_tool_free_suites_print_today_is_named(tmp_path):
    """The real skips of the suites python-tests.yml runs (collected 2026-12-17; kete's re-collected
    2026-12-18, once its tests took kete from the staged fixture) are all named."""
    today = """
SKIPPED [1] runners/oorb/tests/test_run_oorb.py:168: set OORB_DATA_DIR and FIXTURES_PSV; build oorb (make setup-oorb)
SKIPPED [1] runners/findorb/tests/test_findorb_common.py:181: find_orb source not built (runners/findorb/setup.sh)
SKIPPED [1] runners/findorb/tests/test_findorb_common.py:351: find_orb source not built (runners/findorb/setup.sh)
SKIPPED [1] runners/layup/tests/test_run_layup.py:14: could not import 'pandas': No module named 'pandas'
SKIPPED [1] runners/kete/tests/test_ades_psv.py:74: set KETE_DATA_DIR to the kete folder (kete venv)
SKIPPED [1] runners/kete/tests/test_ades_psv.py:119: set KETE_DATA_DIR to the kete folder (kete venv)
SKIPPED [1] runners/kete/tests/test_ades_psv.py:126: set KETE_DATA_DIR to the kete folder (kete venv)
SKIPPED [1] runners/kete/tests/test_kete_cache.py:88: set KETE_DATA_DIR to the kete folder (kete venv)
SKIPPED [1] runners/kete/tests/test_run_kete.py:45: set KETE_DATA_DIR to the kete folder (kete venv)
SKIPPED [1] runners/kete/tests/test_run_kete.py:141: set KETE_DATA_DIR to the kete folder (kete venv)
SKIPPED [1] runners/kete/tests/test_run_kete.py:169: set KETE_DATA_DIR to the kete folder (kete venv)
SKIPPED [1] runners/kete/tests/test_run_kete.py:351: set KETE_DATA_DIR to the kete folder (kete venv)
SKIPPED [1] runners/kete/tests/test_run_kete.py:375: set KETE_DATA_DIR to the kete folder (kete venv)
SKIPPED [1] runners/jorbit/tests/test_jorbit_offline.py:100: jorbit not installed in this interpreter
SKIPPED [1] runners/jorbit/tests/test_run_jorbit.py:210: set JORBIT_DATA_DIR to the jorbit folder (jorbit venv)
SKIPPED [1] runners/cli/tests/test_drive_products.py:298: cli binary or data dir unavailable (offline unit tests still run)
SKIPPED [1] runners/cli/tests/test_drive_products.py:321: cli binary / data dir / 2018 LA fixture unavailable
SKIPPED [1] runners/cli/tests/test_drive_products.py:409: cli binary or data dir unavailable
SKIPPED [1] runners/cli/tests/test_drive_products.py:768: c runner or data dir unavailable
SKIPPED [1] runners/cli/tests/test_reps_override.py:152: daemon binary or data dir unavailable
SKIPPED [1] runners/cli/tests/test_drive_products.py:644: cli runner, data dir or staged plan unavailable
SKIPPED [1] runners/sunstate/tests/test_de440_sun.py:39: set DE440_BSP to a de440.bsp
"""
    assert cs.unnamed(today, NAMED) == []


def test_python_tests_workflow_pipes_every_suite_through_the_check():
    wf = (ROOT / ".github" / "workflows" / "python-tests.yml").read_text()
    assert "scripts/check_skips.py" in wf
    assert wf.count("-rs") >= 2
