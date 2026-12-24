"""The dispatch-input validator (review E1, E2): every refusal, by name, and each shown able to fail.

`scripts/validate_dispatch.py` runs as the first step of every job that runs make, with the inputs in
`env:`. These tests drive it the way the workflow does (a subprocess with a hostile environment) and
through its functions.
"""

import importlib.util
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "validate_dispatch.py"

spec = importlib.util.spec_from_file_location("validate_dispatch", SCRIPT)
vd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vd)

NAMES = vd.catalog_names(ROOT / "src" / "catalog.rs")
VERSION = vd.pinned_version(ROOT / "runners" / "rust" / "Cargo.toml")


def run(sub, env, *extra):
    base = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME")}
    return subprocess.run([sys.executable, str(SCRIPT), sub, *extra], env={**base, **env}, capture_output=True, text=True)


def test_the_catalog_is_read_from_the_source_and_has_fifty_objects():
    assert len(NAMES) == 50, NAMES
    assert "Apophis" in NAMES and "2024 YR4" in NAMES and "1I/'Oumuamua" in NAMES
    # The impact locations (a second table of names in the same file) are not catalog objects.
    assert len(set(NAMES)) == len(NAMES)


@pytest.mark.parametrize(
    "objects",
    ["", "Apophis", "Apophis,2024 YR4", "1I/'Oumuamua,Bennu"],
)
def test_catalog_names_are_accepted(objects):
    r = run("inputs", {"OBJECTS": objects})
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize(
    "objects",
    [
        "$(shell touch pwned)",
        'Apophis"; touch pwned; echo "',
        "`touch pwned`",
        "Apophis,",  # an empty element
        "apophis",  # exact membership, not case-folded
        "Apophis, Bennu",  # a space after the comma is not a name
        "Not An Object",
        "Apophis;Bennu",
    ],
)
def test_anything_but_an_exact_catalog_name_is_refused_by_name(objects):
    r = run("inputs", {"OBJECTS": objects})
    assert r.returncode == 1
    assert "::error title=objects_not_in_catalog::" in r.stderr, r.stderr


@pytest.mark.parametrize(
    "var,value,title",
    [
        ("HEAVY_MIN_S", "$(shell touch x)", "heavy_min_s_not_a_number"),
        ("HEAVY_MIN_S", "5; rm -rf /", "heavy_min_s_not_a_number"),
        ("HEAVY_MIN_S", "-3", "heavy_min_s_not_a_number"),
        ("HEAVY_MIN_S", "1e3", "heavy_min_s_not_a_number"),
        ("EXTERNAL_LEG_TARGET_MIN", "ten", "external_leg_target_min_not_a_number"),
        ("CHANNEL_LEGS", "0", "channel_legs_not_a_count"),
        ("CHANNEL_LEGS", "50 ", "channel_legs_not_a_count"),
        ("REFERENCE_LEGS", "$(id)", "reference_legs_not_a_count"),
        ("EXTERNAL_TOOLS", "assist,rm", "external_tools_unknown"),
        ("EXTERNAL_TOOLS", "assist;kete", "external_tools_unknown"),
        ("TIER", "full", "tier_unknown"),
        ("SUPERSEDE_RELEASE", "v0.11.0", "supersede_version_malformed"),
        ("SUPERSEDE_RELEASE", "0.11", "supersede_version_malformed"),
        ("SUPERSEDE_RELEASE", "0.11.0; true", "supersede_version_malformed"),
    ],
)
def test_every_other_input_is_checked_by_name(var, value, title):
    r = run("inputs", {var: value})
    assert r.returncode == 1 and f"::error title={title}::" in r.stderr, r.stderr


def test_the_workflows_own_defaults_pass():
    env = {
        "OBJECTS": "",
        "HEAVY_MIN_S": "",
        "CHANNEL_LEGS": "50",
        "REFERENCE_LEGS": "10",
        "EXTERNAL_TOOLS": "assist,findorb,oorb,kete,jorbit,layup,adam-core,adam-core-rust,orbfit,grss",
        "EXTERNAL_LEG_TARGET_MIN": "",
        "TIER": "standard",
        "SUPERSEDE_RELEASE": "",
    }
    assert run("inputs", env).returncode == 0
    env["HEAVY_MIN_S"] = "2.5"
    env["EXTERNAL_LEG_TARGET_MIN"] = "10"
    assert run("inputs", env).returncode == 0


# ── the one-time supersede ────────────────────────────────────────────────


def good(**kw):
    env = {
        "SUPERSEDE_RELEASE": VERSION,
        "ERRATA": "The Bennu row was compared at the wrong epoch.",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": "refs/heads/main",
        "OBJECTS": "",
        "PUBLISH": "true",
    }
    env.update(kw)
    return env


def decide(env):
    return vd.decide_supersede(env, VERSION, today=vd.datetime.date(2026, 12, 17))


def test_a_complete_supersede_is_allowed_and_dated_in_utc():
    assert decide(good()) == (True, "2026-12-17")


def test_no_supersede_requested_is_not_a_supersede():
    assert decide(good(SUPERSEDE_RELEASE="", ERRATA="")) == (False, None)


@pytest.mark.parametrize(
    "overrides,title",
    [
        ({"GITHUB_EVENT_NAME": "push"}, "supersede_not_dispatched"),
        ({"GITHUB_EVENT_NAME": "schedule"}, "supersede_not_dispatched"),
        ({"GITHUB_REF": "refs/heads/feature/x"}, "supersede_not_on_main"),
        ({"GITHUB_REF": "refs/heads/main2"}, "supersede_not_on_main"),
        ({"GITHUB_REF": "refs/tags/v0.11.0"}, "supersede_not_on_main"),
        ({"OBJECTS": "Apophis"}, "supersede_on_a_subset"),
        ({"PUBLISH": "false"}, "supersede_gate_closed"),
        ({"PUBLISH": ""}, "supersede_gate_closed"),
        ({"SUPERSEDE_RELEASE": "0.0.1"}, "supersede_version_not_pinned"),
        ({"SUPERSEDE_RELEASE": VERSION + "-rc.1"}, "supersede_version_not_pinned"),
        ({"SUPERSEDE_RELEASE": "x"}, "supersede_version_malformed"),
        ({"ERRATA": ""}, "supersede_without_errata"),
        ({"ERRATA": "  \n"}, "supersede_without_errata"),
        ({"ERRATA": "x" * 2001}, "errata_too_long"),
        ({"ERRATA": "bell\x07"}, "errata_control_characters"),
    ],
)
def test_every_refusal_is_named(overrides, title):
    with pytest.raises(vd.Refusal) as e:
        decide(good(**overrides))
    assert e.value.name == title


def test_errata_without_a_supersede_is_refused_not_dropped():
    with pytest.raises(vd.Refusal) as e:
        decide(good(SUPERSEDE_RELEASE=""))
    assert e.value.name == "errata_without_supersede"


def test_the_supersede_subcommand_writes_outputs_env_and_errata(tmp_path):
    out, genv, errata = tmp_path / "out", tmp_path / "env", tmp_path / "errata.txt"
    r = run("supersede", {**good(), "GITHUB_OUTPUT": str(out), "GITHUB_ENV": str(genv)}, "--errata-out", str(errata))
    assert r.returncode == 0, r.stderr
    text = out.read_text()
    assert "supersede=true" in text and f"version={VERSION}" in text and "date=20" in text
    assert genv.read_text().startswith("CORRECTION_DATE=20")
    assert errata.read_text().startswith("The Bennu row")


def test_the_supersede_subcommand_refuses_with_a_named_error_and_writes_nothing(tmp_path):
    out, genv = tmp_path / "out", tmp_path / "env"
    r = run("supersede", {**good(GITHUB_REF="refs/heads/x"), "GITHUB_OUTPUT": str(out), "GITHUB_ENV": str(genv)})
    assert r.returncode == 1 and "::error title=supersede_not_on_main::" in r.stderr
    assert not out.exists() and not genv.exists()


def test_a_normal_run_writes_supersede_false_and_the_pinned_version(tmp_path):
    out = tmp_path / "out"
    r = run("supersede", {"GITHUB_EVENT_NAME": "push", "GITHUB_REF": "refs/heads/main", "PUBLISH": "true", "GITHUB_OUTPUT": str(out)})
    assert r.returncode == 0, r.stderr
    assert "supersede=false" in out.read_text() and f"version={VERSION}" in out.read_text()
