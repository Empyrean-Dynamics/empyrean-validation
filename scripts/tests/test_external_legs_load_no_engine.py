"""The external legs run third-party tools with no engine, and get everything the harness
prepared for them through the plan artifact.

Hosted run 3 (2026-12-18) failed three ways on this boundary:
- adam-core-rust's runner had taken the engine crate as a time-scale provider, so its leg
  needed an engine library the external job (rightly) never restores;
- GRSS's observation times were converted by the harness binary inside the GRSS leg;
- assemble-final ran strip-plan, which reads the SBDB records, without restoring the inputs.

Each test fails on one of those ways back in. The Makefile is read by a dry run (`make -n`),
exactly as each leg calls it, with the harness binary pointed at a path that does not exist,
so any target that needs the harness has to show its build.
"""

import pathlib
import re
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
VALIDATION = (ROOT / ".github" / "workflows" / "validation.yml").read_text()


def jobs(text):
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\n", body, flags=re.MULTILINE)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}


def code(text):
    return "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))


JOBS = {k: code(v) for k, v in jobs(VALIDATION).items()}
EXTERNAL_TOOLS = re.search(r"^  EXTERNAL_TOOLS: \$\{\{ inputs\.external_tools \|\| '([a-z,-]+)' \}\}$",
                           VALIDATION, re.MULTILINE).group(1).split(",")
MISSING_HARNESS = "/nonexistent/empyrean-validation-harness"
# A dependency on the engine crate (Cargo) or an import of the engine package (Python).
ENGINE_CRATE = re.compile(r"^\s*empyrean(-sys)?\s*=", re.MULTILINE)
ENGINE_IMPORT = re.compile(r"^\s*(import|from)\s+empyrean\b", re.MULTILINE)


def test_the_external_tool_list_is_the_ten_tools():
    assert sorted(EXTERNAL_TOOLS) == sorted(
        ["assist", "findorb", "oorb", "kete", "jorbit", "layup", "adam-core", "adam-core-rust", "orbfit", "grss"])


@pytest.mark.parametrize("tool", EXTERNAL_TOOLS)
def test_no_external_runner_names_the_engine(tool):
    d = ROOT / "runners" / tool
    skip = {".venv", "build", "install", "__pycache__", "target"}
    files = [p for p in d.rglob("*") if p.is_file() and not skip.intersection(p.relative_to(d).parts)]
    manifests = [p for p in files if p.name == "Cargo.toml"]
    sources = [p for p in files if p.suffix == ".py"]
    assert manifests or sources, f"runners/{tool} holds no runner"
    for p in manifests:
        assert not ENGINE_CRATE.search(p.read_text()), f"{p.relative_to(ROOT)} depends on the engine crate"
    for p in sources:
        assert not ENGINE_IMPORT.search(p.read_text()), f"{p.relative_to(ROOT)} imports the engine"


def test_the_engine_patterns_catch_what_they_are_for():
    assert ENGINE_CRATE.search('sha2 = "0.10"\nempyrean = "=0.11.0"\n')
    assert ENGINE_CRATE.search('empyrean-sys = "0.11"\n')
    assert not ENGINE_CRATE.search('# empyrean = "=0.11.0" was here\nempyrean_validation = 1\n')
    assert ENGINE_IMPORT.search("    from empyrean import Epoch\n") and ENGINE_IMPORT.search("import empyrean\n")
    assert not ENGINE_IMPORT.search("import empyrean_validation_helpers\n")


def dry_run(target, tmp_path):
    r = subprocess.run(
        ["make", "-n", target, "PLAN_PREBUILT=1", "EXT_LEG=1", f"RESULTS_DIR={tmp_path / 'results'}",
         f"DATA_DIR={tmp_path / 'data'}", f"EMP_VAL_BIN={MISSING_HARNESS}"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout + r.stderr


@pytest.mark.parametrize("tool", EXTERNAL_TOOLS)
def test_a_tool_leg_runs_its_tool_without_building_or_running_the_harness(tool, tmp_path):
    out = dry_run(f"run-{tool}", tmp_path)
    assert "cargo " not in out, f"run-{tool} compiles in its leg:\n{out}"
    assert MISSING_HARNESS not in out, f"run-{tool} needs the harness in its leg:\n{out}"


def test_the_dry_run_sees_a_target_that_needs_the_harness(tmp_path):
    """The check above can fail: outside a prebuilt plan, the observation times are the
    harness's to make, and the dry run shows it."""
    r = subprocess.run(
        ["make", "-n", "obs-times", f"RESULTS_DIR={tmp_path / 'results'}", f"EMP_VAL_BIN={MISSING_HARNESS}"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert MISSING_HARNESS in r.stdout + r.stderr


def test_the_plan_artifact_carries_the_observation_times_the_grss_leg_reads():
    assemble = JOBS["assemble"]
    assert re.search(r"make plan obs-times PREBUILT_BIN=1 REFERENCE_ASSEMBLED=1", assemble)
    require = assemble.split("Require every path of the plan and leg schedules artifact", 1)[1].split("- name:", 1)[0]
    upload = assemble.split("Upload the plan and the leg schedules", 1)[1].split("retention-days", 1)[0]
    for part in (require, upload):
        assert "empyrean-validation/results/validation_obs_times.json" in part
    assert "--obs-times $(OBS_TIMES)" in (ROOT / "Makefile").read_text()


@pytest.mark.parametrize("job,step", [("assemble", "make plan"), ("assemble-final", "make assemble-final")])
def test_every_job_that_prepares_tool_inputs_restores_the_inputs_first(job, step):
    """strip-plan prepares each tool's input from the SBDB records, so the job that runs it
    restores the pinned inputs snapshot and verifies it offline before it does."""
    text = JOBS[job]
    restore = text.find("key: inputs-${{ needs.prep.outputs.inputs_id }}")
    verify = text.find("make fixtures INPUTS_OFFLINE=1")
    run = text.find(step)
    assert restore >= 0, f"{job} never restores the inputs snapshot"
    assert verify >= 0, f"{job} never verifies the inputs snapshot"
    assert 0 <= restore < verify < run, f"{job} runs `{step}` before its inputs are in place"
    assert "prep" in re.search(r"^    needs: (.*)$", text, re.MULTILINE).group(1)
