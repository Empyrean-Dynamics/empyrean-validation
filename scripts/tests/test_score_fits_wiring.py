"""`score-fits` is wired into the flow: the Makefile target, `report` and `reduce`, and the reduce job.

The scores of every fit against the observations (`results/fit_scores.json`) are made after the
merge and before the render. They read the merged core rows, the cut observations and the pinned
history, offline; the job that makes them gains no credential and fails by name when they fail.
"""

import os
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
MAKEFILE = (ROOT / "Makefile").read_text()
WORKFLOW = (ROOT / ".github" / "workflows" / "validation.yml").read_text()


def make(*args, env=None):
    e = {k: v for k, v in os.environ.items() if k not in ("EMPYREAN_DATA_DIR", "DATA_DIR")}
    e.update(env or {})
    return subprocess.run(["make", "-C", str(ROOT), *args], capture_output=True, text=True, env=e)


def reduce_job():
    return WORKFLOW.split("\n  reduce:\n", 1)[1]


def test_report_depends_on_score_fits():
    line = next(ln for ln in MAKEFILE.splitlines() if ln.startswith("report:"))
    assert "score-fits" in line.split(), line
    assert re.search(r"^\.PHONY: score-fits$", MAKEFILE, flags=re.M)


def test_score_fits_does_not_make_the_merged_file_a_prerequisite():
    # `reduce` writes the merged file itself from whichever externals arrived; a rule for it would
    # try to run a tool whose leg failed.
    line = next(ln for ln in MAKEFILE.splitlines() if ln.startswith("score-fits:"))
    assert "MERGED" not in line and "_OUT" not in line, line


def test_the_scoring_runs_between_the_merge_and_the_render_in_reduce():
    block = MAKEFILE[MAKEFILE.index("\nreduce:") :].split("\n# ── Cleanup")[0]
    merge = block.index('merge-external -i "$$ref"')
    score = block.index("score-fits")
    render = block.index("$(EMP_VAL_BIN) report")
    assert merge < score < render


def test_the_scoring_command_carries_every_input_and_reaches_for_no_network(tmp_path):
    r = make("-n", "score-fits", env={"EMPYREAN_DATA_DIR": str(tmp_path)})
    out = r.stdout
    assert r.returncode == 0, out + r.stderr
    for flag in (
        "score-fits --input",
        "--od-orbits",
        "--od-fit-rows",
        "--sbdb-dir",
        "--od-arcs",
        "--cut-psv-dir",
        "--pinned-psv-dir",
        f"--data-dir {tmp_path}",
        "fit_scores.json",
    ):
        assert flag in out, f"{flag} missing:\n{out}"
    assert "ERROR: score-fits failed" in out, "a failure must name the step"
    for net in ("curl", "wget", "gcloud", "mint-inputs"):
        assert net not in out


def test_a_missing_input_fails_by_name(tmp_path):
    r = make("score-fits", env={"EMPYREAN_DATA_DIR": str(tmp_path)})
    assert r.returncode != 0
    assert "score-fits needs" in r.stdout + r.stderr


def test_the_reduce_job_cuts_the_observations_the_fits_were_given_before_the_merge():
    job = reduce_job()
    cut = job.index("name: Cut the OD fixtures")
    assert job.index("name: Download plan + assembled reference") < cut < job.index("name: Merge + report")
    step = job[cut : job.index("\n      - ", cut)]
    assert "make od-fixtures INPUTS_OFFLINE=1" in step
    assert "PLAN_PREBUILT" not in step, "the plan artifact does not carry the cut observations"


def test_the_job_that_scores_gains_no_credential_and_the_scores_fail_the_job():
    job = reduce_job()
    perms = job.split("permissions:\n", 1)[1].split("steps:", 1)[0]
    assert perms.count("id-token: write") == 1
    step = job[job.index("name: Merge + report") :].split("\n      - ", 1)[0]
    assert "continue-on-error" not in step
    assert "make reduce" in step
    # `make reduce` runs the scoring, so its failure is the step's.
    assert "@$(MAKE) --no-print-directory score-fits" in MAKEFILE
