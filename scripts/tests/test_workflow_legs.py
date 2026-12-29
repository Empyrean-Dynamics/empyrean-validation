"""The validation workflow's job graph for the heavy decoupling (S5) and the
external object legs (S7), read from the workflow text (no YAML dependency).

The graph is what keeps the heavy row off the critical path and keeps it
honest: the heavy legs start from prep, the plan everything replays is
published by assemble, assemble-final checks the full reference against it and
publishes the reference reduce reads, and reduce takes the heavy rows from the
heavy legs. Each test fails on one way to break that."""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
VALIDATION = (ROOT / ".github" / "workflows" / "validation.yml").read_text()


def jobs(text):
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\n", body, flags=re.MULTILINE)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}


def code(text):
    return "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))


JOBS = {k: code(v) for k, v in jobs(VALIDATION).items()}


def needs(job):
    m = re.search(r"^    needs: (.*)$", JOBS[job], re.MULTILINE)
    v = m.group(1).strip()
    return [x.strip() for x in v.strip("[]").split(",")] if v.startswith("[") else [v]


def test_the_heavy_legs_start_from_prep_and_skip_when_nothing_is_heavy():
    for job, out in (("reference-heavy", "reference_heavy_legs"), ("empyrean-heavy", "empyrean_heavy_legs")):
        assert needs(job) == ["prep"], f"{job} must not wait for the reference"
        assert f"if: needs.prep.outputs.{out} != '[]'" in JOBS[job]
        assert f"fromJson(needs.prep.outputs.{out})" in JOBS[job]
        assert f"{out}: ${{{{ steps.schedule-reference.outputs.{out} }}}}" in JOBS["prep"]
    assert "REFERENCE_LEG_SCHEDULE=results/reference-heavy-schedule.json" in JOBS["reference-heavy"]
    heavy = JOBS["empyrean-heavy"]
    assert "PLAN_KIND=heavy" in heavy and "PLAN=results/heavy-plan.json" in heavy and "SCHEDULE=results/schedule-heavy.json" in heavy
    assert "validation_${{ matrix.channel }}_heavy.leg${{ matrix.leg }}.json" in heavy


def test_prep_decouples_and_validates_both_heavy_schedules():
    prep = JOBS["prep"]
    assert "--heavy-schedule results/reference-heavy-schedule.json" in prep
    assert "validate-heavy --heavy-plan results/heavy-plan.json" in prep
    for f in ("heavy.json", "heavy-plan.json", "reference-heavy-schedule.json", "schedule-heavy.json"):
        assert f"empyrean-validation/results/{f}" in prep, f"prep does not upload {f}"


def test_assemble_publishes_the_plan_and_only_assemble_final_publishes_the_reference():
    assert "name: plan\n" in JOBS["assemble"] and "name: prep-plan-and-rust" not in JOBS["assemble"]
    uploads = [j for j, t in JOBS.items() if re.search(r"upload-artifact@v4\n\s+with:\n\s+name: prep-plan-and-rust", t)]
    assert uploads == ["assemble-final"]
    for job in ("empyrean", "external"):
        assert re.search(r"download-artifact@v4\n\s+with:\n\s+name: plan\n", JOBS[job]), f"{job} replays the published plan"
    af = JOBS["assemble-final"]
    assert "validation_rust_heavy_dropped.json" in af and "make assemble-final" in af


def test_assemble_final_waits_for_the_heavy_reference_and_tolerates_none():
    assert set(needs("assemble-final")) >= {"reference-heavy", "assemble"}
    af = JOBS["assemble-final"]
    assert "needs.assemble.result == 'success'" in af
    assert "(needs.reference-heavy.result == 'success' || needs.reference-heavy.result == 'skipped')" in af


def test_reduce_takes_the_heavy_rows_from_the_heavy_legs_and_the_final_reference():
    assert set(needs("reduce")) >= {"assemble-final", "empyrean", "empyrean-heavy", "external"}
    r = JOBS["reduce"]
    assert "needs.assemble-final.result == 'success'" in r
    assert "(needs.empyrean-heavy.result == 'success' || needs.empyrean-heavy.result == 'skipped')" in r
    for flag in ("--heavy-plan results/heavy-plan.json", "--heavy-schedule results/schedule-heavy.json", "--heavy-dir results", "--dropped results/validation_rust_heavy_dropped.json"):
        assert flag in r, f"reduce's channel concat lacks {flag}"
    assert "channel-chunks.py concat-external" in r


def test_external_legs_come_from_the_schedule_with_their_own_timeouts():
    x = JOBS["external"]
    assert "timeout-minutes: ${{ matrix.timeout }}" in x, "an external leg's limit is its own, not a flat budget"
    assert "include: ${{ fromJson(needs.assemble.outputs.external_legs) }}" in x
    assert re.search(r"max-parallel: \d+", x)
    assert 'EXT_LEG="${{ matrix.leg }}"' in x
    assert "name: channel-${{ matrix.tool }}-${{ matrix.leg }}" in x
    assert 'mv "$f" "${f%.json}.leg${{ matrix.leg }}.json"' in x
    assert "make schedule-external" in JOBS["assemble"] and "validate-external" in JOBS["assemble"]


def test_the_tool_inputs_sidecar_travels_wherever_the_plan_artifact_goes():
    """`strip-plan` writes validation_tool_inputs.json beside the plan: the inputs oorb, OrbFit
    and adam-core-rust take, prepared by empyrean. A runner that cannot find it fails, so every
    upload of the plan carries it, and every job that reads the plan downloads the artifact
    whole (by name), never the plan file alone."""
    sidecar = "empyrean-validation/results/validation_tool_inputs.json"
    plan = "empyrean-validation/results/validation_plan.json"
    for artifact in ("plan", "prep-plan-and-rust"):
        uploads = re.findall(
            rf"upload-artifact@v4\n\s+with:\n\s+name: {re.escape(artifact)}\n\s+path: \|\n((?:[ ]+empyrean-validation/results/\S+\n)+)",
            code(VALIDATION),
        )
        assert uploads, artifact
        for block in uploads:
            assert plan in block and sidecar in block, f"the {artifact} upload drops the sidecar"
    # Every consumer downloads those artifacts whole: no `pattern:` or file-named download.
    steps = re.split(r"\n      - ", code(VALIDATION))
    downloads = [st for st in steps if "download-artifact@v4" in st and re.search(r"name: (plan|prep-plan-and-rust)\b", st)]
    assert len(downloads) >= 4, "the plan is downloaded by prep's consumers, the legs and reduce"
    for st in downloads:
        assert "pattern:" not in st and "files:" not in st, st


# Commands that build an engine context in a job: strip-plan (and the make targets that run it),
# merge-external and report-side merges, every channel and external leg.
ENGINE_COMMANDS = ("make plan", "make assemble-final", "make reduce", "strip-plan")


def test_every_job_that_builds_an_engine_context_restores_the_kernel_set():
    """`strip-plan` prepares each tool's input with the engine, so assemble and assemble-final
    need the registered data like the legs and reduce do. A job running an engine command
    without the engine-data step fails at runtime with 'Missing data files'."""
    for name, body in JOBS.items():
        if any(cmd in body for cmd in ENGINE_COMMANDS):
            assert ".github/actions/engine-data" in body or ".github/actions/engine-setup" in body, (
                f"job {name} runs an engine command but never restores the kernel set"
            )


def test_rust_ci_holds_no_token_and_no_kernel_set_and_prep_runs_the_kernel_tests():
    """Owner's rule: only validation.yml's prep and reduce hold `id-token`. rust.yml's per-PR
    `cargo test` runs without the `kernel-tests` feature (no kernels, no token); the kernel tests
    run in prep, which already holds the read-only token and the restored kernel set."""
    rust = (ROOT / ".github" / "workflows" / "rust.yml").read_text()
    rbody = code(rust)
    assert "id-token" not in rbody, "rust.yml must not hold id-token"
    assert "empyrean-data.py" not in rbody and "gcloud" not in rbody and "google-github-actions/auth" not in rbody
    assert "kernel-tests" not in rbody.replace("kernel-tests feature", ""), "rust.yml runs cargo test WITHOUT the feature"
    assert "cargo test --verbose" in rbody
    # It says plainly that kernel tests run in validation runs, not on every PR.
    assert "NOT on every PR" in rust
    prep = jobs(VALIDATION)["prep"]
    pbody = code(prep)
    assert "cargo test --features kernel-tests" in pbody
    step = pbody.split("run: cargo test --features kernel-tests")[0].rsplit("- name:", 1)[1]
    assert 'EMPYREAN_OFFLINE: "1"' in step
    # No permission was added to prep for it: it holds exactly what it held (read + id-token).
    assert pbody.count("id-token: write") == 1
    # The tests run after the kernel set is restored (engine setup) and the harness is built.
    assert pbody.index("Engine setup") < pbody.index("run: cargo test --features kernel-tests")
    # No other job runs the kernel tests, and no job other than prep and reduce holds id-token.
    others = {n: b for n, b in jobs(VALIDATION).items() if n != "prep"}
    assert not any("--features kernel-tests" in code(b) for b in others.values())


def test_a_python_ci_workflow_runs_scripts_tests_and_the_runner_suites():
    py = (ROOT / ".github" / "workflows" / "python-tests.yml").read_text()
    assert 'pytest -q -rs -m "not needs_build" scripts/tests' in py
    # the build-dependent ones run in prep, after the build
    assert "-m needs_build scripts/tests" in VALIDATION
    for tool in ("toolinputs", "orbfit", "oorb", "findorb", "sigmafill", "layup", "kete", "jorbit", "assist"):
        assert tool in py, tool
    # The tool-installed suites run in the external legs and a skip there fails the leg.
    assert "make test-runner TOOL=${{ matrix.tool }}" in VALIDATION


def test_the_mint_workflow_takes_horizons_from_the_suites_own_client_not_the_engines():
    """Every Horizons reference comes from the suite's client, one object per leg; the engine's
    client is never run in the mint (the legs call `plan --sbdb-only`); the assemble job seals the
    job before the all-cache-hits re-plan and fails on any new or changed file."""
    mint = (ROOT / ".github" / "workflows" / "mint-inputs.yml").read_text()
    # The pull steps live in scripts/mint_steps.sh, sourced by the workflow and by the local mint.
    steps = code((ROOT / "scripts" / "mint_steps.sh").read_text())
    body = code(mint) + "\n" + steps
    assert "scripts/horizons_mint.py mint --mint-list" in body
    assert "--only-object" in body
    # The legs fetch SBDB only through the engine: no `plan` without --sbdb-only runs in a leg.
    leg = body[body.index("Mint SBDB"):body.index("Mint Horizons")]
    assert "mint_sbdb " in leg and "--output" not in leg
    assert "--sbdb-only" in steps and "--output" not in steps.split("mint_horizons()")[0]
    # The suite's client runs in the leg, before the shard is uploaded; the assemble job no longer
    # mints Horizons.
    wf = code(mint)
    assert wf.index("mint_horizons ") < wf.index("Upload input shard")
    assem = wf[wf.index("Seal the job from JPL"):]
    assert "horizons_mint.py" not in assem
    # Sealed, then the re-plan, then the before/after comparison of the tree.
    assert wf.index("seal-upstream.sh") < wf.index("Verify the plan builds from the merged tree")
    assert "tree-before.sha" in wf and "tree-after.sha" in wf and "diff " in wf
    # pyerfa is installed from the pinned requirements.
    assert "pip install -r scripts/requirements-mint.txt" in wf
    # Throughput: at most 3 legs at once (Horizons asks for no parallel hammering).
    assert "max-parallel: 3" in wf


def test_the_oorb_leg_builds_the_patched_module_and_never_the_stock_one():
    """OpenOrb runs in process on a pyoorb built from the pinned source with the two-line patch
    (asteroid perturbers on, step 1.0). The leg's setup is the one `make setup-oorb`, which runs
    build_pyoorb.sh and fails by name when the patch does not apply; the tool-build cache is keyed
    on the build script and the patch, so a changed patch rebuilds; the run and the suite use the
    module's own venv, not the ASSIST one. Mutation: restore `findorb|oorb` to the assist case,
    drop the patch from the cache key, or point the Makefile at the ASSIST interpreter."""
    legs = VALIDATION
    assert "findorb) make setup-assist setup-${{ matrix.tool }}" in legs
    assert "findorb|oorb)" not in legs
    assert "runners/{0}/pyoorb_patch.py" in legs and "runners/{0}/build_pyoorb.sh" in legs
    setup = (ROOT / "runners" / "oorb" / "setup.sh").read_text()
    assert 'build_pyoorb.sh" "$BUILD_DIR/oorb"' in setup
    build = (ROOT / "runners" / "oorb" / "build_pyoorb.sh").read_text()
    assert "pyoorb_patch.py" in build and "exit 1" in build and "stock pyoorb is NOT used" in build
    # no path from a failed patch to an install of the stock module
    assert "pip install --quiet --no-build-isolation \"$SRC_COPY\"" in build
    assert "pip install pyoorb" not in build and "pip install --quiet pyoorb" not in build
    make = (ROOT / "Makefile").read_text()
    assert "OORB_PY := $(EMP_VAL_RUNNERS)/oorb/install/venv/bin/python" in make
    assert "@$(OORB_PY) $(EMP_VAL_RUNNERS)/oorb/run_oorb.py" in make
    assert "$(if $(filter oorb,$(TOOL)),$(OORB_PY)" in make
    assert "$(ASSIST_PY) $(EMP_VAL_RUNNERS)/oorb/run_oorb.py" not in make
