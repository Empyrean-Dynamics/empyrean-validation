"""The local mint (`make mint-inputs`) shares the workflow's pull and conversion and can never upload.

Owner ruling 2026-12-22: the developer's local copy of the mint stays, writes a snapshot-shaped tree
to a local folder, uses the same code path as the manual workflow for the pull and the conversion,
and has no way to upload: no upload call on its path, the upload needs the workflow's identity, and
a test fails if the local path can reach `inputs.py upload` or any bucket write. Snapshots of record
come only from the manually dispatched workflow (scripts/tests/test_mint_manual_only.py).

Mutations (each makes a test below fail; restored from a copy afterwards): add
`python3 scripts/inputs.py upload ...` or `gcloud storage cp` to scripts/mint_local.sh or
scripts/mint_steps.sh, or to the Makefile recipe; drop the GITHUB_ACTIONS refusal; make the
workflow stop sourcing scripts/mint_steps.sh.
"""

import os
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOCAL = ROOT / "scripts" / "mint_local.sh"
STEPS = ROOT / "scripts" / "mint_steps.sh"
MAKEFILE = (ROOT / "Makefile").read_text()
WORKFLOW = (ROOT / ".github" / "workflows" / "mint-inputs.yml").read_text()

# Anything that can write to a bucket or use the CI identity. Plain words in prose are not matched:
# the patterns are the calls and the names.
FORBIDDEN = [
    re.compile(r"inputs\.py\s+(?:\S+\s+)*(?:upload|pin)\b"),
    re.compile(r"\bgcloud\b"),
    re.compile(r"\bgsutil\b"),
    re.compile(r"gs://"),
    re.compile(r"INPUTS_GCLOUD_BIN"),
    re.compile(r"google-github-actions"),
    re.compile(r"empyrean-validation/inputs"),
    re.compile(r"id-token"),
    re.compile(r"workload_identity|service_account|empyrean-ci@"),
]
# The only `inputs.py` subcommands the local path may run: local files, no bucket.
LOCAL_INPUTS_SUBCOMMANDS = {"merge", "manifest", "summary"}
# The only scripts the local path may run.
LOCAL_PYTHON_SCRIPTS = {"scripts/inputs.py", "scripts/mpc_mint.py", "scripts/horizons_mint.py"}


def code_lines(text):
    return [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def mint_recipe():
    m = re.search(r"^mint-inputs:[^\n]*\n((?:\t[^\n]*\n)+)", MAKEFILE, flags=re.M)
    assert m, "the Makefile has no mint-inputs recipe"
    return m.group(1)


def offenders(text):
    return [ln.strip() for ln in code_lines(text) if any(p.search(ln) for p in FORBIDDEN)]


def test_nothing_on_the_local_path_can_reach_an_upload_or_a_bucket():
    recipe = mint_recipe()
    for label, text in (("Makefile recipe", recipe), ("scripts/mint_local.sh", LOCAL.read_text()), ("scripts/mint_steps.sh", STEPS.read_text())):
        assert not offenders(text), f"{label} can reach an upload or a bucket: {offenders(text)}"
    # The clients it runs reach JPL and the MPC for reading; neither names a bucket or a cloud tool.
    for client in ("scripts/mpc_mint.py", "scripts/horizons_mint.py"):
        assert not offenders((ROOT / client).read_text()), client


def test_the_forbidden_patterns_can_fail():
    """The reader above is not vacuous: each way to reach a bucket is seen."""
    for bad in (
        "python3 scripts/inputs.py upload --tree t --yes",
        "python3 scripts/inputs.py pin --manifest m --out o",
        "gcloud storage cp a gs://empyrean-validation/inputs/x",
        "gsutil cp a b",
        "INPUTS_GCLOUD_BIN=x python3 scripts/inputs.py manifest",
        "uses: google-github-actions/auth@v2",
        "id-token: write",
    ):
        assert offenders(bad), bad
    assert not offenders("python3 scripts/inputs.py manifest --tree t --provenance p\n# gcloud storage cp is only a comment")


def test_the_local_script_runs_only_the_sanctioned_scripts_and_subcommands():
    text = "\n".join(code_lines(LOCAL.read_text()))
    ran = set(re.findall(r"python3\s+(?:-I\s+)?(scripts/[A-Za-z0-9_.-]+\.py)", text))
    assert ran <= LOCAL_PYTHON_SCRIPTS, ran - LOCAL_PYTHON_SCRIPTS
    subs = set(re.findall(r"inputs\.py\s+([a-z-]+)", text))
    assert subs == LOCAL_INPUTS_SUBCOMMANDS, subs
    sourced = re.findall(r"^\s*\.\s+\"?\$root/(scripts/[A-Za-z0-9_.-]+)\"?", text, flags=re.M)
    assert sourced == ["scripts/mint_steps.sh"], sourced
    steps = "\n".join(code_lines(STEPS.read_text()))
    assert "inputs.py" not in steps, "the shared steps file must not touch the snapshot tool at all"
    assert set(re.findall(r"python3\s+(?:-I\s+)?(scripts/[A-Za-z0-9_.-]+\.py)", steps)) <= {"scripts/horizons_mint.py", "scripts/mpc_mint.py"}


def test_the_makefile_target_is_the_local_script_and_nothing_else():
    lines = [ln.strip() for ln in mint_recipe().splitlines()]
    assert len(lines) == 1 and "scripts/mint_local.sh" in lines[0], lines
    assert len(re.findall(r"^[A-Za-z0-9_.-]*mint[A-Za-z0-9_.-]*\s*:(?!=)", MAKEFILE, flags=re.M)) == 1


def test_the_workflow_and_the_local_mint_share_one_pull_and_conversion():
    """Both source scripts/mint_steps.sh and call its three functions; neither keeps its own copy
    of the pull. Mutation: inline the harness `plan --sbdb-only` or `mpc_mint.py pull` back into
    the workflow and this fails."""
    body = "\n".join(code_lines(WORKFLOW))
    assert body.count(". scripts/mint_steps.sh") == 3, "the SBDB step, the Horizons step and the MPC step"
    for fn in ("mint_sbdb ", "mint_horizons ", "mint_mpc "):
        assert fn in body, fn
        assert fn in LOCAL.read_text(), fn
    for own_copy in ("--sbdb-only", "horizons_mint.py mint", "mpc_mint.py pull"):
        assert own_copy not in body, f"the workflow keeps its own copy of the pull: {own_copy}"
        assert own_copy in STEPS.read_text(), own_copy


def run_local(args, env_extra):
    env = {k: v for k, v in os.environ.items() if k not in ("GITHUB_ACTIONS",)}
    env.update(env_extra)
    return subprocess.run(["bash", str(LOCAL), *args], capture_output=True, text=True, env=env, timeout=60)


def test_the_local_script_refuses_to_run_in_github_actions(tmp_path):
    r = run_local([str(tmp_path / "out")], {"GITHUB_ACTIONS": "true"})
    assert r.returncode != 0 and "does not run in GitHub Actions" in r.stderr, (r.returncode, r.stderr)
    assert not (tmp_path / "out").exists()


def test_the_local_script_needs_a_folder_and_never_overwrites_one(tmp_path):
    r = run_local([], {})
    assert r.returncode == 2 and "usage" in r.stderr, (r.returncode, r.stderr)
    full = tmp_path / "full"
    full.mkdir()
    (full / "keep").write_text("x")
    fake = tmp_path / "harness"
    fake.write_text("#!/bin/sh\nexit 99\n")
    fake.chmod(0o755)
    r = run_local([str(full)], {"MINT_HARNESS": str(fake)})
    assert r.returncode != 0 and "never overwrites" in r.stderr, (r.returncode, r.stderr)
    assert (full / "keep").read_text() == "x"


def test_a_run_with_a_recording_cloud_tool_records_no_call(tmp_path):
    """Run the script against a harness that stops it at the first query, with a recorder in place
    of every cloud tool on PATH: the recorder is never called."""
    rec = tmp_path / "calls.txt"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("gcloud", "gsutil"):
        t = bin_dir / tool
        t.write_text(f'#!/bin/sh\necho "{tool} $@" >> {rec}\nexit 1\n')
        t.chmod(0o755)
    harness = tmp_path / "harness"
    harness.write_text("#!/bin/sh\nexit 3\n")
    harness.chmod(0o755)
    r = run_local(
        [str(tmp_path / "out")],
        {
            "MINT_HARNESS": str(harness),
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "INPUTS_GCLOUD_BIN": str(bin_dir / "gcloud"),
        },
    )
    assert r.returncode != 0
    assert not rec.exists(), rec.read_text()
