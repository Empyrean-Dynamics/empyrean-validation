"""A validation inputs snapshot is minted by hand, once, by one workflow, and by nothing else.

Owner ruling 2026-12-21: "Mint should pull the obs and state vectors, ephemeris, whatever we need
including the solution range. And then we should only mint manually." These tests read the workflow
and Makefile text (no YAML dependency) and fail on each way a second path could appear:

  * a trigger on mint-inputs.yml other than `workflow_dispatch` (a schedule, a push, a pull request,
    a workflow_run, a repository_dispatch, a workflow_call);
  * any other workflow that calls mint-inputs.yml as a reusable workflow;
  * any other workflow, action, Makefile target or script that uploads to the snapshot prefix, writes
    a pin, or reaches the MPC or JPL for the snapshot (`scripts/inputs.py upload`,
    `gs://empyrean-validation/inputs`, a second `mint*` Makefile target). The one local exception is
    `make mint-inputs` / scripts/mint_local.sh: it writes a local manifest (`workflow_run: local`) and
    can never upload; scripts/tests/test_mint_local_never_uploads.py proves that;
  * the `mpc` job gaining a cloud identity (`id-token`), or the assemble job proceeding without it.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
WF = ROOT / ".github" / "workflows"
ACTIONS = ROOT / ".github" / "actions"
MINT = (WF / "mint-inputs.yml").read_text()

# The only files allowed to hold the upload machinery: the tool that defines it, its tests, the
# manual workflow, and this file.
UPLOAD_OWNERS = {"scripts/inputs.py", ".github/workflows/mint-inputs.yml"}
# The local mint may write a local manifest and nothing else of the three patterns below.
LOCAL_MANIFEST_ONLY = {"scripts/mint_local.sh"}
TEST_DIR = "scripts/tests/"


def top_level_block(text, key):
    """The lines of a top-level `key:` block (until the next top-level key), comments dropped."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if re.match(rf"^{key}:", ln))
    out = []
    for ln in lines[start + 1 :]:
        if ln and not ln.startswith((" ", "#")):
            break
        out.append(ln)
    return [ln for ln in out if ln.strip() and not ln.lstrip().startswith("#")]


def triggers(text):
    """The workflow's trigger names: the 2-space keys under `on:`, or the one-line forms."""
    head = next(ln for ln in text.splitlines() if re.match(r"^on:", ln))
    inline = head[len("on:") :].strip()
    if inline:
        return set(re.findall(r"[a-z_]+", inline.strip("[]{} ")))
    return {m.group(1) for ln in top_level_block(text, "on") if (m := re.match(r"^  ([a-z_]+):", ln))}


def non_comment_lines(text):
    return [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]


def all_text_files():
    files = [*WF.glob("*.yml"), *ACTIONS.rglob("*.yml"), ROOT / "Makefile"]
    files += sorted((ROOT / "scripts").glob("*"))
    files += sorted((ROOT / "runners").glob("*/setup.sh"))
    return [p for p in files if p.is_file() and p.suffix in (".yml", ".py", ".sh", "") ]


def rel(p):
    return str(p.relative_to(ROOT))


def test_the_mint_workflow_has_workflow_dispatch_as_its_only_trigger():
    assert triggers(MINT) == {"workflow_dispatch"}, triggers(MINT)


def test_the_trigger_reader_sees_every_other_trigger():
    """Prove the reader above can fail: each way to add a trigger changes what it reports."""
    for extra in ("schedule:\n    - cron: '0 6 * * 1'", "push:\n    branches: [main]", "pull_request:", "workflow_run:", "repository_dispatch:", "workflow_call:"):
        text = MINT.replace("on:\n  workflow_dispatch:", f"on:\n  {extra}\n  workflow_dispatch:", 1)
        assert text != MINT
        assert triggers(text) != {"workflow_dispatch"}, extra
    assert triggers("on: [push, workflow_dispatch]\n") == {"push", "workflow_dispatch"}


def test_no_other_workflow_calls_the_mint_workflow():
    for p in WF.glob("*.yml"):
        if p.name == "mint-inputs.yml":
            continue
        offending = [ln for ln in non_comment_lines(p.read_text()) if "mint-inputs.yml" in ln]
        assert not offending, f"{p.name} references mint-inputs.yml: {offending}"


def test_nothing_but_the_mint_workflow_uploads_to_the_snapshot_prefix():
    patterns = [
        re.compile(r"inputs\.py\s+(?:\S+\s+)*upload\b"),
        re.compile(r"empyrean-validation/inputs"),
        re.compile(r"inputs\.py\s+(?:\S+\s+)*(?:manifest|pin)\b"),
    ]
    offenders = []
    for p in all_text_files():
        r = rel(p)
        if r in UPLOAD_OWNERS or r.startswith(TEST_DIR):
            continue
        active = patterns[:2] if r in LOCAL_MANIFEST_ONLY else patterns
        for ln in non_comment_lines(p.read_text()):
            if any(pat.search(ln) for pat in active):
                offenders.append(f"{r}: {ln.strip()[:100]}")
    assert not offenders, "a second way to write a snapshot:\n  " + "\n  ".join(offenders)


def test_the_makefile_has_one_mint_target_and_it_is_the_local_one():
    targets = re.findall(r"^([A-Za-z0-9_.-]*mint[A-Za-z0-9_.-]*)\s*:(?!=)", (ROOT / "Makefile").read_text(), flags=re.M)
    assert targets == ["mint-inputs"], f"a Makefile target can mint: {targets}"
    recipe = re.search(r"^mint-inputs:[^\n]*\n((?:\t[^\n]*\n)+)", (ROOT / "Makefile").read_text(), flags=re.M).group(1)
    assert "scripts/mint_local.sh" in recipe and "upload" not in recipe


def test_the_snapshot_upload_runs_once_and_only_when_the_dispatch_asked_for_it():
    runs = [ln for ln in non_comment_lines(MINT) if re.search(r"inputs\.py\s+upload", ln)]
    assert len(runs) == 1, runs
    i = MINT.index("inputs.py upload")
    step_head = MINT[MINT.rindex("      - name:", 0, i) : i]
    assert "if: inputs.upload" in step_head


def job_text(name):
    body = MINT.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\n", body, flags=re.MULTILINE)
    jobs = {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}
    return jobs[name]


def test_the_mpc_job_holds_no_cloud_identity_and_no_secret():
    job = job_text("mpc")
    perms = re.search(r"^    permissions:\n((?:      .*\n)+)", job, flags=re.M)
    assert perms, "the mpc job must state its permissions (the workflow-level id-token grant is withdrawn)"
    granted = {m.group(1): m.group(2) for ln in perms.group(1).splitlines() if (m := re.match(r"\s+([a-z-]+): (\w+)", ln))}
    assert granted == {"contents": "read"}, granted
    code = "\n".join(non_comment_lines(job))
    assert "secrets." not in code and "google-github-actions" not in code and "gcloud" not in code
    assert ". scripts/mint_steps.sh" in code and "mint_mpc " in code


def test_assemble_waits_for_the_mpc_job_and_refuses_to_upload_without_it():
    job = job_text("assemble")
    assert re.search(r"needs: \[prep, mint, mpc\]", job)
    gate = job.split("      - name: Require every mint leg", 1)[1].split("      - name:", 1)[0]
    assert "needs.mpc.result != 'success'" in gate
    assert "name: inputs-mpc" in job and "mpc_mint.py check-tree" in job


def test_the_psvs_are_the_mpc_pull_and_never_the_pinned_snapshot():
    job = job_text("assemble")
    assert 'cp "$GITHUB_WORKSPACE/mpc-in/psv/"*.psv' in job
    assert 'cp "$RUNNER_TEMP/psv-src/psv/' not in job, "the pinned snapshot's PSVs must not be carried forward"
    assert "set of record, unchanged" not in MINT


def test_only_prep_and_assemble_hold_a_cloud_identity():
    """The legs that query JPL and the MPC hold `contents: read` and nothing else, as in validation.yml."""
    top = "\n".join(top_level_block(MINT, "permissions"))
    assert "id-token" not in top, "the workflow-level grant must stay read-only"
    holders = set()
    for name in ("prep", "mint", "mpc", "assemble"):
        if "id-token: write" in job_text(name):
            holders.add(name)
    assert holders == {"prep", "assemble"}, holders
