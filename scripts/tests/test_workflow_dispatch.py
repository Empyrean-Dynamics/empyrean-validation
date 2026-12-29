"""Dispatch inputs are data, never code, in the workflows (engineering review E2, E1).

prep and reduce hold `id-token: write`; mint-inputs holds it for every job. A `workflow_dispatch`
input that reached a shell or a make recursive variable would be code with a token. Read from the
workflow text (no YAML dependency), these tests fail on each way to let one through:

  * an input interpolated into a `run:` block (`${{ inputs.x }}` in a script);
  * a job that runs make before `validate_dispatch.py inputs` has run;
  * a validation step that is not the first one after the checkout;
  * a supersede input that is not wired through the one decision step.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
VALIDATION = (WORKFLOWS / "validation.yml").read_text()
MINT = (WORKFLOWS / "mint-inputs.yml").read_text()

VALIDATE = "scripts/validate_dispatch.py inputs"


def jobs(text):
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\n", body, flags=re.MULTILINE)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}


def steps(job):
    pieces = re.split(r"^      - ", job, flags=re.MULTILINE)
    return ["      - " + p for p in pieces[1:]]


def strip_comments(text):
    return "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))


def run_blocks(text):
    """Every `run:` body of a workflow (one-line or block)."""
    out = []
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"^(\s+)run: (.*)$", ln)
        if not m:
            continue
        indent, rest = len(m.group(1)), m.group(2)
        if rest.strip() in ("|", ">", "|-", ">-"):
            body = []
            for nxt in lines[i + 1 :]:
                if nxt.strip() == "" or len(nxt) - len(nxt.lstrip()) > indent:
                    body.append(nxt)
                else:
                    break
            out.append("\n".join(body))
        else:
            out.append(rest)
    return out


def test_no_input_is_interpolated_into_a_run_block():
    for name, text in (("validation.yml", VALIDATION), ("mint-inputs.yml", MINT)):
        for block in run_blocks(strip_comments(text)):
            for bad in ("${{ inputs.", "${{ github.event.inputs", "${{inputs."):
                assert bad not in block, f"{name}: an input is interpolated into a run block: {block[:160]!r}"


def test_inputs_reach_jobs_only_as_env_values():
    for name, text in (("validation.yml", VALIDATION), ("mint-inputs.yml", MINT)):
        for ln in strip_comments(text).splitlines():
            if "inputs." not in ln or "${{" not in ln:
                continue
            if re.search(r"inputs\.(role|skip-build|dataset|gh-pat|python-version|workload-identity-provider|service-account)\b", ln):
                continue  # a composite action's own inputs, set by this repo's workflows
            if re.match(r"^\s+if: inputs\.upload\s*$", ln) or ln.strip() == "- if: inputs.upload":
                continue
            assert re.match(r"^\s+[A-Z][A-Z_]*: \$\{\{ inputs\.[a-z_]+( \|\| '[^']*')? \}\}\s*$", ln), (
                f"{name}: an input is used somewhere other than an env value: {ln.strip()!r}"
            )


def first_make_step(job_steps):
    for i, s in enumerate(job_steps):
        if any(re.search(r"\bmake\b", b) for b in run_blocks(strip_comments(s))):
            return i
    return None


def test_every_job_that_runs_make_validates_the_inputs_before_it_and_first_after_the_checkout():
    for name, text in (("validation.yml", VALIDATION), ("mint-inputs.yml", MINT)):
        checked = 0
        for job, body in jobs(text).items():
            ss = steps(body)
            mk = first_make_step(ss)
            has_checkout = any("actions/checkout@" in s for s in ss)
            if mk is None and not has_checkout:
                continue
            checkout = next(i for i, s in enumerate(ss) if "actions/checkout@" in s)
            v = next((i for i, s in enumerate(ss) if VALIDATE in s), None)
            assert v is not None, f"{name}: job {job} never validates the dispatch inputs"
            # Right after the checkout, or right after the upstream seal that follows it (the seal
            # takes no input and the repo's seal tests require it to come first).
            sealed_first = checkout + 1 < len(ss) and "./scripts/seal-upstream.sh" in ss[checkout + 1]
            assert v == checkout + (2 if sealed_first else 1), (
                f"{name}: job {job}: validation is not the first step after the checkout"
                + (" and its seal" if sealed_first else "")
            )
            if mk is not None:
                assert v < mk, f"{name}: job {job} runs make before it validates the inputs"
            checked += 1
        assert checked >= 3, f"{name}: too few jobs checked ({checked}); the parse found nothing"


def test_the_validation_step_runs_no_make_and_takes_the_supersede_input_through_env():
    for text in (VALIDATION, MINT):
        for body in jobs(text).values():
            for s in steps(body):
                if VALIDATE in s:
                    assert not any("make" in b for b in run_blocks(strip_comments(s)))
    assert "SUPERSEDE_RELEASE: ${{ inputs.supersede_release }}" in VALIDATION


def test_the_supersede_inputs_exist_and_the_decision_step_precedes_the_render_and_the_publish():
    assert re.search(r"^      supersede_release:\n", VALIDATION, flags=re.M)
    assert re.search(r"^      errata:\n", VALIDATION, flags=re.M)
    reduce_steps = steps(jobs(VALIDATION)["reduce"])
    names = [re.search(r"name: (.*)", s).group(1) if re.search(r"name: (.*)", s) else "" for s in reduce_steps]

    def at(prefix):
        return next(i for i, n in enumerate(names) if n.startswith(prefix))

    gate, sup, ts = at("Decide whether this run may publish"), at("Decide the one-time supersede"), at("Mint the archive timestamp")
    render, up, rel, chk = at("Merge + report"), at("Upload to GCS"), at("Publish the per-release report"), at("Check the published report")
    assert gate < sup < ts < render < up < rel < chk
    sup_step = reduce_steps[sup]
    assert "PUBLISH: ${{ steps.publish-gate.outputs.publish }}" in sup_step, "the gate's verdict must reach the decision"
    assert "ERRATA: ${{ inputs.errata }}" in sup_step and "SUPERSEDE_RELEASE: ${{ inputs.supersede_release }}" in sup_step
    assert "validate_dispatch.py supersede" in sup_step
    # The errata never sits in the workflow-level env, where every make would import it.
    top = VALIDATION.split("\njobs:\n", 1)[0]
    assert "ERRATA" not in strip_comments(top).split("env:\n", 1)[1]


def test_the_release_publish_and_the_page_check_follow_the_decision():
    reduce_steps = "\n".join(steps(jobs(VALIDATION)["reduce"]))
    assert "./scripts/publish-release.sh" in reduce_steps
    assert "SUPERSEDE: ${{ steps.supersede.outputs.supersede }}" in reduce_steps
    assert 'marker="${ARCHIVE_TIMESTAMP:?' in reduce_steps, "the page check must look for this run's unique marker"
    assert "Corrected ${CORRECTION}" in reduce_steps, "a superseding page must carry its correction line"
    # The old inline write-once copy is gone: nothing but the script writes releases/.
    assert "gcloud storage cp --no-clobber results/validation_report.html" not in reduce_steps
