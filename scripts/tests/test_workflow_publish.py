"""The publish step of the reduce job, read from the workflow text and RUN.

The first rc.1 publish left GRSS's channel file out of the bucket (its name was
missing from a hand-written copy list) and went out served as application/json,
so a browser showed the source instead of the report. These tests fail on each
way to repeat that:

  * a comparator the run was asked for (EXTERNAL_TOOLS) that a publish loop does
    not copy, in `latest/` or in `archive/`. The loop is executed against a fake
    `gcloud`, with a comparator the workflow has never heard of added to the
    run's list, so a hand-written list cannot pass;
  * a missing post-publish content-type check, one that runs before the copies,
    or one that does not fail the job, by name, unless the public report is
    served as text/html (the check is executed against a fake `curl`).
"""

import os
import pathlib
import re
import stat
import subprocess
import textwrap

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKFLOW = (ROOT / ".github" / "workflows" / "validation.yml").read_text()

BUCKET = "gs://test-bucket"
EMPYREAN_CHANNELS = ["rust", "python", "c", "cli", "core"]


def reduce_job():
    body = WORKFLOW.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\n", body, flags=re.MULTILINE)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}["reduce"]


def steps(job):
    """(name, text) of each step in order; a step runs to the next step or the
    next comment banner."""
    pieces = re.split(r"^      - name: (.*)$", job, flags=re.MULTILINE)
    out = []
    for i in range(1, len(pieces), 2):
        text = re.split(r"^      # ──", pieces[i + 1], flags=re.MULTILINE)[0]
        out.append((pieces[i].strip(), text))
    return out


def step(name_prefix):
    for n, t in steps(reduce_job()):
        if n.startswith(name_prefix):
            return n, t
    raise AssertionError(f"no step named {name_prefix!r} in the reduce job")


def run_block(step_text):
    m = re.search(r"^        run: \|\n((?:          .*\n|\n)+)", step_text, flags=re.MULTILINE)
    assert m, "the step has no run block"
    return textwrap.dedent(m.group(1))


def default_external_tools():
    m = re.search(r"EXTERNAL_TOOLS: \$\{\{ inputs\.external_tools \|\| '([^']+)' \}\}", WORKFLOW)
    assert m, "EXTERNAL_TOOLS default not found"
    return m.group(1).split(",")


def fake_bin(tmp, name, body):
    d = tmp / "bin"
    d.mkdir(exist_ok=True)
    p = d / name
    p.write_text("#!/bin/bash\n" + body)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return d


def test_every_comparator_is_copied_in_both_publish_loops(tmp_path):
    tools = default_external_tools() + ["brand-new-comparator"]
    results = tmp_path / "results"
    results.mkdir()
    for f in ("validation_core_merged.json", "validation_rust_od.json", "validation.json", "od_validation.json",
              "validation_report.html", "validation_report.data.json", "validation_summary.json",
              "validation_rust_dropped.json", "validation_rust_heavy_dropped.json"):
        (results / f).write_text("{}")
    for ch in EMPYREAN_CHANNELS + tools:
        (results / f"validation_{ch}.json").write_text("{}")
    for radar in ("findorb", "grss"):
        (results / f"validation_{radar}_radar.json").write_text("{}")
    log = tmp_path / "gcloud.log"
    bindir = fake_bin(tmp_path, "gcloud", f'echo "$@" >> "{log}"\n')

    _, text = step("Upload to GCS")
    script = run_block(text).replace("${{ env.GCS_BUCKET }}", BUCKET)
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "EXTERNAL_TOOLS": ",".join(tools),
        # Minted before the report was rendered (test_workflow_archive_timestamp.py).
        "ARCHIVE_TIMESTAMP": "20990101_000000",
    }
    r = subprocess.run(["bash", "-e", "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

    copies = log.read_text().splitlines()
    dests = [c.split()[-1] for c in copies if c.startswith("storage cp ")]
    for ch in EMPYREAN_CHANNELS + tools:
        for root in ("latest", "archive"):
            hits = [d for d in dests if d.startswith(f"{BUCKET}/{root}/") and d.endswith(f"/channels/{ch}.json")]
            assert len(hits) == 1, f"{ch} was copied {len(hits)} times under {root}/ (want 1): the publish loop misses it"
    for radar in ("findorb", "grss"):
        assert any(d.endswith(f"/channels/{radar}_radar.json") for d in dests), f"{radar}'s radar pass is not published"
    # GRSS is the comparator the first publish dropped; name it.
    assert "grss" in default_external_tools()


def test_the_publish_loops_are_not_a_hand_written_list():
    _, text = step("Upload to GCS")
    assert "for ch in rust python c cli core assist" not in text, "a literal comparator list is back in a publish loop"
    assert text.count("copy_channels ") >= 2, "both the latest/ and archive/ copies must use the one loop"
    assert "${EXTERNAL_TOOLS}" in text, "the loop must come from the run's EXTERNAL_TOOLS"


def test_the_content_type_check_follows_the_copies_and_gates_on_publishing():
    names = [n for n, _ in steps(reduce_job())]
    up = next(i for i, n in enumerate(names) if n.startswith("Upload to GCS"))
    chk = next((i for i, n in enumerate(names) if n.startswith("Check the published report is served as HTML")), None)
    assert chk is not None, "no post-publish content-type check step"
    assert chk > up, "the content-type check must run after the copies"
    _, text = step("Check the published report is served as HTML")
    assert "if: steps.publish-gate.outputs.publish == 'true'" in text
    assert "https://validation.empyrean-dynamics.com/latest/validation_report.html" in text
    assert "/releases/v${version}/validation_report.html" in text, "the release page is checked too"


def run_check(tmp_path, content_type, status="200", urls=None, body="<html>20990101_000000</html>", written="true", supersede="false",
              correction="2026-12-17", marker="20990101_000000"):
    """Run the post-publish check against a fake curl that answers every URL with `status` and
    `content_type` (headers on `--head`) and `body` (otherwise); `urls` (a list) collects the URLs asked
    for with `--head`."""
    headers = f"HTTP/2 {status}\\r\\n" + (f"Content-Type: {content_type}\\r\\n" if content_type else "") + "\\r\\n"
    asked = tmp_path / "curl-urls.log"
    asked.write_text("")
    bindir = fake_bin(
        tmp_path,
        "curl",
        f'case " $* " in *" --head "*) echo "${{@: -1}}" >> "{asked}"; printf "{headers}";; *) printf \'%s\' "{body}";; esac\n',
    )
    _, text = step("Check the published report is served as HTML")
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "VERSION": "0.11.0", "ARCHIVE_TIMESTAMP": marker,
           "RELEASE_WRITTEN": written, "SUPERSEDE": supersede, "CORRECTION": correction}
    r = subprocess.run(["bash", "-e", "-c", run_block(text)], cwd=tmp_path, env=env, capture_output=True, text=True)
    if urls is not None:
        urls.extend(asked.read_text().split())
    return r


def test_the_check_fetches_the_release_page_and_the_latest_page(tmp_path):
    urls = []
    good = run_check(tmp_path, "text/html; charset=utf-8", urls=urls)
    assert good.returncode == 0, good.stdout + good.stderr
    assert urls == [
        "https://validation.empyrean-dynamics.com/releases/v0.11.0/validation_report.html",
        "https://validation.empyrean-dynamics.com/latest/validation_report.html",
    ]


def test_the_check_fails_by_name_unless_the_report_is_html(tmp_path):
    bad = run_check(tmp_path, "application/json")
    assert bad.returncode != 0, "a report served as application/json must fail the job"
    assert "::error title=Published report is not served as HTML" in bad.stdout
    assert "application/json" in bad.stdout
    none = run_check(tmp_path, None)
    assert none.returncode != 0, "a response with no content-type must fail the job"
    good = run_check(tmp_path, "text/html; charset=utf-8")
    assert good.returncode == 0, good.stdout + good.stderr
    upper = run_check(tmp_path, "TEXT/HTML")
    assert upper.returncode == 0, "the media type is case-insensitive"


def test_the_check_fails_on_a_non_200_even_when_the_type_is_html(tmp_path):
    for status in ("404", "403", "500"):
        r = run_check(tmp_path, "text/html", status=status)
        assert r.returncode != 0, f"status {status} with an HTML body must fail the job"
        assert "::error title=Published report is not served as HTML" in r.stdout


def test_the_check_verifies_the_new_page_by_a_marker_unique_to_this_run(tmp_path):
    """Review E1: an old page served at the URL used to pass. Now it must carry THIS run's timestamp."""
    old = run_check(tmp_path, "text/html", body="<html>the page of an earlier run 20240101_000000</html>")
    assert old.returncode != 0
    assert "::error title=Published page is not this run's" in old.stdout
    assert "/latest/validation_report.html" in old.stdout and "/releases/" in old.stdout
    assert run_check(tmp_path, "text/html").returncode == 0


def test_the_release_page_is_checked_for_the_marker_only_when_this_run_wrote_it(tmp_path):
    # A write-once release published by an earlier run is not this run's page; only latest/ is.
    stale = "<html>no marker here</html>"
    r = run_check(tmp_path, "text/html", body=stale, written="false")
    assert r.returncode != 0 and r.stdout.count("::error title=Published page is not this run's") == 1
    assert "/latest/" in r.stdout.split("::error title=Published page is not this run's")[1]
    assert "marker check is skipped" in r.stdout


def test_a_superseding_page_must_carry_its_correction_line(tmp_path):
    no_line = run_check(tmp_path, "text/html", supersede="true")
    assert no_line.returncode != 0 and "Superseding page lacks its correction line" in no_line.stdout
    ok = run_check(tmp_path, "text/html", supersede="true", body="<html>20990101_000000 Corrected 2026-12-17</html>")
    assert ok.returncode == 0, ok.stdout + ok.stderr
    wrong_date = run_check(tmp_path, "text/html", supersede="true", body="<html>20990101_000000 Corrected 2026-01-01</html>")
    assert wrong_date.returncode != 0


# ── The write-once per-release report ───────────────────────────────────────


def run_release(tmp_path, existing, predict=True, fits=True, ls_error=None, page_text="x"):
    """Run the per-release step (scripts/publish-release.sh, exactly as the workflow calls it)
    against a fake gcloud whose bucket already holds the objects in `existing` (gs:// URLs).
    Returns (result, copies). The supersede cases are in test_publish_release.py."""
    results = tmp_path / "results"
    results.mkdir(exist_ok=True)
    for f in ("validation_report.data.json",):
        (results / f).write_text("x")
    (results / "validation_report.html").write_text(page_text)
    if predict:
        (results / "validation_report.predict.json").write_text("x")
    if fits:
        (results / "validation_report.fits.json").write_text("x")
    log = tmp_path / "gcloud.log"
    log.write_text("")
    held = " ".join(sorted(existing))
    ls_fail = (
        f'echo "{ls_error}" >&2; exit 1' if ls_error else 'echo "ERROR: One or more URLs matched no objects." >&2; exit 1'
    )
    body = f"""
echo "$@" >> "{log}"
if [ "$1 $2" = "storage ls" ]; then
  for h in {held}; do [ "$h" = "$3" ] && {{ echo "$3"; exit 0; }}; done
  {ls_fail}
fi
exit 0
"""
    bindir = fake_bin(tmp_path, "gcloud", body)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "GCS_BUCKET": BUCKET, "VERSION": "0.11.0",
           "RESULTS": str(results), "SUPERSEDE": "false"}
    r = subprocess.run(["bash", str(ROOT / "scripts" / "publish-release.sh")], cwd=tmp_path, env=env, capture_output=True, text=True)
    copies = [ln for ln in log.read_text().splitlines() if ln.startswith("storage cp ")]
    return r, copies


REL = f"{BUCKET}/releases/v0.11.0"


def test_the_release_report_is_published_once_with_its_sidecars(tmp_path):
    r, copies = run_release(tmp_path, existing=set())
    assert r.returncode == 0, r.stdout + r.stderr
    dests = [c.split()[-1] for c in copies]
    assert sorted(dests) == sorted(
        [
            f"{REL}/validation_report.html",
            f"{REL}/validation_report.data.json",
            f"{REL}/validation_report.predict.json",
            f"{REL}/validation_report.fits.json",
        ]
    )
    assert all("--no-clobber" in c for c in copies), "no copy may replace an object"
    assert dests[-1] == f"{REL}/validation_report.html", "the page is copied last: it is the existence marker"


def test_the_release_report_skips_the_whole_set_when_it_exists(tmp_path):
    r, copies = run_release(tmp_path, existing={f"{REL}/validation_report.html"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert copies == [], "an existing release report must never be touched"
    assert "::notice" in r.stdout and "write-once" in r.stdout


def test_the_release_report_without_a_predict_sidecar_copies_the_others(tmp_path):
    r, copies = run_release(tmp_path, existing=set(), predict=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(copies) == 3 and not any("predict" in c for c in copies)


def test_the_release_report_without_a_fits_sidecar_copies_the_others(tmp_path):
    r, copies = run_release(tmp_path, existing=set(), fits=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(copies) == 3 and not any("fits" in c for c in copies)


def test_a_page_that_names_a_file_this_run_did_not_write_is_not_published(tmp_path):
    for name in ("validation_report.fits.json", "validation_report.predict.json"):
        kind = "fits" if "fits" in name else "predict"
        (tmp_path / kind).mkdir()
        r, copies = run_release(
            tmp_path / kind, existing=set(), fits=kind != "fits", predict=kind != "predict",
            page_text=f"<script>fetch('{name}')</script>",
        )
        assert r.returncode == 1 and "::error title=page_names_missing_sidecar::" in r.stderr, r.stderr
        assert copies == [] and name in r.stderr


def test_the_release_report_fails_when_the_bucket_cannot_be_asked(tmp_path):
    r, copies = run_release(tmp_path, existing=set(), ls_error="ERROR: 403 permission denied")
    assert r.returncode != 0 and copies == [], "an unreadable bucket is a stop, not a guess that the page is absent"


def test_the_release_report_follows_the_copies_and_leaves_latest_and_archive_alone():
    names = [n for n, _ in steps(reduce_job())]
    up = next(i for i, n in enumerate(names) if n.startswith("Upload to GCS"))
    rel = next(i for i, n in enumerate(names) if n.startswith("Publish the per-release report"))
    chk = next(i for i, n in enumerate(names) if n.startswith("Check the published report is served as HTML"))
    assert up < rel < chk, "the release copy sits between the dashboard copies and the served-as-HTML check"
    _, text = step("Publish the per-release report")
    assert "if: steps.publish-gate.outputs.publish == 'true'" in text, "the existing publish gate (main, full catalog, not act)"
    script = (ROOT / "scripts" / "publish-release.sh").read_text()
    assert "latest/" not in script.replace("# ", "") and "archive/" not in script.split("set -euo pipefail", 1)[1].replace("superseded", "")
