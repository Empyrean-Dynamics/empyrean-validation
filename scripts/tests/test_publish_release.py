"""The per-release publish and its one-time supersede, run against a fake gcloud (review E1).

`scripts/publish-release.sh` is executed for real; only `gcloud` is replaced by a stand-in that keeps
a bucket in a temp directory (`storage ls`, `storage cp [--no-clobber]`). Every case the owner's ruling
names is run, and each refusal is asserted by name AND by what it left in the bucket: nothing changed.
"""

import os
import pathlib
import stat
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "publish-release.sh"
BUCKET = "gs://test-bucket"
REL = "releases/v0.11.0"

FAKE_GCLOUD = r'''#!/usr/bin/env python3
import os, pathlib, shutil, sys
root = pathlib.Path(os.environ["FAKE_BUCKET"])
args = sys.argv[1:]
assert args[0] == "storage", args
cmd, rest = args[1], args[2:]
def local(url):
    assert url.startswith("gs://"), url
    return root / url[len("gs://"):]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(" ".join(args) + "\n")
if os.environ.get("FAKE_LS_ERROR") and cmd == "ls":
    print("ERROR: 403 permission denied", file=sys.stderr); sys.exit(1)
if cmd == "ls":
    url = rest[0]
    p = local(url)
    if url.endswith("/"):
        if not p.is_dir():
            print("ERROR: One or more URLs matched no objects.", file=sys.stderr); sys.exit(1)
        for c in sorted(p.iterdir()):
            print(f"gs://{c.relative_to(root)}" + ("/" if c.is_dir() else ""))
        sys.exit(0)
    if p.is_file():
        print(url); sys.exit(0)
    print("ERROR: One or more URLs matched no objects.", file=sys.stderr); sys.exit(1)
if cmd == "cp":
    no_clobber = "--no-clobber" in rest
    srcs = [a for a in rest if not a.startswith("--")]
    src, dst = srcs
    s = local(src) if src.startswith("gs://") else pathlib.Path(src)
    d = local(dst)
    if d.exists() and no_clobber:
        sys.exit(0)
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(s, d)
    sys.exit(0)
sys.exit(2)
'''


@pytest.fixture
def world(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    g = bin_ / "gcloud"
    g.write_text(FAKE_GCLOUD)
    g.chmod(g.stat().st_mode | stat.S_IEXEC)
    results = tmp_path / "results"
    results.mkdir()
    for name in (
        "validation_report.html",
        "validation_report.data.json",
        "validation_report.predict.json",
        "validation_report.fits.json",
    ):
        (results / name).write_text(f"NEW {name}")
    bucket = tmp_path / "bucket"
    (bucket / "test-bucket").mkdir(parents=True)
    log = tmp_path / "gcloud.log"
    out = tmp_path / "gh-output"

    class W:
        pass

    w = W()
    w.tmp, w.results, w.bucket, w.log, w.out, w.bin = tmp_path, results, bucket, log, out, bin_

    def put(rel, text):
        p = bucket / "test-bucket" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def get(rel):
        p = bucket / "test-bucket" / rel
        return p.read_text() if p.is_file() else None

    def run(supersede="false", date="", extra=None):
        env = {
            **os.environ,
            "PATH": f"{bin_}:{os.environ['PATH']}",
            "FAKE_BUCKET": str(bucket),
            "FAKE_LOG": str(log),
            "GCS_BUCKET": BUCKET,
            "VERSION": "0.11.0",
            "RESULTS": str(results),
            "SUPERSEDE": supersede,
            "SUPERSEDE_DATE": date,
            "GITHUB_OUTPUT": str(out),
            **(extra or {}),
        }
        return subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)

    w.put, w.get, w.run = put, get, run
    w.written = lambda: out.read_text().strip().splitlines()[-1] if out.exists() else None
    return w


def old_release(w):
    w.put(f"{REL}/validation_report.html", "OLD page")
    w.put(f"{REL}/validation_report.data.json", "OLD data")
    w.put(f"{REL}/validation_report.predict.json", "OLD predict")
    w.put(f"{REL}/validation_report.fits.json", "OLD fits")


def test_a_first_publish_writes_the_release_once(world):
    r = world.run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert world.get(f"{REL}/validation_report.html") == "NEW validation_report.html"
    assert world.written() == "release_written=true"


def test_a_normal_rerun_never_touches_a_published_release(world):
    old_release(world)
    r = world.run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert "write-once" in r.stdout
    assert world.get(f"{REL}/validation_report.html") == "OLD page"
    assert world.written() == "release_written=false"
    assert "storage cp" not in world.log.read_text()


def test_an_unreadable_bucket_is_a_stop_not_a_guess(world):
    r = world.run(extra={"FAKE_LS_ERROR": "1"})
    assert r.returncode != 0
    assert world.get(f"{REL}/validation_report.html") is None


def test_the_supersede_archives_the_old_page_and_writes_the_new_one(world):
    old_release(world)
    r = world.run("true", "2026-12-17")
    assert r.returncode == 0, r.stdout + r.stderr
    arc = f"{REL}/superseded-2026-12-17"
    # The old page is archived, whole, and never deleted.
    assert world.get(f"{arc}/validation_report.html") == "OLD page"
    assert world.get(f"{arc}/validation_report.data.json") == "OLD data"
    assert world.get(f"{arc}/validation_report.predict.json") == "OLD predict"
    assert world.get(f"{arc}/validation_report.fits.json") == "OLD fits"
    # The release now serves the new page.
    assert world.get(f"{REL}/validation_report.html") == "NEW validation_report.html"
    assert world.get(f"{REL}/validation_report.data.json") == "NEW validation_report.data.json"
    assert world.get(f"{REL}/validation_report.fits.json") == "NEW validation_report.fits.json"
    assert world.written() == "release_written=true"
    # Nothing was ever deleted (the fake has no rm; the log has no `rm`).
    assert " rm " not in world.log.read_text()


def test_the_supersede_copies_every_archive_before_it_writes_the_new_page(world):
    old_release(world)
    world.run("true", "2026-12-17")
    cps = [ln for ln in world.log.read_text().splitlines() if ln.startswith("storage cp")]
    first_overwrite = next(i for i, ln in enumerate(cps) if "--no-clobber" not in ln)
    assert all(f"/superseded-2026-12-17/" in ln for ln in cps[:first_overwrite]) and first_overwrite >= 3


def test_a_second_supersede_the_same_day_is_refused_and_changes_nothing(world):
    old_release(world)
    assert world.run("true", "2026-12-17").returncode == 0
    arc_before = world.get(f"{REL}/superseded-2026-12-17/validation_report.html")
    (world.results / "validation_report.html").write_text("THIRD page")
    r = world.run("true", "2026-12-17")
    assert r.returncode == 1 and "::error title=supersede_already_archived::" in r.stderr
    assert world.get(f"{REL}/superseded-2026-12-17/validation_report.html") == arc_before == "OLD page"
    assert world.get(f"{REL}/validation_report.html") == "NEW validation_report.html"


def test_a_later_day_supersede_does_not_archive_the_earlier_archive_into_itself(world):
    old_release(world)
    world.run("true", "2026-12-17")
    (world.results / "validation_report.html").write_text("THIRD page")
    r = world.run("true", "2026-12-18")
    assert r.returncode == 0, r.stdout + r.stderr
    assert world.get(f"{REL}/superseded-2026-12-18/validation_report.html") == "NEW validation_report.html"
    # The directory of the first archive is not copied into the second (only top-level files are).
    assert world.get(f"{REL}/superseded-2026-12-18/superseded-2026-12-17/validation_report.html") is None
    assert world.get(f"{REL}/superseded-2026-12-17/validation_report.html") == "OLD page"


def test_a_supersede_with_nothing_published_is_refused(world):
    r = world.run("true", "2026-12-17")
    assert r.returncode == 1 and "::error title=supersede_nothing_to_supersede::" in r.stderr
    assert world.get(f"{REL}/validation_report.html") is None


def test_a_malformed_supersede_date_is_refused(world):
    old_release(world)
    r = world.run("true", "17-12-2026")
    assert r.returncode == 1 and "::error title=supersede_date_malformed::" in r.stderr
    assert world.get(f"{REL}/validation_report.html") == "OLD page"


def test_a_supersede_that_would_leave_a_stale_predict_file_is_refused(world):
    old_release(world)
    (world.results / "validation_report.predict.json").unlink()
    r = world.run("true", "2026-12-17")
    assert r.returncode == 1 and "::error title=supersede_would_leave_stale_predict::" in r.stderr
    assert world.get(f"{REL}/validation_report.html") == "OLD page"
    assert world.get(f"{REL}/superseded-2026-12-17/validation_report.html") is None


def test_a_supersede_that_would_leave_a_stale_fits_file_is_refused(world):
    old_release(world)
    (world.results / "validation_report.fits.json").unlink()
    r = world.run("true", "2026-12-17")
    assert r.returncode == 1 and "::error title=supersede_would_leave_stale_fits::" in r.stderr
    assert world.get(f"{REL}/validation_report.html") == "OLD page"
    assert world.get(f"{REL}/superseded-2026-12-17/validation_report.html") is None
