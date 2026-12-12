"""scripts/check-citation.sh, run against throwaway git repositories.

Before a tag, the commit to be tagged must cite the release: the tag, the
Cargo.toml version and the CITATION.cff version agree, and CITATION.cff
`date-released:` is the tag date. Each failing case is a way the suite's
citation has gone stale, as `v0.11.0` did when it shipped citing 0.8.1.
"""

import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
CHECK = ROOT / "scripts" / "check-citation.sh"
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
MANIFEST = (
    '[package]\nname = "empyrean-validation"\nversion = "{v}"\n\n'
    '[dependencies]\nempyrean = {{ version = "=9.9.9" }}\n'
)
CFF = 'cff-version: 1.2.0\ntitle: "t"\nversion: {v}\ndate-released: {d}\n'


def git(repo, *args):
    subprocess.run([*GIT, "-C", str(repo), *args], check=True, capture_output=True)


def make_suite(tmp_path, crate="0.12.0-rc.0", cited="0.12.0-rc.0", date="2026-12-20"):
    repo = tmp_path / "suite"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "Cargo.toml").write_text(MANIFEST.format(v=crate))
    (repo / "CITATION.cff").write_text(CFF.format(v=cited, d=date))
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "release")
    return repo


def check(repo, tag="v0.12.0-rc.0", *rest):
    return subprocess.run(
        ["bash", str(CHECK), tag, *rest], cwd=repo, capture_output=True, text=True
    )


def test_passes_when_tag_crate_citation_and_date_agree(tmp_path):
    repo = make_suite(tmp_path)
    r = check(repo, "v0.12.0-rc.0", "HEAD", "2026-12-20")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Citation OK" in r.stdout


def test_fails_when_the_citation_version_is_stale(tmp_path):
    repo = make_suite(tmp_path, cited="0.8.1")
    r = check(repo, "v0.12.0-rc.0", "HEAD", "2026-12-20")
    assert r.returncode == 1
    assert "CITATION.cff version is 0.8.1" in r.stderr


def test_fails_when_the_tag_is_not_the_crate_version(tmp_path):
    repo = make_suite(tmp_path)
    r = check(repo, "v0.12.0", "HEAD", "2026-12-20")
    assert r.returncode == 1
    assert "Cargo.toml says 0.12.0-rc.0" in r.stderr


def test_fails_when_the_release_date_is_not_the_tag_date(tmp_path):
    repo = make_suite(tmp_path, date="2026-12-02")
    r = check(repo, "v0.12.0-rc.0", "HEAD", "2026-12-20")
    assert r.returncode == 1
    assert "date-released is 2026-12-02" in r.stderr
    assert "Set the citation release date for 0.12.0-rc.0" in r.stderr


def test_reads_the_commit_not_the_working_tree(tmp_path):
    repo = make_suite(tmp_path, cited="0.8.1")
    (repo / "CITATION.cff").write_text(CFF.format(v="0.12.0-rc.0", d="2026-12-20"))
    r = check(repo, "v0.12.0-rc.0", "HEAD", "2026-12-20")
    assert r.returncode == 1, "an uncommitted fix is not what the tag will point at"


def test_only_the_package_version_counts(tmp_path):
    repo = make_suite(tmp_path)
    r = check(repo, "v9.9.9", "HEAD", "2026-12-20")
    assert r.returncode == 1, "a dependency's version is not the crate version"


def test_defaults_to_today_in_utc(tmp_path):
    today = subprocess.run(["date", "-u", "+%F"], capture_output=True, text=True, check=True).stdout.strip()
    repo = make_suite(tmp_path, date=today)
    r = check(repo)
    assert r.returncode == 0, r.stdout + r.stderr
