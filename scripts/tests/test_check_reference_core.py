"""scripts/check-reference-core.sh, run against throwaway git repositories.

The reference core is the distribution's core tag plus a test-only runner. The
guard must pass exactly when the reference ref differs from the distribution's
tag only in `Cargo.toml` and `src/bin/`, and it must say what differs. Each
failing case is a way the reference could quietly become a different engine.
"""

import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
GUARD = ROOT / "scripts" / "check-reference-core.sh"
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
# The shape of empyrean-core's manifest: engine dependencies by tag, and the
# harness pin that the reference ref is allowed to move.
RELEASE_MANIFEST = (
    '[package]\nname = "core"\n[dependencies]\n'
    'villeneuve = { tag = "v1.26.5" }\n'
    'empyrean-validation = { rev = "0df81fb", optional = true }\n'
)


def git(repo, *args):
    subprocess.run([*GIT, "-C", str(repo), *args], check=True, capture_output=True)


def write(repo, rel, text):
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def make_core(tmp_path):
    repo = tmp_path / "core"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    write(repo, "Cargo.toml", RELEASE_MANIFEST)
    write(repo, "src/lib.rs", "pub fn engine() {}\n")
    write(repo, "src/bin/validate-core.rs", "fn main() {}\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "release")
    git(repo, "tag", "v0.11.1")
    return repo


def reference_commit(repo, edits):
    git(repo, "checkout", "-q", "-b", "ref", "v0.11.1")
    for rel, text in edits.items():
        write(repo, rel, text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "reference")
    git(repo, "tag", "pin/v0.11.1-validate")


def guard(repo, dist="v0.11.1", ref="pin/v0.11.1-validate"):
    return subprocess.run(["bash", str(GUARD), str(repo), dist, ref], capture_output=True, text=True)


def test_passes_when_only_the_runner_and_the_harness_pin_differ(tmp_path):
    repo = make_core(tmp_path)
    reference_commit(
        repo,
        {
            "Cargo.toml": RELEASE_MANIFEST.replace('rev = "0df81fb"', 'tag = "v0.11.0-rc.1"'),
            "src/bin/validate-core.rs": "fn main() { println!(); }\n",
            "src/bin/shared/seeded_orbit.rs": "pub fn seed() {}\n",
        },
    )
    r = guard(repo)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Reference core OK" in r.stdout
    assert 'empyrean-validation = { tag = "v0.11.0-rc.1", optional = true }' in r.stdout, "the Cargo.toml diff goes to the log"
    assert "src/bin/shared/seeded_orbit.rs" in r.stdout, "every differing file is listed"


def test_passes_for_the_identical_ref(tmp_path):
    repo = make_core(tmp_path)
    git(repo, "tag", "pin/v0.11.1-validate")
    assert guard(repo).returncode == 0


def test_fails_when_a_library_file_differs(tmp_path):
    repo = make_core(tmp_path)
    reference_commit(repo, {"src/lib.rs": "pub fn engine() { /* changed */ }\n"})
    r = guard(repo)
    assert r.returncode != 0
    assert "::error title=Reference core is not the distribution's engine" in r.stderr
    assert "src/lib.rs" in r.stderr


def test_fails_when_a_file_outside_the_allowed_paths_is_added(tmp_path):
    repo = make_core(tmp_path)
    reference_commit(repo, {"build.rs": "fn main() {}\n", "src/binary_helpers.rs": "// not src/bin/\n"})
    r = guard(repo)
    assert r.returncode != 0
    assert "build.rs" in r.stderr and "src/binary_helpers.rs" in r.stderr


def test_fails_when_a_ref_is_missing(tmp_path):
    repo = make_core(tmp_path)
    r = guard(repo, ref="pin/does-not-exist")
    assert r.returncode != 0
    assert "does-not-exist" in r.stderr


def test_the_action_runs_the_guard_on_the_resolved_refs():
    action = (ROOT / ".github" / "actions" / "engine-setup" / "action.yml").read_text()
    assert "check-reference-core.sh" in action
    assert "reference-core-ref" in action, "the ref is read from Cargo.toml, never written into the action"
    assert "ref: ${{ steps.pinned-core.outputs.ref }}" in action, "the checkout uses the reference ref"
    manifest = (ROOT / "Cargo.toml").read_text()
    assert manifest.count("reference-core-ref") == 1, "the reference ref is named in exactly one place"


def test_fails_when_cargo_toml_moves_an_engine_dependency(tmp_path):
    """Only the harness pin may move in Cargo.toml: a changed engine tag builds a
    different engine under the same reference ref."""
    repo = make_core(tmp_path)
    reference_commit(
        repo,
        {
            "Cargo.toml": RELEASE_MANIFEST.replace('rev = "0df81fb"', 'tag = "v0.11.0-rc.1"').replace(
                'tag = "v1.26.5"', 'tag = "v1.26.6"'
            ),
        },
    )
    r = guard(repo)
    assert r.returncode != 0
    assert "changes Cargo.toml beyond the empyrean-validation harness pin" in r.stderr
    assert 'villeneuve = { tag = "v1.26.6" }' in r.stderr
