"""An external leg's setup prepares what the tool's runner tests read even when the tool
cache restored the build.

The cache (validation.yml, "Cache tool build") holds each tool's `.venv`, `install` and
`build`. A cache hit makes `make setup-<tool>` find its venv and skip `setup.sh`, so anything
setup.sh stages OUTSIDE those paths is gone. Hosted run 4 (2026-12-18) was layup's first cache
hit: runners/layup/data was never staged, the runner tests skipped for want of it, and the leg
failed by name. (find_orb's `~/.find_orb` is outside the cache too; its run target re-copies it.)

The Makefile is read by a dry run (`make -n`) with the venv's interpreter pointed at a file
that exists, which is what a cache hit leaves.
"""

import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
VALIDATION = (ROOT / ".github" / "workflows" / "validation.yml").read_text()


def dry_run(tmp_path, *args):
    r = subprocess.run(
        ["make", "-n", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def test_layup_setup_stages_its_data_when_the_cache_restored_the_venv(tmp_path):
    py = tmp_path / "python"
    py.write_text("")
    py.chmod(0o755)
    out = dry_run(tmp_path, "setup-layup", f"LAYUP_PY={py}", f"DATA_DIR={tmp_path / 'data'}")
    assert "layup/stage_data.py" in out, f"a cache hit leaves layup's data unstaged:\n{out}"
    assert "setup.sh" not in out, f"the restored venv is rebuilt:\n{out}"


def test_layup_data_is_outside_the_tool_cache():
    """The reason for the test above: the staged data is not among the cached paths."""
    step = VALIDATION.split("- name: Cache tool build", 1)[1].split("key:", 1)[0]
    paths = re.findall(r"^\s+(empyrean-validation/runners/\S+|~/\S+)$", step, re.MULTILINE)
    assert paths, step
    assert not any(p.endswith("/data") for p in paths), paths


def test_the_runner_tests_run_after_the_setup_in_each_leg():
    ext = VALIDATION.split("\n  external:\n", 1)[1].split("\n  reduce:\n", 1)[0]
    setup = ext.find("- name: Setup ${{ matrix.tool }}")
    tests = ext.find("- name: Runner unit tests (${{ matrix.tool }})")
    assert 0 <= setup < tests, "the runner tests must follow the setup that stages their data"
