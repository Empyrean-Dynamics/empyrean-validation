"""A multi-path artifact upload checks that every path exists first (engineering review E14).

`upload-artifact` with `if-no-files-found: error` fails only when NO listed path matches; one that was
never written is skipped silently and the artifact downstream jobs trust is short by it. These tests
read the workflow, find every multi-path upload, and require the step before it to run
`scripts/require_paths.py` over exactly its non-glob paths; and they run the script on a missing file.
"""

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
WF = (ROOT / ".github" / "workflows" / "validation.yml").read_text()
SCRIPT = ROOT / "scripts" / "require_paths.py"


def step_blocks(text):
    parts = re.split(r"^      - ", text, flags=re.M)
    return ["      - " + p for p in parts[1:]]


def multi_path_uploads():
    blocks = step_blocks(WF)
    out = []
    for i, b in enumerate(blocks):
        if "actions/upload-artifact@" not in b:
            continue
        m = re.search(r"          path: \|\n((?:            .*\n)+)", b)
        if m:
            out.append((i, re.search(r"name: (.*)", b).group(1), [ln.strip() for ln in m.group(1).splitlines()]))
    return blocks, out


def test_every_multi_path_upload_is_preceded_by_a_check_of_its_paths():
    blocks, uploads = multi_path_uploads()
    names = [n for _, n, _ in uploads]
    # The review's three, plus the plan and the report artifacts.
    assert len(uploads) >= 5, names
    for i, name, paths in uploads:
        if name.startswith("Upload ${{ matrix.tool }}"):
            continue  # the external leg: the optional radar file, checked by its own step below
        prev = blocks[i - 1]
        assert "scripts/require_paths.py" in prev, f"{name}: the step before the upload does not check its paths"
        plain = [p for p in paths if "*" not in p]
        checked = [ln.strip().rstrip("\\\\").strip() for ln in prev.splitlines() if ln.strip().startswith("empyrean-validation/")]
        assert checked == plain, f"{name}: the check covers {checked}, the upload takes {plain}"


def test_the_external_leg_requires_both_files_of_a_tool_that_writes_two():
    blocks, uploads = multi_path_uploads()
    i = next(i for i, n, _ in uploads if n.startswith("Upload ${{ matrix.tool }}"))
    prev = blocks[i - 1]
    assert "scripts/require_paths.py" in prev
    assert "validation_${{ matrix.tool }}.leg${{ matrix.leg }}.json" in prev
    assert re.search(r"findorb\|grss\)\n\s+python3 empyrean-validation/scripts/require_paths.py \\\n\s+empyrean-validation/results/validation_\$\{\{ matrix.tool \}\}_radar", prev)


def run(*paths):
    return subprocess.run([sys.executable, str(SCRIPT), *paths], capture_output=True, text=True)


def test_the_script_names_every_missing_path_and_passes_when_all_exist(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text("{}")
    assert run(str(a)).returncode == 0
    r = run(str(a), str(b), str(tmp_path / "c.json"))
    assert r.returncode == 1
    assert "b.json" in r.stderr and "c.json" in r.stderr and "a.json was not" not in r.stderr
    assert run().returncode == 2
    assert run(str(tmp_path)).returncode == 1, "a directory is not a file the leg wrote"
