"""Every place that runs pytest first ensures the ONE pinned pytest is importable.

Hosted run 50208220621 failed in the prep sunstate step with `No module named pytest`: the
setup-python interpreter has none. The same gap sat in `make test-channel-runner` (the wheel venv
holds maturin and the wheel only) and in `make test-runner` (no runners/*/setup.sh installs it;
`uv venv` environments have no pip). These tests read the workflow and Makefile text and exercise
scripts/ensure_test_deps.sh against stub interpreters, so the gap cannot return.
"""

import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ensure_test_deps.sh"
REQ = ROOT / "scripts" / "requirements-test.txt"
WF = ROOT / ".github" / "workflows"
PIN = "9.0.3"


def jobs(text):
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\n", body, flags=re.MULTILINE)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}


def steps(job_text):
    return re.split(r"^      - ", job_text, flags=re.MULTILINE)[1:]


def code(text):
    return "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))


def test_pytest_is_pinned_in_the_one_declared_file():
    lines = [
        ln
        for ln in REQ.read_text().splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    assert lines == [f"pytest=={PIN}"], lines
    assert "PYTEST_VERSION" not in SCRIPT.read_text(), (
        "the script must read the pin from the file"
    )


def test_nothing_installs_pytest_outside_the_declared_file():
    for path in [
        *WF.glob("*.yml"),
        ROOT / "Makefile",
        *ROOT.glob("runners/*/setup.sh"),
    ]:
        for ln in code(path.read_text()).splitlines():
            if re.search(r"(pip|uv)\b.*\binstall\b", ln) and re.search(
                r"\bpytest\b", ln
            ):
                raise AssertionError(
                    f"{path.name}: installs pytest outside scripts/ensure_test_deps.sh: {ln.strip()}"
                )


HELPER = re.compile(r"ensure-test-deps|ensure_test_deps\.sh|ENSURE_TEST_DEPS")


def test_every_workflow_step_that_runs_pytest_goes_through_the_helper_first():
    seen = 0
    for wf in WF.glob("*.yml"):
        for name, job in jobs(wf.read_text()).items():
            ensured = False
            for step in steps(job):
                body = code(step)
                if HELPER.search(body):
                    ensured = True
                if "-m pytest" in body:
                    seen += 1
                    assert ensured, (
                        f"{wf.name}:{name}: a step runs pytest with no ensure-test-deps at or before it"
                    )
    assert seen >= 4, "expected the sunstate, needs_build, python-tests steps"


def test_every_makefile_recipe_that_runs_pytest_goes_through_the_helper_first():
    mk = (ROOT / "Makefile").read_text()
    seen = 0
    for m in re.finditer(
        r"^([A-Za-z0-9_.-]+):[^\n]*\n((?:\t[^\n]*\n|[ \t]*\n|#[^\n]*\n)*)",
        mk,
        flags=re.MULTILINE,
    ):
        recipe = m.group(2)
        if "-m pytest" in recipe:
            seen += 1
            assert HELPER.search(recipe), (
                f"Makefile target {m.group(1)} runs pytest without the helper"
            )
            assert HELPER.search(recipe).start() < recipe.index("-m pytest"), m.group(1)
    assert seen == 2, "test-runner and test-channel-runner"


def test_the_local_gate_goes_through_the_helper_too():
    gate = (ROOT / "scripts" / "local-gate.sh").read_text()
    assert "make -s ensure-test-deps" in gate
    for m in re.finditer(r"""['"]?\$(\w+)/bin/python['"]? -m pytest""", gate):
        var = m.group(1)
        before = gate[: m.start()]
        assert re.search(
            rf'fresh_venv "\${var}"|ensure-test-deps PY="\${var}/bin/python"', before
        ), (
            f"local-gate.sh runs pytest in ${var}, an interpreter the helper never prepared"
        )


# ---- the script itself, against stub interpreters -------------------------------------------


def stub_python(tmp, pip=True, version_ok_after=True):
    marker = tmp / "installed"
    py = tmp / "py"
    py.write_text(
        "#!/bin/sh\n"
        f'M="{marker}"\n'
        'case "$1" in\n'
        f'  -c) [ -f "$M" ] && exit 0 || exit 1 ;;\n'
        + (
            '  -m) if [ "$2" = pip ] && [ "$3" = --version ]; then exit 0; fi\n'
            f'      if [ "$2" = pip ] && [ "$3" = install ]; then echo "$@" > "{tmp}/pip-args"; echo > "$M"; exit 0; fi ;;\n'
            if pip
            else "  -m) exit 1 ;;\n"
        )
        + "esac\nexit 1\n"
    )
    py.chmod(0o755)
    return py


def run(py, path):
    env = {"PATH": f"{path}:/usr/bin:/bin", "HOME": str(path)}
    return subprocess.run(
        ["/bin/bash", str(SCRIPT), str(py)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_script_refuses_a_missing_interpreter(tmp_path):
    r = run(tmp_path / "nope", tmp_path)
    assert r.returncode == 1 and "does not exist" in r.stderr


def test_script_installs_the_pinned_version_with_pip(tmp_path):
    py = stub_python(tmp_path)
    r = run(py, tmp_path)
    assert r.returncode == 0, r.stderr
    assert (
        str(REQ) in (tmp_path / "pip-args").read_text()
        and "install" in (tmp_path / "pip-args").read_text()
    )


def test_script_uses_uv_for_a_pip_less_uv_venv_and_pins_it(tmp_path):
    py = stub_python(tmp_path, pip=False)  # a `uv venv` interpreter: no pip
    uv = tmp_path / "uv"
    uv.write_text(
        f'#!/bin/sh\necho "$@" > "{tmp_path}/uv-args"\necho > "{tmp_path}/installed"\n'
    )
    uv.chmod(0o755)
    r = run(py, tmp_path)
    assert r.returncode == 0, r.stderr
    args = (tmp_path / "uv-args").read_text()
    assert str(REQ) in args and str(py) in args


def test_script_fails_by_name_when_the_interpreter_takes_neither(tmp_path):
    py = stub_python(tmp_path, pip=False)
    r = run(py, tmp_path)
    assert r.returncode == 1
    assert "no pip and uv is not installed" in r.stderr


def test_script_does_nothing_when_the_pinned_pytest_is_already_there(tmp_path):
    py = stub_python(tmp_path)
    (tmp_path / "installed").write_text("")
    r = run(py, tmp_path)
    assert r.returncode == 0
    assert not (tmp_path / "pip-args").exists()


def test_script_prefers_the_interpreters_own_pip_over_uv(tmp_path):
    # uv refuses a non-venv interpreter (a setup-python python3) without --system; pip works.
    py = stub_python(tmp_path)
    uv = tmp_path / "uv"
    uv.write_text("#!/bin/sh\nexit 9\n")
    uv.chmod(0o755)
    r = run(py, tmp_path)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "pip-args").exists()


# ---- the rest of what a `make test-runner` / `make test-channel-runner` leg needs ---------------


def test_no_runner_test_names_a_developers_own_path():
    # The channel suites carried /Users/<owner>/projects/empyrean/data: on a hosted runner the
    # directory does not exist, every end-to-end test skipped, and the leg failed on its skips.
    for path in ROOT.glob("runners/*/tests/*.py"):
        text = path.read_text()
        assert "/Users/" not in text, (
            f"{path.relative_to(ROOT)} names a developer's home path"
        )
        assert 'Path.home() / ".empyrean"' not in text, (
            f"{path.relative_to(ROOT)} reads the home data dir"
        )


def test_test_runner_gives_each_named_skip_its_environment():
    mk = (ROOT / "Makefile").read_text()
    recipe = re.search(
        r"^test-runner:.*?(?=^\S)", mk, flags=re.MULTILINE | re.DOTALL
    ).group(0)
    # Every skip CONTRACT.md names for a tool leg is conditioned on one of these variables.
    for var in (
        "KETE_DATA_DIR",
        "JORBIT_DATA_DIR",
        "GRSS_DATA_DIR",
        "ADAM_CORE_DATA_DIR",
        "OORB_DATA_DIR",
        "FIXTURES_PSV",
    ):
        assert f"{var}=" in recipe, var


def test_the_orbfit_leg_does_not_need_the_assist_venv_it_never_builds():
    mk = (ROOT / "Makefile").read_text()
    recipe = re.search(
        r"^test-runner:.*?(?=^\S)", mk, flags=re.MULTILINE | re.DOTALL
    ).group(0)
    assert "$(filter orbfit,$(TOOL)),$(ORBFIT_PY)" in recipe
    assert re.search(r"^ORBFIT_PY \?= python3$", mk, flags=re.MULTILINE)
