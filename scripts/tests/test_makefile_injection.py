"""A dispatch input is data, never code, in the Makefile (engineering review E2).

Make imports an environment variable, and takes a command-line assignment, as a RECURSIVE variable,
so a `$(shell ...)` in `OBJECTS` or `HEAVY_MIN_S` runs wherever a rule first expands it, and a `"`
closes the quoting of `--only "$(OBJECTS)"`. prep and reduce hold `id-token: write`. These tests run
make with hostile values and look for the side effect, and they show the probe can fail: the same
probe against a Makefile written the old way DOES run the command.
"""

import os
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]

HOSTILE = {
    "OBJECTS": "$(shell touch {flag})",
    "HEAVY_MIN_S": "$(shell touch {flag})",
    "EXTERNAL_TOOLS": "$(shell touch {flag})",
    "EXTERNAL_LEG_TARGET_MIN": "$(shell touch {flag})",
    "TIERS": "$(shell touch {flag})",
    "CHANNEL_LEG_BUDGET": "$(shell touch {flag})",
    "REFERENCE_LEG_BUDGET": "$(shell touch {flag})",
}


def run_make(args, env_extra, cwd=ROOT, makefile=None):
    env = {**os.environ, **env_extra}
    cmd = ["make", "-n"]
    if makefile:
        cmd += ["-f", str(makefile)]
    return subprocess.run(cmd + args, cwd=cwd, env=env, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("var", sorted(HOSTILE))
@pytest.mark.parametrize("how", ["env", "command-line"])
def test_a_shell_function_in_an_input_is_not_run(tmp_path, var, how):
    flag = tmp_path / f"pwned-{var}-{how}"
    value = HOSTILE[var].format(flag=flag)
    # Targets whose recipes expand every input: the object list, the heavy and channel schedule, the
    # external schedule. `-n` prints recipes but still runs a `$(shell ...)` met while expanding.
    for target in ("list-objects", "schedule-reference", "schedule-channels", "schedule-external", "plan"):
        env = {var: value} if how == "env" else {}
        args = [target] + ([f"{var}={value}"] if how == "command-line" else [])
        run_make(args, env)
    assert not flag.exists(), f"{var} given by {how} ran a shell command in make"


def test_the_probe_can_fail_against_a_makefile_that_expands_the_input(tmp_path):
    flag = tmp_path / "pwned-old"
    old = tmp_path / "old.mk"
    old.write_text('OBJECTS ?=\nONLY_FLAG := $(if $(OBJECTS),--only "$(OBJECTS)",)\nt:\n\t@echo $(ONLY_FLAG)\n')
    run_make(["t"], {"OBJECTS": f"$(shell touch {flag})"}, makefile=old)
    assert flag.exists(), "the probe did not catch an input that make expands: it proves nothing"


def test_a_quote_does_not_break_out_of_the_only_flag(tmp_path):
    flag = tmp_path / "pwned-quote"
    hostile = f'x"; touch {flag}; echo "'
    out = run_make(["list-objects"], {"OBJECTS": hostile})
    assert out.returncode == 0, out.stderr
    # The recipe refers to the value by NAME; its text is never pasted into the command line.
    assert '--only "$OBJECTS"' in out.stdout and "touch" not in out.stdout, out.stdout
    # Run the recipe line itself, as the shell would, to prove the quoting holds end to end.
    line = next(ln for ln in out.stdout.splitlines() if "list-objects --only" in ln)
    probe = line.replace(line.split(" list-objects")[0], "printf '%s\\n' ARG", 1).split(" > ")[0]
    res = subprocess.run(["sh", "-c", probe], env={**os.environ, "OBJECTS": hostile}, capture_output=True, text=True)
    assert not flag.exists(), res
    assert hostile in res.stdout, res.stdout


def test_no_recipe_pastes_an_input_into_a_command_line():
    mk = (ROOT / "Makefile").read_text()
    for var in HOSTILE:
        for bad in (f'"$({var})"', f"'$({var})'"):
            assert bad not in mk, f"a recipe quotes $({var}) by text instead of by name ($${var})"


def test_reduce_passes_the_correction_date_and_the_errata_file_only_for_a_supersede():
    """Review E1: `make reduce` hands the superseding render its date and errata, by name and never by
    pasting the value, and an ordinary render gets neither flag."""
    plain = run_make(["reduce", "PREBUILT_BIN=1", "PLAN_PREBUILT=1", "WITH_CORE=1"], {"CORRECTION_DATE": ""})
    assert plain.returncode == 0, plain.stderr
    assert "--correction-date" not in plain.stdout and "--errata-file" not in plain.stdout
    sup = run_make(["reduce", "PREBUILT_BIN=1", "PLAN_PREBUILT=1", "WITH_CORE=1"], {"CORRECTION_DATE": "2026-12-17"})
    assert sup.returncode == 0, sup.stderr
    assert '--correction-date "$CORRECTION_DATE" --errata-file "' in sup.stdout
    assert "errata.txt" in sup.stdout and "2026-12-17" not in sup.stdout.replace('"$CORRECTION_DATE"', ""), "the value is passed by name"


def test_a_hostile_correction_date_is_not_run_either(tmp_path):
    flag = tmp_path / "pwned-correction"
    run_make(["reduce", "PREBUILT_BIN=1", "PLAN_PREBUILT=1", "WITH_CORE=1"], {"CORRECTION_DATE": f"$(shell touch {flag})"})
    assert not flag.exists()
