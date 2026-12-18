"""Each GRSS fit runs in its own worker process, so a fit that kills its interpreter is that
object's named failure and never the whole leg's.

Hosted run 4 (2026-12-18): the Apophis optical+radar fit, diverging from its IOD-sized start,
died on SIGSEGV on Linux, and with it went the GRSS leg and every fit it had finished.
"""

import importlib.util
import inspect
import json
import pathlib
import re
import sys
import textwrap

import pytest

RUNNER = pathlib.Path(__file__).resolve().parents[1] / "run_grss.py"


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_grss_worker", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _worker(tmp_path, body):
    """A stand-in worker: a script given the result path, as the real worker is."""
    script = tmp_path / "worker.py"
    script.write_text(textwrap.dedent(body))
    out = tmp_path / "fit.json"
    return [sys.executable, "-I", str(script), str(out)], out


def test_a_fit_that_kills_its_process_is_a_named_failure_not_the_legs(runner, tmp_path):
    cmd, out = _worker(
        tmp_path,
        """
        import os, signal
        os.kill(os.getpid(), signal.SIGSEGV)
        """,
    )
    ctx = {"removed": set()}
    assert runner._run_fit_worker(ctx, cmd, out) == {
        "grss_error": "GRSS crashed: the fit process died on SIGSEGV, so no fit was produced"
    }
    assert ctx["removed"] == set()


def test_an_exception_the_fit_raised_keeps_its_name_and_its_removed_perturbers(runner, tmp_path):
    cmd, out = _worker(
        tmp_path,
        """
        import json, sys
        with open(sys.argv[1], "w") as f:
            json.dump({"raised": ["LinAlgError", "SVD did not converge"], "removed": ["Vesta"]}, f)
        """,
    )
    ctx = {"removed": {"Pallas"}}
    with pytest.raises(Exception) as e:
        runner._run_fit_worker(ctx, cmd, out)
    # The callers record `f"{type(e).__name__}: {e}"`: the row reads as it did in-process.
    assert f"{type(e.value).__name__}: {e.value}" == "LinAlgError: SVD did not converge"
    assert ctx["removed"] == {"Pallas", "Vesta"}


def test_a_finished_fit_returns_its_update_as_the_worker_wrote_it(runner, tmp_path):
    update = {"grss_converged": True, "grss_od_rms_arcsec": 0.41, "grss_n_iter": 4}
    cmd, out = _worker(
        tmp_path,
        f"""
        import json, sys
        with open(sys.argv[1], "w") as f:
            json.dump({{"update": {update!r}, "removed": []}}, f)
        """,
    )
    assert runner._run_fit_worker({"removed": set()}, cmd, out) == json.loads(json.dumps(update))


def test_a_worker_that_exits_without_a_result_is_a_named_failure(runner, tmp_path):
    cmd = [sys.executable, "-I", "-c", "raise SystemExit(3)"]
    got = runner._run_fit_worker({"removed": set()}, cmd, tmp_path / "never-written.json")
    assert got == {"grss_error": "the GRSS fit process exited with status 3 and wrote no result"}


def test_every_fit_goes_through_a_worker(runner):
    """`fit_object` is called in one place: the worker's own main. Both passes call
    `_fit_in_worker`, which starts the worker."""
    src = RUNNER.read_text()
    calls = [m.start() for m in re.finditer(r"(?<!def )\bfit_object\(", src)]
    worker_src = inspect.getsource(runner._fit_worker_main)
    assert len(calls) == 1 and "fit_object(" in worker_src, calls
    for pass_fn in (runner.run_plan_pass, runner.run_radar_pass):
        assert "_fit_in_worker(ctx, obj, psv," in inspect.getsource(pass_fn), pass_fn.__name__


def test_the_worker_is_started_fresh_with_this_runs_arguments(runner, monkeypatch, tmp_path):
    """Never a fork (GRSS links OpenMP), and with the parent's own arguments, so the worker
    builds the same context from the same files."""
    seen = {}

    def fake(ctx, cmd, out):
        seen["cmd"] = cmd
        return {}

    monkeypatch.setattr(runner, "_run_fit_worker", fake)
    ctx = {"argv": ["--input", "plan.json", "--obs-times", "t.json", "--radar"]}
    runner._fit_in_worker(ctx, "C/2023 A3, B", tmp_path / "x.psv", {}, 60000.123456789)
    cmd = seen["cmd"]
    assert cmd[:2] == [sys.executable, str(RUNNER)]
    assert cmd[2:7] == ctx["argv"]
    i = cmd.index("--fit-worker")
    assert cmd[i + 1] == "C/2023 A3, B"
    assert float(cmd[cmd.index("--fit-worker-epoch") + 1]) == 60000.123456789
