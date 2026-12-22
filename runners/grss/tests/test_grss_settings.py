"""run_grss: every row states GRSS's configuration for the run."""

import importlib.util
import pathlib

import pytest

RUNNER = pathlib.Path(__file__).resolve().parents[1] / "run_grss.py"


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_grss", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_settings_follow_the_run_context(runner):
    ctx = {"de_kernel": 440, "analytic_partials": True, "n_iter_max": 12}
    s = runner.grss_settings(ctx)
    assert s["kernels"] == "DE440 + SB441-N16"
    assert s["partials"] == "STM" and s["od_max_iterations"] == "12"
    assert "remove_body" in s["self_perturbers"]
    ctx2 = {"de_kernel": 441, "analytic_partials": False, "n_iter_max": 5}
    s2 = runner.grss_settings(ctx2)
    assert s2["kernels"] == "DE441 + SB441-N16" and s2["partials"] == "finite difference"
    assert all(isinstance(v, str) for v in s2.values())


def test_the_state_covariance_is_the_leading_6x6_block(runner):
    import numpy as np

    full = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])  # 6 state + 2 non-grav
    full[0, 5] = full[5, 0] = 0.5
    block = runner._state_covariance(full)
    assert len(block) == 6 and all(len(r) == 6 for r in block)
    assert block[2][2] == 3.0 and block[0][5] == 0.5 and block[5][0] == 0.5


def test_a_non_finite_or_small_covariance_is_not_written(runner):
    import numpy as np

    bad = np.eye(6)
    bad[1, 1] = np.nan
    assert runner._state_covariance(bad) is None
    assert runner._state_covariance(np.eye(5)) is None
    assert runner._state_covariance(np.zeros(6)) is None


def test_the_native_epoch_is_the_simulations_own_clock_not_the_requested_target(runner, monkeypatch):
    """GRSS reports `sim.t` after the integration; a clock 0.5 d from the target is what the row
    carries (the harness then refuses it)."""

    class Sim:
        t = 0.0
        xInteg = [1.0, 0.0, 0.0, 0.0, 0.01, 0.0]

        def add_integ_body(self, b):
            pass

        def set_integration_parameters(self, tf):
            self.tf = tf

        def integrate(self):
            self.t = self.tf + 0.5  # its own clock, not the request

    class Lib:
        IntegBody = staticmethod(lambda *a: object())

        class NongravParameters:
            pass

    monkeypatch.setattr(runner, "_new_sim", lambda *a, **k: (Sim(), []))
    ctx = {"libgrss": Lib, "de_kernel": 440, "kernel_path": "", "trim": None, "removed": set()}
    row = {"object": "X", "epoch_mjd_tdb": 60000.0, "t_mjd_tdb": 60030.0,
           "ic_pos_au": [1.0, 0.0, 0.0], "ic_vel_au_d": [0.0, 0.01, 0.0]}
    out = runner.propagate_row(ctx, row)
    assert out["grss_native"]["epoch_mjd"] == 60030.5, out


def test_the_plans_two_od_rows_per_object_are_fitted_once_on_the_plain_row(runner, monkeypatch):
    """GRSS fits an object once: the method-tagged copy of the plan's OD row gets no second fit."""
    fits = []
    # The pass starts each fit through its worker (test_grss_fit_worker.py); counted there.
    monkeypatch.setattr(runner, "_fit_in_worker", lambda ctx, obj, psv, ic, t: fits.append(obj) or {})
    monkeypatch.setattr(runner, "_fit_epoch", lambda row, ic: (60000.0, "src"))
    monkeypatch.setattr(runner, "_model_note", lambda row: None)
    import pathlib, tempfile

    d = pathlib.Path(tempfile.mkdtemp())
    (d / "X.psv").write_text("x")
    base = {"object": "X", "test_type": "orbit_determination", "epoch_mjd_tdb": 60000.0, "t_mjd_tdb": 60000.0,
            "ic_pos_au": [1.0, 0.0, 0.0], "ic_vel_au_d": [0.0, 0.01, 0.0], "dt_days": 0.0}
    ic = {**base, "test_type": "propagation"}
    plan = [ic, dict(base), {**base, "propagation_uncertainty": "none_detection_on"}]
    ctx = {"timestamp": "t", "source_version": "v", "de_kernel": 440, "analytic_partials": True,
           "n_iter_max": 3, "model_notes": {}}
    rows = runner.run_plan_pass(ctx, plan, d)
    od = [r for r in rows if r["test_type"] == "orbit_determination"]
    assert fits == ["X"] and len(od) == 1 and od[0].get("propagation_uncertainty") is None


def test_no_non_grav_term_reaches_the_od_fit(runner):
    """No fitter is told which terms JPL estimated: the helper that turned names into free
    parameters is gone, and the fit's own state carries none. Mutation: bring the helper back and
    this fails."""
    assert not hasattr(runner, "_od_terms_to_estimate") and not hasattr(runner, "ESTIMABLE")
    assert "od_terms" not in open(runner.__file__).read().split("def main")[1]
    d = runner._od_nongrav_dict()
    # No JPL value: every A term starts at zero (the told terms are free parameters of the fit)
    # and the law is the Marsden water-sublimation form.
    assert (d["a1"], d["a2"], d["a3"]) == (0.0, 0.0, 0.0)
    assert (d["alpha"], d["r0_au"], d["m"], d["n"], d["k"]) == (0.1112620426, 2.808, 2.15, 5.093, 4.6142)


def test_the_fitted_model_is_the_fitted_terms_the_held_zeros_and_the_law(runner):
    """What the fit ended with: A1 to A3 in au/day^2 (the fitted value of an estimated term, 0.0
    for a held one), the law the fit was given, no DT."""
    it = type("It", (), {"x_nom": {"a1": 1.0e-9, "a3": -3.0e-11, "x": 1.0}})()
    law = [0.1112620426, 2.808, 2.15, 5.093, 4.6142]
    assert runner._fitted_nongrav(["a1", "a3"], it) == {
        "grss_od_nongrav_gravity_only": False,
        "grss_od_nongrav_a": [1.0e-9, 0.0, -3.0e-11],
        "grss_od_nongrav_g": law,
        "grss_od_nongrav_dt_modelled": False,
    }
    full = type("It", (), {"x_nom": {"a1": 1.0, "a2": 2.0, "a3": 3.0}})()
    assert runner._fitted_nongrav(["a1", "a2", "a3"], full)["grss_od_nongrav_a"] == [1.0, 2.0, 3.0]
    # Told no A term: gravity-only, said so.
    assert runner._fitted_nongrav([], it) == {
        "grss_od_nongrav_gravity_only": True,
        "grss_od_nongrav_dt_modelled": False,
    }
    # An estimated term whose value the fit does not hold writes no model, never a guess.
    assert runner._fitted_nongrav(["a2"], it) == {}
    nan = type("It", (), {"x_nom": {"a2": float("nan")}})()
    assert runner._fitted_nongrav(["a2"], nan) == {}


def test_every_failure_of_an_od_fit_is_named_by_its_kind(runner):
    assert runner._failure("m", runner.KIND_NO_START) == {"grss_error": "m", "grss_error_kind": "no_start"}
    kinds = {runner.KIND_NO_START, runner.KIND_NO_INPUT, runner.KIND_CRASHED, runner.KIND_TIMEOUT,
             runner.KIND_EXCEPTION, runner.KIND_NOT_CONVERGED}
    assert kinds == {"no_start", "no_input", "crashed", "timeout", "exception", "not_converged"}
