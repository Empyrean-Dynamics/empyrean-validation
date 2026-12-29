"""run_assist: one force model. A self-perturber is a named unsupported row; every
other object propagates with the planets and the sixteen SB441-N16 masses.

The runner imports assist and rebound at module level. These tests stand both in
with stubs (the light gate venv carries neither), so what they prove is the
runner's own routing: which ephemeris each propagation is handed, and which rows
are never run, looked up or timed.
"""

import importlib.util
import json
import pathlib
import sys
import threading
import types
from typing import ClassVar

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
RUNNER = HERE / "run_assist.py"

ARMS = {
    "assist_default_variational_off", "assist_default_variational_on",
    "assist_layup_variational_off", "assist_layup_variational_on",
    "assist_asteroid_institute_variational_off", "assist_asteroid_institute_variational_on",
}


class FakeEphem:
    """Stands in for assist.Ephem and records the files it was built from."""

    built: ClassVar[list] = []

    def __init__(self, planets_path, asteroids_path=None):
        self.planets_path = planets_path
        self.asteroids_path = asteroids_path
        FakeEphem.built.append(self)


@pytest.fixture()
def runner(monkeypatch):
    FakeEphem.built = []
    fake_assist = types.ModuleType("assist")
    fake_assist.__version__ = "1.2.3"
    fake_assist.Ephem = FakeEphem
    fake_rebound = types.ModuleType("rebound")
    fake_rebound.__version__ = "4.6.0"
    monkeypatch.setitem(sys.modules, "assist", fake_assist)
    monkeypatch.setitem(sys.modules, "rebound", fake_rebound)
    monkeypatch.syspath_prepend(str(HERE))  # snapshot_inputs
    spec = importlib.util.spec_from_file_location("run_assist", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.warm_up.reset()  # a runner process starts with no kind warmed
    return mod


def plan_row(obj, population, dt, method, excluded=None, test_type="propagation"):
    r = {
        "object": obj, "population": population, "test_type": test_type,
        "epoch_mjd_tdb": 61200.0, "dt_days": dt, "propagation_uncertainty": method,
        "notes": "",
        # the catalog state empyrean prepared: ICRF about the barycentre, au, au/day, TDB
        "ic_pos_au": [0.25, -0.5, 0.125], "ic_vel_au_d": [0.001, 0.002, 0.003],
    }
    if excluded is not None:
        r["excluded_perturbers_naif"] = excluded
    return r


def run_main(runner, monkeypatch, tmp_path, rows):
    """Run main() over `rows` with the propagator and the Horizons lookup spied."""
    data = tmp_path / "assist"
    data.mkdir()
    (data / "linux_p1550p2650.440").write_bytes(b"planets")
    (data / "sb441-n16.bsp").write_bytes(b"DAF/SPK ")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(rows))
    out = tmp_path / "out.json"
    propagated = []
    starts = run_main.starts = []
    calls = run_main.calls = []

    def propagate(pos, vel, epoch, target, ephem, **kw):
        propagated.append((epoch, target, ephem, kw["config"], kw["with_stm"]))
        calls.append(kw)
        if (target - epoch) in getattr(run_main, "fail_dts", ()):
            raise RuntimeError("REBOUND blew up")
        capped = getattr(run_main, "cap_dts", ())
        if (target - epoch) in capped and kw.get("walltime_cap_s") is not None:
            raise runner.WalltimeExceeded(kw["walltime_cap_s"] + 0.5, kw["walltime_cap_s"])
        starts.append((pos.tolist(), vel.tolist()))
        stm = np.eye(6) if kw["with_stm"] else None
        sim_elapsed = float(target) - float(epoch) + getattr(run_main, "sim_offset", 0.0)  # days the sim's clock advanced
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0172, 0.0]), 1.0, 2.0, stm, sim_elapsed

    monkeypatch.setattr(runner, "propagate_assist", propagate)
    monkeypatch.setattr(runner, "resolved_config", lambda config, ephem: {"config": config})
    monkeypatch.setattr(sys, "argv", [
        "run_assist.py", str(plan), "--output", str(out), "--data-dir", str(data),
        "--n-timing-runs", "1",
    ])
    runner.main()
    return json.loads(out.read_text()), propagated, data


def test_the_reason_comes_from_excluded_perturbers_naif_not_the_name_or_population(runner):
    vesta = {"object": "Vesta", "population": "Self-Perturber", "excluded_perturbers_naif": [2000004]}
    assert runner.assist_unsupported_reason(vesta) == runner.SELF_PERTURBER_UNSUPPORTED
    # Every one of the sixteen, and only those, makes a row unsupported.
    for n in runner.SB441_N16:
        assert runner.assist_unsupported_reason({"excluded_perturbers_naif": [2_000_000 + n]})
    assert runner.assist_unsupported_reason({"excluded_perturbers_naif": [2000005]}) is None
    # Population and name alone decide nothing: the plan's exclusion does.
    assert runner.assist_unsupported_reason({"object": "Vesta", "population": "Self-Perturber"}) is None
    assert runner.assist_unsupported_reason({"object": "Eros", "excluded_perturbers_naif": []}) is None
    assert len(runner.SELF_PERTURBER_NAIF) == 16


def test_a_row_whose_record_carries_a_delay_is_named_unsupported_never_run_without_it(runner):
    """ASSIST has no DT term: dropping it silently ran 67P and four more comets under a
    force model JPL did not fit. The row is named unsupported with the harness's wording."""
    comet = {"object": "67P", "ic_a1": 1.0e-9, "ic_a2": -6.7e-11, "ic_a3": 3.0e-10,
             "ic_non_grav_dt": 45.67}
    why = runner.assist_unsupported_reason(comet)
    assert why is not None and why.startswith("force model not supported: DT")
    # A delay with no A term changes nothing (it only delays the A terms): runs.
    assert runner.assist_unsupported_reason({"ic_non_grav_dt": 30.0, "ic_a1": 0.0}) is None
    # No delay, any A terms: runs (ASSIST holds A1, A2, A3 and g(r)).
    assert runner.assist_unsupported_reason({"ic_a1": 5e-13, "ic_non_grav_dt": None}) is None
    assert runner.assist_unsupported_reason({"ic_a2": -2.9e-14, "ic_non_grav_dt": 0.0}) is None


def test_a_self_perturber_is_a_named_unsupported_row_never_run_or_timed(runner, monkeypatch, tmp_path):
    """Vesta (the plan excludes NAIF 2000004 from its own forces) is one of the
    sixteen perturbers ASSIST integrates: every arm of every horizon carries the
    reason, and nothing about it is propagated or timed."""
    rows = []
    for dt in (-30.0, 30.0):
        for method in ("none_detection_on", "first_order_detection_on"):
            rows.append(plan_row("Vesta", "Self-Perturber", dt, method, excluded=[2000004]))
            rows.append(plan_row("Eros", "NEO", dt, method, excluded=[]))
    rows.append(plan_row("Vesta", "Self-Perturber", 30.0, "none_detection_on", [2000004], "ephemeris"))
    got, propagated, _ = run_main(runner, monkeypatch, tmp_path, rows)

    vesta = [r for r in got if r["object"] == "Vesta"]
    assert len(vesta) == 2 * 6
    for dt in (-30.0, 30.0):
        assert {r["propagation_uncertainty"] for r in vesta if r["dt_days"] == dt} == ARMS
    for r in vesta:
        assert r["assist_unsupported"] == runner.SELF_PERTURBER_UNSUPPORTED
        assert r["test_type"] == "assist" and r["assist_version"] == "1.2.3"
        # Never a fabricated value: no position, comparison or timing field.
        for k in ("assist_time_ms", "assist_call_time_ms", "assist_native", "assist_stm"):
            assert k not in r, k
    assert all(target - 61200.0 in (-30.0, 30.0) for _, target, *_ in propagated)
    assert len(propagated) == 2 * 6 + 1, "Eros only: two horizons, six arms timed once, ONE warm-up in all"
    eros = [r for r in got if r["object"] == "Eros"]
    assert len(eros) == 12 and all("assist_unsupported" not in r for r in eros)


def test_a_non_member_propagates_with_the_sixteen_masses_and_no_other_model(runner, monkeypatch, tmp_path):
    """Eros is handed the one ephemeris built from the planets file AND
    sb441-n16.bsp on every arm; no planets-only ephemeris exists to switch to."""
    rows = [plan_row("Eros", "NEO", dt, "none_detection_on", excluded=[]) for dt in (-30.0, 30.0)]
    rows += [plan_row("Iris", "Self-Perturber", 30.0, "none_detection_on", excluded=[2000007])]
    got, propagated, data = run_main(runner, monkeypatch, tmp_path, rows)

    assert len(FakeEphem.built) == 1, "one force model: exactly one ephemeris is built"
    (ephem,) = FakeEphem.built
    assert ephem.planets_path == str(data / "linux_p1550p2650.440")
    assert ephem.asteroids_path == str(data / "sb441-n16.bsp")
    assert len(propagated) == 2 * 6 + 1
    assert all(e is ephem for _, _, e, _, _ in propagated)
    eros = [r for r in got if r["object"] == "Eros"]
    assert len(eros) == 12
    assert all(r["assist_time_ms"] == 1.0 for r in eros)
    # The native result is labelled and carries no comparison: the harness converts and
    # compares it. ASSIST's simulation is barycentric ICRF in au at the target TDB.
    for r in eros:
        assert r["assist_native"] == {
            "frame": "icrf", "origin": "ssb", "time_scale": "tdb", "distance_unit": "au",
            "epoch_mjd": r["t_mjd_tdb"], "pos": [1.0, 0.0, 0.0],
        }
        assert not any(k in r for k in ("assist_vs_horizons_km", "assist_pos_au", "horizons_pos_au"))
    assert [r["object"] for r in got if "assist_unsupported" in r] == ["Iris"] * 6


def test_assist_starts_from_empyreans_catalog_state_not_its_own_horizons_read(runner, monkeypatch, tmp_path):
    """Every propagation starts from the plan row's ic_pos_au / ic_vel_au_d. The runner
    reads no Horizons vector at all. Mutation: start every particle at [1, 0, 0] and the
    assertion below fails."""
    rows = [plan_row("Eros", "NEO", 30.0, "none_detection_on", excluded=[])]
    run_main(runner, monkeypatch, tmp_path, rows)
    assert run_main.starts, "something was propagated"
    assert all(s == ([0.25, -0.5, 0.125], [0.001, 0.002, 0.003]) for s in run_main.starts)


def test_a_plan_row_with_no_starting_state_is_refused_by_name(runner, monkeypatch, tmp_path):
    row = plan_row("Eros", "NEO", 30.0, "none_detection_on", excluded=[])
    del row["ic_pos_au"]
    with pytest.raises(runner.MissingInputError, match="catalog state"):
        run_main(runner, monkeypatch, tmp_path, [row])


def test_the_native_epoch_comes_from_the_simulations_own_clock_not_the_requested_target(runner, monkeypatch, tmp_path):
    """The simulation clock the propagator returns is what the row reports: a clock 0.25 d from the
    target gives an epoch 0.25 d from the target (the harness then refuses that row)."""
    rows = [plan_row("Eros", "NEO", 30, "none_detection_on")]
    run_main.sim_offset = 0.25
    try:
        got, _, _ = run_main(runner, monkeypatch, tmp_path, rows)
    finally:
        run_main.sim_offset = 0.0
    native = [r["assist_native"] for r in got if r.get("assist_native")]
    assert native
    for n in native:
        assert abs((n["epoch_mjd"] - 61230.0) - 0.25) < 1e-9, n


def test_the_keys_of_a_declined_record_are_the_keys_the_merge_takes(runner):
    """`merge-external` takes a record ASSIST declined with only the keys the runner writes on
    one (`ASSIST_DECLINED_KEYS` in src/bin/cli.rs); every other key of it fails the merge as a
    dropped field. The two lists are one list: a key added to `unsupported_rows` and not to the
    merge's list fails here, not in a hosted run."""
    import re

    rows = runner.unsupported_rows(
        "Vesta",
        {"population": "Self-Perturber", "epoch": 61200.0, "notes": ""},
        30.0,
        runner.SELF_PERTURBER_UNSUPPORTED,
        "2026-12-20T00:00:00+00:00",
        "v",
        {c: {} for c in ("assist_default", "assist_layup", "assist_asteroid_institute")},
    )
    written = set().union(*(r.keys() for r in rows))
    src = (HERE.parent.parent / "src" / "bin" / "cli.rs").read_text()
    const = re.search(r"const ASSIST_DECLINED_KEYS: &\[&str\] = &\[(.*?)\];", src, re.S)
    assert const, "ASSIST_DECLINED_KEYS is not in src/bin/cli.rs"
    taken = set(re.findall(r'"([a-z_0-9]+)"', const.group(1)))
    assert written == taken


def test_one_warm_up_per_process_then_every_arm_is_timed_once_at_assists_own_default(runner, monkeypatch, tmp_path):
    """The timing protocol: ONE untimed warm-up call per process (kind `propagation`), made on the
    first row; every arm of every row after it is timed once. The configuration the report reads
    (`assist_default`) applies nothing after attach, so ASSIST runs at its own epsilon 1e-9 and not
    adam-assist's 1e-6. Mutation: warm up on every arm again (the old protocol) and the call count
    is 12 + 12, not 12 + 1; restore best-of-3 and every arm is called three times; put a setting in
    ASSIST_CONFIGS['assist_default'] and the later assertion fails."""
    rows = [plan_row(o, "NEA", dt, "none_detection_on") for o in ("Eros", "Nysa") for dt in (365.0, -365.0)]
    _out, propagated, _data = run_main(runner, monkeypatch, tmp_path, rows)
    n_timed = 2 * 2 * 6  # two objects, two horizons, six arms
    assert len(propagated) == n_timed + 1, len(propagated)
    # The warm-up is the very first call and repeats the first timed call's arguments.
    assert propagated[0] == propagated[1]
    per_arm = {}
    for _epoch, _target, _ephem, config, with_stm in propagated[1:]:
        per_arm[(config, with_stm)] = per_arm.get((config, with_stm), 0) + 1
    assert len(per_arm) == 6
    assert set(per_arm.values()) == {4}, per_arm
    assert runner.ASSIST_CONFIGS["assist_default"] == {}
    assert runner.ASSIST_CONFIGS["assist_asteroid_institute"]["epsilon"] == 1e-6
    monkeypatch.setattr(sys, "argv", ["run_assist.py", "x.json", "--n-timing-runs", "3"])
    with pytest.raises(SystemExit):
        runner.main()


class FakeSim:
    """A simulation whose integrate runs until it is stopped, or for `run_s` seconds."""

    run_s = 0.0

    def __init__(self):
        self.t = 0.0
        self.stopped = threading.Event()
        self.particles = [types.SimpleNamespace(x=1.0, y=0.0, z=0.0, vx=0.0, vy=0.0, vz=0.0)]

    def add(self, **_kw):
        pass

    def stop(self):
        self.stopped.set()

    def integrate(self, tmax):
        if not self.stopped.wait(self.run_s):
            self.t = tmax


def test_the_cap_stops_a_runaway_and_puts_nothing_of_ours_in_the_timed_loop(runner, monkeypatch):
    """The cap must not cost ASSIST time: no per-step callback (`sim.heartbeat`), and one watchdog
    thread for the process, never one started per row. It stops an integration that outlives the
    cap, and a finished row disarms it. Mutation: install a heartbeat again; start a thread on every
    arm; never stop the simulation; leave a finished row armed. Each fails its own assertion."""
    made = []

    def simulation():
        made.append(FakeSim())
        return made[-1]

    monkeypatch.setattr(runner.rebound, "Simulation", simulation, raising=False)
    monkeypatch.setattr(runner.assist, "Extras", lambda sim, ephem: types.SimpleNamespace(), raising=False)
    monkeypatch.setattr(runner, "apply_config", lambda sim, config: None)
    monkeypatch.setattr(runner.Watchdog, "POLL_S", 0.01)
    call = (np.zeros(3), np.zeros(3), 61200.0, 61230.0, None)

    before = threading.active_count()
    for _ in range(3):
        out = runner.propagate_assist(*call, walltime_cap_s=30.0)
        assert out[5] == pytest.approx(30.0)
        assert runner.WATCHDOG.armed is None, "a finished row disarms the watchdog"
    assert threading.active_count() == before + 1, "one watchdog for the process, none per row"

    monkeypatch.setattr(FakeSim, "run_s", 5.0)
    with pytest.raises(runner.WalltimeExceeded) as stopped:
        runner.propagate_assist(*call, walltime_cap_s=0.05)
    assert 0.05 <= stopped.value.elapsed_s < 4.0 and stopped.value.cap_s == 0.05
    assert not any(hasattr(sim, "heartbeat") for sim in made), "no per-step callback"


def test_the_wall_clock_cap_rides_the_timed_call_and_a_capped_row_is_timed_at_the_cap(runner, monkeypatch, tmp_path):
    """The cap (the floor, 10 s, when no prior timing seeds it) is on every call the runner makes,
    the timed one included. A row that hits it is a FAIL row timed at the cap, marked
    `walltime_cap_exceeded`, as GRSS's and layup's timeouts are timed at theirs.
    Mutation: drop `walltime_cap_s` from the timed call and the first assertion fails; leave the
    capped row's time null and the second fails."""
    rows = [plan_row("Eros", "NEA", dt, "none_detection_on") for dt in (30.0, 365.0)]
    run_main.cap_dts = (365.0,)
    try:
        got, _prop, _data = run_main(runner, monkeypatch, tmp_path, rows)
    finally:
        run_main.cap_dts = ()
    assert all(kw["walltime_cap_s"] == 10.0 for kw in run_main.calls), "the cap is on every call"
    capped = [r for r in got if r.get("assist_fail_reason") == "walltime_cap_exceeded"]
    assert len(capped) == 6 and all(r["dt_days"] == 365.0 for r in capped)
    for r in capped:
        assert r["status"] == "FAIL"
        assert r["assist_time_ms"] == 10_000.0 and r["assist_call_time_ms"] == 10_000.0
        assert r["assist_fail_cap_s"] == 10.0
    ok = [r for r in got if r["dt_days"] == 30.0]
    assert len(ok) == 6 and all(r["assist_time_ms"] == 1.0 and "status" not in r for r in ok)


def test_every_object_the_plan_names_runs_there_is_no_object_list(runner, monkeypatch, tmp_path):
    """The runner used to skip, silently, every plan object missing from a hard-coded list (2024 YR4,
    Toutatis, Phaethon and eight more never reached ASSIST and were named nowhere). Every object the
    plan carries now runs on every arm, whatever its name. Mutation: restore a name filter and the
    objects below lose their rows."""
    names = ("2024 YR4", "Toutatis", "Phaethon", "Not In Any List 7")
    rows = [plan_row(n, "NEO", 30.0, "none_detection_on", excluded=[]) for n in names]
    got, propagated, _ = run_main(runner, monkeypatch, tmp_path, rows)
    for n in names:
        mine = [r for r in got if r["object"] == n]
        assert {r["propagation_uncertainty"] for r in mine} == ARMS, n
        assert all("assist_native" in r and "assist_unsupported" not in r for r in mine), n
    assert len(propagated) == 4 * 6 + 1
    assert not hasattr(runner, "ALL_OBJECTS") and not hasattr(runner, "Obj")
    assert "SKIP" not in RUNNER.read_text()


def test_a_run_that_raises_is_a_named_row_with_its_time_never_a_row_left_out(runner, monkeypatch, tmp_path):
    """A generic exception from one arm's propagation wrote nothing: no row, no time, no name. It
    is now a row carrying the error in `assist_unsupported` and the time the attempt took, and the
    other arms and horizons are unaffected. Mutation: swallow the exception again and the six
    failure rows vanish."""
    rows = [plan_row("Eros", "NEO", dt, "none_detection_on", excluded=[]) for dt in (30.0, 365.0)]
    run_main.fail_dts = (365.0,)
    try:
        got, _prop, _data = run_main(runner, monkeypatch, tmp_path, rows)
    finally:
        run_main.fail_dts = ()
    failed = [r for r in got if r.get("assist_unsupported")]
    assert len(failed) == 6 and {r["dt_days"] for r in failed} == {365.0}
    assert {r["propagation_uncertainty"] for r in failed} == ARMS
    for r in failed:
        assert r["assist_unsupported"] == "RuntimeError: REBOUND blew up"
        assert isinstance(r["assist_time_ms"], float) and r["assist_time_ms"] >= 0.0
        assert "assist_native" not in r
    ok = [r for r in got if r["dt_days"] == 30.0]
    assert len(ok) == 6 and all("assist_unsupported" not in r for r in ok)
