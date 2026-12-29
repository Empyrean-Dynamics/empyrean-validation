"""run_jorbit: A1 to A3 through jorbit's own non-gravitational acceleration, a self-perturber left
out of its own forces, every site's observer position from the harness, one worker per object."""

import importlib.util
import json
import pathlib
import sys

import pytest

RUNNER = pathlib.Path(__file__).resolve().parents[1] / "run_jorbit.py"


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_jorbit", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def eph(obj, obs, dt):
    return {
        "object": obj,
        "population": "NEO",
        "epoch_mjd_tdb": 61200.0,
        "test_type": "ephemeris",
        "observer": obs,
        "dt_days": dt,
        "propagation_uncertainty": "none_detection_on",
        "ref_ra_rad": 1.0,
        "ref_dec_rad": 0.1,
    }


def test_source_version_names_jorbit_jax_and_jaxlib_never_blank(runner):
    v = runner._jorbit_source_version()
    for part in ("jorbit ", "jax ", "jaxlib ", "DE440+SB441-N16"):
        assert part in v


# ── one worker process per object (bounded memory) ──────────


def prop(obj, dt, unc="none_detection_on"):
    return {
        "object": obj, "population": "NEO", "epoch_mjd_tdb": 61200.0,
        "test_type": "propagation", "dt_days": dt, "t_mjd_tdb": 61200.0 + dt,
        "propagation_uncertainty": unc,
        "ic_pos_au": [1.0, 0.1, 0.0], "ic_vel_au_d": [0.0, 0.0172, 0.0],
    }


def _plan(tmp_path):
    rows = [
        prop("A", 10.0),
        dict(eph("A", "500", 10.0), t_mjd_tdb=61210.0, ic_pos_au=[1.0, 0.1, 0.0], ic_vel_au_d=[0.0, 0.0172, 0.0]),
        dict(eph("A", "F51", 10.0), t_mjd_tdb=61210.0, ic_pos_au=[1.0, 0.1, 0.0], ic_vel_au_d=[0.0, 0.0172, 0.0]),
        prop("B", 10.0),
        prop("A", 20.0, unc="first_order_detection_on"),  # covariance row: skipped
        {"object": "B", "test_type": "orbit_determination", "propagation_uncertainty": None},
        prop("B", -10.0),
    ]
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(rows))
    # The sidecar: the harness's prepared inputs, the observer position among them for ephemeris rows.
    side = [{"object": r["object"], "test_type": r["test_type"], "dt_days": r["dt_days"],
             "observer": r.get("observer"),
             "tool_inputs": {"jorbit": {"observer_ssb_au": [-1.0, -0.09, -0.04]} if r.get("observer") else {},
                             "oorb": {"pos": [9.0, 9.0, 9.0]}}}
            for r in rows if r["test_type"] in ("propagation", "ephemeris")]
    (tmp_path / "inputs.json").write_text(json.dumps(side))
    return p, rows


def _main(runner, monkeypatch, tmp_path, fake):
    plan, rows = _plan(tmp_path)
    out = tmp_path / "out.json"
    calls = []

    def spy(name, items, data_dir, timeout_s, call_cap_s=None):
        calls.append((name, [i for i, _ in items], [r for _, r in items]))
        return fake(name, items)

    monkeypatch.setattr(runner, "_run_object", spy)
    monkeypatch.setattr(sys, "argv", ["run_jorbit.py", "--input", str(plan), "--output", str(out),
                                      "--tool-inputs", str(tmp_path / "inputs.json"),
                                      "--data-dir", str(tmp_path)])
    rc = runner.main()
    return rc, calls, (json.loads(out.read_text()) if out.exists() else None)


def test_each_object_replays_in_its_own_worker_and_every_site_goes_with_it(runner, monkeypatch, tmp_path):
    def fake(name, items):
        return {str(i): {"jorbit_time_ms": 1.0, "jorbit_pos_au": [float(i), 0.0, 0.0]} for i, _ in items}, 100.0, None

    rc, calls, out = _main(runner, monkeypatch, tmp_path, fake)
    assert rc == 0
    # One worker per object, carrying that object's propagation rows and EVERY ephemeris row: the
    # ground site rides with the geocentre (it used to become one "not attempted" row).
    assert [c[0] for c in calls] == ["A", "B"]
    assert calls[0][1] == [0, 1, 2] and calls[1][1] == [3, 5]
    assert not any("jorbit_not_attempted" in r for r in out)
    # The worker is handed the jorbit input only, never another tool's.
    for row in calls[0][2]:
        assert set(row["tool_inputs"]) == {"jorbit"}
    assert calls[0][2][2]["tool_inputs"]["jorbit"]["observer_ssb_au"] == [-1.0, -0.09, -0.04]
    # Plan order, the OD row kept without a result.
    assert [(r["object"], r["test_type"], r.get("observer")) for r in out] == [
        ("A", "propagation", None), ("A", "ephemeris", "500"), ("A", "ephemeris", "F51"),
        ("B", "propagation", None), ("B", "orbit_determination", None), ("B", "propagation", None)]
    assert out[0]["jorbit_pos_au"] == [0.0, 0.0, 0.0] and out[5]["jorbit_pos_au"] == [5.0, 0.0, 0.0]
    for r in out:
        assert "tool_inputs" not in r, "inputs are not results"
    for r in (out[0], out[1], out[2], out[3], out[5]):
        assert r["jorbit_version"] == r["source_version"]
        assert r["jorbit_settings"] == runner.JORBIT_SETTINGS
    assert "jorbit_pos_au" not in out[4]


def test_the_runner_needs_the_sidecar_and_a_missing_observer_position_is_named(runner, monkeypatch, tmp_path):
    import io

    monkeypatch.setattr(sys, "argv", ["run_jorbit.py", "--input", str(tmp_path / "p.json"),
                                      "--data-dir", str(tmp_path)])
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    with pytest.raises(SystemExit):
        runner.main()
    # A row with no observer position is a named unsupported row, never a computed one.
    row = {**eph("A", "F51", 1.0), "ic_pos_au": [1.0, 0, 0], "ic_vel_au_d": [0, 0.017, 0],
           "tool_inputs": {"jorbit": {}}}
    got = runner._ephemeris_with_jorbit(row)
    assert got == {"jorbit_unsupported": "the plan row's jorbit input carries no observer position"}


def test_a_self_perturber_goes_to_a_worker_with_its_own_body_left_out_not_refused(runner, monkeypatch, tmp_path):
    """Iris (the plan excludes NAIF 2000007 from its own forces) is one of the sixteen perturbers
    jorbit integrates: its rows go to the worker like any other, which builds a fifteen-body list for
    them. No row is refused for being a self-perturber. Mutation: restore the refusal and the
    worker is never called for Iris."""
    rows = [
        {"object": "Iris", "test_type": "propagation", "propagation_uncertainty": "none_detection_on",
         "dt_days": 10.0, "t_mjd_tdb": 61210.0, "excluded_perturbers_naif": [2000007]},
        {"object": "Eros", "test_type": "propagation", "propagation_uncertainty": "none_detection_on",
         "dt_days": 10.0, "t_mjd_tdb": 61210.0},
    ]
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(rows))
    (tmp_path / "inputs.json").write_text("[]")
    out = tmp_path / "out.json"
    calls = []

    def spy(name, items, data_dir, timeout_s, call_cap_s=None):
        calls.append(name)
        return {str(i): {"jorbit_time_ms": 1.0} for i, _ in items}, 100.0, None

    monkeypatch.setattr(runner, "_run_object", spy)
    monkeypatch.setattr(sys, "argv", ["run_jorbit.py", "--input", str(plan), "--output", str(out),
                                      "--tool-inputs", str(tmp_path / "inputs.json"),
                                      "--data-dir", str(tmp_path)])
    assert runner.main() == 0
    got = json.loads(out.read_text())
    assert calls == ["Iris", "Eros"]
    assert all("jorbit_unsupported" not in r for r in got)
    assert not hasattr(runner, "SELF_PERTURBER_UNSUPPORTED")
    assert runner.left_out_ids(rows[0]) == (2000007,)
    assert runner.left_out_ids(rows[1]) == ()
    assert runner.left_out_ids({"excluded_perturbers_naif": [2000433]}) == ()


def test_a_failed_worker_marks_only_its_own_objects_rows(runner, monkeypatch, tmp_path):
    def fake(name, items):
        if name == "A":
            return {}, None, "jorbit worker for A exited -9: LLVM ERROR"
        return {str(i): {"jorbit_time_ms": 1.0} for i, _ in items}, 90.0, None

    rc, _calls, out = _main(runner, monkeypatch, tmp_path, fake)
    assert rc == 0
    a_rows = [r for r in out[:3]]
    assert all(r["jorbit_unsupported"] == "jorbit worker for A exited -9: LLVM ERROR" for r in a_rows)
    assert all("jorbit_time_ms" not in r for r in a_rows)
    b_rows = [out[3], out[5]]
    assert all("jorbit_unsupported" not in r and r["jorbit_time_ms"] == 1.0 for r in b_rows)


def test_a_broken_offline_setup_stops_the_run(runner, monkeypatch, tmp_path):
    def fake(name, items):
        raise runner.OfflineSetupFailed("ERROR: jorbit cannot run offline: de440.bsp missing")

    rc, calls, out = _main(runner, monkeypatch, tmp_path, fake)
    assert rc == 1 and len(calls) == 1 and out is None


def test_a_worker_without_kernels_reports_offline_setup_not_a_row_failure(runner, tmp_path):
    # A real worker process: the kernel check fails before jorbit is imported.
    with pytest.raises(runner.OfflineSetupFailed):
        runner._run_object("A", [[0, prop("A", 10.0)]], tmp_path / "empty", 120.0)


JORBIT_DATA = __import__("os").environ.get("JORBIT_DATA_DIR")


@pytest.mark.skipif(not JORBIT_DATA, reason="set JORBIT_DATA_DIR to the jorbit folder (jorbit venv)")
def test_a_real_worker_integrates_and_the_parent_never_imports_jorbit(runner):
    import sys

    rows = [[0, prop("A", 10.0)], [1, prop("A", -10.0)]]
    updates, peak, failure = runner._run_object("A", rows, pathlib.Path(JORBIT_DATA), 600.0)
    assert failure is None and peak and peak > 0
    assert set(updates) == {"0", "1"}
    n0, n1 = updates["0"]["jorbit_native"], updates["1"]["jorbit_native"]
    assert len(n0["pos"]) == 3 and n0["pos"] != n1["pos"]
    assert (n0["frame"], n0["origin"], n0["time_scale"], n0["distance_unit"]) == ("icrf", "ssb", "tdb", "au")
    assert "jorbit_vs_horizons_km" not in updates["0"]
    assert "jorbit" not in sys.modules and "jax" not in sys.modules


def test_the_jorbit_time_wrapper_converts_nothing_bit_for_bit():
    """The value in equals the value out, bit for bit, and the label is TDB."""
    import struct
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from jorbit_input import jorbit_time

    jds = [2460000.123456789, 2451545.0, 2469999.999999999, 2400000.5]
    t = jorbit_time(jds)
    assert t.scale == "tdb"
    out = [t.jd1[i] + t.jd2[i] for i in range(len(jds))]
    assert [struct.pack("<d", float(a)) for a in out] == [struct.pack("<d", a) for a in jds]


# JPL's solutions, as the plan carries them (au/day^2 and the g(r) constants).
G_INVERSE_SQUARE = {"ic_g_alpha": 1.0, "ic_g_r0": 1.0, "ic_g_m": 2.0, "ic_g_n": 0.0, "ic_g_k": 0.0}
G_COMET = {"ic_g_alpha": 0.1112620426, "ic_g_r0": 2.808, "ic_g_m": 2.15, "ic_g_n": 5.093, "ic_g_k": 4.6142}


def test_an_inverse_square_a_term_is_held_and_any_other_law_or_a_delay_is_named_unsupported(runner):
    """jorbit's `nongrav_acceleration` is A1 to A3 with g = 1/r^2 and no delay. Phaethon and
    Apophis (inverse-square, Apophis with n set but k = 0) run; Toutatis (comet g(r)) and a row with
    a delay are named with the harness's wording and never run. Mutation: accept any g(r), drop the
    delay check, or refuse an inverse-square row, and this fails."""
    ok = {"object": "Phaethon", "ic_a2": -6.3e-15, **G_INVERSE_SQUARE}
    assert runner.jorbit_unsupported_reason(ok) is None
    assert runner.jorbit_unsupported_reason({**ok, "ic_g_n": 5.093}) is None  # Apophis: k = 0
    assert runner.jorbit_unsupported_reason({"object": "Eros", "ic_a1": 0.0, "ic_a2": None}) is None
    why = runner.jorbit_unsupported_reason({"object": "Toutatis", "ic_a2": 1e-14, **G_COMET})
    assert why == "force model not supported: g(r)"
    assert runner.jorbit_unsupported_reason({**ok, "ic_non_grav_dt": 28.5}) == "force model not supported: DT"
    assert (runner.jorbit_unsupported_reason({**G_COMET, "ic_a1": 1e-9, "ic_non_grav_dt": -14.1})
            == "force model not supported: DT, g(r)")
    assert runner.jorbit_unsupported_reason({"ic_a1": 1e-9, "ic_g_alpha": None}) == "force model not supported: g(r)"
    assert runner.nongrav_terms({"ic_a1": None, "ic_a2": -6.3e-15}) == (0.0, -6.3e-15, 0.0)


def test_the_jorbit_timers_wrap_only_the_call_after_one_untimed_warm_up(runner):
    """The timing protocol on jorbit: the particle is built before the timer, the process's first
    call of the kind runs once untimed (JIT) through the shared once-per-process helper, then every
    call runs once inside the timer, and the result is waited for. Mutation: move `t0 =` above
    `_build_particle(` (JIT and setup back in the timer) and the order assertion fails; drop the
    warm-up and the count fails; call the call itself, not the helper, before the timer and the
    warm-up is per row again and the helper assertion fails."""
    import inspect

    for fn, call, kind in ((runner._propagate_with_jorbit, "particle.integrate(", "propagation"),
                           (runner._ephemeris_with_jorbit, "particle.ephemeris(", "ephemeris")):
        src = inspect.getsource(fn)
        assert src.count(call) == 2, fn.__name__  # warm-up + timed
        assert src.count(f'warm_up.once("{kind}", lambda:') == 1, fn.__name__
        assert src.index("_build_particle(row)") < src.index(call) < src.index("t0 = time.perf_counter()"), fn.__name__
        assert src.index(f'warm_up.once("{kind}"') < src.index("t0 = time.perf_counter()"), fn.__name__
        assert src.count("t0 = time.perf_counter()") == 1 and src.count("ms = (time.perf_counter() - t0)") == 1
    assert "block_until_ready" in inspect.getsource(runner._block)


# ── real jorbit: hardcoded states from the plan (no data files), the registered kernels ──

AU_KM = 149597870.7


def _km(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5 * AU_KM


# Vesta (the plan's row dt = +30 d; it excludes its own NAIF id 2000004) and its Horizons position.
VESTA = {
    "object": "Vesta", "test_type": "propagation", "epoch_mjd_tdb": 58849.0, "t_mjd_tdb": 58879.0,
    "dt_days": 30.0, "propagation_uncertainty": "none_detection_on",
    "ic_pos_au": [1.2398061302988215, 2.1406869314716226, 0.6904672131231104],
    "ic_vel_au_d": [-0.008787643183723836, 0.004460680990757415, 0.0029270729787676947],
    "excluded_perturbers_naif": [2000004],
}
VESTA_REF = [0.9670768412237744, 2.257354390195268, 0.7726356828642159]
# Phaethon +10 y, with JPL's A2 under the inverse-square law, and its Horizons position.
PHAETHON = {
    "object": "Phaethon", "test_type": "propagation", "epoch_mjd_tdb": 60728.0, "t_mjd_tdb": 64378.0,
    "dt_days": 3650.0, "propagation_uncertainty": "none_detection_on",
    "ic_pos_au": [0.07967636977563433, 0.8247803468572216, 0.36103476060161627],
    "ic_vel_au_d": [-0.010639370351082018, -0.014148991770928413, -0.010227279119430659],
    "ic_a1": 0.0, "ic_a2": -6.310545510358614e-15, "ic_a3": 0.0, **G_INVERSE_SQUARE,
}
PHAETHON_REF = [0.2414091209220918, 1.01171172623693, 0.5042234938582358]


def _one(runner, row, observer=None):
    row = {**row, "tool_inputs": {"jorbit": {"observer_ssb_au": observer} if observer else {}}}
    updates, peak, failure = runner._run_object("X", [[0, row]], pathlib.Path(JORBIT_DATA), 900.0)
    assert failure is None, failure
    return updates["0"]


@pytest.mark.skipif(not JORBIT_DATA, reason="set JORBIT_DATA_DIR to the jorbit folder (jorbit venv)")
def test_a_self_perturber_is_integrated_without_itself_and_lands_near_horizons(runner):
    """Left in its own forces jorbit returns Vesta hundreds of millions of km off with no error
    (measured: 3e8 to 6.5e9 km); with its own body out of the perturber list it is 0.001 km from
    Horizons at +30 d. Mutation: build the particle with jorbit's default list for this row and
    the distance below fails by eight orders of magnitude."""
    got = _one(runner, VESTA)
    assert "jorbit_unsupported" not in got
    d = _km(got["jorbit_native"]["pos"], VESTA_REF)
    assert d < 1.0, d
    # The same row with the exclusion removed is the garbage the guard exists for.
    kept = {k: v for k, v in VESTA.items() if k != "excluded_perturbers_naif"}
    bad = _one(runner, kept)
    assert "jorbit_native" not in bad or _km(bad["jorbit_native"]["pos"], VESTA_REF) > 1.0e5, bad


@pytest.mark.skipif(not JORBIT_DATA, reason="set JORBIT_DATA_DIR to the jorbit folder (jorbit venv)")
def test_the_a_terms_move_phaethon_toward_horizons_through_jorbits_own_acceleration(runner):
    """Phaethon +10 y: gravity only 70.8 km from Horizons, with A2 through `nongrav_acceleration`
    2.0 km (measured). Mutation: drop the A terms from the state's kwargs, or the acceleration
    from the Partial, and the first number is what comes back."""
    with_ng = _km(_one(runner, PHAETHON)["jorbit_native"]["pos"], PHAETHON_REF)
    without = _km(_one(runner, {**PHAETHON, "ic_a2": 0.0})["jorbit_native"]["pos"], PHAETHON_REF)
    assert with_ng < 10.0 < 50.0 < without, (with_ng, without)


# The engine's observer positions (ICRF about the SSB, au) at MJD 60030 TDB, as the harness hands them.
OBS_500 = [-1.00150238016017390e0, -9.23028482431451081e-2, -3.97759624529613748e-2]
OBS_F51 = [-1.00146688506759896e0, -9.22845222348243482e-2, -3.97610543038376327e-2]


def _direction(target, observer):
    import math

    d = [t - o for t, o in zip(target, observer)]
    r = math.sqrt(sum(x * x for x in d))
    return math.atan2(d[1], d[0]) % math.tau, math.asin(d[2] / r)


@pytest.mark.skipif(not JORBIT_DATA, reason="set JORBIT_DATA_DIR to the jorbit folder (jorbit venv)")
def test_every_site_uses_the_observer_position_the_harness_handed_over(runner):
    """A particle at rest 0.02 au from the geocentre at the ephemeris epoch: jorbit's sky position
    for each site is the direction from THAT site's position, to under a milliarcsecond (the two
    sites are 3.6e-5 au apart, so 1.8e-3 rad at 0.02 au), and the two sites differ.
    Mutation: ignore the observer position, or use one position for every site, and one of the two
    assertions fails."""
    import math

    target = [OBS_500[0] + 0.02, OBS_500[1], OBS_500[2]]
    row = {"object": "X", "test_type": "ephemeris", "epoch_mjd_tdb": 60030.0, "t_mjd_tdb": 60030.0,
           "dt_days": 0.0, "observer": "500", "propagation_uncertainty": "none_detection_on",
           "ic_pos_au": target, "ic_vel_au_d": [0.0, 0.0, 0.0]}
    got = {}
    for code, obs in (("500", OBS_500), ("F51", OBS_F51)):
        sky = _one(runner, {**row, "observer": code}, observer=obs)["jorbit_native_sky"]
        want = _direction(target, obs)
        mas = math.degrees(math.hypot((((sky["ra"] - want[0] + math.pi) % math.tau) - math.pi) * math.cos(want[1]), sky["dec"] - want[1])) * 3.6e6
        assert mas < 1.0, (code, mas)
        got[code] = (sky["ra"], sky["dec"])
    sep = math.degrees(math.hypot((((got["500"][0] - got["F51"][0] + math.pi) % math.tau) - math.pi) * math.cos(got["500"][1]),
                                  got["500"][1] - got["F51"][1])) * 3.6e6
    assert sep > 100.0, sep  # ~ 3.6e-5 au / 0.02 au = 1.8e-3 rad of parallax


@pytest.mark.skipif(not JORBIT_DATA, reason="set JORBIT_DATA_DIR to the jorbit folder (jorbit venv)")
def test_the_ephemeris_window_and_ephemeris_defaults_are_the_particles_own(runner):
    """The runner builds its own `Ephemeris` (a left-out body, A terms) over the window `Particle`
    and `Ephemeris` default to, so every row sees one window. Run in a worker's own interpreter."""
    import subprocess

    code = (
        "import sys, inspect\n"
        f"sys.path.insert(0, {str(RUNNER.parent)!r})\n"
        "import run_jorbit as r\n"
        f"import pathlib; r._load_jorbit_offline(pathlib.Path({JORBIT_DATA!r}))\n"
        "P = inspect.signature(r.jorbit.Particle.__init__).parameters\n"
        "E = inspect.signature(r.jorbit.Ephemeris.__init__).parameters\n"
        "print(P['earliest_time'].default.iso[:10], P['latest_time'].default.iso[:10], "
        "E['earliest_time'].default.iso[:10], E['latest_time'].default.iso[:10])\n"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[-4:] == [runner.EPHEMERIS_EARLIEST, runner.EPHEMERIS_LATEST] * 2


# ── the cap on one call: a hopeless row costs its cap and ends its own chain only ──

FAKE_WORKER = """
import json, sys, time
a = sys.argv
job = json.load(open(a[a.index("--worker-job") + 1]))
out = open(a[a.index("--worker-result") + 1], "a", buffering=1)
out.write(json.dumps({"ready": True}) + "\\n")
for idx, r in job["rows"]:
    if abs(r["dt_days"]) >= 100 and r["dt_days"] > 0:
        time.sleep(60)   # a call that never comes back
    out.write(json.dumps({"idx": idx, "update": {"jorbit_time_ms": 1.0}}) + "\\n")
out.write(json.dumps({"done": True, "peak_rss_mb": 5.0}) + "\\n")
"""


def test_a_hopeless_call_is_a_named_row_at_its_cap_and_ends_only_its_own_direction(runner, tmp_path, monkeypatch):
    """Rows are run from the shortest span outward. The +100 d call never returns: it is stopped at
    the cap and written as a named failure carrying the cap as its time; the longer forward span is
    named not run; the backward rows, run in a new worker, all run. Mutation: lose the per-call
    cap (a per-object timeout only) and every row of the object is lost; run longest-first and
    the short rows are lost with the long one."""
    fake = tmp_path / "fake_worker.py"
    fake.write_text(FAKE_WORKER)
    monkeypatch.setattr(runner, "__file__", str(fake))
    items = [[i, {**prop("A", dt), "dt_days": dt}] for i, dt in enumerate([365.0, -365.0, 10.0, 100.0, -10.0, 30.0, -100.0])]
    updates, peak, failure = runner._run_object("A", items, tmp_path, 120.0, call_cap_s=2.0)
    assert failure is None
    by = {items[int(k)][1]["dt_days"]: v for k, v in updates.items()}
    assert by[10.0] == {"jorbit_time_ms": 1.0} and by[30.0] == {"jorbit_time_ms": 1.0}
    assert by[100.0]["jorbit_unsupported"] == "call cap exceeded: no result after 2 s"
    assert by[100.0]["jorbit_time_ms"] == 2000.0
    assert by[365.0] == {"jorbit_unsupported": runner.SHORTER_CAPPED}
    assert all(by[d] == {"jorbit_time_ms": 1.0} for d in (-10.0, -100.0, -365.0))
    # The worker that was stopped wrote no peak memory: none is claimed.
    assert len(updates) == len(items) and peak is None


def test_the_cap_orders_and_skips_by_chain_and_span(runner):
    rows = [[0, {"test_type": "propagation", "dt_days": 30.0}], [1, {"test_type": "ephemeris", "dt_days": 30.0}],
            [2, {"test_type": "propagation", "dt_days": -30.0}], [3, {"test_type": "propagation", "dt_days": 5.0}],
            [4, {"test_type": "propagation", "dt_days": 30.0, "observer": "F51"}]]
    order = [i for i, _ in runner.order_for_cap(rows)]
    assert order.index(3) < order.index(0) and sorted(order) == [0, 1, 2, 3, 4]
    skips = runner._cap_skips(rows, rows[0][1], done=set())
    # The same direction, state and sky alike: a sky position is the same integration again. The same
    # span is named so, never "shorter"; the other direction and the shorter span are left to run.
    assert skips == {"1": {"jorbit_unsupported": runner.SAME_CAPPED}, "4": {"jorbit_unsupported": runner.SAME_CAPPED}}
    # A span's propagation runs before its ephemerides, so a hopeless span is found once.
    assert order.index(0) < order.index(1)


def test_a_workers_exit_reason_never_quotes_its_set_up_lines(runner):
    """A killed worker's reason once quoted the kernel lines it printed at start, with their paths."""
    setup = "jorbit: kernels from /home/x/data\n  ok       de440.bsp   /home/x/data/de440.bsp -> astropy\n"
    assert runner._exit_reason("A", -9, setup) == "jorbit worker for A exited -9"
    assert runner._exit_reason("A", 1, setup + "LLVM ERROR: no memory\n") == (
        "jorbit worker for A exited 1: LLVM ERROR: no memory"
    )
