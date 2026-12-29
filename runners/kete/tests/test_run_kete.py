"""run_kete: every row states kete's version and configuration."""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_kete", HERE / "run_kete.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DATA = os.environ.get("KETE_DATA_DIR")


def _run_main(tmp_path, plan_rows, *flags, out_name="o.json"):
    """run_kete.py in a fresh process (kete loads its kernels once, at import),
    with a HOME of its own so kete's default cache cannot stand in for the staged
    one. Returns the emitted rows."""
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(plan_rows))
    out = tmp_path / out_name
    env = {k: v for k, v in os.environ.items() if k != "KETE_CACHE_DIR"}
    env["HOME"] = str(tmp_path / "home")
    r = subprocess.run(
        [sys.executable, str(HERE / "run_kete.py"), "--input", str(plan), "--output", str(out),
         "--data-dir", DATA, *flags],
        capture_output=True, text=True, timeout=300, env=env,
    )
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(out.read_text())


@pytest.mark.skipif(not DATA, reason="set KETE_DATA_DIR to the kete folder (kete venv)")
def test_every_emitted_row_carries_version_and_settings(runner, tmp_path):
    # A row kind kete does not replay: emitted, untouched, and still stamped.
    rows = _run_main(tmp_path, [{"object": "Eros", "test_type": "orbit_determination_radar",
                                 "propagation_uncertainty": None}])
    assert len(rows) == 1
    assert rows[0]["kete_version"] == rows[0]["source_version"]
    settings = rows[0]["kete_settings"]
    for key in ("force_model", "self_perturbers", "non_grav", "ephemeris", "od"):
        assert settings[key] == runner.KETE_SETTINGS[key]
    assert settings["asteroid_masses"].startswith("16 (SB441-N16)")


def test_kete_imported_before_its_cache_is_staged_is_refused(runner, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "kete", object())
    with pytest.raises(runner.KeteDataError, match="before the runner staged its cache"):
        runner._load_kete(tmp_path)


# ── the sixteen masses and the self-perturbers (no kete needed) ──────────


def test_the_sixteen_masses_are_kete_five_plus_eleven_registered(runner):
    assert len(runner.SB441_N16) == 16 and len(set(runner.SB441_N16)) == 16
    assert set(runner.KETE_OWN_FIVE) | set(runner.KETE_REGISTERED) == set(runner.SB441_N16)
    assert not set(runner.KETE_OWN_FIVE) & set(runner.KETE_REGISTERED)
    assert len(runner.KETE_MASS_IDS) == 16
    assert 20000704 in runner.KETE_MASS_IDS and 2000007 in runner.KETE_MASS_IDS
    assert 2000004 not in runner.KETE_MASS_IDS  # Vesta rides kete's own Horizons id


@pytest.mark.parametrize(
    "excluded, kete_ids",
    [([2000007], [2000007]),            # Iris: one of the eleven the runner registers, id 2000000+n
     ([2000004], [20000004]),           # Vesta: kete's own five ride Horizons ids 20000000+n
     ([2000002], [20000002]), ([2000010], [20000010]),
     ([2000511], [2000511]), ([], []), ([2000005], []), (None, [])],
)
def test_the_plan_names_the_mass_to_leave_out_by_its_own_kete_id(runner, excluded, kete_ids):
    row = {"object": "X", "test_type": "propagation"}
    if excluded is not None:
        row["excluded_perturbers_naif"] = excluded
    assert runner.left_out_ids(row) == kete_ids
    assert set(kete_ids) <= runner.KETE_MASS_IDS
    assert not hasattr(runner, "kete_unsupported_reason"), "the self-perturber refusal is gone"


class _MassTable:
    """kete's process-wide mass table, as the runner reads and writes it."""

    def __init__(self, ids):
        self.rows = {i: (1e-10, 1e-6) for i in ids}
        self.writes = []
        table = self

        class _Core:
            @staticmethod
            def registered_masses():
                return [(f"b{i}", i, m, r) for i, (m, r) in table.rows.items()]

        class _Prop:
            @staticmethod
            def register_custom_mass(naif, mass, radius):
                table.writes.append((naif, mass, radius))
                table.rows[naif] = (mass, radius)

        self._core, self.propagation = _Core, _Prop


def test_a_mass_left_out_is_zero_inside_the_block_and_restored_after_even_on_error(runner, monkeypatch):
    """The table is process-wide: Vesta's own mass is zero for Vesta's rows and exactly what it was
    for every row after, whether the block ends or raises. Mutation: skip the restore and the table
    stays zero for the next object; skip the zeroing and the in-block mass is unchanged."""
    table = _MassTable(runner.KETE_MASS_IDS)
    table.rows[20000004] = (1.3e-10, 2.6e-6)
    monkeypatch.setattr(runner, "kete", table)
    with runner.masses_left_out([20000004]):
        assert table.rows[20000004] == (0.0, 0.0)
        assert table.rows[20000001] == (1e-10, 1e-6), "no other body is touched"
    assert table.rows[20000004] == (1.3e-10, 2.6e-6)
    with pytest.raises(RuntimeError):
        with runner.masses_left_out([20000004]):
            raise RuntimeError("an impact")
    assert table.rows[20000004] == (1.3e-10, 2.6e-6)
    # Nothing to leave out writes nothing at all.
    table.writes.clear()
    with runner.masses_left_out([]):
        pass
    assert table.writes == []


def test_a_mass_kete_does_not_hold_is_refused_by_name(runner, monkeypatch):
    monkeypatch.setattr(runner, "kete", _MassTable([20000001]))
    with pytest.raises(runner.KeteDataError, match="20000004"):
        with runner.masses_left_out([20000004]):
            pass


def test_pluto_is_registered_and_kete_must_then_hold_it(runner):
    class Pluto(_MassTable):
        def __init__(self, hold):
            super().__init__([20000001])
            self.asked = []
            table = self
            real = self.propagation.register_custom_mass

            class _Prop:
                register_custom_mass = staticmethod(real)

                @staticmethod
                def register_mass(naif):
                    table.asked.append(naif)
                    if hold:
                        table.rows[naif] = (7.3e-9, 0.0)

            self.propagation = _Prop

    ok = Pluto(True)
    runner.register_pluto(ok)
    assert ok.asked == [9] and runner.PLUTO_NAIF == 9
    with pytest.raises(runner.KeteDataError, match="Pluto"):
        runner.register_pluto(Pluto(False))


class _FakeKete:
    """kete's mass registry, as the runner calls it."""

    def __init__(self, table_ids, drop=None):
        self.registered = [(f"b{n}", 20000000 + n, 1e-10, 1e-6) for n in (1, 2, 4, 10, 704)]
        self.calls = []
        self.drop = drop
        table = [(f"b{i}", i, 1e-11 * (i % 1000), 1e-7) for i in table_ids]
        fake = self

        class _Core:
            @staticmethod
            def known_masses():
                return table

            @staticmethod
            def registered_masses():
                return [*fake.registered, ("sun", 10, 1.0, 0.0)]

        class _Prop:
            @staticmethod
            def register_custom_mass(naif, mass, radius):
                fake.calls.append((naif, mass, radius))
                if naif != fake.drop:
                    fake.registered.append((f"c{naif}", naif, mass, radius))

        self._core, self.propagation = _Core, _Prop


def test_the_eleven_are_registered_with_kete_own_masses(runner):
    fake = _FakeKete([20000000 + n for n in runner.SB441_N16])
    ids = runner.register_sb441_n16(fake)
    assert ids == sorted(runner.KETE_MASS_IDS)
    assert [c[0] for c in fake.calls] == [2000000 + n for n in runner.KETE_REGISTERED]
    for naif, mass, radius in fake.calls:
        assert (mass, radius) == (1e-11 * ((naif - 2000000 + 20000000) % 1000), 1e-7)


def test_a_body_missing_from_kete_table_is_named(runner):
    fake = _FakeKete([20000000 + n for n in runner.SB441_N16 if n != 65])
    with pytest.raises(runner.KeteDataError, match="20000065"):
        runner.register_sb441_n16(fake)


def test_a_registry_short_of_sixteen_is_refused(runner):
    fake = _FakeKete([20000000 + n for n in runner.SB441_N16], drop=2000087)
    with pytest.raises(runner.KeteDataError, match="not the sixteen"):
        runner.register_sb441_n16(fake)


# Vesta from the plan (dt = +30 d; the plan excludes its own NAIF id 2000004) and its Horizons
# position, ICRF about the barycentre, au.
VESTA = {
    "object": "Vesta", "test_type": "propagation", "epoch_mjd_tdb": 58849.0, "t_mjd_tdb": 58879.0,
    "dt_days": 30.0, "propagation_uncertainty": "none_detection_on",
    "ic_pos_au": [1.2398061302988215, 2.1406869314716226, 0.6904672131231104],
    "ic_vel_au_d": [-0.008787643183723836, 0.004460680990757415, 0.0029270729787676947],
    "excluded_perturbers_naif": [2000004],
}
VESTA_REF = [0.9670768412237744, 2.257354390195268, 0.7726356828642159]
# 2008 LC18 at -15 y: 413.8 km from Horizons without Pluto, 0.38 km with it (measured).
LC18 = {
    "object": "2008 LC18", "test_type": "propagation", "epoch_mjd_tdb": 60200.0,
    "t_mjd_tdb": 60200.0 - 5475.0, "dt_days": -5475.0, "propagation_uncertainty": "none_detection_on",
}


def _ecliptic_to_icrf(p):
    import math

    s, c = math.sin(84381.448 * math.pi / 648000.0), math.cos(84381.448 * math.pi / 648000.0)
    return [p[0], c * p[1] - s * p[2], s * p[1] + c * p[2]]


@pytest.mark.skipif(not DATA, reason="set KETE_DATA_DIR to the kete folder (kete venv)")
def test_kete_runs_sixteen_masses_pluto_and_leaves_vesta_out_of_its_own_forces(runner, tmp_path):
    """A plain orbit propagates finite with the sixteen masses and Pluto. Vesta, which the plan
    excludes from its own forces, now runs: with its own mass zeroed it lands 1 km or less from
    Horizons at +30 d (with its mass on, kete stops at "impact with 20000004"), and the plain row
    after it is bit-for-bit the plain row before it, so the mass table was put back.
    Mutation: skip the zeroing and the Vesta row has no result; skip the restore and the third
    row differs from the first."""
    base = {"epoch_mjd_tdb": 61200.0, "dt_days": -365.0, "t_mjd_tdb": 60835.0,
            "ic_pos_au": [2.5, 0.0, 0.0], "ic_vel_au_d": [0.0, 0.0108, 0.0005],
            "propagation_uncertainty": "none_detection_on", "test_type": "propagation"}
    plain, vesta, plain_after = _run_main(
        tmp_path, [{**base, "object": "Plain"}, VESTA, {**base, "object": "Plain after"}])
    native = plain["kete_native"]
    assert all(abs(x) < 10 for x in native["pos"]), plain
    # labelled as kete holds it; no converted position and no comparison is written
    # kete 3.3.0's `propagate_n_body` returns the ecliptic frame whatever frame the state went in
    # in (measured: see test_kete_n_body_returns_the_ecliptic_frame_whatever_it_is_given), and the
    # contract (`adapter.rs`, Kete) declares exactly that: one frame, never either.
    assert native["frame"] == "ecliptic_j2000" and native["origin"] == "ssb"
    assert native["time_scale"] == "tdb" and native["distance_unit"] == "au"
    assert not any(k in plain for k in ("kete_pos_au", "kete_vs_horizons_km"))
    assert "kete_unsupported" not in vesta and "kete_native" in vesta
    km = sum((a - b) ** 2 for a, b in zip(_ecliptic_to_icrf(vesta["kete_native"]["pos"]), VESTA_REF)) ** 0.5 * 149597870.7
    assert km < 1.0, km
    assert plain_after["kete_native"]["pos"] == plain["kete_native"]["pos"]
    assert vesta["kete_settings"]["asteroid_masses"].startswith("16 (SB441-N16)")
    assert "Pluto" in vesta["kete_settings"]["force_model"]


# Fields that differ between any two runs of the same rows: the run's clock.
_RUN_CLOCK = ("timestamp", "kete_time_ms")


@pytest.mark.skipif(not DATA, reason="set KETE_DATA_DIR to the kete folder (kete venv)")
def test_object_legs_merge_to_the_unchunked_run(runner, tmp_path):
    """Two object legs (`--only`), merged by concat-external, write exactly the
    rows one unchunked run writes over the same plan, the run's clock aside."""
    sys.path.insert(0, str(HERE.parents[1] / "scripts"))
    import importlib

    sc = importlib.import_module("schedule")
    cc = importlib.util.spec_from_file_location("cc_kete", HERE.parents[1] / "scripts" / "channel-chunks.py")
    cc_mod = importlib.util.module_from_spec(cc)
    cc.loader.exec_module(cc_mod)

    def row(obj, dt, observer=None):
        x = 2.5 if obj == "A" else 1.2
        return {"object": obj, "epoch_mjd_tdb": 61200.0, "dt_days": dt, "t_mjd_tdb": 61200.0 + dt,
                "ic_pos_au": [x, 0.0, 0.0], "ic_vel_au_d": [0.0, 0.0172 / x ** 0.5, 0.0005],
                "propagation_uncertainty": "none_detection_on", "observer": observer, "force_model": "standard",
                "test_type": "ephemeris" if observer else "propagation"}

    plan = [row(o, dt, obs) for o in ("A", "B") for dt in (-365.0, 90.0) for obs in (None, "500")]
    whole = _run_main(tmp_path, plan, out_name="whole.json")
    results = tmp_path / "results"
    results.mkdir()
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps({"schema": 1, "target_leg_min": 1.0, "timeout_factor": 3.0, "timeout_floor_min": 30,
                                 "tools": {"kete": {"setup_min": 0.5, "leg_overhead_min": 0.1,
                                                    "default_object_min": 1.0, "object_min": {"A": 1.0, "B": 1.0}}}}))
    sched = sc.build_external_schedule(tmp_path / "plan.json", costs, ["kete"])
    legs = sched["tools"]["kete"]["legs"]
    assert [leg["objects"] for leg in legs] == [["A"], ["B"]]
    (tmp_path / "external-schedule.json").write_text(json.dumps(sched))
    for leg in legs:
        rows = _run_main(tmp_path, plan, "--only", ",".join(leg["objects"]), out_name=f"leg{leg['leg']}.json")
        assert {r["object"] for r in rows} == set(leg["objects"])
        (results / f"validation_kete.leg{leg['leg']}.json").write_text(json.dumps(rows))
    assert cc_mod.main(["concat-external", "--plan", str(tmp_path / "plan.json"), "--schedule",
                        str(tmp_path / "external-schedule.json"), "--tool", "kete", "--results-dir", str(results)]) == 0
    merged = json.loads((results / "validation_kete.json").read_text())

    def clockless(rows):
        return [{k: v for k, v in r.items() if k not in _RUN_CLOCK} for r in rows]

    assert all(r.get("kete_native") for r in whole if r["test_type"] == "propagation"), "the rows ran"
    assert clockless(merged) == clockless(whole)


class _State:
    """A kete State stand-in carrying the attributes the runner labels from."""

    def __init__(self, pos, vel, frame="ecliptic", center=10, jd=2460000.5):
        self.pos, self.vel, self.frame = pos, vel, frame
        self.center_id, self.jd = center, jd


class _Fit:
    def __init__(self, cov=None, frame="ecliptic", center=10):
        self.state = _State([1.0, 2.0, 3.0], [0.1, 0.2, 0.3], frame, center)
        if cov is not None:
            self.covariance = cov


def test_the_fitted_state_is_written_as_kete_holds_it_with_its_labels(runner):
    out = runner._fitted_state(_Fit())
    # Nothing is rotated or re-centred in the runner: the state is kete's own.
    assert out["kete_od_fit_pos_au"] == [1.0, 2.0, 3.0]
    assert out["kete_od_fit_vel_au_d"] == [0.1, 0.2, 0.3]
    assert (out["kete_od_fit_frame"], out["kete_od_fit_origin"]) == ("ecliptic_j2000", "sun")
    assert "kete_od_fit_cov" not in out, "no covariance is invented when kete gives none"
    eq = runner._fitted_state(_Fit(frame="equatorial", center=0))
    assert (eq["kete_od_fit_frame"], eq["kete_od_fit_origin"]) == ("icrf", "ssb")


def test_a_state_in_an_unknown_frame_or_about_an_unknown_origin_is_not_written(runner):
    assert runner._fitted_state(_Fit(frame="galactic")) == {}
    assert runner._fitted_state(_Fit(center=399)) == {}


def _cov_fit(frame, rows=8, nan=False):
    """A fit whose `uncertain_state.cartesian_cov_matrix` is `rows` square (rows beyond 6 are
    fitted force terms), entry (i, j) = 10*i + j + 1 so a wrong block is visible."""
    full = [[float(10 * i + j + 1) for j in range(rows)] for i in range(rows)]
    if nan:
        full[2][3] = float("nan")
    fit = _Fit(frame=frame)
    fit.uncertain_state = type("U", (), {"cartesian_cov_matrix": full})()
    return fit


def test_the_covariance_is_kete_own_6x6_block_in_the_state_frame_and_nothing_else(runner):
    """kete writes the fit covariance in the same frame as its state (Sun-centred ecliptic, au and
    au/day) and the runner carries the position-velocity block untouched. Mutation: take the
    wrong block (the last six rows), convert it, or write it with another state's label and the
    block below no longer matches."""
    out = runner._fitted_state(_cov_fit("ecliptic"))
    assert out["kete_od_fit_cov"] == [[float(10 * i + j + 1) for j in range(6)] for i in range(6)]
    assert out["kete_od_fit_frame"] == runner.KETE_COV_FRAME
    # Six rows only (no force terms) is the same block.
    assert runner._fitted_state(_cov_fit("ecliptic", rows=6))["kete_od_fit_cov"] == out["kete_od_fit_cov"]
    # A covariance in a frame other than the state's own label is never written.
    assert "kete_od_fit_cov" not in runner._fitted_state(_cov_fit("equatorial"))
    # A covariance kete does not give, or gives non-finite, is not written.
    assert "kete_od_fit_cov" not in runner._fitted_state(_Fit())
    assert "kete_od_fit_cov" not in runner._fitted_state(_cov_fit("ecliptic", nan=True))
    assert not hasattr(runner, "_cov_block6")


def test_only_the_pinned_kete_release_is_accepted(runner):
    runner.check_kete_version("3.3.0")
    for bad in ("3.2.2", "3.4.0", None):
        with pytest.raises(runner.KeteDataError, match="3.3.0"):
            runner.check_kete_version(bad)


def test_the_native_state_reads_every_label_off_the_state(runner):
    st = _State([1.0, 2.0, 3.0], [0.0] * 3, "equatorial", 0, 2460000.5)
    assert runner._native_state(st) == {
        "frame": "icrf", "origin": "ssb", "time_scale": "tdb", "distance_unit": "au",
        "epoch_mjd": 60000.0, "pos": [1.0, 2.0, 3.0],
    }


def test_the_two_plan_rows_of_an_objects_fit_become_one_row(runner):
    skips = runner.kete_skips_row
    # The untagged OD row is kept; the method-tagged copy of the same fit is not.
    assert not skips({"test_type": "orbit_determination"})
    assert skips({"test_type": "orbit_determination", "propagation_uncertainty": "none_detection_on"})
    # A covariance-bearing arm is skipped on every axis; the `none` arms and untagged rows are kept.
    assert skips({"test_type": "propagation", "propagation_uncertainty": "first_order_detection_on"})
    assert not skips({"test_type": "propagation", "propagation_uncertainty": "none_detection_on"})
    assert not skips({"test_type": "propagation", "propagation_uncertainty": "none"})
    assert not skips({"test_type": "ephemeris"})


class _FitState:
    frame, center_id, jd = "equatorial", 0, 2460000.5
    pos, vel = [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]


def test_kete_is_fitted_where_it_converges_and_never_asked_for_the_catalog_epoch(runner, monkeypatch, tmp_path):
    """The fit starts from the initial orbit kete found, at that orbit's own epoch; the
    harness carries the result to the catalog epoch. Mutation: propagate the initial orbit to
    the catalog epoch before the fit (the retired request) and `fit_start` is no longer the
    initial orbit, so the assertion below fails."""
    iod_state = object()
    seen = {}

    class Result:
        state, converged, rms, residuals, covariance = _FitState(), True, 1.0, [(0.1, 0.1)], None

    class Fake:
        class orbit_fitting:
            @staticmethod
            def initial_orbit_determination(obs):
                return [(0, iod_state)]

            @staticmethod
            def fit_orbit(start, obs, **kw):
                seen["fit_start"] = start
                return Result()

        @staticmethod
        def propagate_n_body(states, jd, **kw):
            seen.setdefault("propagated", []).append(states[0])
            return [_FitState()]

    psv = tmp_path / "Bennu.psv"
    psv.write_text("x")
    monkeypatch.setattr(runner, "kete", Fake)
    monkeypatch.setattr(runner, "_HAVE_KETE", True)

    class Ing:
        n_records, observations, dropped = 1, [object()], {}

    monkeypatch.setattr(runner.ades_psv, "parse_psv", lambda t: [])
    monkeypatch.setattr(runner.ades_psv, "to_observations", lambda r, d: Ing())
    row = {"object": "Bennu", "t_mjd_tdb": 60000.0, "epoch_mjd_tdb": 55562.0,
           "test_type": "orbit_determination"}
    out = runner._od_with_kete(row, tmp_path, object())
    assert "kete_od_error" not in out, out
    assert seen["fit_start"] is iod_state
    assert iod_state not in seen.get("propagated", [])


def test_the_native_epoch_is_the_states_own_jd_not_a_requested_one(runner):
    """kete's epoch is the `jd` of the State it returned: a state at another instant reports it."""
    st = _State([1.0, 2.0, 3.0], [0.0] * 3, "equatorial", 0, 2460000.5 + 0.125)
    assert runner._native_state(st)["epoch_mjd"] == 60000.125


def test_kete_writes_a_covariance_as_its_contract_declares(runner):
    """Contract (src/adapter.rs `Kete`): fit_covariance = true. The fitted-state record carries the
    covariance kete itself computed at its own fit epoch, with the state's labels."""
    out = runner._fitted_state(_cov_fit("ecliptic"))
    assert len(out["kete_od_fit_cov"]) == 6 and all(len(r) == 6 for r in out["kete_od_fit_cov"])
    assert (out["kete_od_fit_frame"], out["kete_od_fit_origin"]) == ("ecliptic_j2000", "sun")


def test_kete_n_body_returns_the_ecliptic_frame_whatever_it_is_given(runner, kete):
    """Measured on kete 3.3.0 with one offline propagation per input frame and centre (no network,
    kete loaded from the registered kete folder): `propagate_n_body` returns the ECLIPTIC frame, about the centre it was given,
    whether the state went in equatorial or ecliptic; `propagate_two_body` returns the input
    frame. The runner builds an equatorial input about the barycentre and labels what the State
    says, so the label is `ecliptic_j2000`/`ssb`, which is the contract's. The number is checked
    to be the ecliptic rotation, not an equatorial vector with another label: it agrees with the
    two-body result rotated to the ecliptic to far better than the offset a mislabel would give."""
    for frame in (kete.Frames.Equatorial, kete.Frames.Ecliptic):
        st = kete.State(
            desig="t", jd=2460000.5, pos=kete.Vector([1.0, 0.2, 0.1], frame),
            vel=kete.Vector([-0.005, 0.015, 0.002], frame), frame=frame, center_id=0,
        )
        out = kete.propagate_n_body([st], 2460030.5)[0]
        assert runner._frame_name(out.frame) == "ecliptic", frame
        two = kete.propagate_two_body([st], 2460030.5)[0]
        assert runner._frame_name(two.frame) == runner._frame_name(frame)
        rotated = two.as_ecliptic
        d = sum((out.pos[i] - rotated.pos[i]) ** 2 for i in range(3)) ** 0.5
        assert d < 1e-4, (frame, d)  # perturbations: 2e-6 au measured; a mislabel would be ~0.4
        native = runner._native_state(out)
        assert (native["frame"], native["origin"]) == ("ecliptic_j2000", "ssb")


def test_no_non_grav_term_reaches_the_kete_fit_and_the_fit_is_timed_even_when_it_fails(runner, monkeypatch, tmp_path):
    """No fitter is told which terms JPL estimated: `fit_orbit` is never given a `non_grav` model,
    whatever the plan row carries, and a fit that raises still carries its time. Mutation: pass
    `non_grav=` in `fit_opts` and the first assertion fails; drop the time from the failure row and
    the second fails."""
    seen = {}

    class Fake:
        class orbit_fitting:
            @staticmethod
            def initial_orbit_determination(obs):
                return [(0, object())]

            @staticmethod
            def fit_orbit(start, obs, **kw):
                seen["kw"] = kw
                raise RuntimeError("did not converge")

        @staticmethod
        def propagate_n_body(states, jd, **kw):
            return [_FitState()]

    (tmp_path / "Eros.psv").write_text("x")
    monkeypatch.setattr(runner, "kete", Fake)
    monkeypatch.setattr(runner, "_HAVE_KETE", True)

    class Ing:
        n_records, observations, dropped = 1, [object()], {}

    monkeypatch.setattr(runner.ades_psv, "parse_psv", lambda t: [])
    monkeypatch.setattr(runner.ades_psv, "to_observations", lambda r, d: Ing())
    row = {"object": "Eros", "t_mjd_tdb": 60000.0, "epoch_mjd_tdb": 55562.0,
           "test_type": "orbit_determination", "od_estimate_terms": ["A1", "A2"]}
    out = runner._od_with_kete(row, tmp_path, object())
    assert "non_grav" not in seen["kw"], seen
    assert "kete_od_error" in out and out["kete_time_ms"] >= 0.0


def test_the_propagation_timer_holds_the_propagate_call_after_one_untimed_warm_up(runner, monkeypatch):
    """The timing protocol on kete: ONE untimed warm-up call per process and kind, on the first
    object, then each call timed once; the state is built before the timer. Mutation: key the
    warm-up by object again and the second object makes three calls, not one; remove the warm-up
    and the first row makes one call, not two."""
    calls = []

    class Fake:
        @staticmethod
        def propagate_n_body(states, jd, **kw):
            calls.append(jd)
            return [type("S", (), {"is_finite": True, "frame": "ecliptic", "center_id": 0, "jd": jd,
                                   "pos": [1.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0]})()]

    monkeypatch.setattr(runner, "kete", Fake)
    monkeypatch.setattr(runner, "_HAVE_KETE", True)
    monkeypatch.setattr(runner, "_kete_state", lambda e, p, v: object())
    monkeypatch.setattr(runner, "_kete_prop_opts", lambda r: {})
    monkeypatch.setattr(runner, "_native_state", lambda s: {"pos": s.pos})
    runner.warm_up.reset()
    row = {"object": "A", "ic_pos_au": [1, 0, 0], "ic_vel_au_d": [0, 0, 0], "epoch_mjd_tdb": 1.0, "t_mjd_tdb": 2.0}
    assert runner._propagate_with_kete(row)["kete_time_ms"] >= 0.0
    assert len(calls) == 2  # the warm-up and the timed call
    runner._propagate_with_kete(row)
    assert len(calls) == 3  # the process is warm: one timed call
    runner._propagate_with_kete({**row, "object": "B"})
    assert len(calls) == 4  # a second object is not warmed up again: one timed call


def test_the_od_fit_is_warmed_up_once_per_process_then_timed_once(runner, monkeypatch, tmp_path):
    """The OD fit: one untimed warm-up fit in the process, on its first object, then every fit
    timed once. Mutation: key the warm-up by object and the second object fits twice; drop it and
    the first object fits once."""
    fits = []

    class Fake:
        class orbit_fitting:
            @staticmethod
            def initial_orbit_determination(obs):
                return [(0, "iod")]

            @staticmethod
            def fit_orbit(iod, obs, **kw):
                fits.append(1)
                raise RuntimeError("stop after the fit is called")

        @staticmethod
        def propagate_n_body(*a, **k):
            return []

    class Ing:
        n_records = 1
        observations = [object()]
        dropped = {}

    psv = tmp_path / "A.psv"
    psv.write_text("x")
    (tmp_path / "B.psv").write_text("x")
    monkeypatch.setattr(runner, "kete", Fake)
    monkeypatch.setattr(runner, "_HAVE_KETE", True)
    monkeypatch.setattr(runner.ades_psv, "parse_psv", lambda s: [])
    monkeypatch.setattr(runner.ades_psv, "to_observations", lambda r, d: Ing())
    runner.warm_up.reset()
    row = {"object": "A", "t_mjd_tdb": 60000.0, "epoch_mjd_tdb": 55562.0, "test_type": "orbit_determination"}
    out = runner._od_with_kete(row, tmp_path, object())
    assert len(fits) == 2 and "kete_od_error" in out, "the first fit of the process: warm-up + timed"
    runner._od_with_kete({**row, "object": "B"}, tmp_path, object())
    assert len(fits) == 3, "a second object is timed once, not warmed up again"


def _fit_with(items):
    """A fit result whose `non_grav.items` is `items`, as kete's `FitResult.non_grav` exposes it."""
    ng = type("NG", (), {"items": items})()
    return type("R", (), {"non_grav": ng})()


def test_a_gravity_only_od_fit_records_that_it_is_gravity_only(runner):
    assert runner._fitted_nongrav(None, object()) == {
        "kete_od_nongrav_gravity_only": True,
        "kete_od_nongrav_dt_modelled": False,
    }


def test_the_fitted_model_is_what_kete_holds_for_a_fit_with_only_a2_freed(runner):
    """A1 and A3 are the 0.0 held, A2 the fitted value, as kete's result holds them; the law is
    kete's; DT is not modelled."""
    items = {"a1": 0.0, "a2": -3.1e-15, "a3": 0.0, "alpha": 0.1112620426, "r_0": 2.808,
             "m": 2.15, "n": 5.093, "k": 4.6142, "dt": 0.0}
    out = runner._fitted_nongrav(object(), _fit_with(items))
    assert out == {
        "kete_od_nongrav_gravity_only": False,
        "kete_od_nongrav_a": [0.0, -3.1e-15, 0.0],
        "kete_od_nongrav_g": [0.1112620426, 2.808, 2.15, 5.093, 4.6142],
        "kete_od_nongrav_dt_modelled": False,
    }


def test_a_fit_whose_model_kete_does_not_expose_writes_no_model_never_an_inferred_one(runner):
    """A fit told A terms whose result carries no `non_grav`, or no finite A values, writes none
    of the keys: the harness refuses it by name."""
    assert runner._fitted_nongrav(object(), type("R", (), {"non_grav": None})()) == {}
    assert runner._fitted_nongrav(object(), _fit_with({"a1": 0.0, "a2": float("nan"), "a3": 0.0,
                                                       "alpha": 1.0, "r_0": 1.0, "m": 2.0,
                                                       "n": 0.0, "k": 0.0})) == {}
    assert runner._fitted_nongrav(object(), _fit_with({"a1": 0.0})) == {}
