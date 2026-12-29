"""run_oorb: the patched pyoorb in process, data from the oorb folder, the sixteen SB441-N16
perturbers on (a private indices file), an object among them left out in a process of its own,
and OpenOrb's clock read as TDB.

    OORB_DATA_DIR=<third-party>/oorb <python with pytest> -m pytest runners/oorb/tests -q
"""

import importlib.util
import os
import pathlib
import sys
import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
RUNNER = HERE / "run_oorb.py"
DATA = os.environ.get("OORB_DATA_DIR")
FIXTURES = os.environ.get("FIXTURES_PSV")
BIN = HERE / "install" / "bin" / "oorb"
HAVE_PYOORB = importlib.util.find_spec("pyoorb") is not None


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_oorb", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cli():
    spec = importlib.util.spec_from_file_location("cli_reference", HERE / "cli_reference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Grid:
    """A nested list indexed like the numpy arrays pyoorb returns (`out[0, 8]`, `out[0, 1:4]`):
    the runner's tests need no numpy, as the tool-free suite has none."""

    def __init__(self, data):
        self.data = data

    def __getitem__(self, idx):
        v = self.data
        for k in idx if isinstance(idx, tuple) else (idx,):
            v = v[k]
        return v


class FakePyoorb:
    """Stands in for `pyoorb.pyoorb`: records every call, answers with a fixed state."""

    def __init__(self):
        self.calls = []

    def oorb_propagation(self, in_orbits, in_epoch, in_dynmodel):
        self.calls.append(("propagation", in_orbits, in_epoch, in_dynmodel))
        row = [0.0] * 12
        row[1:4] = [1.5, 2.5, 3.5]
        row[8] = in_epoch[0] + 1e-9  # the epoch the module wrote, not the one asked for
        return Grid([row]), 0

    def oorb_ephemeris_basic(self, in_orbits, in_obscode, in_date_ephems, in_dynmodel):
        self.calls.append(("ephemeris", in_orbits, in_obscode, in_date_ephems, in_dynmodel))
        e = [0.0] * 11
        e[0] = in_date_ephems[0][0] + 1e-10
        e[1], e[2], e[8] = 210.0, -12.5, 1.75
        return Grid([[e]]), 0


@pytest.fixture()
def fake(runner, monkeypatch):
    f = FakePyoorb()
    monkeypatch.setattr(runner, "_PYOORB", f)
    runner.warm_up.reset()
    return f


CONF = """dynamical_model:      2-body
perturber.Moon:    T
perturber.asteroids: F
relativity: T
"""


def test_the_one_conf_sets_n_body_with_the_asteroids_on(cli, tmp_path):
    shipped = tmp_path / "oorb.conf"
    shipped.write_text(CONF)
    conf = cli.write_conf(shipped, tmp_path / "c")
    f = conf.read_text()
    assert "dynamical_model:      n-body" in f and "2-body" not in f
    assert "perturber.asteroids: T" in f and "perturber.asteroids: F" not in f
    assert "relativity: T" in f and "perturber.Moon:    T" in f  # the rest as shipped
    assert [c.name for c in (tmp_path / "c").iterdir()] == ["oorb.conf"]  # no second model


def test_a_conf_without_the_lines_is_refused(cli, tmp_path):
    shipped = tmp_path / "oorb.conf"
    shipped.write_text("relativity: T\n")
    with pytest.raises(ValueError, match="dynamical_model"):
        cli.write_conf(shipped, tmp_path / "c")


REGISTERED = "".join(f"{n}\n" for n in (1, 2, 4, 10, 704, 3, 15, 52, 16, 7, 65, 87, 88, 31, 511, 107, 433, 21, 5))


def test_staging_links_every_file_but_the_indices_which_are_written_private(runner, tmp_path):
    src = tmp_path / "oorb"
    src.mkdir()
    for n in runner.OORB_DATA_FILES[:-1]:
        (src / n).write_text(REGISTERED if n == "asteroid_indices.txt" else "x")
    assert runner.stage_data(src, tmp_path / "d") == ["asteroid_masses.txt"]
    (src / "asteroid_masses.txt").write_text("x")
    assert runner.stage_data(src, tmp_path / "d") == []
    for n in runner.OORB_DATA_FILES:
        link = tmp_path / "d" / n
        if n == "asteroid_indices.txt":
            # a file of its own: the registered one is never changed or linked
            assert not link.is_symlink()
            assert (src / n).read_text() == REGISTERED
        else:
            assert link.is_symlink() and link.resolve() == (src / n).resolve()


def _active(text):
    return [int(l) for l in text.splitlines() if not l.startswith("#")]


def test_the_private_indices_keep_only_the_sixteen_active_in_the_files_own_order(runner):
    out = runner.private_indices(REGISTERED)
    lines = out.splitlines()
    # every registered line stays, in its place (OpenOrb pairs line i with line i of the mass and
    # ephemeris files); the three that are not JPL's (433, 21, 5) are switched off with `#`
    assert [l.lstrip("#") for l in lines] == [l.strip() for l in REGISTERED.splitlines()]
    assert sorted(_active(out)) == sorted(runner.SB441_N16)
    assert {l for l in lines if l.startswith("#")} == {"#433", "#21", "#5"}


def test_a_body_left_out_is_commented_out_of_the_private_indices(runner):
    out = runner.private_indices(REGISTERED, (7,))
    assert 7 not in _active(out) and "#7" in out.splitlines()
    assert sorted(_active(out)) == sorted(set(runner.SB441_N16) - {7})
    assert runner.private_indices(REGISTERED, (7,)).count("#") == 4  # 433, 21, 5 and 7


def test_a_number_of_the_sixteen_missing_from_the_registered_file_is_refused_by_name(runner):
    short = "".join(f"{n}\n" for n in (1, 2, 4, 10, 704, 3, 15, 52, 16, 7, 65, 87, 88, 31, 511))
    with pytest.raises(runner.OorbDataError, match=r"\[107\]"):
        runner.private_indices(short)


def test_a_line_the_registered_file_switched_off_is_switched_on_when_it_is_one_of_the_sixteen_and_a_body_outside_them_cannot_be_left_out(runner):
    text = REGISTERED.replace("107\n", "#107\n")  # present in the file but switched off there
    out = runner.private_indices(text)  # 107 is in the file and is one of the sixteen: active again
    assert 107 in _active(out)
    with pytest.raises(runner.OorbDataError, match="not among the sixteen"):
        runner.private_indices(REGISTERED, (433,))


def test_the_private_file_is_what_a_staged_folder_holds(runner, tmp_path):
    src = tmp_path / "oorb"
    src.mkdir()
    for n in runner.OORB_DATA_FILES:
        (src / n).write_text(REGISTERED if n == "asteroid_indices.txt" else "x")
    runner.stage_data(src, tmp_path / "d", (4,))
    got = (tmp_path / "d" / "asteroid_indices.txt").read_text()
    assert got == runner.private_indices(REGISTERED, (4,))
    assert (src / "asteroid_indices.txt").read_text() == REGISTERED


def test_settings_name_the_model(runner):
    for key in ("commit", "dynamical_model", "perturbers", "self_perturbers", "relativity",
                "planetary_ephemeris", "frame"):
        assert key in runner.OORB_SETTINGS
    assert "BC430" in runner.OORB_SETTINGS["perturbers"] and "sixteen" in runner.OORB_SETTINGS["perturbers"]
    assert "300" not in runner.OORB_SETTINGS["perturbers"]
    assert runner.OORB_SETTINGS["clock"].startswith("TDB")


def test_the_plan_names_the_body_to_leave_out_by_its_own_id(runner):
    assert runner.left_out_numbers({"excluded_perturbers_naif": [2000007]}) == (7,)
    assert runner.left_out_numbers({"excluded_perturbers_naif": [2000004, 2000010]}) == (4, 10)
    # an id that is not one of the sixteen is not in OpenOrb's model here, so it is not its to leave out
    assert runner.left_out_numbers({"excluded_perturbers_naif": [2000433]}) == ()
    assert runner.left_out_numbers({"excluded_perturbers_naif": []}) == ()
    assert runner.left_out_numbers({}) == ()
    assert not hasattr(runner, "SELF_PERTURBER_UNSUPPORTED"), "the refusal is gone"


def test_a_self_perturber_runs_in_a_process_of_its_own_with_its_line_commented_out(runner, tmp_path, monkeypatch):
    """Iris (7) runs, not refused: its rows go to a process loaded from a folder whose private
    asteroid_indices.txt has `#7`; Apophis and Eros (not one of the sixteen) run in this process, whose
    folder has only the sixteen active, 7 included. Mutation: run Iris in this process (the mask is
    read once, at oorb_init), or skip its rows, and this fails."""
    import json

    prefix = tmp_path / "install"
    prefix.mkdir()
    (prefix / "COMMIT").write_text("2334c5c0a351ff11d13502ee6436abebd0b138bc\n")
    data = tmp_path / "oorb"
    data.mkdir()
    for n in runner.OORB_DATA_FILES:
        (data / n).write_text(REGISTERED if n == "asteroid_indices.txt" else "x")
    ran = []

    def fake_kind(kind):
        def run(row):
            ran.append((row["object"], kind))
            return {"oorb_native": {}} if kind == "p" else {"oorb_native_sky": {}}
        return run

    inits, own = [], []
    monkeypatch.setattr(runner, "init_process", lambda staged: inits.append(staged))
    monkeypatch.setattr(runner, "_propagate", fake_kind("p"))
    monkeypatch.setattr(runner, "_ephemeris", fake_kind("e"))

    def fake_own(staged, items):
        own.append((staged, [r["object"] for _k, r in items]))
        return [fake_kind("p" if k == "propagation" else "e")(r) for k, r in items]

    monkeypatch.setattr(runner, "run_in_own_process", fake_own)
    plan = [{"object": o, "test_type": t, "dt_days": 30.0, "observer": "500",
             "propagation_uncertainty": "none_detection_on",
             **({"excluded_perturbers_naif": [2000007]} if o == "Iris" else {})}
            for o in ("Apophis", "Iris", "Eros") for t in ("propagation", "ephemeris")]
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "inputs.json").write_text("[]")
    out = tmp_path / "o.json"
    monkeypatch.setattr(sys, "argv", ["run_oorb.py", "--input", str(tmp_path / "plan.json"),
                                      "--tool-inputs", str(tmp_path / "inputs.json"),
                                      "--output", str(out), "--prefix", str(prefix), "--data-dir",
                                      str(data), "--jobs", "1"])
    assert runner.main() == 0
    rows = json.loads(out.read_text())
    assert [(r["object"], r["test_type"]) for r in rows] == [(p["object"], p["test_type"]) for p in plan]
    assert all("oorb_unsupported" not in r for r in rows), "no self-perturber refusal"
    assert sorted(ran) == sorted((o, k) for o in ("Apophis", "Iris", "Eros") for k in "pe")
    assert len(inits) == 1 and pathlib.Path(inits[0]).name == "data"
    assert 7 in _active((pathlib.Path(inits[0]) / "asteroid_indices.txt").read_text())
    assert len(own) == 1 and own[0][1] == ["Iris", "Iris"]
    left_out_file = pathlib.Path(own[0][0]) / "asteroid_indices.txt"
    assert 7 not in _active(left_out_file.read_text()) and "#7" in left_out_file.read_text()
    assert sorted(_active(left_out_file.read_text())) == sorted(set(runner.SB441_N16) - {7})
    assert all(r["oorb_settings"]["self_perturbers"].startswith("Iris: each runs in a process of its own")
               for r in rows)


def _prepared(**over):
    inp = {"frame": "ecliptic_j2000", "origin": "sun", "time_scale": "tdb", "distance_unit": "au",
           "epoch_mjd": 59999.9992, "target_mjd": 60029.9992, "target_mjd_utc": 60029.9988,
           "pos": [0.999, -0.002, -0.003], "vel": [-1e-6, 0.015, -3e-6]}
    inp.update(over)
    return {"tool_inputs": {"oorb": inp}}


def test_the_runner_passes_the_prepared_input_through_and_converts_nothing(runner):
    inp = runner._oorb_input(_prepared())
    assert inp["pos"] == [0.999, -0.002, -0.003] and inp["epoch_mjd"] == 59999.9992
    # No plan input: nothing to run, and nothing is made up from the SSB state.
    assert runner._oorb_input({"ic_pos_au": [1.0, 0.0, 0.0]}) is None
    # OpenOrb's clock is TDB (it reads DE440 at the number unconverted, planetary_data.f90:613), so
    # the harness hands it TDB: a TT input is refused by name, never run as if it were TDB.
    for bad in ({"origin": "ssb"}, {"frame": "icrf"}, {"time_scale": "tt"}):
        with pytest.raises(ValueError, match="not heliocentric ecliptic au in TDB"):
            runner._oorb_input(_prepared(**bad))


def test_the_runner_no_longer_carries_a_sun_state_a_rotation_or_a_leap_table(runner):
    for gone in ("_heliocentric_ic", "_ecl_to_eq", "_tt_minus_utc_s", "SunEphemeris"):
        assert not hasattr(runner, gone), gone
    src = RUNNER.read_text().lower()
    assert "obliquity" not in src and "rotat" not in src.replace("rotates it", "")


@pytest.mark.skipif(not (DATA and FIXTURES and BIN.exists() and HAVE_PYOORB),
                    reason="set OORB_DATA_DIR and FIXTURES_PSV; build oorb (make setup-oorb)")
def test_main_propagates_with_the_registered_data(runner, tmp_path):
    """A real oorb run on the registered folder: Apophis and Eros (a BC430 body that is not one of the
    sixteen, so it is integrated by nothing but itself) run; Iris, one of the sixteen, runs with its
    own line commented out, in a process of its own, and so lands elsewhere than the same state with
    its mass on. Run in one process and in two spawned workers: the same numbers. Hardcoded states
    only; the data is the registered folder."""
    import json
    import subprocess

    def prop(obj, **extra):
        return {"object": obj, "test_type": "propagation", "epoch_mjd_tdb": 60000.0,
                "t_mjd_tdb": 60030.0, "dt_days": 30.0, "propagation_uncertainty": "none_detection_on",
                "ic_pos_au": [2.5, 0.3, 0.1], "ic_vel_au_d": [-0.002, 0.011, 0.001], **extra}

    names = ("Apophis", "Eros", "Iris", "Iris on")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([
        prop("Apophis"), prop("Eros"),
        prop("Iris", excluded_perturbers_naif=[2000007]), prop("Iris on")]))
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps([
        {"object": o, "test_type": "propagation", "dt_days": 30.0, "observer": None,
         "tool_inputs": _prepared(pos=[2.5, 0.3, 0.1], vel=[-0.002, 0.011, 0.001])["tool_inputs"]}
        for o in names]))

    def run(jobs, name):
        out = tmp_path / name
        argv = ["--input", str(plan), "--tool-inputs", str(inputs), "--output", str(out),
                "--prefix", str(HERE / "install"), "--jobs", str(jobs), "--data-dir", DATA]
        # The script itself, in a process of its own: `oorb_init` answers an error the second time a
        # process calls it, and the agreement test has already called it in this one.
        r = subprocess.run([sys.executable, str(RUNNER), *argv], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return json.loads(out.read_text())

    one = run(1, "o1.json")
    rows = run(2, "o2.json")
    assert [r.get("oorb_native", {}).get("pos") for r in one] == [r.get("oorb_native", {}).get("pos") for r in rows]
    assert all("oorb_unsupported" not in r and r["oorb_time_ms"] > 0 for r in rows)
    assert all(len(r["oorb_native"]["pos"]) == 3 for r in rows)
    assert all(r["oorb_native"]["time_scale"] == "tdb" for r in rows)
    iris_out, iris_on = rows[2]["oorb_native"]["pos"], rows[3]["oorb_native"]["pos"]
    assert iris_out != iris_on, "its own mass must be out of the left-out run"
    assert rows[0]["oorb_native"]["pos"] == iris_on, "the same state, mass on, in this process"
    assert rows[0]["oorb_settings"]["self_perturbers"].startswith("Iris: each runs in a process of its own")
    assert all(r["oorb_version"] == r["source_version"] for r in rows)
    assert rows[0]["oorb_settings"]["commit"] == "2334c5c0a351ff11d13502ee6436abebd0b138bc"


def test_the_native_epoch_is_the_one_the_module_wrote_not_the_one_asked_for(runner, fake):
    got = runner._propagate({"object": "X", "dt_days": 30.0, "tool_inputs": _prepared()["tool_inputs"]})
    asked = 60029.9992
    assert got["oorb_native"]["epoch_mjd"] == asked + 1e-9 != asked
    assert got["oorb_native"]["pos"] == [1.5, 2.5, 3.5]
    assert got["oorb_native"]["frame"] == "ecliptic_j2000" and got["oorb_native"]["time_scale"] == "tdb"


def test_the_sky_epoch_is_the_one_the_module_wrote_not_the_one_asked_for(runner, fake):
    row = {"object": "X", "dt_days": 30.0, "observer": "W84", "tool_inputs": _prepared()["tool_inputs"]}
    got = runner._ephemeris(row)["oorb_native_sky"]
    assert got["epoch_mjd"] == 60029.9988 + 1e-10 != 60029.9988
    assert (got["ra"], got["dec"], got["range"]) == (210.0, -12.5, 1.75)
    assert got["time_scale"] == "utc" and got["frame"] == "icrf"


def test_the_module_is_called_with_the_tdb_numbers_under_its_tt_label_and_the_nbody_model(runner, fake):
    """OpenOrb's `TT` label is its TDB clock: the module is handed the TDB numbers unchanged with
    its scale code 3, and nothing converts them. Mutation: add TT - TDB in the runner, or label the
    result `tt`, and this or the native-label test fails."""
    runner._propagate({"object": "X", "dt_days": 30.0, "tool_inputs": _prepared()["tool_inputs"]})
    kind, orb, when, model = fake.calls[-1]
    assert kind == "propagation" and model == "N"
    assert orb[0][1:7] == [0.999, -0.002, -0.003, -1e-6, 0.015, -3e-6]
    assert orb[0][7] == runner.ELEMENTS_CART and orb[0][8] == 59999.9992 and orb[0][9] == runner.SCALE_TT
    assert when == [60029.9992, runner.SCALE_TT]
    runner._ephemeris({"object": "X", "dt_days": 30.0, "observer": "W84", "tool_inputs": _prepared()["tool_inputs"]})
    kind, _orb, code, dates, model = fake.calls[-1]
    assert (kind, code, model) == ("ephemeris", "W84", "N")
    assert dates == [[60029.9988, runner.SCALE_UTC]]


def test_each_kind_is_warmed_up_once_per_process_and_only_the_one_call_is_timed(runner, fake, monkeypatch):
    """The timing protocol: ONE untimed warm-up per process and kind, then one timed call per row;
    the timer wraps the module call and nothing else. Mutation: warm up on every row (the calls
    double), or time the array building (the clock reads move), and this fails."""
    clock = iter(float(x) for x in range(1000))
    reads = []

    def perf():
        reads.append(1)
        return next(clock)

    monkeypatch.setattr(runner.time, "perf_counter", perf)
    row = {"object": "X", "dt_days": 30.0, "observer": "W84", "tool_inputs": _prepared()["tool_inputs"]}
    first = runner._propagate(row)
    runner._propagate(row)
    runner._propagate(row)
    assert [c[0] for c in fake.calls] == ["propagation"] * 4, "one warm-up, then three timed calls"
    assert len(reads) == 6, "two clock reads per timed call, none for the warm-up"
    assert first["oorb_time_ms"] == 1000.0  # (1 - 0) s between the two reads of the first timed call
    runner._ephemeris(row)
    runner._ephemeris(row)
    assert [c[0] for c in fake.calls].count("ephemeris") == 3, "the ephemeris kind warms up on its own, once"


def test_the_timed_rows_run_one_at_a_time():
    """No timed call competes with another for a core: one job is the default and the hosted recipe
    asks for no other. Mutation: default to the CPU count again, or pass `--jobs 4` in the Makefile."""
    import re

    src = (HERE / "run_oorb.py").read_text()
    default = re.search(r'"--jobs",\s*type=int,\s*default=([^,]+),', src)
    assert default and default.group(1) == "1", default and default.group(1)
    makefile = (HERE.parents[1] / "Makefile").read_text()
    recipe = makefile.split("\nrun-oorb:", 1)[1].split("\n\n", 1)[0]
    assert "run_oorb.py" in recipe and "--jobs" not in recipe


def test_setup_is_done_only_when_the_patched_module_is_built():
    """The setup target is the module's interpreter, never the CLI, which setup.sh builds first.
    Mutation: make `setup-oorb` depend on `$(OORB_BIN)` again."""
    makefile = (HERE.parents[1] / "Makefile").read_text()
    assert "\nsetup-oorb: $(OORB_PY)\n$(OORB_PY):\n" in makefile
    setup = (HERE / "setup.sh").read_text()
    assert setup.rindex("build_pyoorb.sh") > setup.rindex("cp "), "the module is built last"


def test_a_module_error_code_is_a_failed_row_not_a_number(runner, fake):
    fake.oorb_propagation = lambda **kw: (Grid([[0.0] * 12]), 7)
    assert runner._propagate({"object": "X", "dt_days": 1.0, "tool_inputs": _prepared()["tool_inputs"]}) is None


def test_a_row_with_no_prepared_input_runs_nothing(runner, fake):
    assert runner._propagate({"object": "X", "ic_pos_au": [1.0, 0.0, 0.0]}) is None
    assert runner._ephemeris({"object": "X", "observer": "W84"}) is None
    assert fake.calls == []


def test_the_cli_reference_parsers_read_what_the_cli_prints(cli, tmp_path):
    out = tmp_path / "out.des"
    out.write_text("# header\n1 1.0 2.0 3.0 0.1 0.2 0.3 60030.0012345678 20.0 0.15\n")
    assert cli.parse_propagated_state(out)[-1] == 60030.0012345678
    row = ("Bennu            W84   50086.9992802775       1.9317308754     311.3705902301     "
           "-19.9446391037      -0.0015207776")
    parsed = cli.parse_eph_basic("#Designation Code MJD_UTC/UT1 Delta RA Dec\n" + row + "\n")
    assert parsed["mjd_utc"] == 50086.9992802775
    assert parsed["ra_deg"] == 311.3705902301 and parsed["rho_au"] == 1.9317308754


def test_openorbs_printed_epoch_has_the_declared_eight_decimals():
    """The CLI's printed epoch (the reference of the agreement check, and what the harness's
    declared epoch resolution was measured on) carries exactly eight decimals."""
    from pathlib import Path

    fx = Path(__file__).resolve().parents[3] / "fixtures" / "known-answers" / "oorb_printed_output.txt"
    lines = [ln for ln in fx.read_text().splitlines() if ln.strip()]
    assert len(lines) >= 6
    assert all(len(ln.split()[7].split(".")[1]) == 8 for ln in lines)


def test_a_row_with_a_non_gravitational_term_is_named_unsupported_never_run(runner):
    """OpenOrb models gravity only: an A term would run under another force model than JPL's,
    so the row is named unsupported (never a model note on a number)."""
    assert runner.has_nongrav({"ic_a2": -2.9e-14})
    assert runner.has_nongrav({"ic_a1": 1e-9, "ic_a2": 0.0})
    assert not runner.has_nongrav({"ic_a1": 0.0, "ic_a2": 0.0, "ic_a3": 0.0})
    assert not runner.has_nongrav({"ic_a1": None})
    assert runner.NONGRAV_UNSUPPORTED.startswith("force model not supported")


def test_the_settings_drop_the_start_up_line_and_name_the_patch_in_one_line(runner):
    """The timer is the module call, so the old "program start-up included" line is gone, and the
    build-time patch is named in one short line. Mutation: restore the start-up wording, drop the
    `patch` key, or lengthen it past one line, and this fails."""
    timer = runner.OORB_SETTINGS["timer"]
    assert "start-up" not in timer and "program" not in timer
    assert "warmed up once per process" in timer and "in process" in timer
    patch = runner.OORB_SETTINGS["patch"]
    assert "\n" not in patch and len(patch) < 120
    assert "patched at build time" in patch and "asteroid perturbers on" in patch and "1.0 d" in patch
    assert not any("start-up" in str(v) for v in runner.OORB_SETTINGS.values())


def test_the_patch_text_the_runner_states_is_the_patch_the_build_applies():
    import pyoorb_patch  # noqa: PLC0415

    assert pyoorb_patch.EXPECTED_STEP_LINES == 4 and pyoorb_patch.EXPECTED_SETPARAMETERS_ENDS == 5
    assert b"1.0_8" in pyoorb_patch.STEP_NEW and b"asteroid_perturbers=.TRUE." in pyoorb_patch.PERTURBERS
