"""Tests for find_orb's propagation and ephemeris of a supplied state (findorb_state.py).

A stub stands in for `fo`: it records its arguments and writes the output file each test asks for.
The same stage against the real binary is in test_findorb_common.py, which runs in the findorb leg.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RUNNER))

import findorb_state as FS  # noqa: E402
import run_findorb as OD  # noqa: E402



def _vec(x: float, y: float, z: float, jd: str = "2453341.50000") -> str:
    """One vector file as find_orb prints it: every coordinate in 21 characters."""
    return (
        "2461400.1 0.000000 1 0,1,1 (Sun) Sun: (433)\n"
        + jd + "".join(f"{v:21.16f}" for v in (x, y, z)) + " " + "".join(f"{v:21.17f}" for v in (-0.017, -0.001, -0.003))
        + "\n"
    )


VEC = _vec(-0.1338, 1.0085, 0.5489)
# 2453341.5 TDB is 2453341.499257130 UTC (64.184 s earlier).
SKY = "#(500) Geocentric: (433)\n2453341.499257130 161.393406 19.991060 0.527271 1.156 101.0 11.2 1.1 110.8\n"


def _stub(tmp_path: Path, output: str | None, *, exit_code: int = 0, also: str = "") -> Path:
    """An `fo` that appends its arguments to calls.jsonl, writes `output` and exits."""
    fo = tmp_path / "fo"
    fo.write_text(
        f"#!{sys.executable}\n"
        "import json, os, signal, sys\n"
        "from pathlib import Path\n"
        f"open({str(tmp_path / 'calls.jsonl')!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        f"out = {output!r}\n"
        "if out is not None: Path('out.txt').write_text(out)\n"
        f"{also}\n"
        f"sys.exit({exit_code})\n"
    )
    fo.chmod(0o755)
    return fo


def _calls(tmp_path: Path) -> list[list[str]]:
    f = tmp_path / "calls.jsonl"
    return [json.loads(ln) for ln in f.read_text().splitlines()] if f.exists() else []


def _row(**kw) -> dict:
    row = {
        "object": "Eros", "test_type": "propagation", "dt_days": 30.0,
        "ic_a1": 0.0, "ic_a2": 0.0, "ic_a3": 0.0,
        "tool_inputs": {"findorb": {
            "frame": "icrf", "origin": "sun", "time_scale": "tdb", "distance_unit": "au",
            "epoch_mjd": 53311.0, "target_mjd": 53341.0, "target_mjd_utc": 53340.999257129624,
            "pos": [0.374, 0.977, 0.623], "vel": [-0.0164, 0.00366, -0.000882],
        }},
    }
    row.update(kw)
    return row


def _work(tmp_path: Path) -> Path:
    w = tmp_path / "work"
    w.mkdir(exist_ok=True)
    return w


def test_a_state_run_hands_fo_the_state_and_no_observation(tmp_path):
    fo = _stub(tmp_path, VEC)
    rec = FS.propagate(_row(), fo, tmp_path / "cfg", _work(tmp_path), "433")
    (args,) = _calls(tmp_path)
    assert args[0] == "-o433", "find_orb reads the object name from its first argument only"
    assert args[-1] == "-vJD 2453311.5,0.374,0.977,0.623,-0.0164,0.00366,-0.000882,eq"
    assert ["-E", "0,17"] == args[args.index("-E"):][:2] and ["-C", "Sun"] == args[args.index("-C"):][:2]
    assert not [a for a in args if a.endswith((".psv", ".ades"))]
    # What find_orb wrote, labelled in its own frame and origin; the harness converts it.
    assert rec["fo_native"] == {
        "frame": "icrf", "origin": "sun", "time_scale": "tdb", "distance_unit": "au",
        "epoch_mjd": 53341.0, "pos": [-0.1338, 1.0085, 0.5489],
    }
    assert rec["fo_time_ms"] > 0 and "fo_unsupported" not in rec


def test_the_epochs_are_handed_over_in_tdb_unconverted(tmp_path):
    """find_orb looks DE440 up with its own time number, so that number is TDB. Mutation: ask it to
    convert (`,TDB`), or shift the target to TT, and this fails."""
    fo, work = _stub(tmp_path, VEC), _work(tmp_path)
    FS.propagate(_row(), fo, tmp_path / "cfg", work, "433")
    assert (work / "times.txt").read_text() == "OPTION T\nJD 2453341.500000000000\n"
    assert "TDB" not in _calls(tmp_path)[0][-1] and "UTC" not in _calls(tmp_path)[0][-1]


def test_jpls_a_terms_are_all_named_when_any_is_nonzero(tmp_path):
    """find_orb takes the number of terms from the last one it reads: A2 alone would leave A1 unset."""
    row = _row(ic_a2=-2.9e-14)
    assert FS.state_argument(FS.state_input(row), FS.nongrav_terms(row)).endswith(
        ",eq,A1=0.0,A2=-2.9e-14,A3=0.0"
    )
    assert FS.state_argument(FS.state_input(_row()), FS.nongrav_terms(_row())).endswith(",eq")


def test_an_ephemeris_row_asks_its_own_site_and_reads_ra_dec_and_range(tmp_path):
    fo = _stub(tmp_path, SKY)
    rec = FS.ephemeris(_row(test_type="ephemeris", observer="500"), fo, tmp_path / "cfg", _work(tmp_path), "433")
    (args,) = _calls(tmp_path)
    assert args[args.index("-C") + 1] == "500" and args[args.index("-E") + 1] == "5,17"
    assert rec["fo_native_sky"] == {
        "frame": "icrf", "angle_unit": "deg", "range_unit": "au", "ra": 161.393406, "dec": 19.991060,
        "range": 0.527271, "epoch_mjd": 53341.0, "time_scale": "tdb",
    }


def test_light_bending_is_off_and_the_vector_options_are_written():
    extra = dict(ln.split("=", 1) for ln in FS.ENVIRON_EXTRA)
    assert extra["DISABLE_LIGHT_BENDING"] == "1"
    # Absent, find_orb's vector writer crashes on an unset length.
    assert extra["VECTOR_OPTS"] == "0,1,1"
    assert extra["EPHEM_STEPS"] == "1 ttimes.txt"


def test_a_numbered_object_is_named_by_its_number(tmp_path):
    """find_orb leaves a body out of its own perturbers by that number, and by nothing else."""
    psv = tmp_path / "Eros.psv"
    psv.write_text("# version=2017\n! observatory\npermID |provID|obsTime\n433 | |2004-11-02\n")
    assert FS.fixture_number(psv) == 433 and FS.fo_name(433) == "433"
    psv.write_text("permID |provID|obsTime\n | 2020 XL5|2020-12-12\n")
    assert FS.fixture_number(psv) is None and FS.fo_name(None) == "DUMMY"
    psv.write_text("permID |provID|obsTime\n67P | |2020-12-12\n")
    assert FS.fixture_number(psv) is None, "a comet is not a numbered asteroid"
    with pytest.raises(FS.StateRunError, match="no fixture absent.psv"):
        FS.fixture_number(tmp_path / "absent.psv")


@pytest.mark.parametrize(
    "kw, needle",
    [
        ({"output": None}, "wrote 0 rows"),
        ({"output": VEC + VEC.splitlines()[1] + "\n"}, "wrote 2 rows"),
        ({"output": VEC[:80] + "\n"}, "does not read"),
        ({"output": VEC.replace("2453341.50000", "2453342.50000")}, "is for MJD 53342.0, not 53341.0"),
        ({"output": VEC, "also": "Path('covar.json').write_text('{}')"}, "fitted an orbit"),
        ({"output": VEC, "also": "os.kill(os.getpid(), signal.SIGSEGV)"}, "ended by signal 11"),
    ],
)
def test_a_run_that_did_not_answer_is_named_and_its_time_kept(tmp_path, kw, needle):
    """A failed attempt is timed like any other and carries its reason; it is never a value."""
    rec = FS.propagate(_row(), _stub(tmp_path, **kw), tmp_path / "cfg", _work(tmp_path), "433")
    assert needle in rec["fo_unsupported"] and rec["fo_time_ms"] > 0 and "fo_native" not in rec


def test_fos_exit_code_255_with_a_row_written_is_an_answer(tmp_path):
    """fo returns 255 after a complete vector ephemeris."""
    rec = FS.propagate(_row(), _stub(tmp_path, VEC, exit_code=255), tmp_path / "cfg", _work(tmp_path), "433")
    assert "fo_native" in rec


def test_a_stale_output_file_is_never_read_as_the_next_rows_answer(tmp_path):
    work = _work(tmp_path)
    (work / "out.txt").write_text(VEC)
    rec = FS.propagate(_row(), _stub(tmp_path, None), tmp_path / "cfg", work, "433")
    assert "wrote 0 rows" in rec["fo_unsupported"]


def test_a_sky_row_at_another_instant_is_refused(tmp_path):
    late = SKY.replace("2453341.499257130", "2453341.500000000")
    rec = FS.ephemeris(_row(test_type="ephemeris", observer="500"), _stub(tmp_path, late), tmp_path / "cfg",
                       _work(tmp_path), "433")
    assert "UTC, not" in rec["fo_unsupported"]


def test_an_input_in_another_basis_is_refused():
    row = _row()
    row["tool_inputs"]["findorb"]["frame"] = "ecliptic_j2000"
    with pytest.raises(ValueError, match="not heliocentric equatorial"):
        FS.state_input(row)


def test_each_covariance_free_row_is_run_once_and_no_other(tmp_path):
    """One timed call per row, in plan order; the covariance arms are not find_orb's to run."""
    rows = [
        _row(propagation_uncertainty=None), _row(propagation_uncertainty="none_detection_off", dt_days=60.0),
        _row(propagation_uncertainty="first_order_detection_on"), _row(test_type="orbit_determination"),
    ]
    (tmp_path / "Eros.psv").write_text("permID |provID|obsTime\n433 | |2004-11-02\n")
    recs = FS.run_rows(rows, _stub(tmp_path, VEC), tmp_path / "cfg", _work(tmp_path), tmp_path)
    assert [r["dt_days"] for r in recs] == [30.0, 60.0] and len(_calls(tmp_path)) == 2
    assert all(c[0] == "-o433" for c in _calls(tmp_path))


def test_an_object_with_no_fixture_is_refused_and_never_run_unnumbered(tmp_path):
    """Read as "unnumbered", Eros would be handed over under a name that lets it attract itself."""
    (rec,) = FS.run_rows([_row(propagation_uncertainty=None)], _stub(tmp_path, VEC), tmp_path / "cfg",
                         _work(tmp_path), tmp_path)
    assert "no fixture Eros.psv" in rec["fo_unsupported"] and not _calls(tmp_path)


def test_the_optical_pass_refuses_a_plan_without_the_prepared_inputs(tmp_path, monkeypatch, capsys):
    plan = tmp_path / "plan.json"
    plan.write_text("[]")
    monkeypatch.setattr(sys, "argv", ["run_findorb.py", str(tmp_path), "--plan", str(plan)])
    assert OD.main() == 1
    assert "--tool-inputs" in capsys.readouterr().err


def test_the_settings_say_what_a_propagation_starts_from(tmp_path):
    """The report keeps find_orb's propagation offsets only where the row says this."""
    import findorb_common as FC

    d = tmp_path / "findorb"
    d.mkdir()
    for name in (FC.BC405_DAT, FC.BIAS_DAT, FC.JPL_DE_FILE):
        (d / name).write_bytes(b"x")
    rec = FC.settings_record(d, debiasing=True)
    assert rec["propagation_start"] == FC.PROPAGATION_START == "the catalog state (fo -v), no fit"


def test_a_vector_row_is_read_by_width_past_100_au(tmp_path):
    """At 100 au and beyond a negative coordinate fills its 21 characters and touches the one before:
    3I/ATLAS at 15 years failed as "6 columns". Mutation: split on spaces and this fails."""
    text = _vec(12.5, -152.25, -190.75)
    assert len(text.splitlines()[1].split()) < 7, "the columns touch"
    rec = FS.propagate(_row(), _stub(tmp_path, text), tmp_path / "cfg", _work(tmp_path), "433")
    assert rec["fo_native"]["pos"] == [12.5, -152.25, -190.75]
    # The first coordinate touches the date.
    assert FS.vector_columns(_vec(-152.25, 1.0, 2.0).splitlines()[1]) == (2453341.5, [-152.25, 1.0, 2.0])


def test_a_force_model_find_orb_cannot_hold_is_named_and_never_run(tmp_path):
    """Its `-v` state takes A1 to A3 under an inverse-square law: a comet's g(r) or a delay is refused
    before any run, in the harness's words."""
    square = {"ic_g_alpha": 1.0, "ic_g_r0": 1.0, "ic_g_m": 2.0, "ic_g_n": 5.093, "ic_g_k": 0.0}
    comet = {"ic_g_alpha": 0.1112620426, "ic_g_r0": 2.808, "ic_g_m": 2.15, "ic_g_n": 5.093, "ic_g_k": 4.6142}
    assert FS.force_model_refusal(_row(**comet)) is None, "no A term: the law multiplies nothing"
    assert FS.force_model_refusal(_row(ic_a2=1e-14, **square)) is None
    assert FS.force_model_refusal(_row(ic_a2=1e-14, **comet)) == "force model not supported: g(r)"
    assert FS.force_model_refusal(_row(ic_a1=1e-9, ic_non_grav_dt=20.0, **comet)) == (
        "force model not supported: DT, g(r)"
    )
    (tmp_path / "Eros.psv").write_text("permID |provID|obsTime\n433 | |2004-11-02\n")
    (rec,) = FS.run_rows([_row(ic_a1=1e-9, propagation_uncertainty=None, **comet)], _stub(tmp_path, VEC),
                         tmp_path / "cfg", _work(tmp_path), tmp_path)
    assert rec["fo_unsupported"] == "force model not supported: g(r)" and not _calls(tmp_path)


def test_a_relative_binary_path_still_runs(tmp_path, monkeypatch):
    """Each `fo` runs in its own directory, so a relative path has to be resolved first: a replay
    given one failed all 50 fits as "no such file". Mutation: drop `.absolute()` in main()."""
    import inspect

    src = inspect.getsource(OD.main)
    assert "else FO_BINARY).absolute()" in src
