"""The covariance, the epoch and the fixture path of an OrbFit fit."""
import importlib.util
import math
import pathlib

import pytest

HERE = pathlib.Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_orbfit", HERE.parent / "run_orbfit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def packed(n):
    """Row-major upper triangle of an n x n matrix with M[i][j] = 10 * i + j + 1."""
    return [float(10 * i + j + 1) for i in range(n) for j in range(i, n)]


@pytest.mark.parametrize("n", [6, 7, 8])
def test_every_cov_value_is_read_whatever_the_width(runner, n):
    # 21, 28 and 36 values: the first 21 of a wider block are NOT a 6x6.
    m = runner._unpack_upper_triangle(packed(n))
    assert len(m) == n and all(len(row) == n for row in m)
    assert m[0][n - 1] == float(n) and m[n - 1][0] == float(n)
    assert m[n - 1][n - 1] == float(10 * (n - 1) + n)


def test_a_length_that_is_no_triangle_is_refused(runner):
    with pytest.raises(ValueError):
        runner._unpack_upper_triangle([1.0] * 22)


def test_the_non_grav_covariance_has_a_positive_state_block(runner):
    # An 8x8 with a positive diagonal: reading the first 21 values of its 36 gave
    # the negative diagonals the 0.11.0 data carries.
    n = 8
    full = [[0.0] * n for _ in range(n)]
    for i in range(n):
        full[i][i] = 1e-12 * (i + 1)
    tri = [full[i][j] for i in range(n) for j in range(i, n)]
    m = runner._unpack_upper_triangle(tri)
    assert all(m[i][i] > 0 for i in range(6))
    # The first 21 values of the 36 are not a 6x6: their "diagonal" is another mix of
    # rows entirely, which is how the 0.11.0 data came to carry negative variances.
    wrong = runner._unpack_upper_triangle(tri[:21])
    assert wrong[3][3] != m[3][3]


def test_the_result_is_written_as_orbfit_wrote_it_and_labelled(runner, tmp_path):
    # OrbFit's post-fit CAR record is ecliptic J2000 about the Sun, its epoch a TDT (TT) date:
    # the runner returns all of it unconverted (the harness rotates and moves the epoch).
    cov = [f" COV {v:.15E} {v:.15E} {v:.15E}" for v in packed(6)[:18:3]]
    cov.append(f" COV {packed(6)[18]:.15E} {packed(6)[19]:.15E} {packed(6)[20]:.15E}")
    car = [" CAR  -3.0E+00 -1.8E+00  5.2E-01  8.1E-03  8.8E-03  1.0E-03", " MJD     60366.5 TDT"]
    text = "\n".join(["END_OF_HEADER", "X", *car, *cov]) + "\n"
    postfit = tmp_path / "x.eq0_postfit"
    postfit.write_text(text)
    rwo = tmp_path / "x.rwo"
    rwo.write_text("RMSast  =  0.5\nEND_OF_HEADER\n")
    res = runner._parse_neofit_outputs(postfit, rwo)
    assert res["orbit_pos_au"] == [-3.0, -1.8, 0.52]
    assert res["orbit_vel_au_d"] == [8.1e-3, 8.8e-3, 1.0e-3]
    assert res["epoch_mjd_tt"] == 60366.5
    assert "epoch_mjd_tdb" not in res
    assert res["covariance_6x6"][0][0] == pytest.approx(1.0)


def test_the_runner_holds_no_frame_or_time_scale_conversion(runner):
    for gone in ("icrf_to_ecliptic", "ecliptic_to_icrf", "rotate_covariance_ecliptic_to_icrf",
                 "mjd_tt_to_tdb", "_COS_OBL", "_SIN_OBL"):
        assert not hasattr(runner, gone), gone


def test_the_fixture_path_replaces_every_slash(runner):
    src = (HERE.parent / "run_orbfit.py").read_text()
    assert "object_name.replace('/', '_')" in src
    assert 'psv_dir / f"{object_name}.psv"' not in src


def test_a_cometary_record_after_the_car_block_does_not_widen_its_covariance(runner, tmp_path):
    # neofit2.x writes a COT (cometary, true anomaly) record after CAR for comets; its COV
    # lines belong to that record. Reading them into the CAR block gave 56 values (two 7x7
    # triangles) and crashed the whole run on C/2023 A3.
    cov = [f" COV {v:.15E} {v:.15E} {v:.15E}" for v in packed(7)[:27:3]]
    cov.append(f" COV {packed(7)[27]:.15E}")
    car = [" CAR  -3.0E+00 -1.8E+00  5.2E-01  8.1E-03  8.8E-03  1.0E-03", " MJD     60366.0 TDT"]
    cot = [" COT   3.9E-01  1.0  139.1  21.5  308.4  10.0", " MJD     60366.0 TDT"]
    text = "\n".join(["END_OF_HEADER", "C2023A3", *car, *cov, "C2023A3", *cot, *cov]) + "\n"
    postfit = tmp_path / "x.eq0_postfit"
    postfit.write_text(text)
    rwo = tmp_path / "x.rwo"
    rwo.write_text("RMSast = 0.5\nEND_OF_HEADER\n")
    out = runner._parse_neofit_outputs(postfit, rwo)
    assert len(out["covariance_6x6"]) == 6
