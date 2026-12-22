"""The build-time patch: exact, CRLF-preserving, and failing by name; never a stock fallback.

Synthetic text always runs (no tool needed). The real-source test reads the pinned checkout
setup.sh clones, and runs in the oorb leg where it exists (a skip is listed in CONTRACT.md).
"""

import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import pyoorb_patch as P  # noqa: E402

REAL = HERE / "build" / "oorb" / "python" / "pyoorb" / "pyoorb.f90"


def synthetic(steps=4, ends=5):
    body = b"subroutine s\r\n" + b"    integration_step = 5.0_8\r\n" * steps
    body += b"".join(b"  call setParameters(x, &\r\n" + P.SET_END + b"\r\n" for _ in range(ends))
    return body


def test_it_patches_every_site_and_keeps_the_crlf():
    out = P.patch_bytes(synthetic())
    assert out.count(b"integration_step = 1.0_8\r\n") == 4 and b"5.0_8" not in out
    assert out.count(b"asteroid_perturbers=.TRUE., &\r\n") == 5
    assert b"\n" not in out.replace(b"\r\n", b"")
    # the new line sits directly before each call's closing line, inside the argument list
    assert out.count(P.PERTURBERS + P.SET_END) == 5


@pytest.mark.parametrize("steps,ends", [(3, 5), (5, 5), (4, 4), (4, 6), (0, 0)])
def test_a_source_that_is_not_the_pinned_one_fails_by_name(steps, ends):
    with pytest.raises(P.PatchError, match="expected"):
        P.patch_bytes(synthetic(steps, ends))


def test_lf_line_endings_fail_by_name_not_silently():
    with pytest.raises(P.PatchError, match="CRLF"):
        P.patch_bytes(synthetic().replace(b"\r\n", b"\n"))


def test_an_already_patched_source_is_refused():
    with pytest.raises(P.PatchError, match="not pristine"):
        P.patch_bytes(P.patch_bytes(synthetic()))


def test_the_command_exits_nonzero_naming_the_patch_and_writes_nothing(tmp_path):
    f = tmp_path / "pyoorb.f90"
    f.write_bytes(synthetic(3, 5))
    r = subprocess.run([sys.executable, str(HERE / "pyoorb_patch.py"), str(f)], capture_output=True, text=True)
    assert r.returncode == 1 and "the pyoorb build-time patch did not apply" in r.stderr
    assert f.read_bytes() == synthetic(3, 5)
    g = tmp_path / "ok.f90"
    g.write_bytes(synthetic())
    r = subprocess.run([sys.executable, str(HERE / "pyoorb_patch.py"), "--check", str(g)], capture_output=True, text=True)
    assert r.returncode == 0 and g.read_bytes() == synthetic()


def test_the_build_script_stops_on_a_failed_patch_and_never_installs_stock(tmp_path):
    """build_pyoorb.sh against a source whose pyoorb.f90 does not match: exit 1, the named error,
    and no venv made (so nothing it could have installed)."""
    src = tmp_path / "src"
    (src / "python" / "pyoorb").mkdir(parents=True)
    (src / "python" / "pyoorb" / "pyoorb.f90").write_bytes(synthetic(3, 5))
    prefix = tmp_path / "prefix"
    r = subprocess.run(["bash", str(HERE / "build_pyoorb.sh"), str(src), str(prefix), "deadbeefcafe"],
                       capture_output=True, text=True)
    assert r.returncode == 1
    assert "build-time patch did not apply" in r.stderr and "stock pyoorb is NOT used" in r.stderr
    assert not (prefix / "venv").exists()


@pytest.mark.skipif(not REAL.exists(), reason="oorb source not built (make setup-oorb)")
def test_the_pinned_source_takes_the_patch_exactly():
    out = P.patch_bytes(REAL.read_bytes())
    assert out.count(b"asteroid_perturbers=.TRUE.") == 5 and out.count(b"1.0_8") >= 4
