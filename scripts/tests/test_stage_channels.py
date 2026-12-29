"""The channel artifacts are staged by the exact names the matrices imply (review E9).

`merge-multiple: true` over `pattern: channel*` flattened every match into one directory, last
writer winning, so a compromised external tool's artifact could overwrite another leg's rows. These
tests build the downloaded layout (one directory per artifact) and fail on each way to let a forged
or misplaced file through.
"""

import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "stage_channels.py"
spec = importlib.util.spec_from_file_location("stage_channels", SCRIPT)
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

LEGS = [{"channel": "python", "leg": "01"}, {"channel": "python", "leg": "02"}, {"channel": "c", "leg": "01"}]
EXT = [{"tool": "kete", "leg": "1", "timeout": 30}, {"tool": "grss", "leg": "1", "timeout": 30}]
HEAVY = [{"channel": "python", "leg": "1"}]


def put(root, artifact, name, text="x"):
    p = root / artifact / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def full(root):
    put(root, "channel-python-01", "validation_python.leg01.json")
    put(root, "channel-python-02", "validation_python.leg02.json")
    put(root, "channel-c-01", "validation_c.leg01.json")
    put(root, "channel-heavy-python-1", "validation_python_heavy.leg1.json")
    put(root, "channel-kete-1", "validation_kete.leg1.json")
    put(root, "channel-grss-1", "validation_grss.leg1.json")
    put(root, "channel-grss-1", "validation_grss_radar.leg1.json")


def stage(tmp, ext=EXT, heavy=HEAVY):
    exp = sc.expected_artifacts(LEGS, ext, heavy)
    return sc.stage(tmp / "dl", tmp / "results", exp)


def test_the_expected_layout_stages_every_file(tmp_path):
    full(tmp_path / "dl")
    missing, n = stage(tmp_path)
    assert missing == [] and n == 7
    assert (tmp_path / "results" / "validation_grss_radar.leg1.json").is_file()


def test_an_unexpected_artifact_is_refused_by_name(tmp_path):
    full(tmp_path / "dl")
    put(tmp_path / "dl", "channel-evil", "validation_rust_propeph.json", "forged")
    with pytest.raises(sc.Refusal) as e:
        stage(tmp_path)
    assert "UNEXPECTED artifact 'channel-evil'" in str(e.value)
    assert not (tmp_path / "results").exists(), "a refused staging writes nothing"


def test_an_expected_artifact_carrying_another_legs_file_is_refused(tmp_path):
    full(tmp_path / "dl")
    # kete's artifact tries to deliver the reference's file, and grss's leg file.
    put(tmp_path / "dl", "channel-kete-1", "validation_rust_propeph.json", "forged")
    put(tmp_path / "dl", "channel-kete-1", "validation_grss.leg1.json", "forged")
    with pytest.raises(sc.Refusal) as e:
        stage(tmp_path)
    msg = str(e.value)
    assert "UNEXPECTED file 'validation_rust_propeph.json' in artifact 'channel-kete-1'" in msg
    assert "UNEXPECTED file 'validation_grss.leg1.json' in artifact 'channel-kete-1'" in msg


def test_a_nested_path_inside_an_artifact_is_refused(tmp_path):
    full(tmp_path / "dl")
    put(tmp_path / "dl", "channel-c-01", "sub/validation_c.leg01.json")
    with pytest.raises(sc.Refusal) as e:
        stage(tmp_path)
    assert "UNEXPECTED file" in str(e.value)


def test_a_missing_empyrean_leg_is_refused_but_a_missing_external_leg_is_allowed_and_listed(tmp_path):
    full(tmp_path / "dl")
    import shutil

    shutil.rmtree(tmp_path / "dl" / "channel-kete-1")
    missing, n = stage(tmp_path)
    assert missing == ["channel-kete-1"] and n == 6
    shutil.rmtree(tmp_path / "results")
    shutil.rmtree(tmp_path / "dl" / "channel-c-01")
    with pytest.raises(sc.Refusal) as e:
        stage(tmp_path)
    assert "MISSING artifact 'channel-c-01'" in str(e.value)


def test_a_missing_heavy_leg_is_refused(tmp_path):
    full(tmp_path / "dl")
    import shutil

    shutil.rmtree(tmp_path / "dl" / "channel-heavy-python-1")
    with pytest.raises(sc.Refusal) as e:
        stage(tmp_path)
    assert "MISSING artifact 'channel-heavy-python-1'" in str(e.value)


def test_a_file_already_in_the_destination_is_a_collision(tmp_path):
    full(tmp_path / "dl")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "validation_c.leg01.json").write_text("the assembled one")
    with pytest.raises(sc.Refusal) as e:
        stage(tmp_path)
    assert "COLLISION" in str(e.value) and "validation_c.leg01.json" in str(e.value)
    assert (tmp_path / "results" / "validation_c.leg01.json").read_text() == "the assembled one"


def test_the_matrices_cannot_imply_one_name_twice():
    with pytest.raises(sc.Refusal):
        sc.expected_artifacts(LEGS + [LEGS[0]], [], [])


def test_the_cli_exits_1_with_a_named_error_and_0_on_a_clean_layout(tmp_path):
    full(tmp_path / "dl")

    def cli(dest):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--downloaded", str(tmp_path / "dl"), "--dest", str(tmp_path / dest),
             "--leg-matrix", json.dumps(LEGS), "--external-legs", json.dumps(EXT), "--heavy-legs", json.dumps(HEAVY)],
            capture_output=True, text=True)

    ok = cli("results")
    assert ok.returncode == 0, ok.stderr
    put(tmp_path / "dl", "channel-evil", "x.json")
    bad = cli("r2")
    assert bad.returncode == 1 and "Channel artifacts refused" in bad.stderr and "channel-evil" in bad.stderr


def test_the_reduce_job_stages_by_this_script_not_by_a_merging_download():
    wf = (ROOT / ".github" / "workflows" / "validation.yml").read_text()
    reduce = wf.split("\n  reduce:\n", 1)[1]
    code = "\n".join(ln for ln in reduce.splitlines() if not ln.lstrip().startswith("#"))
    assert "merge-multiple" not in code, "a merging download lets the last writer of a file name win"
    assert "scripts/stage_channels.py" in code
    assert "needs.assemble.outputs.leg_matrix" in code and "needs.assemble.outputs.external_legs" in code
    assert "needs.prep.outputs.empyrean_heavy_legs" in code
