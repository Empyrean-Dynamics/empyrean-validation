"""The kernel cache is verified by hash against the registered dataset's manifest (review E9)."""

import hashlib
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("verify_kernel_set", ROOT / "scripts" / "verify_kernel_set.py")
vk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vk)


def make(tmp, contents):
    data = tmp / "data"
    data.mkdir()
    files = []
    for name, body in contents.items():
        (data / name).write_bytes(body)
        files.append({"name": name, "size": len(body), "sha256": hashlib.sha256(body).hexdigest()})
    man = {"dataset": "dataset:x", "files": files, "tree_hash": vk.tree_hash(files)}
    (tmp / "MANIFEST.json").write_text(json.dumps(man))
    return tmp / "MANIFEST.json", data


def test_the_registered_bytes_verify(tmp_path):
    m, d = make(tmp_path, {"de440.bsp": b"DAF/SPK abc", "bias.dat": b"table"})
    assert vk.verify(m, d) == []
    assert vk.main(["verify", "--manifest", str(m), "--data", str(d)]) == 0


def test_a_flipped_byte_of_the_same_size_is_refused_by_name(tmp_path):
    m, d = make(tmp_path, {"de440.bsp": b"DAF/SPK abc", "bias.dat": b"table"})
    (d / "bias.dat").write_bytes(b"tabLe")
    problems = vk.verify(m, d)
    assert len(problems) == 1 and "bias.dat" in problems[0] and "sha256" in problems[0]
    assert vk.main(["verify", "--manifest", str(m), "--data", str(d)]) == 1


def test_a_truncated_a_missing_and_a_grown_file_are_each_named(tmp_path):
    m, d = make(tmp_path, {"a.bsp": b"0123456789", "b.bpc": b"abcdef", "c.tpc": b"zz"})
    (d / "a.bsp").write_bytes(b"01234")
    (d / "b.bpc").unlink()
    (d / "c.tpc").write_bytes(b"zzzz")
    text = "\n".join(vk.verify(m, d))
    assert "a.bsp: 5 bytes" in text and "b.bpc: named by the manifest, absent" in text and "c.tpc: 4 bytes" in text


def test_a_manifest_edited_to_match_a_swapped_file_fails_its_own_tree_hash(tmp_path):
    m, d = make(tmp_path, {"de440.bsp": b"DAF/SPK abc"})
    (d / "de440.bsp").write_bytes(b"DAF/SPK xyz")
    man = json.loads(m.read_text())
    man["files"][0]["sha256"] = hashlib.sha256(b"DAF/SPK xyz").hexdigest()
    m.write_text(json.dumps(man))
    assert any("tree_hash does not match" in p for p in vk.verify(m, d))


def test_an_absent_or_malformed_manifest_is_refused_by_name(tmp_path):
    _, d = make(tmp_path, {"x": b"1"})
    assert "absent" in vk.verify(tmp_path / "nope.json", d)[0]
    (tmp_path / "bad.json").write_text("[1]")
    assert "not a manifest" in vk.verify(tmp_path / "bad.json", d)[0]


def test_every_job_that_runs_the_engine_verifies_by_hash():
    ed = (ROOT / ".github" / "actions" / "engine-data" / "action.yml").read_text()
    es = (ROOT / ".github" / "actions" / "engine-setup" / "action.yml").read_text()
    for name, text in (("engine-data", ed), ("engine-setup", es)):
        assert "verify_kernel_set.py" in text, f"{name} does not verify the kernels by hash"
    assert "gs://empyrean-data/datasets/${{ inputs.dataset }}/MANIFEST.json" in es, "prep must fetch the registered manifest"
    # The hosted path never skips: only `ACT=true` (a local rehearsal) does, with a notice.
    assert 'if [ "${ACT:-}" = "true" ]' in ed
