"""The sealed IOD-scale fixture: its provenance is the pinned snapshot's, and every optical OD
fixture of the snapshot has an entry (a measurement or a stated failure)."""

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _fixture():
    return json.loads((ROOT / "fixtures/od-start-scale.json").read_text())


def test_the_fixtures_provenance_matches_the_pinned_snapshot():
    f = _fixture()
    manifest = json.loads((ROOT / "fixtures/snapshot-manifest.json").read_text())
    assert f["snapshot_id"] == manifest["snapshot_id"], "re-run scripts/measure_od_start_scale.py"
    assert f["kete_version"] == "3.3.0"
    assert f["script"] == "scripts/measure_od_start_scale.py"
    assert (ROOT / f["script"]).is_file()
    assert len(f["measured_utc"]) == 10  # a date


def test_every_optical_fixture_has_a_measured_scale_or_a_stated_failure():
    f = _fixture()
    stems = {p.stem.replace("_", "/", 0) for p in (ROOT / "fixtures/psv").glob("*.psv")}
    assert stems
    # An entry is keyed by the catalog name, whose fixture file replaces `/` by `_`.
    keyed = {name.replace("/", "_") for name in f["objects"]}
    # Self-perturbers skip OD, so they have no entry; every other fixture does.
    skipped = {"7 Iris", "Iris", "Vesta", "Pallas", "Hygiea"}
    missing = {s for s in stems if s not in keyed and s not in skipped}
    assert not missing, f"no scale entry for {sorted(missing)}"
    for name, e in f["objects"].items():
        assert e["status"] in ("measured", "failed"), name
        if e["status"] == "measured":
            assert e["position_offset_km"] > 0 and e["velocity_offset_km_s"] > 0, name
            assert e["iod_epoch_mjd_tdb"] > 40000, name
        else:
            assert e.get("failure"), f"{name}: a failure without its reason"
