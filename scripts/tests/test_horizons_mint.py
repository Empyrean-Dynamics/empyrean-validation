"""The suite's own Horizons mint client, tested offline: against the recorded responses in the
pinned snapshot (no network, ever) and synthetic responses for the checks."""

import importlib.util
import json
import pathlib
import random
import re
from decimal import ROUND_HALF_UP, Decimal

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("horizons_mint", ROOT / "scripts" / "horizons_mint.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

SNAP = ROOT / "fixtures" / "horizons"
VEC_FILE = SNAP / "101955__50087.00000000.json"
EPH_FILE = SNAP / "101955__500_2450087.5000000000.json"
EPH_BIG = SNAP / "101955__500_2455472.5000000000.json"

# The parameters the engine itself sends (villeneuve/src/io/jpl/horizons.rs), by request kind: the
# mint's requests carry every one of them with the same value, except the per-request ones.
ENGINE_VECTORS = {
    "OBJ_DATA": "NO", "MAKE_EPHEM": "YES", "EPHEM_TYPE": "VECTORS", "CENTER": "@0", "REF_PLANE": "FRAME",
    "VEC_TABLE": "2", "VEC_LABELS": "YES", "CSV_FORMAT": "NO", "OUT_UNITS": "AU-D",
}
ENGINE_OBSERVER = {
    "OBJ_DATA": "NO", "MAKE_EPHEM": "YES", "EPHEM_TYPE": "OBSERVER", "TLIST_TYPE": "JD", "CAL_FORMAT": "JD",
    "TIME_TYPE": "TT", "ANG_FORMAT": "DEG", "EXTRA_PREC": "YES", "CSV_FORMAT": "YES",
    "QUANTITIES": "'1,3,9,19,20,21,23,24'",
}


def recorded(path):
    if not path.exists():
        pytest.fail(f"{path} is not fetched: run `make fixtures`")
    return json.loads(path.read_text())


def test_keys_and_file_names_are_the_ones_the_snapshot_holds():
    assert H.cache_file_name(H.vectors_key("101955;", Decimal("50087.0"))) == VEC_FILE.name
    assert H.cache_file_name(H.ephemeris_key("101955;", "500", Decimal("50087.0"))) == EPH_FILE.name
    assert recorded(VEC_FILE)["key"] == H.vectors_key("101955;", Decimal("50087.0"))
    assert recorded(EPH_FILE)["key"] == H.ephemeris_key("101955;", "500", Decimal("50087.0"))


def test_the_requests_carry_every_parameter_the_engine_sends_with_the_same_value():
    t = Decimal("50087.0")
    v = H.vectors_request("101955;", t)
    e = H.ephemeris_request("101955;", "500", t)
    for k, want in ENGINE_VECTORS.items():
        assert v.get(k) == want, f"vectors {k}: {v.get(k)!r} != {want!r}"
    for k, want in ENGINE_OBSERVER.items():
        assert e.get(k) == want, f"observer {k}: {e.get(k)!r} != {want!r}"
    # The reference plane is the frame, not the Horizons default (ecliptic).
    assert v["REF_PLANE"] == "FRAME" and v["REF_SYSTEM"] == "ICRF"
    # The extras are the mint's own explicit statements of Horizons defaults, checked by header.
    assert set(v) - set(ENGINE_VECTORS) == {"format", "COMMAND", "REF_SYSTEM", "TIME_TYPE", "TLIST_TYPE", "TLIST"}
    assert set(e) - set(ENGINE_OBSERVER) == {"format", "COMMAND", "CENTER", "TLIST"}


def test_the_requests_built_here_match_the_header_of_a_recorded_response():
    """The header of each recorded response shows what its request asked for; the request the client
    builds for the same query must satisfy it (frame, time-scale label, units, formats)."""
    t = Decimal("50087.0")
    H.check_header("vectors", H.vectors_request("101955;", t), recorded(VEC_FILE)["response"]["result"])
    H.check_header("ephemeris", H.ephemeris_request("101955;", "500", t), recorded(EPH_FILE)["response"]["result"])


def test_a_response_in_the_wrong_frame_or_scale_or_units_is_refused_by_name():
    vec = recorded(VEC_FILE)["response"]["result"]
    req = H.vectors_request("101955;", Decimal("50087.0"))
    # The Horizons default plane: an ecliptic response.
    ecl = vec.replace("Reference frame : ICRF", "Reference frame : Ecliptic of J2000.0")
    assert ecl != vec
    with pytest.raises(H.MintError, match="ICRF reference frame"):
        H.check_header("vectors", req, ecl)
    # A table labelled in the wrong scale.
    with pytest.raises(H.MintError, match="JDTDB"):
        H.check_header("vectors", req, vec.replace("JDTDB", "JDTT"))
    with pytest.raises(H.MintError, match="output units AU-D"):
        H.check_header("vectors", req, vec.replace("Output units    : AU-D", "Output units    : KM-S"))
    eph = recorded(EPH_FILE)["response"]["result"]
    ereq = H.ephemeris_request("101955;", "500", Decimal("50087.0"))
    with pytest.raises(H.MintError, match="JDTT"):
        H.check_header("ephemeris", ereq, eph.replace("JDTT", "JDTDB"))
    with pytest.raises(H.MintError, match="Julian-date time format"):
        H.check_header("ephemeris", ereq, re.sub(r"Time format\s*:\s*JD", "Time format     : CAL", eph))
    with pytest.raises(H.MintError, match="no \\$\\$SOE"):
        H.check_header("vectors", req, "nothing")


def test_the_epoch_is_compared_with_the_exact_string_sent_within_half_a_printed_step():
    sent = "2455562.6234567894"
    page = lambda jd: f"header\n$$SOE\n{jd} = A.D. x TDB \n X = 1\n$$EOE\n"
    H.check_epoch("vectors", sent, page("2455562.623456789"))  # 0.4 printed step off: Horizons printed it
    for bad in ("2455562.623456790", "2455562.623456788", "2455562.623500000"):
        with pytest.raises(H.MintError, match="refusing the entry"):
            H.check_epoch("vectors", sent, page(bad))
    # Half a printed step is 43.2 us, not 1 us: no false claim of finer resolution.
    assert abs(float(H.EPOCH_TOLERANCE) * 86400e6 - 43.2) < 0.01


def test_no_epoch_is_refused_spuriously_when_horizons_prints_the_instant_sent():
    """The 4.5% of entries the old check refused: it compared the printed 9 decimals with the round-9
    of the unrounded TT while the request sent 10 decimals. Horizons rounds the instant sent to 9
    decimals for printing; every such entry is accepted."""
    rnd = random.Random(7)
    for _ in range(3000):
        mjd = Decimal(repr(50000 + rnd.random() * 20000))
        for kind, req in (("vectors", H.vectors_request("1;", mjd)), ("ephemeris", H.ephemeris_request("1;", "500", mjd))):
            sent = req["TLIST"].strip("'")
            printed = Decimal(sent).quantize(Decimal("1e-9"), rounding=ROUND_HALF_UP)
            H.check_epoch(kind, sent, f"h\n$$SOE\n{printed}, x\n$$EOE\n")


def test_tdb_minus_tt_is_the_sofa_standard_and_the_two_term_series_is_gone():
    pytest.importorskip  # noqa: B018  (erfa is a pinned requirement: its absence is an error, below)
    import erfa  # a failure by name if the pinned requirement is missing

    # At MJD 60000.5 TDB the geocentric TDB-TT is +1.2930 ms (erfa.dtdb), not the series' +1.3152 ms.
    d = H.tdb_minus_tt_seconds(2460001.0)
    assert abs(d - 1.2930e-3) < 5e-8, d
    assert abs(d - 1.3152e-3) > 1e-5
    assert d == float(erfa.dtdb(2460001.0, 0.0, 0.5, 0.0, 0.0, 0.0))
    # The TT instant of a TDB instant is behind it by that term, and the two round-trip.
    t = Decimal("60000.5")
    tt = H.tdb_to_tt_mjd(t)
    assert abs(float(t - tt) * 86400 - 1.2930e-3) < 5e-8
    assert abs(float(tt + Decimal(repr(H.tdb_minus_tt_seconds(float(tt + H.MJD_TO_JD)))) / 86400 - t)) * 86400 < 1e-9
    src = (ROOT / "scripts" / "horizons_mint.py").read_text()
    assert "0.001657" not in src and "357.53" not in src


def test_pyerfa_is_pinned_the_same_in_the_requirements_and_the_mint_workflow():
    req = (ROOT / "scripts" / "requirements-mint.txt").read_text()
    pin = re.search(r"^pyerfa==([0-9.]+)", req, re.M).group(1)
    wf = (ROOT / ".github" / "workflows" / "mint-inputs.yml").read_text()
    assert "scripts/requirements-mint.txt" in wf, "the mint workflow installs the pinned requirements"
    import erfa

    assert erfa.__version__ == pin, f"the local pyerfa {erfa.__version__} is not the pinned {pin}"


def test_requests_are_written_from_exact_decimals_with_the_right_time_scale():
    t = Decimal("55562.123456789012")
    v = H.vectors_request("101955;", t)
    assert v["TIME_TYPE"] == "TDB" and v["TLIST"] == "'2455562.6234567890'", v
    e = H.ephemeris_request("101955;", "500", t)
    assert e["TIME_TYPE"] == "TT"
    tt = H.tdb_to_tt_mjd(t)
    assert 0 < abs(float(t - tt)) * 86400 < 1.7e-3
    assert e["TLIST"] == f"'{H.jd_string(tt)}'" and e["TLIST"] != v["TLIST"]


ML = {
    "objects": [
        {"horizons_command": "101955;", "vectors": [{"epoch_mjd_tdb": 55562.0, "held": True}, {"epoch_mjd_tdb": 55592.0}],
         "ephemeris": [{"observer": "500", "epoch_mjd_tdb": 55562.0}, {"observer": "W84", "epoch_mjd_tdb": 55562.0, "held": True}]},
        {"horizons_command": "433;", "vectors": [{"epoch_mjd_tdb": 55562.0}], "ephemeris": []},
    ],
    "sun_vectors": [{"epoch_mjd_tdb": 55562.0, "held": True}, {"epoch_mjd_tdb": 55592.0}],
}


def test_the_request_list_has_each_instant_once_and_the_sun_at_every_epoch():
    reqs = H.requests_for(ML)
    keys = [q["key"] for q in reqs]
    assert len(keys) == len(set(keys)) == 7, keys
    assert sorted(q["kind"] for q in reqs).count("ephemeris") == 2
    assert "10|55562.00000000" in keys and "10|55592.00000000" in keys
    assert [q["held"] for q in reqs].count(True) == 3
    for q in reqs:
        assert q["sent_jd"] == q["params"]["TLIST"].strip("'")


def test_skip_held_skips_exactly_the_held_entries(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(H, "fetch", lambda q: sent.append(q["key"]) or {"result": "x"})
    monkeypatch.setattr(H, "write_entry", lambda out, q, resp: out / "x")
    ml = tmp_path / "ml.json"
    ml.write_text(json.dumps(ML))
    assert H.main(["mint", "--mint-list", str(ml), "--out", str(tmp_path / "o"), "--skip-held"]) == 0
    assert len(sent) == 4 and not any(k in sent for k in ("10|55562.00000000", "101955;|55562.00000000"))
    sent.clear()
    assert H.main(["mint", "--mint-list", str(ml), "--out", str(tmp_path / "o2")]) == 0
    assert len(sent) == 7


def _good_response(kind, mjd):
    req = H.vectors_request("101955;", mjd) if kind == "vectors" else H.ephemeris_request("101955;", "500", mjd)
    src = recorded(VEC_FILE if kind == "vectors" else EPH_FILE)["response"]["result"]
    printed = Decimal(req["TLIST"].strip("'")).quantize(Decimal("1e-9"), rounding=ROUND_HALF_UP)
    head, tail = src.split("$$SOE", 1)
    row, rest = tail.split("\n", 2)[1], tail.split("\n", 2)[2]
    body = re.sub(r"^[0-9]+\.[0-9]+", str(printed), row, count=1)
    return req, {"result": f"{head}$$SOE\n{body}\n{rest}", "signature": {"v": "1"}}


def test_an_entry_is_written_in_the_snapshot_format_once_and_a_wrong_epoch_is_not_written(tmp_path):
    mjd = Decimal("50087.0")
    for kind in ("vectors", "ephemeris"):
        req, resp = _good_response(kind, mjd)
        q = {"kind": kind, "params": req, "key": H.vectors_key("101955;", mjd) if kind == "vectors" else H.ephemeris_key("101955;", "500", mjd),
             "sent_jd": req["TLIST"].strip("'")}
        p = H.write_entry(tmp_path, q, resp)
        assert json.loads(p.read_text()) == {"key": q["key"], "response": {"result": resp["result"], "signature": resp["signature"]}}
        # Never overwritten.
        with pytest.raises(H.MintError, match="already exists"):
            H.write_entry(tmp_path, q, resp)
        # A wrong instant is refused and writes nothing.
        other = tmp_path / "other"
        other.mkdir(exist_ok=True)
        with pytest.raises(H.MintError, match="refusing the entry"):
            H.write_entry(other, dict(q, sent_jd="2450088.5000000000"), resp)
        assert not list(other.iterdir())


def test_a_shard_holds_one_objects_requests_and_the_sun_at_its_epochs_only():
    named = dict(ML, objects=[dict(o, object=n) for o, n in zip(ML["objects"], ("Bennu", "Eros"))])
    reqs = H.requests_for(named, "Bennu")
    keys = [q["key"] for q in reqs]
    # Bennu: 2 vectors + 2 observer tables, and the Sun at 55562 and 55592 (its epochs).
    assert len(keys) == 6 and "433;|55562.00000000" not in keys, keys
    assert "10|55562.00000000" in keys and "10|55592.00000000" in keys
    with pytest.raises(H.MintError, match="no object named"):
        H.requests_for(named, "Nobody")
    # The shards of every object together are the whole mint.
    whole = {q["key"] for q in H.requests_for(named)}
    assert {q["key"] for n in ("Bennu", "Eros") for q in H.requests_for(named, n)} == whole
