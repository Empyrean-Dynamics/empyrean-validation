"""The suite's own Horizons mint client, tested offline: against the recorded responses in the
pinned snapshot (no network, ever) and synthetic responses for the checks."""

import importlib.util
import json
import math
import pathlib
import random
import re
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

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
    "OBJ_DATA": "NO", "MAKE_EPHEM": "YES", "EPHEM_TYPE": "OBSERVER", "CAL_FORMAT": "JD",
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
    assert set(e) - set(ENGINE_OBSERVER) == {"format", "COMMAND", "CENTER", "TLIST", "TLIST_TYPE"}
    # Every epoch is sent as an MJD, never a Julian date (the engine's own client sends JD).
    assert v["TLIST_TYPE"] == e["TLIST_TYPE"] == "MJD"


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


def test_a_response_for_another_body_is_refused_by_name():
    """Review E14: the mint checks Horizons' `Target body name` against the requested object, by the
    reader's rule (src/horizons_ref.rs `target_name_matches`)."""
    vec = recorded(VEC_FILE)["response"]["result"]
    assert "Target body name: 101955 Bennu" in vec
    req = H.vectors_request("101955;", Decimal("50087.0"))
    other = vec.replace("101955 Bennu (1999 RQ36)", "99942 Apophis (2004 MN4)")
    assert other != vec
    with pytest.raises(H.MintError, match="99942 Apophis.*101955"):
        H.check_header("vectors", req, other)
    eph = recorded(EPH_FILE)["response"]["result"]
    ereq = H.ephemeris_request("101955;", "500", Decimal("50087.0"))
    with pytest.raises(H.MintError, match="not the body"):
        H.check_header("ephemeris", ereq, eph.replace("101955 Bennu (1999 RQ36)", "433 Eros (A898 PA)"))
    with pytest.raises(H.MintError, match="names no target body"):
        H.check_header("vectors", req, re.sub(r"Target body name:[^\n]*\n", "", vec))


def test_the_target_rule_covers_every_command_form_of_the_catalog():
    ok = [
        ("99942;", "99942 Apophis (2004 MN4)"),
        ("'99942;'", "99942 Apophis (2004 MN4)"),
        ("10", "Sun (10)"),
        ("DES=2024 YR4;", "(2024 YR4)"),
        ("DES=103P;CAP;NOFRAG", "103P/Hartley 2"),
        ("DES=2I;", "Borisov (C/2019 Q4)"),
        ("DES=3I;", "ATLAS (C/2025 N1)"),
    ]
    for cmd, name in ok:
        assert H.target_name_matches(cmd, name), (cmd, name)
    for cmd, name in [("99942;", "999420 Other"), ("99942;", "Apophis"), ("10", "Mercury (199)"), ("DES=2I;", "ATLAS (C/2025 N1)"), ("x", "x")]:
        assert not H.target_name_matches(cmd, name), (cmd, name)


def _page(jd):
    return f"header\n$$SOE\n{jd} = A.D. x TDB \n X = 1\n$$EOE\n"


def test_the_epoch_bound_is_derived_from_the_print_step_and_the_binary64_spacing():
    jd = Decimal("2460652.5")
    bound_us = float(H.epoch_bound_days(jd)) * 86400e6
    # 43.2 (half the 9-decimal print step) + 20.1 (half the binary64 spacing of a JD in [2^21, 2^22))
    # + 0.043 (half a step of a 12-decimal string).
    assert abs(bound_us - (43.2 + 20.1165 + 0.0432)) < 0.001, bound_us
    assert math.ulp(2460652.5) * 86400e6 == pytest.approx(40.2328, abs=1e-3)
    # The spacing is computed from the JD, not a constant: a JD in [2^20, 2^21) has half the spacing.
    assert H.epoch_bound_days(Decimal("1500000.5")) < H.epoch_bound_days(jd)
    # The string's decimals enter: 15 decimals add less than 12.
    assert H.epoch_bound_days(jd, 15) < H.epoch_bound_days(jd, 12)


def test_the_epoch_is_compared_with_the_exact_mjd_string_sent_within_the_derived_bound():
    sent = "60652.000000008600"  # JD 2460652.5000000086
    H.check_epoch("vectors", sent, _page("2460652.500000009"))  # the print, 0.4 of a step off
    # Rehearsal 2's refusal is now accepted: JD 2460652.500000008 for 2460652.5000000086 (-51.8 us).
    H.check_epoch("vectors", sent, _page("2460652.500000008"))
    # 63.4 us is the limit; a step and a half is refused, by name, with expected and found.
    for bad in ("2460652.500000010", "2460652.500000007", "2460652.500001000"):
        with pytest.raises(H.MintError, match=r"refusing the entry.*") as ei:
            H.check_epoch("vectors", sent, _page(bad))
        assert f"JD {bad}" in str(ei.value) and "MJD 60652.000000008600" in str(ei.value) and "limit 63.4 us" in str(ei.value)


def test_no_epoch_is_refused_spuriously_when_horizons_prints_the_instant_computed():
    """Horizons computes at the binary64 JD nearest the input and prints it to 9 decimals. Simulate that
    model (the live probe held it on 10 of 10 rows, in both input modes) over many instants, for both
    request kinds: every one is accepted, and the worst case approaches but stays inside the bound."""
    rnd = random.Random(7)
    worst = 0.0
    for _ in range(3000):
        mjd = Decimal(repr(50000 + rnd.random() * 20000))
        for kind, req in (("vectors", H.vectors_request("1;", mjd)), ("ephemeris", H.ephemeris_request("1;", "500", mjd))):
            sent = req["TLIST"].strip("'")
            computed = Decimal(float(Decimal(sent) + H.MJD_TO_JD))  # the nearest binary64 JD, exactly
            printed = computed.quantize(Decimal("1e-9"), rounding=ROUND_HALF_UP)
            H.check_epoch(kind, sent, f"h\n$$SOE\n{printed}, x\n$$EOE\n")
            worst = max(worst, abs(float(printed - H.sent_instant_jd(sent))) * 86400e6)
    assert 55 < worst < 63.4, worst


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
    pin = re.search(r"^pyerfa==([0-9.]+)", req, re.MULTILINE).group(1)
    wf = (ROOT / ".github" / "workflows" / "mint-inputs.yml").read_text()
    assert "scripts/requirements-mint.txt" in wf, "the mint workflow installs the pinned requirements"
    import erfa

    assert erfa.__version__ == pin, f"the local pyerfa {erfa.__version__} is not the pinned {pin}"


def test_requests_are_written_from_exact_decimals_with_the_right_time_scale():
    t = Decimal("55562.123456789012")
    v = H.vectors_request("101955;", t)
    assert v["TIME_TYPE"] == "TDB" and v["TLIST_TYPE"] == "MJD" and v["TLIST"] == "'55562.123456789012'", v
    e = H.ephemeris_request("101955;", "500", t)
    assert e["TIME_TYPE"] == "TT" and e["TLIST_TYPE"] == "MJD"
    tt = H.tdb_to_tt_mjd(t)
    assert 0 < abs(float(t - tt)) * 86400 < 1.7e-3
    assert e["TLIST"] == f"'{H.mjd_string(tt)}'" and e["TLIST"] != v["TLIST"]
    # At least 12 decimals, written from the exact Decimal (a float would carry 11 here).
    assert len(v["TLIST"].strip("'").split(".")[1]) == len(e["TLIST"].strip("'").split(".")[1]) == 12
    assert H.mjd_string(Decimal("60652.1")) == "60652.100000000000"
    # The snapshot key still names the logical TDB epoch, in the unchanged format.
    assert H.vectors_key("101955;", t) == "101955;|55562.12345679"
    assert H.ephemeris_key("101955;", "500", t) == "101955;|500|2455562.6234567890"


ML = {
    "objects": [
        {"object": "Bennu", "catalog_epoch_mjd_tdb": 55562.0, "horizons_command": "101955;",
         "vectors": [{"epoch_mjd_tdb": 55562.0, "held": True}, {"epoch_mjd_tdb": 55592.0}],
         "ephemeris": [{"observer": "500", "epoch_mjd_tdb": 55562.0}, {"observer": "W84", "epoch_mjd_tdb": 55562.0, "held": True}]},
        {"object": "Eros", "catalog_epoch_mjd_tdb": 55562.0, "horizons_command": "433;", "vectors": [{"epoch_mjd_tdb": 55562.0}],
         "ephemeris": []},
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
        assert q["sent_mjd"] == q["params"]["TLIST"].strip("'") and q["params"]["TLIST_TYPE"] == "MJD"
        assert len(q["sent_mjd"].split(".")[1]) == 12


CANARY_OK = {"measured_spacing_us": 30.2, "sent_spacing_us": 30.0, "error_us": 0.2, "tolerance_us": 1.0}


def test_skip_held_skips_exactly_the_held_entries(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(H, "run_canary", lambda t0, send=None: dict(CANARY_OK))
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
    printed = (Decimal(req["TLIST"].strip("'")) + H.MJD_TO_JD).quantize(Decimal("1e-9"), rounding=ROUND_HALF_UP)
    head, tail = src.split("$$SOE", 1)
    row, rest = tail.split("\n", 2)[1], tail.split("\n", 2)[2]
    body = re.sub(r"^[0-9]+\.[0-9]+", str(printed), row, count=1)
    return req, {"result": f"{head}$$SOE\n{body}\n{rest}", "signature": {"v": "1"}}


def test_an_entry_is_written_in_the_snapshot_format_once_and_a_wrong_epoch_is_not_written(tmp_path):
    mjd = Decimal("50087.0")
    for kind in ("vectors", "ephemeris"):
        req, resp = _good_response(kind, mjd)
        q = {"kind": kind, "params": req, "key": H.vectors_key("101955;", mjd) if kind == "vectors" else H.ephemeris_key("101955;", "500", mjd),
             "sent_mjd": req["TLIST"].strip("'")}
        p = H.write_entry(tmp_path, q, resp)
        assert json.loads(p.read_text()) == {"key": q["key"], "response": {"result": resp["result"], "signature": resp["signature"]}}
        # Never overwritten.
        with pytest.raises(H.MintError, match="already exists"):
            H.write_entry(tmp_path, q, resp)
        # A wrong instant is refused and writes nothing.
        other = tmp_path / "other"
        other.mkdir(exist_ok=True)
        with pytest.raises(H.MintError, match="refusing the entry"):
            H.write_entry(other, dict(q, sent_mjd="50088.000000000000"), resp)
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


# ── short Horizons responses: the header lines the client checks, and hardcoded table rows ──────


def vector_table(target, rows, units="AU-D"):
    """A vector response: the header lines `check_header` reads and the given table rows."""
    return (
        f"Target body name: {target} {{source: DE441}}\n"
        "Center body name: Solar System Barycenter (0)     {source: DE441}\n"
        f"Output units    : {units}\n"
        "Output format   : 2 (position and velocity)\n"
        "Reference frame : ICRF\n"
        "JDTDB\n"
        f"$$SOE\n{rows}\n$$EOE\n"
    )


# ── the resolution canary, on five rows Horizons returned to a live probe (2026-12-16) ──────────
# Earth about the SSB (km, km/s) at five instants 8.0, 8.6, 8.65, 8.6504 and 9.0 e-9 d after MJD 60652.0,
# sent once as MJD and once as the same instants as Julian dates.

PROBE_SENT_MJD = "'60652.000000008' '60652.0000000086' '60652.000000009' '60652.00000000865' '60652.0000000086504'"
PROBE_ROWS = {
    "V_MJD": """\
2460652.500000008, A.D. 2024-Dec-08 00:00:00.0007,  3.466439313031014E+07,  1.305418650849698E+08,  5.661772373966477E+07, -2.938620304286897E+01,  6.474513962805028E+00,  2.805455635598990E+00,
2460652.500000008, A.D. 2024-Dec-08 00:00:00.0007,  3.466439312879679E+07,  1.305418650853032E+08,  5.661772373980925E+07, -2.938620304294320E+01,  6.474513962524213E+00,  2.805455635477187E+00,
2460652.500000009, A.D. 2024-Dec-08 00:00:00.0007,  3.466439312865667E+07,  1.305418650853341E+08,  5.661772373982263E+07, -2.938620304295008E+01,  6.474513962498212E+00,  2.805455635465909E+00,
2460652.500000009, A.D. 2024-Dec-08 00:00:00.0007,  3.466439312865667E+07,  1.305418650853341E+08,  5.661772373982263E+07, -2.938620304295008E+01,  6.474513962498212E+00,  2.805455635465909E+00,
2460652.500000009, A.D. 2024-Dec-08 00:00:00.0008,  3.466439312778790E+07,  1.305418650855255E+08,  5.661772373990557E+07, -2.938620304299270E+01,  6.474513962337004E+00,  2.805455635395984E+00,""",
    "V_JD": """\
2460652.500000008, A.D. 2024-Dec-08 00:00:00.0007,  3.466439313052733E+07,  1.305418650849220E+08,  5.661772373964404E+07, -2.938620304285831E+01,  6.474513962845330E+00,  2.805455635616472E+00,
2460652.500000008, A.D. 2024-Dec-08 00:00:00.0007,  3.466439312934678E+07,  1.305418650851821E+08,  5.661772373975674E+07, -2.938620304291623E+01,  6.474513962626269E+00,  2.805455635521453E+00,
2460652.500000009, A.D. 2024-Dec-08 00:00:00.0008,  3.466439312816624E+07,  1.305418650854422E+08,  5.661772373986945E+07, -2.938620304297414E+01,  6.474513962407208E+00,  2.805455635426435E+00,
2460652.500000009, A.D. 2024-Dec-08 00:00:00.0008,  3.466439312816624E+07,  1.305418650854422E+08,  5.661772373986945E+07, -2.938620304297414E+01,  6.474513962407208E+00,  2.805455635426435E+00,
2460652.500000009, A.D. 2024-Dec-08 00:00:00.0008,  3.466439312816624E+07,  1.305418650854422E+08,  5.661772373986945E+07, -2.938620304297414E+01,  6.474513962407208E+00,  2.805455635426435E+00,""",
}


def probe(name):
    """(params, result text) of a probe response."""
    vec = H.vectors_request("399", Decimal("60652.0"))
    params = dict(vec, COMMAND="'399'", OUT_UNITS="KM-S", CSV_FORMAT="YES", TLIST_TYPE="MJD", TLIST=PROBE_SENT_MJD)
    return params, vector_table("Earth (399)", PROBE_ROWS[name], units="KM-S")


def probe_pair(name, i, j):
    """A canary-shaped (params, result) for rows i and j of a probe response: the request is the MJD
    request of the probe (for `V_JD` too: the canary only ever sends MJD, and the JD rows are what
    Horizons answers if it quantizes the input), its TLIST holds the two instants sent for those rows (the probe sent its instants unsorted; Horizons returned the
    rows sorted by time, so index i is the i-th smallest instant), the table holds only those rows."""
    params, result = probe(name)
    params = probe("V_MJD")[0]
    sent = sorted(params["TLIST"].split(), key=lambda x: Decimal(x.strip("'")))  # the rows come back sorted
    head, tail = result.split("$$SOE", 1)
    rows = tail.split("$$EOE", 1)[0].strip().splitlines()
    pair = dict(params, TLIST=f"{sent[i]} {sent[j]}")
    return pair, f"{head}$$SOE\n{rows[i]}\n{rows[j]}\n$$EOE\n"


# Probe instants (fractions of a day after MJD 60652.0, ascending: 8.0, 8.6, 8.65, 8.6504, 9.0 e-9)
# in microseconds after the anchor: the row pairs 2 and 4 are 30.2 us apart, the canary's shape.
PROBE_PAIR = (2, 4)


def test_the_probe_responses_are_what_the_tests_assume():
    mjd, res = probe("V_MJD")
    assert mjd["TLIST_TYPE"] == "MJD"
    assert len(H.table_rows(res)) == len(H.table_rows(probe("V_JD")[1])) == 5
    # Spacing of the instants sent, from the strings: rows 2 and 4 are 30.24 us apart.
    sent = sorted(Decimal(x.strip("'")) for x in mjd["TLIST"].split())
    assert float((sent[4] - sent[2]) * 86400 * 10**6) == pytest.approx(30.24, abs=1e-3)


def test_the_canary_passes_on_the_mjd_rows_and_measures_what_was_sent():
    params, result = probe_pair("V_MJD", *PROBE_PAIR)
    rep = H.canary_evaluate(params, result)
    # Probe: 29.564 us measured for 30.24 us sent (error -0.68 us), inside 1 us.
    assert rep["sent_spacing_us"] == pytest.approx(30.24, abs=1e-3)
    assert rep["measured_spacing_us"] == pytest.approx(29.564, abs=0.01)
    assert abs(rep["error_us"]) <= 1.0 and rep["tolerance_us"] == 1.0
    # Other MJD pairs of the probe pass too, each measured within 1 us of what was sent.
    for i, j in ((0, 1), (1, 4), (0, 4), (1, 2)):
        p, r = probe_pair("V_MJD", i, j)
        assert abs(H.canary_evaluate(p, r)["error_us"]) <= 1.0, (i, j)


def test_the_canary_fails_by_name_on_the_jd_rows_so_it_can_fail():
    """The same instants sent as Julian dates land on the 40.2 us grid of the binary64 JD: the pair
    30.24 us apart comes back at 0.0 us (both snap to one double), and the canary refuses it."""
    for pair in ((2, 4), (3, 4), (1, 2), (0, 1)):
        params, result = probe_pair("V_JD", *pair)
        with pytest.raises(H.MintError, match=r"Horizons does not resolve MJD input below 1 us: measured [0-9.]+ us for [0-9]+ us sent"):
            H.canary_evaluate(params, result)
    params, result = probe_pair("V_JD", 2, 4)
    with pytest.raises(H.MintError, match=r"measured 0\.000 us for 30 us sent"):
        H.canary_evaluate(params, result)
    params, result = probe_pair("V_JD", 0, 1)  # 51.84 us sent, 40.2 us measured
    with pytest.raises(H.MintError, match=r"measured 40\.17[0-9] us for 52 us sent"):
        H.canary_evaluate(params, result)


def test_the_canary_refuses_a_request_that_was_not_sent_as_mjd():
    params, result = probe_pair("V_MJD", *PROBE_PAIR)
    with pytest.raises(H.MintError, match="TLIST_TYPE is 'JD', not MJD"):
        H.canary_evaluate(dict(params, TLIST_TYPE="JD"), result)


def test_the_canary_matches_rows_by_value_not_position():
    """Rows given in the opposite order measure the same spacing: the separation is the displacement
    projected on the velocity, in absolute value; a canary reading it by position would flip sign."""
    params, result = probe_pair("V_MJD", *PROBE_PAIR)
    head, tail = result.split("$$SOE", 1)
    r0, r1 = tail.split("$$EOE", 1)[0].strip().splitlines()
    swapped = f"{head}$$SOE\n{r1}\n{r0}\n$$EOE\n"
    assert H.canary_evaluate(params, swapped)["measured_spacing_us"] == pytest.approx(
        H.canary_evaluate(params, result)["measured_spacing_us"], abs=1e-9
    )


def test_the_canary_refuses_a_malformed_or_mismatched_response_by_name():
    params, result = probe_pair("V_MJD", *PROBE_PAIR)
    one_row = result.replace(result.split("$$SOE")[1].strip().splitlines()[1], "")
    with pytest.raises(H.MintError, match="2 instants were sent but the response has 1 rows"):
        H.canary_evaluate(params, one_row)
    with pytest.raises(H.MintError, match="ICRF reference frame"):
        H.canary_evaluate(params, result.replace("Reference frame : ICRF", "Reference frame : Ecliptic of J2000.0"))
    far = result.replace("2460652.500000009", "2460652.500001500")
    with pytest.raises(H.MintError, match="refusing the leg"):
        H.canary_evaluate(params, far)


def test_the_canary_request_is_two_mjd_instants_30_us_apart_near_the_catalog_epoch():
    t0 = Decimal("60735.000000012345")
    req = H.canary_request(t0)
    assert req["COMMAND"] == "'399'" and req["CENTER"] == "'500@0'" and req["EPHEM_TYPE"] == "VECTORS"
    assert (req["TIME_TYPE"], req["TLIST_TYPE"], req["REF_PLANE"], req["OUT_UNITS"], req["VEC_TABLE"], req["CSV_FORMAT"]) == (
        "TDB", "MJD", "FRAME", "KM-S", "2", "YES")
    a, b = (Decimal(x.strip("'")) for x in req["TLIST"].split())
    assert float((b - a) * 86400 * 10**6) == pytest.approx(30.0, abs=1e-4)
    assert len(req["TLIST"].split()[0].strip("'").split(".")[1]) == 15
    ml = {"objects": [{"object": "A", "catalog_epoch_mjd_tdb": 60735.0, "vectors": [{"epoch_mjd_tdb": 60700.0}]},
                      {"object": "B", "catalog_epoch_mjd_tdb": 59215.5, "vectors": []}]}
    assert H.canary_epoch(ml) == Decimal("60735.000000000000")
    assert H.canary_epoch(ml, "B") == Decimal("59215.500000000000")
    with pytest.raises(H.MintError, match="'C' has no catalog_epoch_mjd_tdb"):
        H.canary_epoch({"objects": [{"object": "C", "vectors": [{"epoch_mjd_tdb": 55562.0}]}]})
    with pytest.raises(H.MintError, match="no object"):
        H.canary_epoch(ml, "Nobody")


def test_a_mint_leg_runs_the_canary_first_and_a_failed_canary_mints_nothing(tmp_path, monkeypatch):
    ml = tmp_path / "ml.json"
    ml.write_text(json.dumps(ML))
    sent = []
    monkeypatch.setattr(H, "fetch", lambda q: sent.append(q["key"]) or {"result": "x"})
    monkeypatch.setattr(H, "write_entry", lambda out, q, resp: out / "x")
    order = []
    monkeypatch.setattr(H, "run_canary", lambda t0, send=None: order.append(("canary", sent[:])) or dict(CANARY_OK, epoch_mjd_tdb=str(t0)))
    rep = tmp_path / "r" / "canary.json"
    assert H.main(["mint", "--mint-list", str(ml), "--out", str(tmp_path / "o"), "--canary-report", str(rep)]) == 0
    assert order == [("canary", [])], "the canary ran before any entry was requested"
    assert json.loads(rep.read_text())["measured_spacing_us"] == 30.2 and len(sent) == 7

    def fail(t0, send=None):
        raise H.MintError("Horizons does not resolve MJD input below 1 us: measured 0.000 us for 30 us sent")

    sent.clear()
    monkeypatch.setattr(H, "run_canary", fail)
    assert H.main(["mint", "--mint-list", str(ml), "--out", str(tmp_path / "o2"), "--canary-report", str(rep)]) == 1
    assert sent == [] and "measured 0.000 us" in json.loads(rep.read_text())["failed"]


def test_run_canary_sends_the_request_and_reports_the_measured_value():
    params, result = probe_pair("V_MJD", *PROBE_PAIR)
    got = []

    def send(q):
        got.append(q)
        # the recorded rows stand in for Horizons' answer to whatever instants the client asked for
        return {"result": result}

    # The response was recorded for other instants: take the instants it was sent for, so the printed
    # epochs agree with what this call sent.
    t0 = Decimal(params["TLIST"].split()[0].strip("'"))  # the pair's earlier instant
    rep = H.run_canary(t0, send)
    assert got[0]["params"]["TLIST_TYPE"] == "MJD" and rep["epoch_mjd_tdb"] == str(t0)
    assert rep["measured_spacing_us"] == pytest.approx(29.564, abs=0.01)


# ── Horizons declining an ephemeris before the start of an object's span ───────────────────
# JPL restricts 2020 CD3's span at its start: a refusal for the -15 y rung (vectors, TDB label; observer
# tables, TT label), written here in full, and normal tables after it (2015 and 2099).

CD3 = "DES=2020 CD3;"


def entry(key, result):
    """A response as the snapshot holds it, under its key."""
    return {"key": key, "response": {"result": result, "signature": {"source": "NASA/JPL Horizons API", "version": "1.2"}}}


SPAN_VEC_REFUSED = entry(
    f"{CD3}|53439.00000000",
    '\nNo ephemeris for target "(2020 CD3)" prior to A.D. 2014-DEC-31 23:59:07.1839 TDB\n',
)
SPAN_EPH_REFUSED = entry(
    f"{CD3}|W84|2453439.5000000000",
    '\nNo ephemeris for target "(2020 CD3)" prior to A.D. 2014-DEC-31 23:59:07.1840 TT\n',
)
SPAN_EPH_REFUSED_500 = entry(f"{CD3}|500|2455264.5000000000", SPAN_EPH_REFUSED["response"]["result"])
SPAN_VEC_2015 = entry(
    f"{CD3}|57089.00000000",
    vector_table("(2020 CD3)", """\
2457089.500000000 = A.D. 2015-Mar-08 00:00:00.0000 TDB
 X =-7.020415691765686E-01 Y = 6.045647048829761E-01 Z = 2.456051108885881E-01
 VX=-1.203205068811139E-02 VY=-1.199558799207478E-02 VZ=-4.969260211051642E-03"""),
)
SPAN_VEC_2099 = entry(
    f"{CD3}|88000.00000000",
    vector_table("(2020 CD3)", """\
2488000.500000000 = A.D. 2099-Oct-24 00:00:00.0000 TDB
 X = 9.549748933945279E-01 Y =-2.463087486954575E-01 Z =-9.329140175271035E-02
 VX= 4.087213788662641E-03 VY= 1.532910014557455E-02 VZ= 6.665725902402282E-03"""),
)


def span_req(kind, mjd, observer="W84", command=CD3):
    """The request the client builds, in the dict form `requests_for` lists."""
    mjd = Decimal(mjd)
    if kind == "vectors":
        params, key = H.vectors_request(command, mjd), H.vectors_key(command, mjd)
    else:
        params, key = H.ephemeris_request(command, observer, mjd), H.ephemeris_key(command, observer, mjd)
    return {"kind": kind, "key": key, "params": params, "sent_mjd": params["TLIST"].strip("'")}


def span_text(rec):
    return rec["response"]["result"]


def test_the_span_refusals_are_accepted_and_sealed_as_entries(tmp_path):
    for i, (rec, req) in enumerate((
        (SPAN_VEC_REFUSED, span_req("vectors", "53439.0")),
        (SPAN_EPH_REFUSED, span_req("ephemeris", "53439.0", "W84")),
        (SPAN_EPH_REFUSED_500, span_req("ephemeris", "55264.0", "500")),
    )):
        assert rec["key"] == req["key"], "the response is under the key the client asks for"
        sealed = H.span_refusal(req, rec["response"]["result"])
        assert sealed["target"] == "2020 CD3" and sealed["scale"] == req["params"]["TIME_TYPE"]
        assert sealed["boundary"].startswith("2014-DEC-31 23:59:07.18")
        out = tmp_path / str(i)
        out.mkdir()
        p = H.write_entry(out, req, rec["response"])
        # The unchanged file format, holding Horizons' full response.
        assert json.loads(p.read_text()) == {"key": req["key"], "response": rec["response"]}
        assert p.name == H.cache_file_name(req["key"])
        assert H.sealed_refusal(req, rec["response"]["result"]) == sealed


def test_the_normal_tables_around_the_span_still_pass_the_table_checks(tmp_path):
    for rec, mjd in ((SPAN_VEC_2015, "57089.0"), (SPAN_VEC_2099, "88000.0")):
        req = span_req("vectors", mjd)
        assert rec["key"] == req["key"]
        assert H.write_entry(tmp_path, req, rec["response"]).name == H.cache_file_name(req["key"])
        assert H.sealed_refusal(req, rec["response"]["result"]) is None, "a table is never a sealed refusal"


def test_the_boundary_is_compared_as_an_exact_instant_in_its_own_scale():
    # 2014-12-31 23:59:07.1839 = MJD 57022 + 86347.1839 / 86400, exactly (not a terminating decimal).
    text = span_text(SPAN_VEC_REFUSED)
    b = H.boundary_mjd(H.SPAN_REFUSAL.fullmatch(text.strip()))
    assert b == 57022 + Fraction(863471839, 864000000)
    req = span_req("vectors", "53439.0")
    # The request's own twelve-decimal string just below and just above the boundary decides it.
    scaled = b * 10**12
    below = Decimal(scaled.numerator // scaled.denominator) / Decimal(10**12)
    above = below + Decimal(1) / Decimal(10**12)
    assert Fraction(below) < b < Fraction(above)
    assert H.span_refusal(dict(req, sent_mjd=f"{below:.12f}"), text)["scale"] == "TDB"
    with pytest.raises(H.MintError, match="not before"):
        H.span_refusal(dict(req, sent_mjd=f"{above:.12f}"), text)


def test_a_span_refusal_failing_any_check_is_refused_by_name_and_writes_nothing(tmp_path):
    vec, eph = span_text(SPAN_VEC_REFUSED), span_text(SPAN_EPH_REFUSED)
    cases = [
        # the scale label is not the request's TIME_TYPE (a TT refusal for a TDB request, and back)
        ("scale label", span_req("vectors", "53439.0"), eph, "labelled TT but the request's TIME_TYPE is TDB"),
        ("scale label", span_req("ephemeris", "53439.0", "W84"), vec, "labelled TDB but the request's TIME_TYPE is TT"),
        # the instant sent lies after the boundary (a 2015 epoch, which Horizons answers with a table)
        ("instant", span_req("vectors", "57089.0"), vec, "not before"),
        # the target is another object
        ("target", span_req("vectors", "53439.0", command="DES=2020 XX1;"), vec, r"names target \(2020 CD3\) but the request is for \(2020 XX1\)"),
        # a command that is not DES=<designation>; cannot be checked
        ("command", span_req("vectors", "53439.0", command="101955;"), vec, "not `DES=<designation>;`"),
        # unknown messages
        ("unknown", span_req("vectors", "53439.0"), 'No ephemeris for target "(2020 CD3)" after A.D. 2014-DEC-31 23:59:07.1839 TDB', "not the one accepted span refusal"),
        ("unknown", span_req("vectors", "53439.0"), vec.replace("23:59:07.1839", "23:59:07.18"), "not the one accepted span refusal"),
        ("unknown", span_req("vectors", "53439.0"), vec.strip() + " and more", "not the one accepted span refusal"),
        ("unknown", span_req("vectors", "53439.0"), "No such object", r"no \$\$SOE table"),
        ("unknown", span_req("vectors", "53439.0"), vec.replace("DEC", "XXX"), "not a calendar instant"),
    ]
    for label, req, text, why in cases:
        with pytest.raises(H.MintError, match=why) as ei:
            H.write_entry(tmp_path, req, {"result": text, "signature": None})
        assert req["key"] in str(ei.value), (label, str(ei.value))
        assert not list(tmp_path.iterdir()), f"{label}: nothing is written"
    # An impossible calendar boundary is refused by name too.
    with pytest.raises(H.MintError, match="not a calendar"):
        H.span_refusal(span_req("vectors", "53439.0"), vec.replace("DEC-31", "DEC-45"))


def test_a_span_refusal_cannot_pass_as_a_table_and_a_table_cannot_be_sealed_as_a_refusal():
    req = span_req("vectors", "53439.0")
    # Text with a table is held to the table checks, whatever else it says.
    sneaky = span_text(SPAN_VEC_REFUSED).strip() + "\n$$SOE\n$$EOE"
    with pytest.raises(H.MintError):
        H.write_entry(Path("/nonexistent"), req, {"result": sneaky, "signature": None})
    assert H.sealed_refusal(req, sneaky) is None


def test_the_mint_report_lists_every_sealed_entry_by_key_with_its_boundary(tmp_path, monkeypatch, capsys):
    ml = {
        "objects": [{
            "object": "2020 CD3", "catalog_epoch_mjd_tdb": 58914.0, "horizons_command": CD3,
            "vectors": [{"epoch_mjd_tdb": 53439.0}, {"epoch_mjd_tdb": 57089.0}],
            "ephemeris": [{"observer": "W84", "epoch_mjd_tdb": 53439.0}],
        }],
        "sun_vectors": [],
    }
    answers = {
        f"{CD3}|53439.00000000": SPAN_VEC_REFUSED["response"],
        f"{CD3}|57089.00000000": SPAN_VEC_2015["response"],
        f"{CD3}|W84|2453439.5000000000": SPAN_EPH_REFUSED["response"],
    }
    monkeypatch.setattr(H, "run_canary", lambda t0, send=None: dict(CANARY_OK))
    monkeypatch.setattr(H, "fetch", lambda q: answers[q["key"]])
    mlp = tmp_path / "ml.json"
    mlp.write_text(json.dumps(ml))
    rep = tmp_path / "rep" / "sealed.json"
    assert H.main(["mint", "--mint-list", str(mlp), "--out", str(tmp_path / "o"), "--sealed-report", str(rep)]) == 0
    sealed = json.loads(rep.read_text())["sealed_no_reference"]
    assert [(s["key"], s["boundary"], s["scale"]) for s in sealed] == [
        (f"{CD3}|53439.00000000", "2014-DEC-31 23:59:07.1839", "TDB"),
        (f"{CD3}|W84|2453439.5000000000", "2014-DEC-31 23:59:07.1840", "TT"),
    ]
    err = capsys.readouterr().err
    assert err.count("SEALED NO-REFERENCE") == 2 and "2014-DEC-31 23:59:07.1839 TDB" in err
    assert len(list((tmp_path / "o").iterdir())) == 3
    # A leg with a bad refusal fails by name and still writes the report of what it sealed.
    answers[f"{CD3}|53439.00000000"] = {"result": "No ephemeris for target \"(2020 CD3)\" after A.D. 2014-DEC-31 23:59:07.1839 TDB", "signature": None}
    rep2 = tmp_path / "rep" / "sealed2.json"
    assert H.main(["mint", "--mint-list", str(mlp), "--out", str(tmp_path / "o2"), "--sealed-report", str(rep2)]) == 1
    assert len(json.loads(rep2.read_text())["sealed_no_reference"]) == 1
    assert "REFUSED" in capsys.readouterr().err
