"""The MPC and radar half of the mint (scripts/mpc_mint.py), with invented observations.

No MPC astrometry is committed: every row here is made up (a fictitious object, round numbers). The
network is a function argument, so nothing here reaches a host. What these tests pin:

  * the PSV is a transcription: every element the MPC serves is a column, every value is kept
    unchanged, no row is dropped, and there is no date floor (a row from 1852 stays);
  * a value the PSV cannot hold unchanged, and a record type the mint does not know, stop the pull
    by name instead of being rewritten or skipped;
  * the `mode` UNK rows are tallied by their 80-column note 2, joined on station and minute, with a
    second line of a satellite or roving record never mistaken for an observation;
  * the radar table converts delay (us -> s) and Doppler (Hz), maps the station codes, and refuses a
    code it has no source for.
"""

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import mpc_mint as m  # noqa: E402


def optical(stn, t, mode="CCD", ra="10.5", dec="-2.25", astcat="Gaia2", extra=""):
    return (
        f"<optical><permID>999</permID><trkSub>d'Fict</trkSub><mode>{mode}</mode><stn>{stn}</stn>"
        f"<obsTime>{t}</obsTime><ra>{ra}</ra><dec>{dec}</dec><astCat>{astcat}</astCat>{extra}</optical>"
    )


def xml_of(*records):
    return '<?xml version="1.0"?><ades version="2022">' + "".join(records) + "</ades>"


def line80(note2, y, mo, day, stn, tail=""):
    """A made-up 80-column line: the columns the join reads (note 2 at 15, date at 16-32, stn at 78-80)."""
    s = "00999         " + note2 + f"{y:04d} {mo:02d} {day:09.6f}"
    s = s.ljust(77) + stn
    return s


XML = xml_of(
    optical("500", "1852-01-15T12:00:00.000Z", mode="PHO", astcat="UNK", extra="<ref>AN 1, 1</ref>"),
    optical("695", "1994-01-26T06:00:00.000Z", mode="UNK", astcat="UNK"),
    optical("T12", "1994-01-26T18:00:00.000Z", mode="UNK", astcat="UNK"),
    optical("F51", "2024-06-01T00:00:00.000Z", mode="CCD", ra="10.123456789012", extra="<fltr>w</fltr>"),
)
OBS80 = "\n".join(
    [
        line80("A", 1852, 1, 15.500000, "500"),
        line80(" ", 1994, 1, 26.250000, "695"),
        line80("A", 1994, 1, 26.750000, "T12"),
        line80("s", 1994, 1, 26.750000, "T12"),  # the second line of a satellite record
        line80("C", 2024, 6, 1.0, "F51"),
        "",
    ]
)


def test_the_psv_is_a_transcription_with_no_floor_and_every_uncarried_element_counted():
    rows, other = m.xml_rows(XML, "fict")
    assert other == {}
    psv, cols = m.rows_to_psv(rows, "fict")
    lines = psv.splitlines()
    assert lines[0] == "# version=2017"
    assert lines[1].split("|") == cols
    body = [dict(zip(cols, ln.split("|"))) for ln in lines[2:]]
    assert len(body) == 4, "every observation is kept"
    assert body[0]["obsTime"] == "1852-01-15T12:00:00.000Z", "no 1972 floor"
    assert body[0]["trkSub"] == "d'Fict", "the apostrophe the IAU schema refuses is kept"
    assert body[3]["ra"] == "10.123456789012", "all ten-plus decimals are kept"
    assert cols.index("permID") < cols.index("mode") < cols.index("obsTime") < cols.index("ra"), "ADES order"
    # the engine's reader returns zero observations for these headers (measured), so they are not
    # carried; each is counted by name, never dropped silently
    assert not ({"ref", "fltr", "subFrm"} & set(cols))
    assert m.not_carried(rows) == {"fltr": 1, "ref": 1}


def test_an_observation_the_mpc_withdrew_is_left_out_and_named(tmp_path):
    """Mutation: write the deprecated record to the PSV, or drop its line from the report."""
    withdrawn = optical("501", "1901-02-03T04:05:06.000Z", mode="PHO", extra="<deprecated>X</deprecated>")

    def http(_url, _body):
        return json.dumps([{"XML": xml_of(optical("500", "2020-01-01T00:00:00Z"), withdrawn), "OBS80": OBS80}]).encode()

    rep = m.pull_object("Fict", "999", False, tmp_path, http)
    text = (tmp_path / "psv" / "Fict.psv").read_text()
    assert "2020-01-01" in text and "1901-02-03" not in text
    assert rep["optical_rows"] == 1 and rep["first_obs"].startswith("2020")
    assert rep["deprecated_records"] == [{"stn": "501", "obsTime": "1901-02-03T04:05:06.000Z"}]

    def all_withdrawn(_url, _body):
        return json.dumps([{"XML": xml_of(withdrawn), "OBS80": OBS80}]).encode()

    with pytest.raises(m.MintError, match="every optical record deprecated"):
        m.pull_object("Fict", "999", False, tmp_path, all_withdrawn)


def test_no_column_that_makes_the_engine_reader_return_nothing_is_carried():
    for bad in ("subFrm", "rmsTime", "uncTime", "disc", "deprecated"):
        assert bad not in m.CARRIED_COLUMNS, bad


def test_a_value_the_psv_cannot_hold_unchanged_stops_the_pull():
    rows, _ = m.xml_rows(xml_of(optical("500", "2020-01-01T00:00:00Z", extra="<remarks>a|b</remarks>")), "fict")
    with pytest.raises(m.MintError, match="remarks.*pipe"):
        m.rows_to_psv(rows, "fict")


def test_an_unknown_record_type_stops_the_pull_and_an_occultation_is_counted_not_hidden():
    with pytest.raises(m.MintError, match=r"offset"):
        m.xml_rows(xml_of(optical("500", "2020-01-01T00:00:00Z"), "<offset><permID>1</permID></offset>"), "fict")
    rows, other = m.xml_rows(xml_of(optical("500", "2020-01-01T00:00:00Z"), "<occultation><permID>1</permID></occultation>"), "fict")
    assert len(rows) == 1 and other == {"occultation": 1}
    with pytest.raises(m.MintError, match="no optical"):
        m.xml_rows(xml_of("<occultation><permID>1</permID></occultation>"), "fict")


def test_the_mode_tally_reads_the_unk_rows_by_note_2_and_skips_continuation_lines():
    rows, _ = m.xml_rows(XML, "fict")
    t = m.tally(rows, OBS80)
    assert t["modes"] == {"CCD": 1, "PHO": 1, "UNK": 2}
    assert t["unk_by_note2"] == {"blank": 1, "A": 1}, "UNK is reported by its note 2, never relabelled"
    assert t["unjoined_rows"] == 0


def test_a_row_the_80_column_text_cannot_place_is_counted_unjoined_not_guessed():
    rows, _ = m.xml_rows(XML, "fict")
    only_one_line = line80("A", 1852, 1, 15.500000, "500")
    t = m.tally(rows, only_one_line)
    assert t["unjoined_rows"] == 3
    assert t["unk_by_note2"] == {"unjoined": 2}
    # two 80-column lines on one station-minute that disagree on note 2 place nothing
    a = m.note2_by_row(rows[:1], line80("A", 1852, 1, 15.500000, "500") + "\n" + line80("P", 1852, 1, 15.500001, "500"))
    assert a == [None]


RADAR = {
    "fields": ["des", "epoch", "value", "sigma", "units", "freq", "rcvr", "xmit", "bp", "notes"],
    "data": [
        ["999", "2019-01-08 10:50:00", "210312110.7", "20.00", "us", "8560", "-14", "-14", "C", "x"],
        ["999", "1988-12-02 23:30:00", "-39889.0", "10.00", "Hz", "2380", "-1", "-1", "P", "x"],
        ["999", "1992-11-27 22:20:00", "613910.6", "1.000", "Hz", "8510", "-13", "-14", "C", "x"],
    ],
}


def test_radar_converts_units_maps_stations_and_marks_the_centre_of_mass():
    rows = m.radar_rows(RADAR, "999")
    assert rows[0] == ["999", "253", "253", "2019-01-08T10:50:00Z", "", "210.31211069999998", "", "20", "1", "8560"]  # the set of record's own float text for 210312110.7 us
    assert rows[1] == ["999", "251", "251", "1988-12-02T23:30:00Z", "-39889", "", "10", "", "0", "2380"]
    assert rows[2][1:3] == ["253", "252"], "transmit DSS-14, receive DSS-13 (the bistatic geometry)"
    text = m.radar_table(rows)
    assert text.splitlines()[0] == "permID|trx|rcv|obsTime|doppler|delay|rmsDoppler|rmsDelay|com|frq"


def test_a_radar_station_without_a_source_stops_the_pull():
    bad = {**RADAR, "data": [["999", "2019-01-08 10:50:00", "1.0", "1.0", "us", "8560", "-99", "-14", "C", "x"]]}
    with pytest.raises(m.MintError, match="-99"):
        m.radar_rows(bad, "999")
    bad = {**RADAR, "data": [["999", "2019-01-08 10:50:00", "1.0", "1.0", "ms", "8560", "-14", "-14", "C", "x"]]}
    with pytest.raises(m.MintError, match="neither us nor Hz"):
        m.radar_rows(bad, "999")


class FakeHttp:
    def __init__(self, radar=RADAR):
        self.calls = []
        self.radar = radar

    def __call__(self, url, body):
        self.calls.append((url, body))
        if url == m.MPC_URL:
            return json.dumps([{"XML": XML, "OBS80": OBS80, "ADES_DF": None, "OBS_DF": None}]).encode()
        assert url.startswith(m.RADAR_URL), url
        return json.dumps(self.radar).encode()


def test_one_object_asks_for_xml_and_obs80_in_one_request_and_writes_both_trees(tmp_path):
    http = FakeHttp()
    rep = m.pull_object("9/Fict", "999", True, tmp_path, http)
    body = json.loads(http.calls[0][1])
    assert http.calls[0][0] == m.MPC_URL
    assert body == {"desigs": ["999"], "output_format": ["XML", "OBS80"]}
    optical_psv = (tmp_path / "psv" / "9_Fict.psv").read_text()
    both = (tmp_path / "psv-radar" / "9_Fict.psv").read_text()
    assert both.startswith(optical_psv), "the radar variant carries the optical table byte for byte"
    assert both[len(optical_psv) :].startswith("permID|trx|rcv|")
    assert rep["optical_rows"] == 4 and rep["radar_rows"] == 3
    assert rep["first_obs"].startswith("1852-01-15") and rep["last_obs"].startswith("2024-06-01")
    assert rep["unk_by_note2"] == {"blank": 1, "A": 1}
    assert len(rep["mpc_xml_sha256"]) == 64 and len(rep["mpc_obs80_sha256"]) == 64


def test_an_object_without_radar_writes_no_radar_file_and_asks_sb_radar_nothing(tmp_path):
    http = FakeHttp()
    m.pull_object("Plain", "5", False, tmp_path, http)
    assert [c[0] for c in http.calls] == [m.MPC_URL]
    assert not (tmp_path / "psv-radar").exists()


def test_a_radar_object_with_no_radar_records_stops_the_pull(tmp_path):
    with pytest.raises(m.MintError, match="no records"):
        m.pull_object("9/Fict", "999", True, tmp_path, FakeHttp({"fields": RADAR["fields"], "data": []}))


def test_the_client_identifies_itself_generically():
    """The exact generic name: no person, address or project beyond the suite's own."""
    assert m.USER_AGENT == "empyrean-validation-mint/1"


def test_the_designations_file_is_four_tab_separated_fields(tmp_path):
    f = tmp_path / "d.tsv"
    f.write_text("Eros\tEros\t433\t1\n2P_Encke\t2P/Encke\t2P\t0\n")
    assert m.read_objects(f) == [("Eros", "433", True), ("2P/Encke", "2P", False)]
    f.write_text("Eros\tEros\t433\n")
    with pytest.raises(m.MintError, match="not a designations line"):
        m.read_objects(f)


def test_a_pull_with_a_failed_object_exits_nonzero_and_names_it(tmp_path, capsys):
    f = tmp_path / "d.tsv"
    f.write_text("Eros\tEros\t433\t0\n")

    def broken(url, body):
        return json.dumps([{"XML": None, "OBS80": OBS80}]).encode()

    import argparse

    ns = argparse.Namespace(objects=str(f), out=str(tmp_path / "t"), report=str(tmp_path / "r.json"), pace=0)
    assert m.cmd_pull(ns, http=broken) == 1
    assert "no XML" in capsys.readouterr().err
    assert json.loads((tmp_path / "r.json").read_text())["objects"] == []


def test_check_tree_names_a_missing_and_an_extra_psv(tmp_path):
    f = tmp_path / "d.tsv"
    f.write_text("Eros\tEros\t433\t1\n2P_Encke\t2P/Encke\t2P\t0\n")
    tree = tmp_path / "t"
    (tree / "psv").mkdir(parents=True)
    (tree / "psv-radar").mkdir()
    (tree / "psv" / "Eros.psv").write_text("x")
    (tree / "psv" / "Stray.psv").write_text("x")
    errs = m.check_tree(m.read_objects(f), tree)
    assert "psv/2P_Encke.psv is on the pull list and was not pulled" in errs
    assert "psv/Stray.psv was pulled and is not on the pull list" in errs
    assert "psv-radar/Eros.psv is on the pull list and was not pulled" in errs
    (tree / "psv" / "2P_Encke.psv").write_text("x")
    (tree / "psv" / "Stray.psv").unlink()
    (tree / "psv-radar" / "Eros.psv").write_text("x")
    assert m.check_tree(m.read_objects(f), tree) == []
