#!/usr/bin/env python3
"""The MPC and radar half of the inputs mint: every observation of every catalog object, one date.

Owner ruling 2026-12-21: the mint pulls the observations, the state vectors, the ephemerides and
the solution range, and only ever runs by hand. This script is the observation half. It runs in
the manual mint (`.github/workflows/mint-inputs.yml`, job `mpc`) and nowhere else; a validation
job never reaches the MPC or JPL (`scripts/tests/test_no_upstream_fetch.py`).

For every catalog object it

  1. asks the MPC observations API (`data.minorplanetcenter.net/api/get-obs`) for the object's
     whole history as ADES XML *and* as the 80-column records (one request, both formats),
  2. writes the XML as an ADES PSV table, element for element, with no value rewritten, no date
     floor and no arc cut (the cut to JPL's solution arc is the plan-time `trim-psv`, identical for
     every tool). The one observation left out is one the MPC itself marks `deprecated` (withdrawn):
     the PSV cannot carry the mark (see `CARRIED_COLUMNS`), so a tool would fit it as a live one.
     Each is named in the report,
  3. for the radar objects, appends the `<radar>` table from JPL's `sb_radar` API, and
  4. records, per object, what it pulled: rows, first and last observation, the `mode` tally, and
     the `mode` UNK rows by their 80-column note 2.

Why not the IAU `xmltopsv`: the converter validates the XML against the ADES schema before it
writes a row, and the MPC's own XML does not pass it (the apostrophe in `d'Encke`, the 10-decimal
right ascensions of the Gaia era, the `fltr` element, `trkMPC` values starting with `/`). On the
2P/Encke response it refuses the file with exit status 255 and writes nothing. The conversion
here is a transcription, so it cannot disagree with the MPC about a value.

Nothing is written outside `--out`. The raw responses are never kept: the snapshot is the PSVs,
and the report carries each response's sha256 so a PSV can be traced to the bytes it came from.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

MPC_URL = "https://data.minorplanetcenter.net/api/get-obs"
RADAR_URL = "https://ssd-api.jpl.nasa.gov/sb_radar.api"
# A generic client name: the mint tells the services what it is, never who runs it.
USER_AGENT = "empyrean-validation-mint/1"
HTTP_TIMEOUT = 600.0
HTTP_RETRIES = 4

# JPL's radar-station codes as `sb_radar` serves them, and the MPC observatory codes they
# denote. Every code the five radar objects use is checked against the set of record's radar
# tables in `test_mpc_mint.py`'s live-free fixture and in the dry run; a code not listed here
# stops the mint by name (no guess).
RADAR_STATIONS = {"-1": "251", "-13": "252", "-14": "253"}

# The columns the PSV carries: the set of record's own column set plus `provID` (an unnumbered
# object has no other identifier), in the order the ADES standard lists them. These are the
# columns the suite's tools read. The MPC serves more (obsID, trkID, ref, subFrm, subFmt, precTime,
# rmsTime, uncTime, disc, ...); each is counted per object in the report (`not_carried`: its
# non-empty values), never dropped silently. Why not all of them: empyrean 0.11.0's `read_ades`
# answers Ok with ZERO observations when the header holds any of `subFrm`, `rmsTime`, `uncTime`,
# `disc` or `deprecated` (measured 2026-12-21 on Eros, one column at a time), so carrying them
# would hand the engine an empty fit with no error. Leaving `subFrm` out loses nothing the fits
# need: it names the frame an observation was submitted in, and the `ra` and `dec` served beside it
# are J2000 (all 4,857 B1950.0 rows of Eros and 2P equal their 80-column J2000 positions to the last
# printed digit). `deprecated` does matter, and `split_deprecated` acts on it.
CARRIED_COLUMNS = (
    "permID provID trkSub mode stn sys ctr pos1 pos2 pos3 prog obsTime ra dec rmsRA rmsDec rmsCorr "
    "astCat mag rmsMag band photCat photAp logSNR exp rmsFit notes remarks"
).split()

RADAR_HEADER = ["permID", "trx", "rcv", "obsTime", "doppler", "delay", "rmsDoppler", "rmsDelay", "com", "frq"]

HttpFn = Callable[[str, bytes | None], bytes]


class MintError(Exception):
    """A pull that cannot proceed honestly; the message names the object and the cause."""


# ── network ──────────────────────────────────────────────────────────────────


def http_request(url: str, body: bytes | None, *, timeout: float = HTTP_TIMEOUT, retries: int = HTTP_RETRIES) -> bytes:
    """GET (the MPC API takes its JSON body on a GET) with 4 attempts and 2/4/6 s back-off."""
    last: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=body, method="GET", headers={"User-Agent": USER_AGENT})
        if body is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
            if isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500 and exc.code != 429:
                break
            time.sleep(2 * (attempt + 1))
    raise MintError(f"{url}: no answer after {retries} attempts: {last}")


def fetch_observations(designation: str, http: HttpFn) -> tuple[str, str]:
    """(ADES XML, 80-column text) for one designation, from one request."""
    body = json.dumps({"desigs": [designation], "output_format": ["XML", "OBS80"]}).encode()
    reply = json.loads(http(MPC_URL, body))
    if not isinstance(reply, list) or len(reply) != 1:
        raise MintError(f"{designation}: the MPC answered {len(reply) if isinstance(reply, list) else type(reply).__name__} entries for one designation")
    entry = reply[0]
    xml, obs80 = entry.get("XML"), entry.get("OBS80")
    if not xml or not obs80:
        raise MintError(f"{designation}: the MPC returned no {'XML' if not xml else 'OBS80'} (keys: {sorted(entry)})")
    return xml, obs80


def fetch_radar(designation: str, http: HttpFn) -> dict:
    return json.loads(http(f"{RADAR_URL}?des={urllib.request.quote(designation)}&notes=false", None))


# ── optical: XML -> rows -> PSV ──────────────────────────────────────────────


# The one other record type the MPC serves for a catalog object: stellar-occultation astrometry,
# a separate ADES table (star-referenced offsets) the suite's fits do not read. It is counted in
# the report by name, never carried silently as optical. Any other record type stops the mint.
UNCARRIED_TYPES = ("occultation",)


def xml_rows(xml_text: str, who: str) -> tuple[list[dict[str, str]], dict[str, int]]:
    """(the `<optical>` records as dicts in the order served, the uncarried records by type)."""
    root = ET.fromstring(xml_text)
    rows: list[dict[str, str]] = []
    other: Counter[str] = Counter()
    for rec in root:
        if rec.tag == "optical":
            rows.append({c.tag: (c.text or "") for c in rec})
        else:
            other[rec.tag] += 1
    unknown = {k: v for k, v in other.items() if k not in UNCARRIED_TYPES}
    if unknown:
        raise MintError(f"{who}: the MPC XML carries record types this mint does not transcribe: {unknown}")
    if not rows:
        raise MintError(f"{who}: the MPC XML carries no optical records")
    return rows, dict(sorted(other.items()))


def split_deprecated(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """(the live records, the records the MPC marks `deprecated`), each in the order served."""
    live = [r for r in rows if not r.get("deprecated", "").strip()]
    gone = [r for r in rows if r.get("deprecated", "").strip()]
    return live, gone


def column_list(rows: list[dict[str, str]]) -> list[str]:
    """The carried columns the response uses, in standard order."""
    present = {k for r in rows for k in r}
    return [c for c in CARRIED_COLUMNS if c in present]


def not_carried(rows: list[dict[str, str]]) -> dict[str, int]:
    """Each element the PSV does not carry, with the number of records that hold a value for it."""
    count: Counter[str] = Counter()
    for r in rows:
        for k, v in r.items():
            if k not in CARRIED_COLUMNS and v != "":
                count[k] += 1
    return dict(sorted(count.items()))


def psv_cell(v: str, who: str, col: str) -> str:
    if "|" in v or "\n" in v or "\r" in v:
        raise MintError(f"{who}: a {col} value carries a pipe or a line break ({v[:40]!r}); the PSV cannot hold it unchanged")
    return v


def rows_to_psv(rows: list[dict[str, str]], who: str) -> tuple[str, list[str]]:
    cols = column_list(rows)
    out = ["# version=2017", "|".join(cols)]
    for r in rows:
        out.append("|".join(psv_cell(r.get(c, ""), who, c) for c in cols))
    return "\n".join(out) + "\n", cols


# ── the 80-column note 2, joined to the XML rows ─────────────────────────────


CONTINUATION_NOTE2 = ("s", "v", "r")


def _obs80_time(line: str) -> datetime:
    day = float(line[23:32])
    return datetime(int(line[15:19]), int(line[20:22]), int(day)) + timedelta(days=day - int(day))


def _xml_time(s: str) -> datetime:
    return datetime.fromisoformat(s.rstrip("Z"))


def note2_by_row(rows: list[dict[str, str]], obs80: str) -> list[str | None]:
    """Each XML row's 80-column note 2 (column 15), joined on station and minute.

    The XML and the 80-column text carry the same observations (a satellite observation is two
    80-column lines, the second marked `s`). A row whose station and minute match one note 2, or
    several that agree, gets it; a row that matches none, or several that disagree, gets None and
    is counted as unjoined, never guessed.
    """
    index: dict[tuple[str, str], list[str]] = {}
    for line in obs80.split("\n"):
        # `s`, `v` and `r` mark the second line of a satellite, roving-observer or radar record.
        if len(line) < 80 or line[14] in CONTINUATION_NOTE2:
            continue
        index.setdefault((line[77:80], _obs80_time(line).strftime("%Y-%m-%dT%H:%M")), []).append(line[14])
    out: list[str | None] = []
    for r in rows:
        t = _xml_time(r["obsTime"])
        found: set[str] = set()
        for dm in (0, -1, 1):
            key = (r.get("stn", ""), (t + timedelta(minutes=dm)).strftime("%Y-%m-%dT%H:%M"))
            if key in index:
                found = set(index[key])
                break
        out.append(found.pop() if len(found) == 1 else None)
    return out


def tally(rows: list[dict[str, str]], obs80: str) -> dict:
    """The `mode` tally and the UNK rows by note 2 ('blank' for a space)."""
    notes = note2_by_row(rows, obs80)
    modes = Counter(r.get("mode", "") or "(none)" for r in rows)
    unk: Counter[str] = Counter()
    unjoined = 0
    for r, n in zip(rows, notes):
        if n is None:
            unjoined += 1
        if r.get("mode") == "UNK":
            unk["unjoined" if n is None else ("blank" if n == " " else n)] += 1
    return {
        "modes": dict(sorted(modes.items())),
        "unk_by_note2": dict(sorted(unk.items())),
        "unjoined_rows": unjoined,
    }


# ── radar ────────────────────────────────────────────────────────────────────


def _num(x: float) -> str:
    """The shortest decimal that reads back as the same float (Rust `Display` for an f64)."""
    s = repr(float(x))
    return s[:-2] if s.endswith(".0") else s


def radar_rows(reply: dict, designation: str) -> list[list[str]]:
    fields = reply.get("fields")
    if fields is None:
        raise MintError(f"{designation}: sb_radar answered without `fields`: {str(reply)[:120]}")
    out: list[list[str]] = []
    for rec in reply.get("data", []):
        d = dict(zip(fields, rec))
        for st in (d["xmit"], d["rcvr"]):
            if st not in RADAR_STATIONS:
                raise MintError(f"{designation}: sb_radar station code {st} has no MPC code in RADAR_STATIONS; add it with its source")
        units = d["units"]
        value, sigma = float(d["value"]), float(d["sigma"])
        if units == "us":
            doppler = rms_doppler = ""
            delay, rms_delay = _num(value * 1e-6), _num(sigma)
        elif units == "Hz":
            doppler, rms_doppler = _num(value), _num(sigma)
            delay = rms_delay = ""
        else:
            raise MintError(f"{designation}: sb_radar unit {units!r} is neither us nor Hz")
        # `bp` C is the centre of mass; P is the peak of the echo.
        if d["bp"] not in ("C", "P"):
            raise MintError(f"{designation}: sb_radar bp {d['bp']!r} is neither C nor P")
        t = d["epoch"].replace(" ", "T") + "Z"
        out.append(
            [designation, RADAR_STATIONS[d["xmit"]], RADAR_STATIONS[d["rcvr"]], t, doppler, delay, rms_doppler, rms_delay,
             "1" if d["bp"] == "C" else "0", _num(float(d["freq"]))]
        )
    return out


def radar_table(rows: list[list[str]]) -> str:
    return "\n".join(["|".join(RADAR_HEADER)] + ["|".join(r) for r in rows]) + "\n"


# ── one object ───────────────────────────────────────────────────────────────


def file_stem(name: str) -> str:
    return name.replace("/", "_")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def pull_object(name: str, designation: str, radar: bool, out: Path, http: HttpFn) -> dict:
    xml, obs80 = fetch_observations(designation, http)
    served, uncarried = xml_rows(xml, name)
    rows, deprecated = split_deprecated(served)
    if not rows:
        raise MintError(f"{name}: the MPC marks every optical record deprecated")
    psv, cols = rows_to_psv(rows, name)
    times = sorted(r["obsTime"] for r in rows)
    rep = {
        "name": name,
        "designation": designation,
        "optical_rows": len(rows),
        "first_obs": times[0],
        "last_obs": times[-1],
        "uncarried_records": uncarried,
        "deprecated_records": [{"stn": r.get("stn", ""), "obsTime": r["obsTime"]} for r in deprecated],
        "columns": cols,
        "not_carried": not_carried(rows),
        "mpc_xml_sha256": sha256(xml),
        "mpc_obs80_sha256": sha256(obs80),
        **tally(rows, obs80),
    }
    stem = file_stem(name)
    (out / "psv").mkdir(parents=True, exist_ok=True)
    (out / "psv" / f"{stem}.psv").write_text(psv)
    if radar:
        rr = radar_rows(fetch_radar(designation, http), designation)
        if not rr:
            raise MintError(f"{name}: a radar object, but sb_radar returned no records")
        (out / "psv-radar").mkdir(parents=True, exist_ok=True)
        (out / "psv-radar" / f"{stem}.psv").write_text(psv + radar_table(rr))
        rep["radar_rows"] = len(rr)
    return rep


# ── cli ──────────────────────────────────────────────────────────────────────


def read_objects(path: Path) -> list[tuple[str, str, bool]]:
    """`list-objects --format designations`: slug TAB name TAB MPC designation TAB radar (0|1)."""
    out = []
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        parts = ln.split("\t")
        if len(parts) != 4 or parts[3] not in ("0", "1"):
            raise MintError(f"{path}: not a designations line: {ln!r}")
        out.append((parts[1], parts[2], parts[3] == "1"))
    if not out:
        raise MintError(f"{path}: no objects")
    return out


def cmd_pull(args: argparse.Namespace, http: HttpFn = http_request) -> int:
    objects = read_objects(Path(args.objects))
    out = Path(args.out)
    reports, failures = [], []
    for name, designation, radar in objects:
        try:
            reports.append(pull_object(name, designation, radar, out, http))
            print(f"{name}: {reports[-1]['optical_rows']} rows {reports[-1]['first_obs'][:10]}..{reports[-1]['last_obs'][:10]}"
                  f"{' +' + str(reports[-1]['radar_rows']) + ' radar' if radar else ''}", flush=True)
        except MintError as exc:
            failures.append(f"{name}: {exc}")
            print(f"FAILED {name}: {exc}", file=sys.stderr, flush=True)
        time.sleep(args.pace)
    Path(args.report).write_text(
        json.dumps(
            {
                "pulled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "endpoints": [MPC_URL, RADAR_URL],
                "objects": reports,
            },
            indent=1,
        )
    )
    if failures:
        print("\n".join(["The mint pulled a partial set; it will not be uploaded:"] + failures), file=sys.stderr)
        return 1
    return 0


def check_tree(objects: list[tuple[str, str, bool]], tree: Path) -> list[str]:
    """Errors if the pulled tree's PSVs are not exactly the pull list's (psv: all; psv-radar: radar ones)."""
    want = {"psv": {file_stem(n) for n, _, _ in objects}, "psv-radar": {file_stem(n) for n, _, r in objects if r}}
    errors = []
    for product, stems in want.items():
        d = tree / product
        have = {p.stem for p in d.glob("*.psv")} if d.is_dir() else set()
        for missing in sorted(stems - have):
            errors.append(f"{product}/{missing}.psv is on the pull list and was not pulled")
        for extra in sorted(have - stems):
            errors.append(f"{product}/{extra}.psv was pulled and is not on the pull list")
    return errors


def cmd_check_tree(args: argparse.Namespace) -> int:
    errors = check_tree(read_objects(Path(args.objects)), Path(args.tree))
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pull", help="pull every object's optical history (and radar) into a tree")
    p.add_argument("--objects", required=True, help="the `list-objects --format designations` output")
    p.add_argument("--out", required=True, help="tree root: psv/ and psv-radar/ are written under it")
    p.add_argument("--report", required=True, help="per-object JSON report (counts, arc, mode tally)")
    p.add_argument("--pace", type=float, default=1.0, help="seconds between objects")
    c = sub.add_parser("check-tree", help="fail unless the tree holds exactly the pull list's PSVs")
    c.add_argument("--objects", required=True)
    c.add_argument("--tree", required=True)
    args = ap.parse_args(argv)
    try:
        return cmd_pull(args) if args.cmd == "pull" else cmd_check_tree(args)
    except MintError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
