#!/usr/bin/env python3
"""The suite's own JPL Horizons client for the inputs mint, independent of the engine under test.

Why it exists. The engine's Horizons client (the one the harness `plan` subcommand used) sends a TDB
value labelled TT for observer ephemerides (bead empyrean-uod9g) and rounds epochs to about 20 us, so
a snapshot minted through it holds references at an instant 1.6 ms off the one the key names, in a
tool the suite is validating. This client forms its own requests:

- vectors: the epoch is sent as a TDB Julian date, `TIME_TYPE=TDB`, written from the exact decimal
  MJD (no float rounding), 10 decimals (8.6 us); `REF_PLANE=FRAME` (the Horizons default is the
  ecliptic) with `REF_SYSTEM=ICRF`;
- observer ephemerides: the epoch is converted from TDB to TT with the IAU SOFA `erfa.dtdb` (pyerfa,
  pinned in `scripts/requirements-mint.txt`; independent of the engine and of the harness's own
  series) and sent as `TIME_TYPE=TT`, the same way; `CAL_FORMAT=JD`, `EXTRA_PREC=YES`, `OBJ_DATA=NO`;
- every request's parameters are the engine's own (see `tests/test_horizons_mint.py`, which builds
  the request and compares it with the header of a recorded response);
- every response's header is checked by name: the reference frame (`Reference frame : ICRF` for
  vectors, `(ICRF)` columns for observer tables), the time-scale label (`JDTDB` for vectors, `JDTT`
  for observer tables), the units and formats the request asked for;
- every response's first epoch is read back and compared with the exact string sent; Horizons prints
  a Julian date to 9 decimals, so a printed value is within half a printed step (43.2 us) of the
  instant asked for, and a difference beyond that refuses the entry by name. This checks that Horizons
  evaluated the instant asked for, to the printed digit; it cannot resolve below it.

It writes exactly the snapshot format the runs read (`horizons/<sanitized key>.json` holding
`{"key", "response": {"result", "signature"}}`), under the key the engine's cache looks up at run
time (vectors `<command>|<mjd:.8f>`, ephemerides `<command>|<observer>|<jd:.10f>`, both from the
TDB epoch), so a run that asks for an instant finds the entry. The queries come from the mint list
(`empyrean-validation mint-list`): each object's catalog epoch plus its dt grid, the observers, and
the Sun at every distinct epoch.

    horizons_mint.py requests --mint-list mint-list.json            # what would be sent, no network
    horizons_mint.py mint --mint-list mint-list.json --out DIR      # sends them (the mint workflow only)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import urllib.parse
import urllib.request
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

API = "https://ssd.jpl.nasa.gov/api/horizons.api"
MJD_TO_JD = Decimal("2400000.5")
# Horizons prints a table epoch as a Julian date to nine decimals.
PRINTED_JD_DECIMALS = 9
# Half of the printed step (10^-9 d = 86.4 us): a printed epoch rounds to within half a step of the
# instant sent, 43.2 us. A tiny allowance covers the decimal arithmetic's own last digit.
EPOCH_TOLERANCE = Decimal(5) * Decimal(10) ** -(PRINTED_JD_DECIMALS + 1) + Decimal(10) ** -15
QUANTITIES = "1,3,9,19,20,21,23,24"  # the columns the runs read (RA/Dec, rates, range, light time)


class MintError(RuntimeError):
    """A request or response the mint refuses, naming the key and why."""


# ── the suite's own time code (independent of the engine) ──────────────────────────────────


def _erfa():
    try:
        import erfa
    except ImportError as e:  # a failure by name, never a fallback to another series
        raise MintError(
            "pyerfa is required by the mint client for TT-TDB (erfa.dtdb, the IAU SOFA standard): "
            "pip install -r scripts/requirements-mint.txt"
        ) from e
    return erfa


def tdb_minus_tt_seconds(jd_tdb: float) -> float:
    """TDB - TT in seconds by `erfa.dtdb` (the SOFA model of Fairhead and Bretagnon, 787 terms),
    geocentric (no topocentric terms). The date is the TDB Julian date."""
    return float(_erfa().dtdb(jd_tdb, 0.0, 0.5, 0.0, 0.0, 0.0))


def tdb_to_tt_mjd(mjd_tdb: Decimal) -> Decimal:
    """The MJD in TT of an MJD in TDB, by fixed-point iteration of TT = TDB - (TDB - TT)."""
    tt = mjd_tdb
    for _ in range(4):
        d = tdb_minus_tt_seconds(float(tt + MJD_TO_JD))
        tt = mjd_tdb - Decimal(repr(d)) / Decimal(86400)
    return tt


def jd_string(mjd: Decimal, decimals: int = 10) -> str:
    """The Julian date of an MJD, in exact decimal arithmetic, to `decimals` places."""
    q = Decimal(1).scaleb(-decimals)
    return str((mjd + MJD_TO_JD).quantize(q, rounding=ROUND_HALF_EVEN))


# ── keys and file names (the snapshot's own rules) ─────────────────────────────────────────


def cache_file_name(key: str) -> str:
    """The engine's disk-cache file name: every ASCII letter, digit, `_`, `-`, `.` kept, `_` otherwise."""
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", key) + ".json"


def vectors_key(command: str, mjd_tdb: Decimal) -> str:
    return f"{command}|{mjd_tdb.quantize(Decimal(1).scaleb(-8), rounding=ROUND_HALF_EVEN)}"


def ephemeris_key(command: str, observer: str, mjd_tdb: Decimal) -> str:
    return f"{command}|{observer}|{jd_string(mjd_tdb, 10)}"


# ── requests ───────────────────────────────────────────────────────────────────────────────


def vectors_request(command: str, mjd_tdb: Decimal) -> dict[str, str]:
    """The barycentric (SSB-centred) ICRF vector table at one TDB instant."""
    return {
        "format": "json",
        "COMMAND": f"'{command}'",
        "OBJ_DATA": "NO",
        "MAKE_EPHEM": "YES",
        "EPHEM_TYPE": "VECTORS",
        "CENTER": "@0",
        # The Horizons default reference plane is the ecliptic; the engine sends FRAME (the frame of
        # REF_SYSTEM, ICRF), and a response in another frame is refused by `check_header`.
        "REF_PLANE": "FRAME",
        "REF_SYSTEM": "ICRF",
        "OUT_UNITS": "AU-D",
        "VEC_TABLE": "2",
        "VEC_LABELS": "YES",
        "CSV_FORMAT": "NO",
        "TIME_TYPE": "TDB",
        "TLIST_TYPE": "JD",
        "TLIST": f"'{jd_string(mjd_tdb)}'",
    }


def ephemeris_request(command: str, observer: str, mjd_tdb: Decimal) -> dict[str, str]:
    """The astrometric observer table at one instant, sent as the TT instant of a TDB epoch."""
    return {
        "format": "json",
        "COMMAND": f"'{command}'",
        "OBJ_DATA": "NO",
        "MAKE_EPHEM": "YES",
        "EPHEM_TYPE": "OBSERVER",
        "CENTER": f"'{observer}'",
        "QUANTITIES": f"'{QUANTITIES}'",
        "ANG_FORMAT": "DEG",
        # Without CAL_FORMAT=JD the table dates are calendar strings; EXTRA_PREC=YES keeps the RA/Dec
        # digits (without it they are rounded by 18 mas).
        "CAL_FORMAT": "JD",
        "EXTRA_PREC": "YES",
        "CSV_FORMAT": "YES",
        "TIME_TYPE": "TT",
        "TLIST_TYPE": "JD",
        "TLIST": f"'{jd_string(tdb_to_tt_mjd(mjd_tdb))}'",
    }


def requests_for(mint_list: dict, only_object: str | None = None) -> list[dict]:
    """Every request the mint list asks for, as {key, params, kind, epoch, sent_jd, held}, in a
    stable order. Each (command, epoch) vector is listed once, whichever objects share it.

    `sent_jd` is the exact Julian-date string in the request's TLIST, which the read-back compares
    with; `held` is the mint list's flag that the pinned snapshot already holds the entry.
    """
    out: list[dict] = []
    seen: set[str] = set()

    def add(kind, key, params, epoch, held, observer=None):
        if key not in seen:
            seen.add(key)
            out.append(
                {
                    "kind": kind,
                    "key": key,
                    "params": params,
                    "epoch_mjd_tdb": str(epoch),
                    "observer": observer,
                    "sent_jd": params["TLIST"].strip("'"),
                    "held": bool(held),
                }
            )

    objects = mint_list["objects"]
    sun = mint_list["sun_vectors"]
    if only_object is not None:
        # One object's shard: its own vectors and observer tables, and the Sun at its epochs only.
        objects = [o for o in objects if o["object"] == only_object]
        if not objects:
            raise MintError(f"the mint list has no object named {only_object!r}")
        epochs = {v["epoch_mjd_tdb"] for o in objects for v in o["vectors"]}
        sun = [s_ for s_ in sun if s_["epoch_mjd_tdb"] in epochs]
    for obj in objects:
        cmd = obj["horizons_command"]
        for v in obj["vectors"]:
            t = Decimal(repr(v["epoch_mjd_tdb"]))
            add("vectors", vectors_key(cmd, t), vectors_request(cmd, t), t, v.get("held"))
        for e in obj["ephemeris"]:
            t = Decimal(repr(e["epoch_mjd_tdb"]))
            add(
                "ephemeris",
                ephemeris_key(cmd, e["observer"], t),
                ephemeris_request(cmd, e["observer"], t),
                t,
                e.get("held"),
                e["observer"],
            )
    for s_ in sun:
        t = Decimal(repr(s_["epoch_mjd_tdb"]))
        add("vectors", vectors_key("10", t), vectors_request("10", t), t, s_.get("held"))
    return out


# ── responses ──────────────────────────────────────────────────────────────────────────────


def header_of(result: str) -> str:
    """The response text before the table (`$$SOE`)."""
    return result.split("$$SOE", 1)[0]


def check_header(kind: str, params: dict[str, str], result: str) -> None:
    """Refuse, by name, a response whose header does not show what the request asked for: the
    reference frame, the time-scale label, the units and formats."""
    if "$$SOE" not in result:
        raise MintError("the response has no $$SOE table: " + result[:200].replace("\n", " "))
    head = header_of(result)

    def need(label: str, pattern: str) -> None:
        if re.search(pattern, head) is None:
            raise MintError(f"the response header does not show {label} (expected /{pattern}/)")

    if kind == "vectors":
        need("the ICRF reference frame", r"Reference frame\s*:\s*ICRF\b")
        need("the JDTDB time-scale label", r"(?<![A-Za-z])JDTDB(?![A-Za-z])")
        need(f"output units {params['OUT_UNITS']}", rf"Output units\s*:\s*{re.escape(params['OUT_UNITS'])}")
        need("output format 2 (position and velocity)", r"Output format\s*:\s*2\b")
        need("the barycentre as centre", r"Center body name:\s*Solar System Barycenter")
    else:
        need("the JDTT time-scale label", r"(?<![A-Za-z])JDTT(?![A-Za-z])")
        need("ICRF right ascension", r"R\.A\.___\(ICRF\)")
        need("a Julian-date time format", r"Time format\s*:\s*JD\b")
        need(f"RA format {params['ANG_FORMAT']}", rf"RA format\s*:\s*{re.escape(params['ANG_FORMAT'])}")
        need("comma-separated values", r"Table format\s*:\s*Comma Separated")
        need("a TT start time", r"Start time\s*:[^\n]*\bTT\b")


def returned_epoch_jd(kind: str, result: str) -> Decimal:
    """The Julian date Horizons printed for the first table row (JDTDB for vectors, JDTT for
    observer tables). Refused by name when there is no table row."""
    if "$$SOE" not in result:
        raise MintError("the response has no $$SOE table: " + result[:200].replace("\n", " "))
    row = result.split("$$SOE", 1)[1].strip().splitlines()[0]
    m = re.match(r"\s*([0-9]+\.[0-9]+)", row)
    if m is None:
        raise MintError(f"the first table row does not start with a Julian date: {row[:80]!r}")
    return Decimal(m.group(1))


def check_epoch(kind: str, sent_jd: str, result: str) -> None:
    """Refuse a response whose printed epoch is not the instant sent: the printed Julian date
    (9 decimals) must be within half a printed step (43.2 us) of the exact string sent."""
    got = returned_epoch_jd(kind, result)
    off = got - Decimal(sent_jd)
    if abs(off) > EPOCH_TOLERANCE:
        raise MintError(
            f"Horizons returned epoch JD {got} but JD {sent_jd} was sent "
            f"({float(off) * 86400e6:+.1f} us; limit {float(EPOCH_TOLERANCE) * 86400e6:.1f} us): refusing the entry"
        )


def entry(key: str, response: dict) -> dict:
    """The snapshot file's content: the key and the response's `result` and `signature`."""
    return {"key": key, "response": {"result": response["result"], "signature": response.get("signature")}}


def write_entry(out_dir: Path, req: dict, response: dict) -> Path:
    check_header(req["kind"], req["params"], response["result"])
    check_epoch(req["kind"], req["sent_jd"], response["result"])
    path = out_dir / cache_file_name(req["key"])
    try:
        # Exclusive: an existing entry is never overwritten (a re-mint into a tree that already has
        # the key is a mistake to name, not to paper over).
        with open(path, "x") as f:
            f.write(json.dumps(entry(req["key"], response)))
    except FileExistsError:
        raise MintError(f"{req['key']}: {path.name} already exists; refusing to overwrite it") from None
    return path


def fetch(req: dict, *, pause: float = 0.3, attempts: int = 4) -> dict:
    """Send one request (the mint workflow only). Retries transient failures; any other is an error."""
    url = API + "?" + urllib.parse.urlencode(req["params"])
    last: Exception | None = None
    for i in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                doc = json.load(r)
            if "result" not in doc:
                raise MintError(f"{req['key']}: no `result` in the response: {str(doc)[:200]}")
            time.sleep(pause)
            return doc
        except MintError:
            raise
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2.0 * (i + 1))
    raise MintError(f"{req['key']}: the request failed {attempts} times: {last}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("requests", help="print the requests the mint list asks for; sends nothing")
    r.add_argument("--mint-list", type=Path, required=True)
    m = sub.add_parser("mint", help="send the requests and write the snapshot's horizons/ files")
    m.add_argument("--mint-list", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--skip-held", action="store_true", help="skip entries the mint list marks as held")
    for sp in (r, m):
        sp.add_argument("--only-object", help="one object's shard: its requests and the Sun at its epochs")
    a = ap.parse_args(argv)
    reqs = requests_for(json.loads(a.mint_list.read_text()), a.only_object)
    if getattr(a, "skip_held", False):
        n_held = sum(1 for q in reqs if q["held"])
        reqs = [q for q in reqs if not q["held"]]
        print(f"--skip-held: {n_held} held entries skipped, {len(reqs)} to mint", file=sys.stderr)
    if a.cmd == "requests":
        counts: dict[str, int] = {}
        for q in reqs:
            counts[q["kind"]] = counts.get(q["kind"], 0) + 1
        print(json.dumps({"total": len(reqs), "by_kind": counts, "first": reqs[:2]}, indent=1))
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    bad = []
    t_start = time.monotonic()
    for q in reqs:
        try:
            write_entry(a.out, q, fetch(q))
        except MintError as e:
            bad.append(str(e))
            print(f"REFUSED {e}", file=sys.stderr)
    # The measured per-request time (pause and round trip included), for sizing the next mint.
    elapsed = time.monotonic() - t_start
    if reqs:
        print(
            f"{len(reqs)} requests in {elapsed:.1f} s: {elapsed / len(reqs):.2f} s per request",
            file=sys.stderr,
        )
    if bad:
        print(f"{len(bad)} of {len(reqs)} entries refused (above); nothing is silently skipped", file=sys.stderr)
        return 1
    print(f"wrote {len(reqs)} entries to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
