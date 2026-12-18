#!/usr/bin/env python3
"""The suite's own JPL Horizons client for the inputs mint, independent of the engine under test.

Why it exists. The engine's Horizons client (the one the harness `plan` subcommand used) sends a TDB
value labelled TT for observer ephemerides (bead empyrean-uod9g) and rounds epochs to about 20 us, so
a snapshot minted through it holds references at an instant 1.6 ms off the one the key names, in a
tool the suite is validating. This client forms its own requests:

- every epoch is sent as a MODIFIED Julian date (`TLIST_TYPE=MJD`), written from the exact decimal
  to 12 decimals (86 ns), never through a float. Horizons parses a Julian-date TLIST into a binary64
  float and computes at the nearest double, which lies on a 40.2 us grid at JD 2.46e6 (the instant
  computed is up to 20.1 us from the one sent); an MJD input is not quantized that way (a live probe
  measured it within 0.7 us, see `fixtures/known-answers/horizons-probe/`). Vectors: the TDB epoch,
  `TIME_TYPE=TDB`; `REF_PLANE=FRAME` (the Horizons default is the ecliptic) with `REF_SYSTEM=ICRF`;
- observer ephemerides: the epoch is converted from TDB to TT with the IAU SOFA `erfa.dtdb` (pyerfa,
  pinned in `scripts/requirements-mint.txt`; independent of the engine and of the harness's own
  series) and sent as `TIME_TYPE=TT`, as an MJD the same way; `CAL_FORMAT=JD`, `EXTRA_PREC=YES`,
  `OBJ_DATA=NO`;
- every request's parameters are the engine's own (see `tests/test_horizons_mint.py`, which builds
  the request and compares it with the header of a recorded response);
- every response's header is checked by name: the reference frame (`Reference frame : ICRF` for
  vectors, `(ICRF)` columns for observer tables), the time-scale label (`JDTDB` for vectors, `JDTT`
  for observer tables), the units and formats the request asked for;
- every response's first epoch is read back and compared with the exact string sent. The printed
  epoch is the binary64 Julian date Horizons computed at, rounded to 9 decimals, so it is within
  `epoch_bound_days` of the instant sent: half the print step (43.2 us) plus half the binary64 spacing
  of a Julian date (20.1 us) plus the sent string's own rounding, 63.4 us in all. A difference beyond
  that refuses the entry by name. This checks that Horizons evaluated the instant asked for, to the
  printed digit; it cannot resolve below it, which is what the canary is for;
- at the start of every mint leg, before any entry, the resolution canary requests Earth about the SSB
  at two MJD instants 30 us apart, in one TLIST, and measures their separation from the returned
  states (displacement projected on velocity). A leg whose measured spacing is not within 1 us of
  the 30 us sent stops there: "Horizons does not resolve MJD input below 1 us". The measured value
  is printed and written to `--canary-report`;
- a response with no table is accepted in ONE form and no other: Horizons declining an ephemeris
  before the start of an object's span (`No ephemeris for target "(2020 CD3)" prior to A.D.
  2014-DEC-31 23:59:07.1839 TDB`). It is sealed as an entry, in the same file format and holding the
  full response, when the scale label equals the request's `TIME_TYPE`, the target names the object
  requested, and the instant sent lies before the boundary (exact rational arithmetic, in the
  boundary's own scale). Every sealed refusal is listed by key with its boundary on stderr and in
  `--sealed-report`. Any other response without a table (other wording, "after A.D.", a failed
  check) refuses the entry and fails the leg by name.

It writes exactly the snapshot format the runs read (`horizons/<sanitized key>.json` holding
`{"key", "response": {"result", "signature"}}`), under the key the engine's cache looks up at run
time (vectors `<command>|<mjd:.8f>`, ephemerides `<command>|<observer>|<jd:.10f>`, both from the
logical TDB epoch, whatever the input type), so a run that asks for an instant finds the entry. The queries come from the mint list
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
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal
from fractions import Fraction
from pathlib import Path

API = "https://ssd.jpl.nasa.gov/api/horizons.api"
MJD_TO_JD = Decimal("2400000.5")
# Horizons prints a table epoch as a Julian date to nine decimals.
PRINTED_JD_DECIMALS = 9
# Every epoch is sent as an exact decimal MJD with this many decimals (1e-12 d = 86 ns).
SENT_MJD_DECIMALS = 12
# The canary's two instants are this far apart (30 us), and must be measured within the tolerance.
CANARY_SPACING_DAYS = Decimal("0.000000000347222")  # 29.999981 us, from 30 us / 86400 s
CANARY_TOLERANCE_US = 1.0
CANARY_STRING_DECIMALS = 15


def epoch_bound_days(printed_jd: Decimal, sent_decimals: int = SENT_MJD_DECIMALS) -> Decimal:
    """The largest distance, in days, a printed epoch may lie from the instant sent. Derived:

    - half the print step: Horizons prints the JD to 9 decimals (a step of 1e-9 d = 86.4 us), so the
      print rounds by up to half of it, 43.2 us;
    - half the binary64 spacing of the JD: Horizons computes at the double nearest the input, and a JD
      between 2^21 and 2^22 days (2 097 152 to 4 194 304, the years 1100 to 5200 or so) has doubles
      2^-31 d = 40.23 us apart, so the instant computed is up to 20.1 us from the one sent;
    - half a step of the sent string (1e-12 d = 86 ns at 12 decimals).

    Total 63.4 us at JD 2.46e6. The spacing is `math.ulp` of the printed JD, never a constant.
    Evidence: rehearsal 2 (run 49902876909) printed JD 2460652.500000008 for a JD sent as
    2460652.5000000086, 51.8 us off, which is 18.8 us of binary64 quantization plus 33 us of print
    rounding; the live probe in `fixtures/known-answers/horizons-probe/` held the model on 10 of 10
    rows, in both input modes."""
    print_half = Decimal(10) ** -PRINTED_JD_DECIMALS / 2
    spacing_half = Decimal(math.ulp(float(printed_jd))) / 2  # a float's decimal expansion is exact
    sent_half = Decimal(10) ** -sent_decimals / 2
    return print_half + spacing_half + sent_half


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


def mjd_string(mjd: Decimal, decimals: int = SENT_MJD_DECIMALS) -> str:
    """An MJD as the exact decimal string sent in a TLIST, to `decimals` places (never via a float)."""
    return str(mjd.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_EVEN))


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
    """The barycentric (SSB-centred) ICRF vector table at one TDB instant, sent as an MJD."""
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
        "TLIST_TYPE": "MJD",
        "TLIST": f"'{mjd_string(mjd_tdb)}'",
    }


def ephemeris_request(command: str, observer: str, mjd_tdb: Decimal) -> dict[str, str]:
    """The astrometric observer table at one instant, sent as the TT instant of a TDB epoch, as an MJD."""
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
        "TLIST_TYPE": "MJD",
        "TLIST": f"'{mjd_string(tdb_to_tt_mjd(mjd_tdb))}'",
    }


def requests_for(mint_list: dict, only_object: str | None = None) -> list[dict]:
    """Every request the mint list asks for, as {key, params, kind, epoch, sent_mjd, held}, in a
    stable order. Each (command, epoch) vector is listed once, whichever objects share it.

    `sent_mjd` is the exact MJD string in the request's TLIST (the TDB epoch for vectors, its TT
    instant for observer tables), which the read-back compares with; `held` is the mint list's flag
    that the pinned snapshot already holds the entry.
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
                    "sent_mjd": params["TLIST"].strip("'"),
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


# The two interstellar comets Horizons prints under their comet names, not their designations. The
# table is the same one `target_name_matches` in src/horizons_ref.rs holds, and nowhere else.
TARGET_NAME_EXCEPTIONS = {"2I": "Borisov", "3I": "ATLAS"}


def target_name_matches(command: str, name: str) -> bool:
    """Whether Horizons' printed `Target body name` is the body the command asked for: a numbered
    body prints its number first (`99942 Apophis (2004 MN4)`), the Sun `Sun (10)`, and a
    `DES=<designation>;` command prints the designation inside the name. The mint refuses a response
    for another body, as the reader (`src/horizons_ref.rs`) does, by the same rule."""
    c = command.strip().strip("'")
    if re.fullmatch(r"\d+", c):
        # A major body or barycentre code prints as `<name> (<code>)`: `Sun (10)`, `Earth (399)`.
        return name.endswith(f"({c})")
    m = re.fullmatch(r"(\d+);", c)
    if m:
        return name.startswith(m.group(1) + " ")
    if c.startswith("DES="):
        des = c[4:].split(";", 1)[0]
        if not des:
            return False
        if des in TARGET_NAME_EXCEPTIONS:
            return name.startswith(TARGET_NAME_EXCEPTIONS[des])
        return des in name
    return False


def check_header(kind: str, params: dict[str, str], result: str) -> None:
    """Refuse, by name, a response whose header does not show what the request asked for: the
    reference frame, the time-scale label, the units and formats."""
    if "$$SOE" not in result:
        raise MintError("the response has no $$SOE table: " + result[:200].replace("\n", " "))
    head = header_of(result)

    def need(label: str, pattern: str) -> None:
        if re.search(pattern, head) is None:
            raise MintError(f"the response header does not show {label} (expected /{pattern}/)")

    named = re.search(r"^Target body name:[ \t]*(.*?)[ \t]*(?:\{.*)?$", head, flags=re.MULTILINE)
    if named is None:
        raise MintError("the response header names no target body")
    if not target_name_matches(params["COMMAND"], named.group(1)):
        raise MintError(
            f"the response is for `{named.group(1)}`, not the body {params['COMMAND']} asked for"
        )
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


def sent_instant_jd(sent_mjd: str) -> Decimal:
    """The Julian date, exactly, of the MJD string sent."""
    return Decimal(sent_mjd) + MJD_TO_JD


def check_epoch(kind: str, sent_mjd: str, result: str) -> None:
    """Refuse a response whose printed epoch is not the instant sent: the printed Julian date must be
    within `epoch_bound_days` of the exact MJD string sent (print rounding, binary64 spacing, the
    string's own rounding)."""
    got = returned_epoch_jd(kind, result)
    sent_jd = sent_instant_jd(sent_mjd)
    decimals = max(0, -Decimal(sent_mjd).as_tuple().exponent)
    bound = epoch_bound_days(got, decimals)
    off = got - sent_jd
    if abs(off) > bound:
        raise MintError(
            f"Horizons returned epoch JD {got} but MJD {sent_mjd} (JD {sent_jd}) was sent "
            f"({float(off) * 86400e6:+.1f} us; limit {float(bound) * 86400e6:.1f} us): refusing the entry"
        )


# ── Horizons declining an ephemeris before the start of an object's span ───────────────────

# The one observed form, in full: `No ephemeris for target "(2020 CD3)" prior to A.D.
# 2014-DEC-31 23:59:07.1839 TDB` (vectors, TDB label) and `... 23:59:07.1840 TT` (observer
# tables, TT label). Nothing broader is accepted: "after A.D." and every other wording fail loudly
# until a real example of them is seen.
SPAN_REFUSAL = re.compile(
    r'No ephemeris for target "\((?P<target>[^"()]+)\)" prior to A\.D\. '
    r"(?P<year>\d{4})-(?P<mon>[A-Z]{3})-(?P<day>\d{2}) "
    r"(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2})\.(?P<f>\d{4}) (?P<scale>TT|TDB)"
)
MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
MJD_EPOCH_ORDINAL = date(1858, 11, 17).toordinal()
NO_EPHEMERIS_PREFIX = "No ephemeris for target"


def boundary_mjd(m: re.Match) -> Fraction:
    """The boundary's calendar instant as an MJD, exactly (a rational; the calendar-to-MJD step is
    scale-free arithmetic, so the boundary stays in its own scale)."""
    mon = MONTHS.index(m["mon"]) + 1 if m["mon"] in MONTHS else None
    h, mi, sec = int(m["h"]), int(m["m"]), int(m["s"])
    if mon is None or h > 23 or mi > 59 or sec > 59:
        raise MintError(f"the span refusal's boundary is not a calendar instant: {m.group(0)!r}")
    try:
        days = date(int(m["year"]), mon, int(m["day"])).toordinal() - MJD_EPOCH_ORDINAL
    except ValueError as e:
        raise MintError(f"the span refusal's boundary is not a calendar date: {m.group(0)!r}: {e}") from None
    seconds = Fraction(h * 3600 + mi * 60 + sec) + Fraction(int(m["f"]), 10_000)
    return Fraction(days) + seconds / 86400


def designation_of(command: str) -> str | None:
    """The designation a `DES=<designation>;` command names, `None` for any other command form."""
    c = command.strip("'")
    if c.startswith("DES=") and c.endswith(";") and len(c) > 5:
        return c[4:-1]
    return None


def span_refusal(req: dict, result: str) -> dict:
    """The sealed no-reference record of a response that is Horizons declining an ephemeris before an
    object's span, or a `MintError` by name when it is anything else. Every check must hold:

    - the whole response is the one observed form (`SPAN_REFUSAL`, nothing before or after it);
    - the scale label equals the request's `TIME_TYPE` (TDB for vectors, TT for observer tables);
    - the target is the object requested (`COMMAND` is `DES=<designation>;` and the target is
      `(<designation>)`);
    - the instant sent (the request's `TLIST`) lies strictly before the boundary, compared as exact
      rationals in the boundary's own scale (the request is in that scale: the check above)."""
    key = req["key"]
    m = SPAN_REFUSAL.fullmatch(result.strip())
    if m is None:
        raise MintError(
            f"{key}: the response has no $$SOE table and is not the one accepted span refusal "
            f"(`{NO_EPHEMERIS_PREFIX} \"(<target>)\" prior to A.D. <YYYY-MON-DD HH:MM:SS.ffff> <TT|TDB>`): "
            + result[:200].replace("\n", " ")
        )
    want_scale = req["params"]["TIME_TYPE"]
    if m["scale"] != want_scale:
        raise MintError(
            f"{key}: the span refusal is labelled {m['scale']} but the request's TIME_TYPE is "
            f"{want_scale}: refusing the entry"
        )
    designation = designation_of(req["params"]["COMMAND"])
    if designation is None:
        raise MintError(
            f"{key}: cannot check the span refusal's target: COMMAND {req['params']['COMMAND']!r} is not "
            "`DES=<designation>;`"
        )
    if m["target"] != designation:
        raise MintError(
            f"{key}: the span refusal names target ({m['target']}) but the request is for "
            f"({designation}): refusing the entry"
        )
    try:
        boundary = boundary_mjd(m)
    except MintError as e:
        raise MintError(f"{key}: {e}") from None
    sent = Fraction(Decimal(req["sent_mjd"]))
    if not sent < boundary:
        raise MintError(
            f"{key}: the instant sent (MJD {req['sent_mjd']} {want_scale}) is not before the span "
            f"refusal's boundary ({m['year']}-{m['mon']}-{m['day']} {m['h']}:{m['m']}:{m['s']}.{m['f']} "
            f"{m['scale']}): Horizons should have answered: refusing the entry"
        )
    return {
        "key": key,
        "target": m["target"],
        "boundary": f"{m['year']}-{m['mon']}-{m['day']} {m['h']}:{m['m']}:{m['s']}.{m['f']}",
        "scale": m["scale"],
        "sent_mjd": req["sent_mjd"],
    }


def sealed_refusal(req: dict, result: str) -> dict | None:
    """The span-refusal record of an accepted no-table response, `None` for a table (or for text that
    is not the accepted form, which `write_entry` has already refused by name)."""
    if "$$SOE" in result or SPAN_REFUSAL.fullmatch(result.strip()) is None:
        return None
    return span_refusal(req, result)


# ── the resolution canary ──────────────────────────────────────────────────────────────────


def canary_request(t0: Decimal) -> dict:
    """Earth about the SSB (ICRF, km and km/s, CSV) at two MJD instants `CANARY_SPACING_DAYS` (30 us)
    apart, in one TLIST: `t0` and `t0` plus the spacing, both written to 15 decimals."""
    t1 = t0 + CANARY_SPACING_DAYS
    return {
        "format": "json",
        "COMMAND": "'399'",
        "OBJ_DATA": "NO",
        "MAKE_EPHEM": "YES",
        "EPHEM_TYPE": "VECTORS",
        "CENTER": "'500@0'",
        "REF_PLANE": "FRAME",
        "REF_SYSTEM": "ICRF",
        "OUT_UNITS": "KM-S",
        "VEC_TABLE": "2",
        "CSV_FORMAT": "YES",
        "TIME_TYPE": "TDB",
        "TLIST_TYPE": "MJD",
        "TLIST": f"'{mjd_string(t0, CANARY_STRING_DECIMALS)}' '{mjd_string(t1, CANARY_STRING_DECIMALS)}'",
    }


def table_rows(result: str) -> list[list[str]]:
    """The comma-separated rows between `$$SOE` and `$$EOE`, fields stripped."""
    if "$$SOE" not in result or "$$EOE" not in result:
        raise MintError("the response has no $$SOE ... $$EOE table: " + result[:200].replace("\n", " "))
    body = result.split("$$SOE", 1)[1].split("$$EOE", 1)[0].strip()
    return [[c.strip() for c in line.split(",")] for line in body.splitlines() if line.strip()]


def measured_spacing_us(row_a: list[str], row_b: list[str]) -> float:
    """The time between two vector-table rows (`JDTDB, calendar, X, Y, Z, VX, VY, VZ`, km and km/s),
    in microseconds, measured from the states themselves: the displacement projected on the mean
    velocity, |dx . v| / |v|^2. The absolute value makes it independent of the order the rows are
    given in: rows are matched to instants by this physical value, never by position (Horizons sorts
    a TLIST by time, and the printed epoch, a step of 86.4 us, cannot tell two instants 30 us apart)."""
    fa = [Decimal(c) for c in row_a[2:8]]
    fb = [Decimal(c) for c in row_b[2:8]]
    dx = [fb[i] - fa[i] for i in range(3)]
    v = [(fa[3 + i] + fb[3 + i]) / 2 for i in range(3)]
    dt = sum(dx[i] * v[i] for i in range(3)) / sum(c * c for c in v)  # seconds
    return abs(float(dt)) * 1e6


def canary_evaluate(params: dict, result: str, *, tolerance_us: float = CANARY_TOLERANCE_US) -> dict:
    """Evaluate a canary response: the header shows what the request asked for, the table has the two
    rows, each printed epoch is within `epoch_bound_days` of the instants sent, and the measured spacing
    is within `tolerance_us` of the spacing sent. Refuses by name with the measured value otherwise.
    Returns the report entry."""
    if params.get("TLIST_TYPE") != "MJD":
        raise MintError(f"canary: the request's TLIST_TYPE is {params.get('TLIST_TYPE')!r}, not MJD")
    check_header("vectors", params, result)
    # Horizons returns a TLIST sorted by time, whatever order it was sent in: the instants are sorted
    # by value to line up with the rows.
    sent = sorted((s_.strip("'") for s_ in params["TLIST"].split()), key=Decimal)
    rows = table_rows(result)
    if len(rows) != len(sent):
        raise MintError(f"canary: {len(sent)} instants were sent but the response has {len(rows)} rows")
    for row in rows:  # each printed epoch is within the bound of one of the instants sent (by value)
        got = Decimal(row[0])
        off = min(abs(got - sent_instant_jd(s_)) for s_ in sent)
        if off > epoch_bound_days(got, CANARY_STRING_DECIMALS):
            raise MintError(
                f"canary: Horizons returned epoch JD {got}, {float(off) * 86400e6:.1f} us from the nearest "
                f"instant sent ({', '.join(sent)}): refusing the leg"
            )
    sent_us = float((Decimal(sent[1]) - Decimal(sent[0])) * 86400 * 10**6)
    measured = measured_spacing_us(rows[0], rows[1])
    report = {
        "sent_mjd": sent,
        "sent_spacing_us": sent_us,
        "measured_spacing_us": measured,
        "error_us": measured - sent_us,
        "tolerance_us": tolerance_us,
    }
    if abs(measured - sent_us) > tolerance_us:
        raise MintError(
            f"Horizons does not resolve MJD input below {tolerance_us:g} us: measured {measured:.3f} us "
            f"for {sent_us:.0f} us sent (error {measured - sent_us:+.3f} us)"
        )
    return report


def canary_epoch(mint_list: dict, only_object: str | None = None) -> Decimal:
    """The leg's catalog epoch (MJD TDB), exactly: the first selected object's, as the mint list gives
    it (`catalog_epoch_mjd_tdb`, which the harness's mint list always writes). An object without one
    is refused by name: nothing falls back to another epoch."""
    objects = mint_list["objects"]
    if only_object is not None:
        objects = [o for o in objects if o["object"] == only_object]
    if not objects:
        raise MintError("the canary has no object to take a catalog epoch from")
    o = objects[0]
    epoch = o.get("catalog_epoch_mjd_tdb")
    if epoch is None:
        raise MintError(f"the canary: {o.get('object')!r} has no catalog_epoch_mjd_tdb in the mint list")
    return Decimal(repr(epoch)).quantize(Decimal(1).scaleb(-SENT_MJD_DECIMALS), rounding=ROUND_HALF_EVEN)


def run_canary(t0: Decimal, send=None) -> dict:
    """Send the canary and evaluate it (`send` defaults to `fetch`; tests pass a recorded response)."""
    params = canary_request(t0)
    resp = (send or fetch)({"key": "resolution-canary", "params": params})
    report = canary_evaluate(params, resp["result"])
    report["epoch_mjd_tdb"] = str(t0)
    return report


def entry(key: str, response: dict) -> dict:
    """The snapshot file's content: the key and the response's `result` and `signature`."""
    return {"key": key, "response": {"result": response["result"], "signature": response.get("signature")}}


def write_entry(out_dir: Path, req: dict, response: dict) -> Path:
    if "$$SOE" in response["result"]:
        check_header(req["kind"], req["params"], response["result"])
        check_epoch(req["kind"], req["sent_mjd"], response["result"])
    elif response["result"].strip().startswith(NO_EPHEMERIS_PREFIX):
        # Horizons declining before the span's start: sealed as an entry when every check holds.
        span_refusal(req, response["result"])
    else:
        raise MintError(f"{req['key']}: the response has no $$SOE table: " + response["result"][:200].replace("\n", " "))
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
    m.add_argument("--canary-report", type=Path, help="write the resolution canary's measured value (JSON) here")
    m.add_argument("--sealed-report", type=Path, help="write the sealed no-reference entries (JSON, by key with the boundary) here")
    for sp in (r, m):
        sp.add_argument("--only-object", help="one object's shard: its requests and the Sun at its epochs")
    a = ap.parse_args(argv)
    mint_list = json.loads(a.mint_list.read_text())
    reqs = requests_for(mint_list, a.only_object)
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
    # The canary comes first, before any entry is minted: a leg that cannot show Horizons resolves
    # MJD input below 1 us mints nothing.
    try:
        canary = run_canary(canary_epoch(mint_list, a.only_object))
    except MintError as e:
        print(f"CANARY FAILED {e}", file=sys.stderr)
        if a.canary_report:
            a.canary_report.parent.mkdir(parents=True, exist_ok=True)
            a.canary_report.write_text(json.dumps({"failed": str(e)}, indent=1) + "\n")
        return 1
    print(
        f"canary: Horizons resolved MJD input: measured {canary['measured_spacing_us']:.3f} us for "
        f"{canary['sent_spacing_us']:.0f} us sent (error {canary['error_us']:+.3f} us; limit "
        f"{canary['tolerance_us']:g} us)",
        file=sys.stderr,
    )
    if a.canary_report:
        a.canary_report.parent.mkdir(parents=True, exist_ok=True)
        a.canary_report.write_text(json.dumps(canary, indent=1) + "\n")
    a.out.mkdir(parents=True, exist_ok=True)
    bad = []
    sealed = []
    t_start = time.monotonic()
    for q in reqs:
        try:
            resp = fetch(q)
            write_entry(a.out, q, resp)
            if (s_ := sealed_refusal(q, resp["result"])) is not None:
                sealed.append(s_)
                print(
                    f"SEALED NO-REFERENCE {s_['key']}: Horizons has no ephemeris for ({s_['target']}) "
                    f"before {s_['boundary']} {s_['scale']}",
                    file=sys.stderr,
                )
        except MintError as e:
            bad.append(str(e))
            print(f"REFUSED {e}", file=sys.stderr)
    if a.sealed_report:
        a.sealed_report.parent.mkdir(parents=True, exist_ok=True)
        a.sealed_report.write_text(json.dumps({"sealed_no_reference": sealed}, indent=1) + "\n")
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
    print(f"wrote {len(reqs)} entries to {a.out} ({len(sealed)} sealed no-reference, listed above)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
