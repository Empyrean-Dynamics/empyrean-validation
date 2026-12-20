"""The inputs the harness prepared for each tool, attached to plan rows.

`empyrean-validation strip-plan` writes, beside the plan, a sidecar of each tool's input
prepared from the catalog state by the engine (frame, origin, time scale, unit already the
tool's own; see `src/convert.rs`). It is a sidecar rather than a plan key because the
empyrean-core replay reads the plan through a pinned schema that refuses a key it does not
know. A runner that takes a prepared input calls :func:`attach` once on the rows it loaded;
after that the row carries ``tool_inputs`` and the runner only passes it through.
"""

from __future__ import annotations

import json
from pathlib import Path


def _key(object_name: str, test_type: str, dt_days: float, observer: str | None):
    return (object_name, test_type, float(dt_days), observer or "")


def attach(rows: list[dict], path: Path | str) -> int:
    """Set ``row["tool_inputs"]`` on every propagation and ephemeris row the sidecar covers.

    Returns the number of rows set. A sidecar that is missing or unreadable is an error
    naming the file; a row the sidecar does not cover is left without ``tool_inputs`` and
    the runner refuses it by name when it needs one.
    """
    p = Path(path)
    try:
        records = json.loads(p.read_text())
    except OSError as e:
        raise FileNotFoundError(
            f"tool inputs {p}: {e}. `empyrean-validation strip-plan` writes it beside the plan."
        ) from e
    by_key = {
        _key(r["object"], r["test_type"], r["dt_days"], r.get("observer")): r["tool_inputs"]
        for r in records
        if r.get("od_estimate_terms") is None
    }
    n = 0
    for row in rows:
        if row.get("test_type") not in ("propagation", "ephemeris"):
            continue
        got = by_key.get(
            _key(row["object"], row["test_type"], row.get("dt_days", 0.0), row.get("observer"))
        )
        if got is not None:
            row["tool_inputs"] = got
            n += 1
    return n


def attach_od_terms(rows: list[dict], path: Path | str) -> int:
    """Set ``row["od_estimate_terms"]`` on every orbit-determination row the sidecar covers.

    The value is the list of NAMES of the non-gravitational terms JPL estimated for the object
    (``A1``, ``A2``, ``A3``, ``DT``, ``AMRAT``, ``RHO``); an empty list means JPL estimated none.
    No JPL value is in the sidecar. A runner that must tell its tool which terms to estimate
    calls this once; a row the sidecar does not cover is left without the key and the runner
    refuses it by name (it never falls back to gravity-only silently).
    """
    p = Path(path)
    try:
        records = json.loads(p.read_text())
    except OSError as e:
        raise FileNotFoundError(
            f"tool inputs {p}: {e}. `empyrean-validation strip-plan` writes it beside the plan."
        ) from e
    by_object = {
        r["object"]: list(r["od_estimate_terms"])
        for r in records
        if r.get("od_estimate_terms") is not None
    }
    n = 0
    for row in rows:
        if row.get("test_type") not in ("orbit_determination", "orbit_determination_radar"):
            continue
        got = by_object.get(row["object"])
        if got is not None:
            row["od_estimate_terms"] = got
            n += 1
    return n


# The smallest distance from JPL's orbit a start may have, km: below it the start IS JPL's orbit.
MIN_OD_START_OFFSET_KM = 1e-3
# The keys a row carries about its start (written on the result row beside the fit).
OD_START_USED_KEYS = (
    "seed",
    "draw_index",
    "n_rejected",
    "position_offset_km",
    "velocity_offset_km_s",
    "target_position_offset_km",
)


# Keys the sidecar attaches to a plan row as INPUTS; a runner's result row must not carry them.
SIDECAR_ROW_KEYS = ("od_estimate_terms", "od_start", "od_start_error")


class OdStartError(RuntimeError):
    """An object has no usable start: the tool refuses it by this message, never from a default."""


def attach_od_start(rows: list[dict], path: Path | str) -> int:
    """Set ``row["od_start"]`` (the start `strip-plan` drew) or ``row["od_start_error"]`` (why the
    object has none) on every orbit-determination row the sidecar covers.

    GRSS and OrbFit cannot start a fit from observations alone, so the harness gives them an
    IOD-sized random offset of JPL's orbit (`src/od_start.rs`), the same start for both, in each
    tool's own basis. A row the sidecar does not cover is left without either key and
    :func:`od_start_input` refuses it by name. Returns the number of rows set.
    """
    p = Path(path)
    try:
        records = json.loads(p.read_text())
    except OSError as e:
        raise FileNotFoundError(
            f"tool inputs {p}: {e}. `empyrean-validation strip-plan` writes it beside the plan."
        ) from e
    by_object = {
        r["object"]: r for r in records if r.get("od_estimate_terms") is not None
    }
    n = 0
    for row in rows:
        if row.get("test_type") not in ("orbit_determination", "orbit_determination_radar"):
            continue
        rec = by_object.get(row["object"])
        if rec is None:
            continue
        if rec.get("od_start") is not None:
            row["od_start"] = rec["od_start"]
            n += 1
        elif rec.get("od_start_error") is not None:
            row["od_start_error"] = rec["od_start_error"]
            n += 1
    return n


def od_start_entry(row: dict) -> dict | None:
    """The start (or its absence) one row carries: ``{"od_start": ...}`` or
    ``{"od_start_error": ...}``; ``None`` for a row the sidecar did not cover."""
    for key in ("od_start", "od_start_error"):
        if row.get(key) is not None:
            return {key: row[key]}
    return None


def od_starts_by_object(rows: list[dict]) -> dict[str, dict]:
    """The start (or its absence) the rows carry, by object. The same object's rows carry the
    same one."""
    out: dict[str, dict] = {}
    for row in rows:
        entry = od_start_entry(row)
        if entry is not None and row["object"] not in out:
            out[row["object"]] = entry
    return out


def od_start_input(
    object_name: str, entry: dict | None, tool: str, basis: dict, catalog_epoch_mjd_tdb: float,
    jpl_pos_au, jpl_vel_au_d,
) -> tuple[dict, dict]:
    """The start for ``tool`` as (its input in the tool's basis, the record of the start used).

    Refuses with :class:`OdStartError`, a reason that begins with what it is (the row already
    names the object, so the reason never repeats it, and the card groups reasons by that
    beginning): an object with no start recorded (and why); a start the sidecar did not prepare for this tool; one not in the tool's basis (``basis`` maps
    frame, origin, time_scale, distance_unit to the expected labels); one not at the catalog epoch;
    and a start that IS JPL's orbit (its offset below ``MIN_OD_START_OFFSET_KM``, or its state
    equal to ``jpl_pos_au`` / ``jpl_vel_au_d``, JPL's catalog state, in the tool's basis when the
    tool takes JPL's state in that basis).
    """
    if entry is None:
        raise OdStartError(
            "the tool-inputs sidecar carries no start for the object: run with "
            "--tool-inputs (strip-plan draws it); GRSS and OrbFit never start from a default"
        )
    if "od_start_error" in entry:
        raise OdStartError(f"no start: {entry['od_start_error']}")
    start = entry["od_start"]
    inp = (start.get("tool_inputs") or {}).get(tool)
    if inp is None:
        raise OdStartError(f"the start carries no input prepared for {tool}")
    got = {k: inp.get(k) for k in basis}
    if got != basis:
        raise OdStartError(f"the start for {tool} is in {got}, not {basis}")
    if abs(float(inp["epoch_mjd"]) - float(catalog_epoch_mjd_tdb)) > 1e-6 and basis.get("time_scale") == "tdb":
        raise OdStartError(
            f"the start is at MJD {inp['epoch_mjd']}, not the catalog epoch {catalog_epoch_mjd_tdb}"
        )
    used = start["used"]
    if not used["position_offset_km"] >= MIN_OD_START_OFFSET_KM:
        raise OdStartError(
            f"the start is {used['position_offset_km']} km from JPL's orbit: it is "
            "JPL's orbit, which GRSS and OrbFit must never be started from"
        )
    if (
        jpl_pos_au is not None
        and list(inp["pos"]) == list(jpl_pos_au)
        and list(inp["vel"]) == list(jpl_vel_au_d)
    ):
        raise OdStartError("the start equals JPL's catalog state: refused")
    return inp, {k: used[k] for k in OD_START_USED_KEYS}
