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
