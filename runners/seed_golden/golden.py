"""The seed the channel tests start covariance-bearing rows from.

`apophis.json` is the `input_cov` the rust channel writes on an Apophis row: the
object's own SBDB covariance and the state of the same solution. The harness's
`seed` tests pin the file to the pinned snapshot, so a test row built here carries
what a real row carries and nothing made up.
"""

from __future__ import annotations

import json
from pathlib import Path

_GOLDEN = Path(__file__).resolve().parent / "apophis.json"


def apophis_input_cov() -> dict:
    return json.loads(_GOLDEN.read_text())


def carries_covariance(tag: str | None) -> bool:
    """Whether a composite method tag runs from a covariance (every method but
    `none`, and not the untagged legacy row)."""
    return bool(tag) and not tag.startswith("none")


def with_seed(row: dict) -> dict:
    """Give a covariance-bearing row its seed and its source, as the rust
    channel's rows carry them; a `none` / untagged row carries neither."""
    if carries_covariance(row.get("propagation_uncertainty")):
        row["input_cov"] = apophis_input_cov()
        row["input_cov_source"] = "sbdb:" + row["input_cov"]["orbit_id"]
    return row
