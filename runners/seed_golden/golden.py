"""The seed the channel tests start covariance-bearing rows from.

`apophis.json` is the `input_cov` the rust channel writes on an Apophis row: the
object's own SBDB covariance and the state of the same solution. The harness's
`seed` tests pin the file to the pinned snapshot, so a test row built here carries
what a real row carries and nothing made up.
"""

from __future__ import annotations

import copy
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


# Vesta from F51 a year after its catalog epoch, by sigma points: a plan row of a body the engine
# also uses as a perturber, which `excluded_perturbers_naif` leaves out. The state and the
# covariance are JPL solution 36's.
_VESTA_SIGMA_POINT_ROW = {
    "object": "Vesta",
    "population": "Self-Perturber",
    "test_type": "ephemeris",
    "propagation_uncertainty": "sigma_point_detection_on",
    "force_model": "standard",
    "observer": "F51",
    "dt_days": 365.0,
    "epoch_mjd_tdb": 58849.0,
    "t_mjd_tdb": 59214.0,
    "ic_pos_au": [1.2398061302988215, 2.1406869314716226, 0.6904672131231104],
    "ic_vel_au_d": [-0.008787643183723836, 0.004460680990757415, 0.0029270729787676947],
    "excluded_perturbers_naif": [2000004],
    "input_cov": {
        "elements": [
            2.15270823108896, 0.08857261385730482, 7.14181494423702,
            103.8092892453337, 150.8357762126256, 58247.30383314565,
        ],
        "epoch_mjd_tdb": 58849.0,
        "layout_present": 0,
        "orbit_id": "36",
        "tri": [
            3.706982470403254e-18, -4.447209358950594e-19, 5.363605359073425e-20,
            -4.154154397207632e-16, 5.02000828988549e-17, 4.709573846035369e-14,
            7.04949720011888e-16, -8.285700772120846e-17, -7.617737479051041e-14,
            1.505179562188086e-13, 2.532801921933749e-16, -3.1951277911456e-17,
            -3.102925388768283e-14, 3.24714246923201e-14, 3.231921988738844e-14,
            7.906268952768047e-15, -9.468875639387323e-16, -8.840261672360678e-13,
            1.512471086244402e-12, 5.321256375707258e-13, 1.687189630446177e-11,
        ],
        "width": 6,
    },
    "input_cov_source": "sbdb:36",
    "notes": "SB441-N16 perturber, Dawn target",
}


def vesta_sigma_point_row() -> dict:
    return copy.deepcopy(_VESTA_SIGMA_POINT_ROW)
