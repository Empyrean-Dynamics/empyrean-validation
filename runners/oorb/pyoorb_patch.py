"""The build-time patch to OpenOrb's Python module source (python/pyoorb/pyoorb.f90).

Stock pyoorb never sets ``asteroid_perturbers`` (the BC430 asteroids stay off) and hard-codes
``integration_step = 5.0``, while the OpenOrb CLI this suite measured runs with the BC430 asteroids
on and a 1.0 d step (runners/oorb/run_oorb.py's conf). So the in-process runner would integrate a
different force model than the CLI did (measured 2026-12-21: 4 to 12 km at 15 years, against 0.01
to 0.1 m once patched). The patch makes pyoorb run the model the suite specifies, in the same two
kinds of line wherever the source builds an orbit for integration:

  * ``integration_step = 5.0_8``                   ->  ``integration_step = 1.0_8``
  * ``integration_step=integration_step)`` (the end of each ``setParameters`` call) gains the line
    ``asteroid_perturbers=.TRUE., &`` before it.

The file has CRLF line endings; the patch keeps them. It is exact: every pattern must be found the
stated number of times in a pristine file, or it FAILS BY NAME and nothing is written. There is no
fallback to the stock module and no partial application: ``setup.sh`` stops on a non-zero exit.

    python3 pyoorb_patch.py PATH/TO/pyoorb.f90        # patch in place
    python3 pyoorb_patch.py --check PATH/TO/pyoorb.f90  # report what it would do, write nothing
"""

from __future__ import annotations

import sys
from pathlib import Path

# The pinned OpenOrb commit (setup.sh's OORB_COMMIT) has these sites; a different commit that
# moves them must be re-read and these counts changed deliberately.
EXPECTED_STEP_LINES = 4
EXPECTED_SETPARAMETERS_ENDS = 5

STEP_OLD = b"    integration_step = 5.0_8\r\n"
STEP_NEW = b"    integration_step = 1.0_8\r\n"
SET_END = b"            integration_step=integration_step)\r\n"
PERTURBERS = b"            asteroid_perturbers=.TRUE., &\r\n"

STATE_LINE = (
    "OpenOrb pyoorb patch: asteroid perturbers on, integration step 1.0 d "
    "(the force model the CLI runs)"
)


class PatchError(Exception):
    """The source is not the one the patch was written for. Named, never worked around."""


def patch_bytes(data: bytes) -> bytes:
    """The patched source, or a PatchError naming what did not match."""
    if b"asteroid_perturbers" in data:
        raise PatchError(
            "pyoorb.f90 already names asteroid_perturbers: the source is not pristine "
            "(restore it with `git checkout -- python/pyoorb/pyoorb.f90` before patching)"
        )
    n_step = data.count(STEP_OLD)
    if n_step != EXPECTED_STEP_LINES:
        raise PatchError(
            f"pyoorb.f90: expected {EXPECTED_STEP_LINES} lines `integration_step = 5.0_8` with CRLF "
            f"endings, found {n_step}: the pinned OpenOrb source changed or lost its line endings"
        )
    n_end = data.count(SET_END)
    if n_end != EXPECTED_SETPARAMETERS_ENDS:
        raise PatchError(
            f"pyoorb.f90: expected {EXPECTED_SETPARAMETERS_ENDS} setParameters calls ending "
            f"`integration_step=integration_step)` with CRLF endings, found {n_end}: the pinned "
            "OpenOrb source changed"
        )
    return data.replace(STEP_OLD, STEP_NEW).replace(SET_END, PERTURBERS + SET_END)


def main(argv: list[str]) -> int:
    check = "--check" in argv
    paths = [a for a in argv if not a.startswith("--")]
    if len(paths) != 1:
        print("usage: pyoorb_patch.py [--check] PATH/TO/pyoorb.f90", file=sys.stderr)
        return 2
    path = Path(paths[0])
    try:
        patched = patch_bytes(path.read_bytes())
    except (PatchError, OSError) as e:
        print(f"ERROR: the pyoorb build-time patch did not apply to {path}: {e}", file=sys.stderr)
        return 1
    if not check:
        path.write_bytes(patched)
    print(f"{STATE_LINE}: {'would patch' if check else 'patched'} {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
