"""Put the python channel runner (``runners/python/run.py``) on ``sys.path`` so
the tests can ``import run`` directly, independent of the CWD pytest runs from.
"""

from __future__ import annotations

import sys
from pathlib import Path

_RUNNER_DIR = Path(__file__).resolve().parent.parent
if str(_RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(_RUNNER_DIR))


# The golden seed the covariance-bearing test rows carry (runners/seed_golden).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "seed_golden"))


def pytest_sessionstart(session):
    """The engine library must be present, by name: a missing one is a failure, never a skip."""
    import os

    import pytest

    lib = os.environ.get("EMPYREAN_LIB")
    if not lib:
        root = Path(os.environ.get("EMPYREAN_ROOT", "/nonexistent")) / "target" / "release"
        cands = [root / "libempyrean.dylib", root / "libempyrean.so"]
        if not any(c.is_file() for c in cands):
            raise pytest.UsageError(
                "the engine library is absent: set EMPYREAN_LIB to a built libempyrean "
                f"(looked for {cands[0]}); it is never built in the shared empyrean checkout"
            )
    elif not Path(lib).is_file():
        raise pytest.UsageError(f"EMPYREAN_LIB={lib} is not a file: the engine library is absent")
