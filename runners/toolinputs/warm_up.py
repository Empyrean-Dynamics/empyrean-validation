"""The timing protocol's warm-up, one rule for every Python runner.

ONE untimed warm-up call per process and per call kind (``propagation``, ``ephemeris``,
``od``), made on the process's first object; every call after it, of any object, is timed
once. It is per process, never per object: a per-object warm-up lets the timed call reuse
caches that were warmed for that very object, which no other tool gets. A tool that starts
a fresh process for each object has no process to warm and does not call this.
"""

from __future__ import annotations

from collections.abc import Callable

_DONE: set[str] = set()


def once(kind: str, call: Callable[[], object]) -> None:
    """Run ``call`` the first time ``kind`` is seen in this process, and never again.

    The kind is marked before the call runs, so a warm-up that raises is that row's failure
    exactly as its timed call's would be, and the next object is not warmed up in its place.
    """
    if kind in _DONE:
        return
    _DONE.add(kind)
    call()


def reset() -> None:
    """Forget every kind (tests only: a runner process never resets)."""
    _DONE.clear()
