"""The shared warm-up helper: one untimed call per process and kind, whatever the object."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import warm_up  # noqa: E402


def test_a_kind_is_warmed_up_once_per_process_whatever_the_object():
    """Mutation: key the warm-up by object (or always call) and the counts move."""
    warm_up.reset()
    calls = []
    warm_up.once("propagation", lambda: calls.append("A"))
    warm_up.once("propagation", lambda: calls.append("B"))
    assert calls == ["A"], "the second object is not warmed up again"
    warm_up.once("ephemeris", lambda: calls.append("E"))
    assert calls == ["A", "E"], "a kind warms up on its own"
    warm_up.once("od", lambda: calls.append("O"))
    warm_up.once("od", lambda: calls.append("O2"))
    assert calls == ["A", "E", "O"]


def test_a_warm_up_that_raises_is_not_retried_on_the_next_object():
    warm_up.reset()
    n = []

    def boom():
        n.append(1)
        raise RuntimeError("x")

    try:
        warm_up.once("propagation", boom)
    except RuntimeError:
        pass
    warm_up.once("propagation", boom)
    assert n == [1]


def test_reset_forgets_every_kind():
    warm_up.reset()
    calls = []
    warm_up.once("od", lambda: calls.append(1))
    warm_up.reset()
    warm_up.once("od", lambda: calls.append(2))
    assert calls == [1, 2]
