"""The adam-core runner's timing protocol: one untimed warm-up per process and kind.

Pure tests with fakes for the adam_core imports: they run anywhere, with or without the stack.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import run_adam_core as R  # noqa: E402


# ── the timing protocol: one untimed warm-up per process and kind ────────────


def _fake_adam_core(monkeypatch):
    """Stand-ins for the adam_core imports and the shared helpers, so the timing structure is
    tested without the stack: every propagator call is counted."""
    import types

    calls: list[str] = []

    class Ts:
        @staticmethod
        def from_mjd(v, scale="tdb"):
            return ("ts", tuple(v))

    class Obs:
        @staticmethod
        def from_code(code, times):
            return ("obs", code)

    mod_time = types.ModuleType("adam_core.time")
    mod_time.Timestamp = Ts
    mod_obs = types.ModuleType("adam_core.observers")
    mod_obs.Observers = Obs
    pkg = types.ModuleType("adam_core")
    monkeypatch.setitem(sys.modules, "adam_core", pkg)
    monkeypatch.setitem(sys.modules, "adam_core.time", mod_time)
    monkeypatch.setitem(sys.modules, "adam_core.observers", mod_obs)

    class Col:
        def __init__(self, v):
            self.v = v

        def __getitem__(self, i):
            return types.SimpleNamespace(as_py=lambda: self.v)

    coords = types.SimpleNamespace(x=Col(1.0), y=Col(2.0), z=Col(3.0), lon=Col(10.0), lat=Col(20.0), rho=Col(1.5))

    class Prop:
        def propagate_orbits(self, orbit, times):
            calls.append("propagate")
            return types.SimpleNamespace(coordinates=coords)

        def generate_ephemeris(self, orbit, observers):
            calls.append("ephemeris")
            return types.SimpleNamespace(coordinates=coords)

    monkeypatch.setattr(R.C, "force_model_label", lambda o: "x")
    monkeypatch.setattr(R.C, "propagator_label", lambda p: "p")
    monkeypatch.setattr(R.C, "is_self_perturber", lambda o: False)
    monkeypatch.setattr(R.C, "plan_orbit", lambda row: (object(), None))
    monkeypatch.setattr(R.C, "prepared_ecliptic_orbit", lambda row, orbit: orbit)
    monkeypatch.setattr(R.C, "native_state", lambda c, pos: {"pos": pos})
    monkeypatch.setattr(R.C, "native_sky", lambda sc, ra, dec, rho: {"ra": ra})
    return Prop(), calls


def test_propagation_and_ephemeris_are_each_warmed_up_once_per_process_then_timed_once(monkeypatch):
    """One untimed warm-up per process and kind, on the first object, then every call timed once.
    Mutation: key the warm-up by object and the second object's counts rise; drop it and the first
    row makes one call, not two."""
    R.warm_up.reset()
    prop, calls = _fake_adam_core(monkeypatch)
    row = {"object": "A", "t_mjd_tdb": 60000.0, "observer": "500"}
    out = R.propagation(row, prop)
    assert calls == ["propagate", "propagate"] and out["adam_core_time_ms"] >= 0.0
    R.propagation({**row, "object": "B"}, prop)
    assert calls == ["propagate"] * 3, "a second object is timed once, never warmed up again"
    R.ephemeris(row, prop, lambda code: True)
    assert calls[3:] == ["ephemeris", "ephemeris"]
    R.ephemeris({**row, "object": "B"}, prop, lambda code: True)
    assert calls[5:] == ["ephemeris"]


def test_the_adam_core_timers_wrap_the_call_alone_after_the_warm_up():
    """The epoch and the observers are built before the timer; the warm-up precedes it."""
    import inspect

    for fn, kind, call in ((R.propagation, "propagation", "prop.propagate_orbits(orbit, times)"),
                           (R.ephemeris, "ephemeris", "prop.generate_ephemeris(orbit, observers)")):
        src = inspect.getsource(fn)
        assert src.count(f'warm_up.once("{kind}", lambda:') == 1, fn.__name__
        assert src.index("Timestamp.from_mjd") < src.index("warm_up.once(") < src.index("t0 = time.perf_counter()"), fn.__name__
        timed = src[src.index("t0 = time.perf_counter()"):]
        assert timed.count(call) == 1 and "Timestamp" not in timed.split("time_ms")[0], fn.__name__
