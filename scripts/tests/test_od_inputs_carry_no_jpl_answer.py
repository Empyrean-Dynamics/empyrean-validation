"""No orbit-determination runner input carries JPL's answer (owner's rulings, 2026-12-17).

A tool fits from the observations: no JPL orbit or catalog state as its start, no JPL non-grav
VALUES held fixed (term NAMES to estimate are allowed). Two tools are given an orbit to
start from: GRSS (no IOD at all) and OrbFit (`neofit2.x` refits a prior orbit; the image's own
starting program led to a fit for 20 of 46 objects against 36 from the offset), and the engine 0.11.0 wrapper exposes no way to get the IOD state empyrean's own fit starts from
(`Context::determine` runs IOD and differential correction in one call). They are started from an
IOD-sized random offset of JPL's orbit instead (`src/od_start.rs`): the size is kete's measured IOD
distance from JPL (`fixtures/od-start-scale.json`), the direction a seeded draw on JPL's covariance.
The test pins that neither runner seeds its fit from JPL's state, that both take the drawn start
through `od_start_input` (which refuses a start equal to JPL's), that the contract declares them
as needing help to start, and that no tool declares a JPL start.
"""

import ast
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
FORBIDDEN = re.compile(r"ic_pos_au|ic_vel_au_d|ic_a[123]\b|ic_g_|ic_non_grav_dt|tool_inputs|_seed_state|helio")


def function_source(path, name):
    text = (ROOT / path).read_text()
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    raise AssertionError(f"{path}: no function {name}")


# (file, the function that runs the fit)
CLEAN = [
    ("runners/kete/run_kete.py", "_od_with_kete"),
    ("runners/layup/run_layup.py", "_fit_one"),
    ("runners/findorb/run_findorb.py", "run_findorb"),
]
# The two tools that are given an orbit to start from: file, the function that makes the seed,
# the token that proves the drawn start is the seed, and the token that must NOT be the seed.
NEEDS_HELP = [
    ("runners/orbfit/run_orbfit.py", "process_od_row", 'write_eq0_seed(desig, start_in["pos"], start_in["vel"]',
     'write_eq0_seed(desig, inp["pos"], inp["vel"]'),
    ("runners/grss/run_grss.py", "fit_object", "_seed_state(ctx, start_row, t_fit)",
     "_seed_state(ctx, ic_row, t_fit)"),
]


def test_the_od_functions_of_the_unblocked_tools_touch_no_jpl_state_or_value():
    for path, fn in CLEAN:
        src = function_source(path, fn)
        # find_orb's one function also runs the propagation arm's ephemeris stage, which reads
        # nothing of JPL either; the scan is the same for all three.
        hit = FORBIDDEN.search(src)
        assert hit is None, f"{path}:{fn} carries `{hit.group(0)}`"


def test_the_adam_core_rust_od_and_layup_fit_one_carry_none_either():
    for path in ("runners/adam-core-rust/src/od.rs", "runners/layup/fit_one.py"):
        text = (ROOT / path).read_text()
        hit = FORBIDDEN.search(text)
        assert hit is None, f"{path} carries `{hit.group(0)}`"
    # layup's optional guess is never set by the runner that is scored.
    assert "--guess" not in (ROOT / "runners/layup/run_layup.py").read_text()


def test_grss_and_orbfit_seed_their_fit_from_the_drawn_start_and_never_from_jpls_state():
    for path, fn, drawn, jpl in NEEDS_HELP:
        src = function_source(path, fn)
        assert drawn in src, f"{path}:{fn} no longer seeds from the drawn start"
        assert jpl not in src, f"{path}:{fn} seeds the fit from JPL's state"
        assert "od_start_input" in src or "_od_start_row" in src, f"{path}:{fn} skips the start check"
    # The helper both runners call refuses a start that is JPL's orbit, by name.
    helper = function_source("runners/toolinputs/tool_inputs.py", "od_start_input")
    assert "MIN_OD_START_OFFSET_KM" in helper and "JPL's orbit" in helper and "OdStartError" in helper
    grss = function_source("runners/grss/run_grss.py", "_od_start_row")
    assert "od_start_input" in grss and "ic_row" in grss


def test_the_contract_declares_grss_and_orbfit_as_needing_help_and_no_tool_a_jpl_start():
    rs = (ROOT / "src/adapter.rs").read_text()
    for tool in ("orbfit", "grss"):
        i = rs.index(f'id: "{tool}"')
        j = rs.index("od_setup:", i)
        assert "OdStart::IodSizedOffset" in rs[j : j + 200], tool
    for tool in ("findorb", "layup", "adam-core-rust", "kete"):
        i = rs.index(f'id: "{tool}"')
        j = rs.index("od_setup:", i)
        assert "OdStart::OwnIod" in rs[j : j + 200], tool
        assert "HoldsJplValues" not in rs[j : j + 200], tool
    # No `od_setup` declares `JplState`: it is a refused value, never a setup.
    for m in re.finditer(r"od_setup: Some\(OdSetup \{\s*start: (OdStart::\w+)", rs):
        assert m.group(1) != "OdStart::JplState", "a tool is declared as started from JPL's orbit"


def test_the_sealed_scale_gives_every_start_an_offset_that_is_not_jpls_orbit():
    scale = json.loads((ROOT / "fixtures/od-start-scale.json").read_text())
    measured = [o for o in scale["objects"].values() if o["status"] == "measured"]
    assert measured, "the scale fixture has no measured object"
    for name, o in scale["objects"].items():
        if o["status"] == "measured":
            assert o["position_offset_km"] > 1e-3, f"{name}: a zero IOD offset would be JPL's orbit"
        else:
            assert o.get("failure"), f"{name}: a failed entry states its failure"
