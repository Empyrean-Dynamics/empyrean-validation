"""The runner conversion lint fails on each planted violation and allows only its listed exceptions."""

import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("lint", ROOT / "scripts" / "lint_runner_conversions.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)

PLANTED = {
    "obliquity": "OBL = math.radians(84381.448 / 3600)",
    "tdb_series": "d = 0.001657 * math.sin(g)",
    "rotation": "def rotate_to_equatorial(v):",
    "astropy_scale": 't = Time(x, scale="utc").tdb',
    "unit_factor": "km = d * 149_597_870.7",
    "reference_diff": 'row["kete_vs_horizons_km"] = norm(a - b)',
}


def rules(text, path="runners/x/run.py"):
    return {f[1] for f in L.scan_text(text, path)}


def test_each_planted_violation_is_found_by_its_rule():
    for rule, text in PLANTED.items():
        assert rule in rules(text), (rule, text)


def test_a_clean_runner_line_and_a_none_field_and_a_comment_pass():
    for text in ('out["kete_native"] = native', 'emp_vs_horizons_km: None,', "# 84381.448 is the obliquity",
                 "timestamp = datetime.now(timezone.utc).isoformat()"):
        assert not L.scan_text(text, "runners/x/run.py"), text


def test_the_engine_query_rule_applies_to_the_mint_path_only():
    q = "h = empyrean.query_horizons(cmd, epoch)"
    assert "engine_query" in rules(q, "scripts/inputs.py")
    assert "engine_query" in rules(q, ".github/workflows/mint-inputs.yml")
    assert "engine_query" not in rules(q, "runners/x/run.py")


def test_only_the_listed_exceptions_are_allowed_and_each_has_a_reason():
    assert L.allowed("runners/sunstate/de440_sun.py", "obliquity")
    assert not L.allowed("runners/oorb/run_oorb.py", "obliquity")
    assert not L.allowed("runners/sunstate2/x.py", "obliquity")
    for suffix, rule, reason in L.ALLOW:
        assert len(reason) > 20, suffix


def test_tests_are_not_scanned_and_planted_files_are_found(tmp_path):
    (tmp_path / "runners" / "a").mkdir(parents=True)
    (tmp_path / "runners" / "a" / "tests").mkdir()
    (tmp_path / "runners" / "a" / "run.py").write_text("x = 84381.448\n")
    (tmp_path / "runners" / "a" / "tests" / "test_a.py").write_text("x = 84381.448\n")
    found = L.lint_tree(tmp_path)
    assert [f[0] for f in found] == ["runners/a/run.py"] and found[0][1] == "obliquity"
    (tmp_path / "runners" / "a" / "run.py").write_text("x = native\n")
    assert L.lint_tree(tmp_path) == []


def test_the_mint_client_is_scanned_for_engine_queries_and_only_those():
    assert "scripts/horizons_mint.py" in L.MINT_PATHS
    # An engine query in the mint client is a finding; its own TT-TDB arithmetic is not.
    hits = L.scan_text("x = empyrean.query_horizons(a)\\n", "scripts/horizons_mint.py")
    assert any(h[1] == "engine_query" for h in hits), hits
    assert L.scan_text("tt = a / Decimal(86400)\\n", "scripts/horizons_mint.py") == []
    # And a runner file with the same arithmetic is still a finding.
    assert L.scan_text("tt = a / 86400\\n", "runners/x/run.py")
