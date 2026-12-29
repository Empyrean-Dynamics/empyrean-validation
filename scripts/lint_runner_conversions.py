#!/usr/bin/env python3
"""Runner conversion lint: a runner passes inputs through and writes native, labelled results.

The validation contract (CONTRACT.md) puts every conversion and every comparison in the harness,
done by empyrean. This lint fails the build when a runner, or the mint path, does either itself.
It scans the Python and Rust sources under `runners/` (tests excluded, except where a rule says
otherwise) and `scripts/inputs.py` plus `.github/workflows/mint-inputs.yml` for:

  obliquity          J2000 obliquity constants (84381.448, 23.4392...)
  tdb_series         TT/TDB series terms (0.001657, 0.000014, 357.53, 0.98560028)
  rotation           rotation helpers or matrices (a function or name that rotates a frame)
  astropy_scale      astropy `Time` scale conversions (.tdb, .tt, .utc, .rescale) and `SkyCoord` transforms
  unit_factor        au/km or day/second factors used to convert (AU_KM, 149597870, 86400, c in au/day)
  reference_diff     a computed difference against a reference (`*_vs_horizons*`, separation computations)
  engine_query       an empyrean query function in the mint path (query_horizons, query_sbdb, ...)

Every legitimate exception is in ALLOW below, with its reason. The list changes only with the
owner's approval (CONTRACT.md).

    lint_runner_conversions.py            # lint the tree; exit 1 on any finding
    lint_runner_conversions.py --text X   # lint one string (the tests plant violations this way)
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RULES: dict[str, re.Pattern[str]] = {
    "obliquity": re.compile(r"84381\.4|23\.4392|23\.439_?2|OBLIQ", re.I),
    "tdb_series": re.compile(r"0\.001_?657|0\.000_?014|357\.53|0\.985_?600_?28"),
    "rotation": re.compile(
        r"\b(def|fn)\s+\w*(rotate|rotation|ecl_to_eq|eq_to_ecl|icrf_to_ecliptic|ecliptic_to)\w*"
        r"|\brotation_matrix\b|\brot_x\b|\bRx\s*=",
        re.I,
    ),
    "astropy_scale": re.compile(
        r"\.rescale\(|\bTime\([^)]*scale\s*=|\.(tdb|tt)\b(?!\s*=)|(?<!timezone)\.utc\b(?!\s*[,)=])|SkyCoord"
        r"|\.transform_to\("
    ),
    "unit_factor": re.compile(
        r"AU_KM|_AU_KM|149_?597_?870|\b86_?400(\.0)?\b|C_AU_PER_DAY|_C_AU_PER_DAY|173\.1446"
    ),
    "reference_diff": re.compile(
        r"_vs_horizons\w*\"?\]?\s*=\s*(?!None\b)\S|_vs_horizons\w*:\s*Some\("
        r"|separation_arcsec\"?\]?\s*=\s*(?!None\b)\S|\bangular_sep\w*\("
        r"|ref_pos_au\b[^\n]*(\bnorm\b|\bdist\b|\bsqrt\b)|ref_ra_rad\b[^\n]*-",
    ),
    "engine_query": re.compile(r"\bquery_horizons\w*|\bquery_sbdb\w*|empyrean\.query"),
}

# Rules that apply to every scanned file vs only to the mint path.
MINT_ONLY = {"engine_query"}
MINT_PATHS = ("scripts/inputs.py", "scripts/horizons_mint.py", ".github/workflows/mint-inputs.yml")

# The mint client is independent of the engine by design, and its own TT-TDB (pyerfa) is the
# reference conversion, not a runner conversion: it is scanned for engine queries only.
MINT_CLIENT_FILES = ("scripts/horizons_mint.py",)

SKIP_PARTS = ("/tests/", "/.venv/", "/target/", "/build/", "/install/", "/__pycache__/", "/node_modules/")

# (path suffix, rule, reason). A finding in that file for that rule is allowed.
ALLOW: list[tuple[str, str, str]] = [
    (
        "runners/sunstate/de440_sun.py",
        "*",
        "the independent DE440 evaluation the known-answer tests check the engine against; "
        "no runner imports it (allowed only because it is a test reference)",
    ),
    (
        "runners/sunstate/README.md",
        "*",
        "documentation of the independent test reference",
    ),
    (
        "runners/findorb/radar_mpc80.py",
        "unit_factor",
        "formats radar astrometry into MPC 80-column records (a tool input format, not a frame or "
        "unit conversion of a state)",
    ),
    (
        "runners/jorbit/jorbit_input.py",
        "astropy_scale",
        "Time(value, scale='tdb') labels an empyrean-prepared TDB value; converts nothing",
    ),
    (
        "runners/layup/stage_data.py",
        "unit_factor",
        "stages observation files for layup; the 86400 is a timestamp field width, not a conversion",
    ),
]


def scan_text(text: str, path: str = "<text>") -> list[tuple[str, str, int, str]]:
    """Findings in one string: (path, rule, line number, line)."""
    mint = path.endswith(MINT_PATHS) or path == "<mint>"
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith(("#", "//", "///", "//!")):
            continue
        for rule, pat in RULES.items():
            if rule in MINT_ONLY and not mint:
                continue
            if path.endswith(MINT_CLIENT_FILES) and rule not in MINT_ONLY:
                continue
            if pat.search(line):
                out.append((path, rule, i, stripped[:120]))
    return out


def allowed(path: str, rule: str) -> bool:
    return any(path.endswith(suffix) and r in ("*", rule) for suffix, r, _ in ALLOW)


def lint_tree(root: Path = ROOT) -> list[tuple[str, str, int, str]]:
    files: list[Path] = []
    for ext in ("*.py", "*.rs", "*.sh"):
        files += list((root / "runners").rglob(ext))
    files += [root / p for p in MINT_PATHS if (root / p).exists()]
    findings = []
    for f in sorted(set(files)):
        rel = "/" + str(f.relative_to(root)).replace("\\", "/")
        if any(part in rel + "/" for part in SKIP_PARTS):
            continue
        rel = rel.lstrip("/")
        for path, rule, line, text in scan_text(f.read_text(errors="replace"), rel):
            if not allowed(path, rule):
                findings.append((path, rule, line, text))
    return findings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", help="lint this string instead of the tree")
    a = ap.parse_args(argv)
    findings = scan_text(a.text, "<mint>" if a.text and "query_" in a.text else "<text>") if a.text else lint_tree()
    for path, rule, line, text in findings:
        print(f"{path}:{line}: [{rule}] {text}")
    if findings:
        print(f"\n{len(findings)} runner conversion lint finding(s): runners pass inputs through and write native, labelled results (CONTRACT.md)")
        return 1
    print("runner conversion lint: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
