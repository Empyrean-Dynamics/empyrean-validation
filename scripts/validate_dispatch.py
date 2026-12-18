#!/usr/bin/env python3
"""Validate the workflow_dispatch inputs before any `make` or shell sees them.

Why this exists. Make imports every environment variable as a RECURSIVE variable, so a
`$(shell ...)` in `OBJECTS` or `HEAVY_MIN_S` runs the first time any rule expands it, and a `"`
in `OBJECTS` breaks out of `--only "$(OBJECTS)"`. prep and reduce hold `id-token: write`, so an
input is code with a token. The workflow therefore runs this script as the FIRST step after the
checkout of every job that runs make, with the inputs passed only through `env:` (never
interpolated into a `run:`), and a refusal names the input and the rule.

Subcommands:

    validate_dispatch.py inputs
        Check OBJECTS (exact membership in the catalog's names), HEAVY_MIN_S and
        EXTERNAL_LEG_TARGET_MIN (plain numbers), CHANNEL_LEGS and REFERENCE_LEGS (positive
        integers), EXTERNAL_TOOLS (known tools), TIER, and the supersede inputs.

    validate_dispatch.py supersede [--errata-out FILE]
        Decide the one-time supersede of a published per-release report: allowed only on
        refs/heads/main, from a workflow_dispatch, for the full catalog, for the version the
        runner manifest pins, with errata text. Writes `supersede=true|false`, `version=`
        and `date=` to $GITHUB_OUTPUT, `CORRECTION_DATE=` to $GITHUB_ENV, and the errata to
        FILE. Every other case is refused by name.

Every value is read from the environment (the workflow's `env:`), so the tests drive it with a
plain dict.
"""

import argparse
import datetime
import os
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
KNOWN_TOOLS = ("assist", "findorb", "oorb", "kete", "jorbit", "layup", "adam-core", "adam-core-rust", "orbfit", "grss")
TIERS = ("approximate", "basic", "standard")
NUMBER = re.compile(r"^[0-9]+(\.[0-9]+)?$")
COUNT = re.compile(r"^[1-9][0-9]{0,3}$")
VERSION = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$")
ERRATA_MAX = 2000


class Refusal(Exception):
    """A refused input: `name` is the stable refusal name the tests and the log carry."""

    def __init__(self, name, message):
        super().__init__(f"{name}: {message}")
        self.name = name


def catalog_names(catalog_rs):
    """The catalog's object names, read from src/catalog.rs: every `name: "..."` of the
    `&[ValidationObject]` tables, which sit between the first of them and RADAR_FIXTURE_OBJECTS."""
    text = pathlib.Path(catalog_rs).read_text()
    start = text.index("&[ValidationObject]")
    end = text.index("pub const RADAR_FIXTURE_OBJECTS")
    names = re.findall(r'^\s+name: "([^"]+)",$', text[start:end], flags=re.MULTILINE)
    if not names:
        raise Refusal("catalog_unreadable", f"no object names found in {catalog_rs}")
    return names


def pinned_version(cargo_toml):
    m = re.search(r'^empyrean = "=([^"]+)"', pathlib.Path(cargo_toml).read_text(), flags=re.MULTILINE)
    if not m:
        raise Refusal("pin_unreadable", f"no `empyrean = \"=x.y.z\"` pin in {cargo_toml}")
    return m.group(1)


def check_objects(value, names):
    if value == "":
        return
    for part in value.split(","):
        if part not in names:
            raise Refusal(
                "objects_not_in_catalog",
                f"{part!r} is not a catalog object name; the input must be an exact, comma-separated "
                f"list of names with no spaces around the commas (e.g. 'Apophis,2024 YR4')",
            )


def check_number(name, value):
    if value != "" and not NUMBER.match(value):
        raise Refusal(f"{name.lower()}_not_a_number", f"{name} must be a plain non-negative number, got {value!r}")


def check_count(name, value):
    if value != "" and not COUNT.match(value):
        raise Refusal(f"{name.lower()}_not_a_count", f"{name} must be a positive integer, got {value!r}")


def check_tools(value):
    if value == "":
        return
    for t in value.split(","):
        if t not in KNOWN_TOOLS:
            raise Refusal("external_tools_unknown", f"{t!r} is not an external tool of the suite ({', '.join(KNOWN_TOOLS)})")


def check_inputs(env, names, version):
    check_objects(env.get("OBJECTS", ""), names)
    check_number("HEAVY_MIN_S", env.get("HEAVY_MIN_S", ""))
    check_number("EXTERNAL_LEG_TARGET_MIN", env.get("EXTERNAL_LEG_TARGET_MIN", ""))
    check_count("CHANNEL_LEGS", env.get("CHANNEL_LEGS", ""))
    check_count("REFERENCE_LEGS", env.get("REFERENCE_LEGS", ""))
    check_tools(env.get("EXTERNAL_TOOLS", ""))
    tier = env.get("TIER", "")
    if tier != "" and tier not in TIERS:
        raise Refusal("tier_unknown", f"TIER must be one of {', '.join(TIERS)}, got {tier!r}")
    # The supersede inputs are checked in the same first step, so a malformed one stops the run
    # before any job starts; `decide_supersede` applies the publication rules in reduce.
    sup = env.get("SUPERSEDE_RELEASE", "")
    if sup != "" and not VERSION.match(sup):
        raise Refusal("supersede_version_malformed", f"supersede_release must be an exact version like {version}, got {sup!r}")


def decide_supersede(env, version, today=None):
    """Return (supersede, date). Raise Refusal for every case the owner's ruling excludes."""
    sup = env.get("SUPERSEDE_RELEASE", "")
    errata = env.get("ERRATA", "")
    if sup == "":
        if errata != "":
            raise Refusal("errata_without_supersede", "errata was given without supersede_release; it would be silently dropped")
        return False, None
    if not VERSION.match(sup):
        raise Refusal("supersede_version_malformed", f"supersede_release must be an exact version like {version}, got {sup!r}")
    if env.get("GITHUB_EVENT_NAME", "") != "workflow_dispatch":
        raise Refusal("supersede_not_dispatched", "a supersede is owner-dispatched: only a workflow_dispatch may carry one")
    if env.get("GITHUB_REF", "") != "refs/heads/main":
        raise Refusal("supersede_not_on_main", f"a supersede runs on refs/heads/main only, not {env.get('GITHUB_REF', '')!r}")
    if env.get("OBJECTS", "") != "":
        raise Refusal("supersede_on_a_subset", "a supersede replaces the validation of record, which is the full catalog; objects must be empty")
    if env.get("PUBLISH", "") != "true":
        raise Refusal("supersede_gate_closed", "the publish gate did not pass, so nothing may be superseded")
    if sup != version:
        raise Refusal(
            "supersede_version_not_pinned",
            f"supersede_release {sup!r} is not the empyrean version runners/rust/Cargo.toml pins ({version!r}); a version the owner did not name is refused",
        )
    if errata.strip() == "":
        raise Refusal("supersede_without_errata", "a supersede carries the errata on the page; errata is empty")
    if len(errata) > ERRATA_MAX:
        raise Refusal("errata_too_long", f"errata is {len(errata)} characters; the limit is {ERRATA_MAX}")
    if any(ord(c) < 32 and c not in "\n\t" for c in errata):
        raise Refusal("errata_control_characters", "errata holds a control character")
    date = (today or datetime.datetime.now(datetime.UTC).date()).isoformat()
    return True, date


def main(argv=None, env=None):
    env = dict(os.environ if env is None else env)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", default=str(ROOT / "src" / "catalog.rs"))
    ap.add_argument("--cargo", default=str(ROOT / "runners" / "rust" / "Cargo.toml"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inputs")
    ps = sub.add_parser("supersede")
    ps.add_argument("--errata-out", default=None)
    args = ap.parse_args(argv)
    try:
        version = pinned_version(args.cargo)
        if args.cmd == "inputs":
            check_inputs(env, catalog_names(args.catalog), version)
            print("dispatch inputs valid")
            return 0
        supersede, date = decide_supersede(env, version)
        out = env.get("GITHUB_OUTPUT")
        lines = [f"supersede={'true' if supersede else 'false'}", f"version={version}", f"date={date or ''}"]
        if out:
            with open(out, "a") as f:
                f.write("\n".join(lines) + "\n")
        else:
            print("\n".join(lines))
        if supersede:
            genv = env.get("GITHUB_ENV")
            if genv:
                with open(genv, "a") as f:
                    f.write(f"CORRECTION_DATE={date}\n")
            if args.errata_out:
                pathlib.Path(args.errata_out).write_text(env["ERRATA"].strip() + "\n")
            print(f"supersede of v{version} dated {date}")
        else:
            print("no supersede requested")
        return 0
    except Refusal as r:
        print(f"::error title={r.name}::{r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
