#!/usr/bin/env python3
"""Fail on any pytest skip that CONTRACT.md does not name (engineering review E14).

python-tests.yml runs the tool-free suites with `-rs`, which prints every skip and fails nothing. A
suite that starts skipping everything (a renamed import, a missing fixture) then stays green. This reads
the `-rs` summary on stdin and fails, by name, on every `SKIPPED [n] path:line: reason` whose path and
reason CONTRACT.md's "Named skip-conditional tests" section does not list. Each named skip runs
un-skipped in the job that has what it needs (its tool's leg, or prep with the kernel set).

    python3 -m pytest -q -rs runners/kete/tests | python3 scripts/check_skips.py

The section's entries are lines of the form

    - `runners/kete/tests/test_run_kete.py`: "set KETE_DATA_DIR" (runs in the kete leg)

A reason matches when it contains the quoted text.
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
HEADING = "## Named skip-conditional tests"
SKIP = re.compile(r"^SKIPPED \[(\d+)\] (\S+?):(\d+): (.*)$")


def named_skips(contract_text):
    """[(path, reason text)] from the CONTRACT.md section; empty is an error (the list is the rule)."""
    if HEADING not in contract_text:
        raise SystemExit(f"CONTRACT.md has no '{HEADING}' section")
    body = contract_text.split(HEADING, 1)[1]
    body = re.split(r"^## ", body, maxsplit=1, flags=re.MULTILINE)[0]
    out = [(m.group(1), m.group(2)) for m in re.finditer(r'^- `([^`]+)`: "([^"]+)"', body, flags=re.MULTILINE)]
    if not out:
        raise SystemExit(f"the '{HEADING}' section of CONTRACT.md lists no skip")
    return out


def unnamed(pytest_output, named):
    bad = []
    for line in pytest_output.splitlines():
        m = SKIP.match(line.strip())
        if not m:
            continue
        n, path, lineno, reason = m.groups()
        if not any(path == p and why in reason for p, why in named):
            bad.append(f"{path}:{lineno}: {reason} ({n} test(s))")
    return bad


def main(argv=None):
    contract = ROOT / "CONTRACT.md"
    named = named_skips(contract.read_text())
    out = sys.stdin.read()
    sys.stdout.write(out)
    bad = unnamed(out, named)
    for b in bad:
        print(f"::error title=Unnamed skip::{b}: not on CONTRACT.md's named skip-conditional list", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
