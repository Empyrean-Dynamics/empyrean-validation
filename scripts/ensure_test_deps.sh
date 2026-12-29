#!/usr/bin/env bash
# Install the declared test dependencies into the interpreter that will run a test suite.
#
#   scripts/ensure_test_deps.sh <python> [requirements-file]
#
# The file defaults to scripts/requirements-test.txt (pytest, pinned). EVERY place that runs pytest
# (the prep sunstate and build-dependent steps, python-tests.yml, `make test-runner`,
# `make test-channel-runner`, scripts/local-gate.sh) goes through this helper, so no environment gets
# its test tools any other way and the version is pinned in one file. Setup scripts install the tool,
# not its test runner; a venv made by `uv venv` carries no pip.
#
# Order: the interpreter has pytest at the pinned version and the file asks for nothing else ->
# nothing to do (no network, so a sealed job passes). Else `<py> -m pip install -r <file>` when the
# interpreter has pip (a setup-python interpreter or `python -m venv` venv: `uv pip --python` refuses
# a non-venv interpreter without --system), else `uv pip install --python <py> -r <file>` (a `uv venv`
# environment). An interpreter that can take neither is refused by name. Never skips, never falls
# back to another interpreter.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
py="${1:-}"
req="${2:-$here/requirements-test.txt}"
if [ -z "$py" ]; then
  echo "ensure_test_deps: usage: ensure_test_deps.sh <python> [requirements-file]" >&2
  exit 2
fi
if ! command -v "$py" >/dev/null 2>&1; then
  echo "ensure_test_deps: the interpreter '$py' does not exist or is not executable" >&2
  exit 1
fi
if [ ! -f "$req" ]; then
  echo "ensure_test_deps: the requirements file '$req' does not exist" >&2
  exit 1
fi

pin="$(sed -n 's/^pytest==\([^[:space:]#]*\).*/\1/p' "$here/requirements-test.txt")"
if [ -z "$pin" ]; then
  echo "ensure_test_deps: $here/requirements-test.txt pins no pytest==<version>" >&2
  exit 1
fi

have() {
  "$py" -c "import sys, pytest; sys.exit(0 if pytest.__version__ == '$pin' else 1)" 2>/dev/null
}

# Only pytest asked for, and it is there at the pin: nothing to fetch.
if [ "$(grep -cvE '^[[:space:]]*(#|$)' "$req")" = "1" ] && grep -qE '^-r +requirements-test.txt$|^pytest==' "$req" && have; then
  exit 0
fi

if "$py" -m pip --version >/dev/null 2>&1; then
  echo "ensure_test_deps: $py -m pip install -r $req"
  "$py" -m pip install --quiet -r "$req"
elif command -v uv >/dev/null 2>&1; then
  echo "ensure_test_deps: uv pip install --python $py -r $req"
  uv pip install --quiet --python "$py" -r "$req"
else
  echo "ensure_test_deps: $py has no pip and uv is not installed; cannot install $req into it" >&2
  exit 1
fi

if ! have; then
  echo "ensure_test_deps: pytest==$pin is still not importable in $py after the install" >&2
  exit 1
fi
