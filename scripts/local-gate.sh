#!/usr/bin/env bash
# The local gate: runs the commands the hosted jobs run, in the environments the hosted jobs build.
#
#   EMPYREAN_DATA_DIR=<registered kernel set> scripts/local-gate.sh [--tools "kete grss ..."]
#       [--channels "python c cli"] [--skip-cargo] [--skip-python] [--with-build]
#
# What each part is the local twin of (every pytest run goes through `make ensure-test-deps`, the one
# helper; no part uses a shared or pre-made scratch venv):
#   python-tests.yml  a FRESH `python -m venv` interpreter + scripts/requirements-python-tests.txt; the
#                     runner-conversion lint, scripts/tests (-m "not needs_build") and the tool-free runner
#                     suites, every skip checked by scripts/check_skips.py
#   prep sunstate     a fresh venv + DE440_BSP from the kernel set; a skip fails
#   rust.yml / prep   `cargo test` and `cargo test --features kernel-tests`, harness and runners/rust
#   external legs     `make setup-<tool>` (the tool's own setup.sh builds its own venv when absent), then
#                     `make test-runner TOOL=<tool>` in THAT venv
#   channel legs      `make test-channel-runner CHANNEL=<c>` in the wheel venv, when it is built
#   prep needs_build  (--with-build) `make build`, then scripts/tests -m needs_build
# Offline: EMPYREAN_OFFLINE=1 is exported. Logs: $GATE_LOG_DIR (default a fresh mktemp dir).
# Hosted commands this cannot run here are printed at the end as NOT RUN with the reason.
set -uo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
tools="kete grss jorbit layup adam-core assist findorb oorb orbfit"
channels="python c cli"
do_cargo=1; do_python=1; with_build=0
while [ $# -gt 0 ]; do
  case "$1" in
    --tools) tools="$2"; shift 2 ;;
    --channels) channels="$2"; shift 2 ;;
    --skip-cargo) do_cargo=0; shift ;;
    --skip-python) do_python=0; shift ;;
    --with-build) with_build=1; shift ;;
    *) echo "local-gate: unknown argument $1" >&2; exit 2 ;;
  esac
done
: "${EMPYREAN_DATA_DIR:?local-gate: set EMPYREAN_DATA_DIR to the registered kernel set}"
export EMPYREAN_OFFLINE=1 CARGO_INCREMENTAL=0 DATA_DIR="$EMPYREAN_DATA_DIR"
logs="${GATE_LOG_DIR:-$(mktemp -d)}"; mkdir -p "$logs"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
results=(); notrun=()

leg() { # leg <name> <command...>: run, log, record the exit status
  local name="$1"; shift
  "$@" >"$logs/$name.log" 2>&1; local rc=$?
  results+=("$name exit=$rc  $(grep -E '[0-9]+ (passed|failed)|test result' "$logs/$name.log" | tail -1)")
}

fresh_venv() { # fresh_venv <dir> <requirements>: a new venv with the declared test dependencies
  python3 -m venv "$1" && make -s ensure-test-deps PY="$1/bin/python" TEST_REQ="$2" >/dev/null
}

if [ "$do_python" = 1 ]; then
  py="$tmp/python-tests"
  fresh_venv "$py" "$root/scripts/requirements-python-tests.txt" || { echo "local-gate: venv failed"; exit 1; }
  leg conversion-lint "$py/bin/python" scripts/lint_runner_conversions.py
  leg scripts-tests bash -c "set -o pipefail; '$py/bin/python' -m pytest -q -rs -m 'not needs_build' scripts/tests | '$py/bin/python' scripts/check_skips.py"
  for t in toolinputs orbfit oorb findorb sigmafill layup kete jorbit assist cli sunstate; do
    leg "runner-suite-$t" bash -c "set -o pipefail; '$py/bin/python' -m pytest -q -rs runners/$t/tests | '$py/bin/python' scripts/check_skips.py"
  done
  sun="$tmp/sunstate"; python3 -m venv "$sun" && make -s ensure-test-deps PY="$sun/bin/python" >/dev/null
  leg sunstate bash -c "out=\$(DE440_BSP='$EMPYREAN_DATA_DIR/de440.bsp' '$sun/bin/python' -m pytest -q -rs runners/sunstate/tests 2>&1); rc=\$?; echo \"\$out\" | tail -5; [ \$rc -eq 0 ] && ! echo \"\$out\" | grep -qE '[0-9]+ skipped'"
fi

if [ "$do_cargo" = 1 ]; then
  leg cargo-harness cargo test --verbose
  leg cargo-harness-kernel cargo test --features kernel-tests --verbose
  leg cargo-rust-runner bash -c "cd runners/rust && cargo test --verbose"
  leg cargo-rust-runner-kernel bash -c "cd runners/rust && cargo test --features kernel-tests --verbose"
fi

if [ "$with_build" = 1 ]; then
  leg make-build make build
  nb="$tmp/needs-build"; python3 -m venv "$nb" && make -s ensure-test-deps PY="$nb/bin/python" >/dev/null
  leg scripts-tests-needs-build "$nb/bin/python" -m pytest -q -rs -m needs_build scripts/tests
else
  notrun+=("prep needs_build scripts/tests: needs \`make build\` (the engine, the sibling empyrean checkout); pass --with-build")
fi

for t in $tools; do
  leg "setup-$t" make "setup-$t"
  leg "test-runner-$t" make test-runner TOOL="$t"
done

wheel_py="$(make -pn 2>/dev/null | sed -n 's/^WHEEL_PY := //p' | head -1)"
for c in $channels; do
  if [ -x "$wheel_py" ]; then
    leg "test-channel-runner-$c" make test-channel-runner CHANNEL="$c"
  else
    notrun+=("test-channel-runner CHANNEL=$c: the wheel venv $wheel_py is not built (make build-wheel needs the sibling empyrean checkout)")
  fi
done

echo "── local gate: exit statuses (logs in $logs) ──"
fail=0
for r in "${results[@]}"; do echo "  $r"; case "$r" in *"exit=0"*) ;; *) fail=1 ;; esac; done
for n in "${notrun[@]}"; do echo "  NOT RUN: $n"; done
exit $fail
