#!/usr/bin/env bash
# Build OpenOrb's Python module (pyoorb) from the pinned oorb checkout, PATCHED, into a private
# venv. The in-process runner (run_oorb.py) imports it; the CLI built by setup.sh stays beside it
# for the agreement check only.
#
# Stock pyoorb never sets asteroid_perturbers and hard-codes integration_step 5.0, while the CLI the
# suite specifies runs the BC430 asteroids on at step 1.0. The two-line change is applied to a COPY
# of the source by pyoorb_patch.py, which FAILS BY NAME when the source is not what the patch was
# written for. This script stops on that failure: there is no fallback to the stock module.
#
#   ./build_pyoorb.sh OORB_SRC PREFIX COMMIT
#     OORB_SRC  the pinned oorb checkout (build/oorb)
#     PREFIX    install prefix; the venv goes to PREFIX/venv, the patched copy of the source to
#               PREFIX/pyoorb-src
#     COMMIT    the pinned oorb commit (stamped into the module's version, with `.patched`)
#   OORB_PYTHON  the interpreter that makes the venv (default python3; 3.10 to 3.13)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OORB_SRC="${1:?usage: build_pyoorb.sh OORB_SRC PREFIX COMMIT}"
PREFIX="${2:?usage: build_pyoorb.sh OORB_SRC PREFIX COMMIT}"
COMMIT="${3:?usage: build_pyoorb.sh OORB_SRC PREFIX COMMIT}"
PY="${OORB_PYTHON:-python3}"

SRC_COPY="$PREFIX/pyoorb-src"
VENV="$PREFIX/venv"
F90="$SRC_COPY/python/pyoorb/pyoorb.f90"

rm -rf "$SRC_COPY"
mkdir -p "$SRC_COPY"
(cd "$OORB_SRC" && tar --exclude=.git --exclude=build --exclude=lib -cf - .) | tar -xf - -C "$SRC_COPY"

echo "Patching pyoorb.f90 (asteroid perturbers on, integration step 1.0)..."
if ! python3 "$SCRIPT_DIR/pyoorb_patch.py" "$F90"; then
    echo "ERROR: the pyoorb build-time patch did not apply; stock pyoorb is NOT used (it integrates a" >&2
    echo "       different force model than the suite specifies). Re-read the pinned OpenOrb source" >&2
    echo "       and runners/oorb/pyoorb_patch.py." >&2
    exit 1
fi

echo "Building the pyoorb venv ($PY)..."
rm -rf "$VENV"
"$PY" -m venv "$VENV"
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/python" -m pip install --quiet numpy scikit-build-core "setuptools_scm[simple]" cmake ninja pybind11
SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0+${COMMIT:0:7}.patched" \
    "$VENV/bin/python" -m pip install --quiet --no-build-isolation "$SRC_COPY"

"$VENV/bin/python" -c "import pyoorb; print('pyoorb imported from', pyoorb.__file__)"
printf '%s\n' "$COMMIT" > "$PREFIX/PYOORB_COMMIT"
echo "pyoorb built (patched) at $PREFIX/venv"
