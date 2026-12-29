"""Test markers for scripts/tests.

``needs_build``: the test reads something only a build produces (the harness binary, the rust
runner the Makefile's reference rules name, the engine crate in cargo's registry). python-tests.yml
(no build) runs ``-m "not needs_build"``; validation.yml's prep, which builds, runs ``-m needs_build``
and a skip there fails the step. A needs_build test never skips: missing build output fails by name.
"""


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "needs_build: needs a build product; runs in validation prep, not python-tests",
    )
