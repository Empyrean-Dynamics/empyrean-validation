"""The one way this suite imports kete in-process.

kete loads its kernels once per process, when first imported, from its cache directory:
KETE_CACHE_DIR, else ~/.kete, downloading from NAIF whatever is missing there. A test that
imports kete itself therefore reads whatever the developer's ~/.kete happens to hold, and
passes on that machine, while the hosted kete leg (an empty home, sealed from NAIF) fails
inside kete's downloader. That is what hosted run 3 found on 2026-12-18: five tests that had
passed locally only because ~/.kete held kete's kernels.

So every in-process use of kete goes through the `kete` fixture, which imports it as the runner
does: `run_kete._load_kete` stages the registered kete folder (KETE_DATA_DIR) into a private
cache first, and refuses a kete imported before that. Without KETE_DATA_DIR the fixture skips by
name, as the tool-free suite expects; in the kete leg a skip fails the leg (`make test-runner`).
`test_kete_cache.py` fails on any test file that imports kete another way.
"""

import importlib.util
import os
import pathlib

import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def kete(tmp_path_factory):
    data = os.environ.get("KETE_DATA_DIR")
    if not data:
        pytest.skip("set KETE_DATA_DIR to the kete folder (kete venv)")
    # A runner module of its own, so the per-file `runner` fixtures keep their unloaded kete.
    spec = importlib.util.spec_from_file_location("run_kete_session", HERE / "run_kete.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.KETE_CACHE_DIR = tmp_path_factory.mktemp("kete-cache")
    mod._load_kete(pathlib.Path(data))
    return mod.kete
