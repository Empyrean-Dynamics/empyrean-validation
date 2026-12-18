#!/usr/bin/env python3
"""Fail, naming each, unless every path given exists (engineering review E14).

`actions/upload-artifact` with several `path:` entries and `if-no-files-found: error` fails only when
NO file matches: an entry whose file was never written is skipped without a word, and the artifact
that downstream jobs trust is short by one. The workflow runs this before each multi-path upload with
the upload's own non-glob paths, so a missing file stops the job that should have written it.

    require_paths.py PATH [PATH ...]
"""

import pathlib
import sys


def main(argv=None):
    paths = list(sys.argv[1:] if argv is None else argv)
    if not paths:
        print("::error title=No paths::require_paths.py was given no path to check", file=sys.stderr)
        return 2
    missing = [p for p in paths if not pathlib.Path(p).is_file()]
    for p in missing:
        print(f"::error title=Artifact path missing::{p} was not written, so the artifact would be short by it", file=sys.stderr)
    if missing:
        return 1
    print(f"all {len(paths)} paths exist")
    return 0


if __name__ == "__main__":
    sys.exit(main())
