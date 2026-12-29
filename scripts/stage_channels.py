#!/usr/bin/env python3
"""Stage the leg artifacts into results/ by the EXACT names the job matrices imply.

reduce used to download `pattern: channel*` with `merge-multiple: true`, which flattens every
matching artifact into one directory: the LAST writer of a file name won, silently. An external
tool's leg runs upstream code, so a compromised tool could upload an artifact named `channel-x`
holding `validation_rust_propeph.json` (or a leg file of another tool) and have its rows read as
someone else's (review E9). Now each artifact is downloaded into its own directory and this script
checks, by name:

  - every artifact present is one the matrices imply (anything else is refused: UNEXPECTED artifact);
  - every artifact of an empyrean channel leg (light or heavy) is present (a missing one is refused);
    a missing EXTERNAL leg is allowed and listed, because comparator isolation lets a dead tool
    leave its channel out of the report, loudly (`concat-external` writes the `.absent` note);
  - every file in an artifact is one that artifact's leg writes (anything else: UNEXPECTED file);
  - no file name arrives twice across artifacts (COLLISION), and none already sits in the
    destination (it would be overwritten).

Usage:
    stage_channels.py --downloaded DIR --dest DIR \\
        --leg-matrix JSON --external-legs JSON --heavy-legs JSON

The three matrices are the job outputs: [{"channel","leg"}], [{"tool","leg","timeout"}] and
[{"channel","leg"}] (the heavy list is `[]` when nothing is heavy).
"""

import argparse
import json
import pathlib
import shutil
import sys


class Refusal(Exception):
    pass


def expected_artifacts(leg_matrix, external_legs, heavy_legs):
    """name -> (required, allowed file names)."""
    out = {}

    def add(name, required, files):
        if name in out:
            raise Refusal(f"the matrices imply the artifact name {name!r} twice")
        out[name] = (required, set(files))

    for e in leg_matrix:
        ch, leg = e["channel"], e["leg"]
        add(f"channel-{ch}-{leg}", True, [f"validation_{ch}.leg{leg}.json"])
    for e in heavy_legs:
        ch, leg = e["channel"], e["leg"]
        add(f"channel-heavy-{ch}-{leg}", True, [f"validation_{ch}_heavy.leg{leg}.json"])
    for e in external_legs:
        t, leg = e["tool"], e["leg"]
        add(f"channel-{t}-{leg}", False, [f"validation_{t}.leg{leg}.json", f"validation_{t}_radar.leg{leg}.json"])
    return out


def stage(downloaded, dest, expected):
    downloaded, dest = pathlib.Path(downloaded), pathlib.Path(dest)
    present = sorted(p.name for p in downloaded.iterdir() if p.is_dir()) if downloaded.is_dir() else []
    loose = sorted(p.name for p in downloaded.iterdir() if not p.is_dir()) if downloaded.is_dir() else []
    problems = []
    for f in loose:
        problems.append(f"UNEXPECTED file {f!r} sits outside any artifact directory")
    for name in present:
        if name not in expected:
            problems.append(f"UNEXPECTED artifact {name!r}: no leg of this run's matrices uploads it")
    missing_ext = []
    for name, (required, _) in sorted(expected.items()):
        if name not in present:
            if required:
                problems.append(f"MISSING artifact {name!r}: an empyrean channel leg must have uploaded it")
            else:
                missing_ext.append(name)
    seen = {}
    moves = []
    for name in present:
        if name not in expected:
            continue
        allowed = expected[name][1]
        for f in sorted(p for p in (downloaded / name).rglob("*") if p.is_file()):
            rel = f.relative_to(downloaded / name)
            if str(rel) not in allowed:
                problems.append(f"UNEXPECTED file {str(rel)!r} in artifact {name!r}: the leg writes only {sorted(allowed)}")
                continue
            if rel.name in seen:
                problems.append(f"COLLISION: {rel.name!r} is in both {seen[rel.name]!r} and {name!r}")
                continue
            if (dest / rel.name).exists():
                problems.append(f"COLLISION: {rel.name!r} from {name!r} would overwrite a file already in {dest}")
                continue
            seen[rel.name] = name
            moves.append((f, dest / rel.name))
    if problems:
        raise Refusal("\n".join(problems))
    dest.mkdir(parents=True, exist_ok=True)
    for src, dst in moves:
        shutil.copyfile(src, dst)
    return missing_ext, len(moves)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--downloaded", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--leg-matrix", required=True, help="JSON text")
    ap.add_argument("--external-legs", required=True, help="JSON text")
    ap.add_argument("--heavy-legs", default="[]", help="JSON text")
    a = ap.parse_args(argv)
    try:
        exp = expected_artifacts(json.loads(a.leg_matrix), json.loads(a.external_legs), json.loads(a.heavy_legs or "[]"))
        missing_ext, n = stage(a.downloaded, a.dest, exp)
    except (Refusal, KeyError, ValueError) as e:
        print(f"::error title=Channel artifacts refused::{e}", file=sys.stderr)
        for line in str(e).splitlines():
            print(f"  {line}", file=sys.stderr)
        return 1
    for name in missing_ext:
        print(f"::warning title=External leg absent::{name} was not uploaded; its tool's channel is absent or incomplete (named by concat-external)")
    print(f"staged {n} file(s) from {len(exp) - len(missing_ext)} of {len(exp)} expected artifacts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
