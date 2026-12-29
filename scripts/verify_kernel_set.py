#!/usr/bin/env python3
"""Verify a kernel directory against the registered dataset's manifest, by hash.

The engine-data action restored the kernel cache and checked only that the engine's required
files were present and non-empty (review E9): a truncated or substituted file passed. The
registered dataset (gs://empyrean-data/datasets/<slug>/MANIFEST.json) names every file with its
size and sha256 and carries a tree hash over them. prep, the one writer, fetches that manifest
and checks the synced directory against it (`verify`, after the sync); it is saved in its own
cache beside the kernels (never inside the directory, which stays the registered set and
nothing else), and every job that runs the engine verifies the restored directory against it
before the engine starts.

    verify_kernel_set.py verify --manifest MANIFEST.json --data DIR

Refused by name: a manifest whose tree hash does not match its own entries; a file the manifest
names that is absent, of another size, or of another sha256. Files in DIR the manifest does not
name are not checked (the directory may hold nothing else, but the check is on the registered
bytes).
"""

import argparse
import hashlib
import json
import pathlib
import sys

CHUNK = 1 << 20


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(entries):
    """sha256 over `name\\0sha256\\n` lines sorted by name: the rule empyrean-data.py writes."""
    h = hashlib.sha256()
    for e in sorted(entries, key=lambda e: e["name"]):
        h.update(f"{e['name']}\0{e['sha256']}\n".encode())
    return h.hexdigest()


def verify(manifest_path, data_dir):
    """Return the list of problems (empty = every named file is the registered bytes)."""
    mp = pathlib.Path(manifest_path)
    if not mp.is_file():
        return [f"the dataset manifest {mp} is absent: the kernel cache cannot be verified against the registered hashes"]
    try:
        man = json.loads(mp.read_text())
        files = man["files"]
        declared = man["tree_hash"]
    except (ValueError, KeyError, TypeError) as e:
        return [f"the dataset manifest {mp} is not a manifest: {e!r}"]
    problems = []
    if tree_hash(files) != declared:
        problems.append(f"{mp}: tree_hash does not match its own entries")
    for f in sorted(files, key=lambda f: f["name"]):
        p = pathlib.Path(data_dir) / f["name"]
        if not p.is_file():
            problems.append(f"{f['name']}: named by the manifest, absent from {data_dir}")
            continue
        if p.stat().st_size != f["size"]:
            problems.append(f"{f['name']}: {p.stat().st_size} bytes, the manifest says {f['size']}")
            continue
        if sha256_file(p) != f["sha256"]:
            problems.append(f"{f['name']}: sha256 differs from the manifest's {f['sha256'][:12]}")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--manifest", required=True)
    v.add_argument("--data", required=True)
    a = ap.parse_args(argv)
    problems = verify(a.manifest, a.data)
    if problems:
        for p in problems:
            print(f"::error title=Kernel set differs from the registered dataset::{p}", file=sys.stderr)
        return 1
    n = len(json.loads(pathlib.Path(a.manifest).read_text())["files"])
    print(f"kernel set verified against the dataset manifest: {n} files, sha256 and size")
    return 0


if __name__ == "__main__":
    sys.exit(main())
