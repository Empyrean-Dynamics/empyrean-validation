#!/usr/bin/env bash
# The LOCAL mint (`make mint-inputs`): the manual workflow's pull and conversion, written to a
# local folder for development. It can never upload.
#
#   scripts/mint_local.sh OUT_DIR [OBJECTS]
#
# OUT_DIR gets tree/ (the snapshot-shaped tree: sbdb/, horizons/, psv/, psv-radar/, and a
# MANIFEST.json that names itself local), shards/, mpc/ and canary/. OBJECTS is the workflow's
# comma list of catalog names (empty = the whole catalog; a subset is a partial tree, named so in
# its manifest). It reaches JPL and the MPC from this machine: run it deliberately.
#
# Why it cannot upload:
#   * the pull and the conversion are scripts/mint_steps.sh, the file the workflow sources; that
#     file has no upload, pin, manifest or cloud call in it;
#   * this script calls `inputs.py merge`, `manifest` and `summary` (local files only) and never
#     `inputs.py upload` or `pin`, never gcloud or gsutil, and names no bucket;
#   * the upload exists only in the workflow's assemble job, behind the CI identity
#     (workload-identity, impersonating empyrean-ci from GitHub); a laptop has none;
#   * this script refuses to run inside GitHub Actions, so the workflow cannot reach it.
# scripts/tests/test_mint_local_never_uploads.py fails if any of that stops being true.
#
# Snapshots of record come only from the manually dispatched `mint-inputs` workflow, which
# records its run in the manifest. This tree's manifest says `workflow_run: local`.
set -euo pipefail

if [ -n "${GITHUB_ACTIONS:-}" ]; then
  echo "ERROR: scripts/mint_local.sh is the developer's local mint; it does not run in GitHub Actions." >&2
  exit 1
fi
out="${1:-}"
objects="${2:-}"
if [ -z "$out" ]; then
  echo "usage: scripts/mint_local.sh OUT_DIR [OBJECTS]" >&2
  exit 2
fi
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
HARNESS="${MINT_HARNESS:-$root/target/release/empyrean-validation}"
if [ ! -x "$HARNESS" ]; then
  echo "ERROR: the harness binary $HARNESS is not built (make build-empyrean-validation)." >&2
  exit 1
fi
export MINT_HARNESS="$HARNESS"
# shellcheck source=scripts/mint_steps.sh
. "$root/scripts/mint_steps.sh"

if [ -e "$out" ] && [ -n "$(ls -A "$out" 2>/dev/null)" ]; then
  echo "ERROR: $out is not empty; a local mint never overwrites (pick a new folder or remove it)." >&2
  exit 1
fi
mkdir -p "$out/shards" "$out/mpc" "$out/canary" "$out/tmp"
out="$(cd "$out" && pwd)"

only=()
if [ -n "$objects" ]; then only=(--only "$objects"); fi
"$HARNESS" list-objects ${only[@]+"${only[@]}"} --format designations > "$out/designations.tsv"
"$HARNESS" list-objects ${only[@]+"${only[@]}"} --format json > "$out/objects.json"
test -s "$out/designations.tsv" || { echo "ERROR: no objects to mint." >&2; exit 1; }

# Per object: the workflow's mint leg, into its own shard (the workflow's shards, merged below).
python3 - "$out/objects.json" > "$out/object-list.tsv" <<'PY'
import json, sys
for o in json.load(open(sys.argv[1])):
    print(f"{o['slug']}\t{o['name']}")
PY
while IFS=$'\t' read -r slug name; do
  echo "== mint $name"
  shard="$out/shards/inputs-shard-$slug"
  mkdir -p "$shard"
  mint_sbdb "$name" "$shard"
  mint_horizons "$name" "$slug" "$shard" "$out/canary" "$out/tmp/$slug"
done < "$out/object-list.tsv"

# The MPC job: the whole observation history and the radar astrometry.
mint_mpc "$out/designations.tsv" "$out/mpc" 1

# The assemble job's local steps: merge, attach the PSVs, check them against the pull list.
python3 scripts/inputs.py merge --out "$out/tree" "$out"/shards/*
mkdir -p "$out/tree/psv" "$out/tree/psv-radar"
cp "$out/mpc/psv/"*.psv "$out/tree/psv/"
python3 scripts/mpc_mint.py check-tree --objects "$out/designations.tsv" --tree "$out/mpc"
if ls "$out/mpc/psv-radar/"*.psv >/dev/null 2>&1; then
  cp "$out/mpc/psv-radar/"*.psv "$out/tree/psv-radar/"
fi

OUT="$out" python3 - > "$out/provenance.json" <<'PY'
import json, os
mpc = json.load(open(os.path.join(os.environ["OUT"], "mpc", "mpc-report.json")))
print(json.dumps({
    "catalog_commit": "local",
    "distribution_version": "local",
    "workflow_run": "local",
    "endpoints": [
        "https://ssd-api.jpl.nasa.gov/sbdb.api",
        "https://ssd.jpl.nasa.gov/api/horizons.api",
        "https://ssd-api.jpl.nasa.gov/sb_radar.api",
        "https://data.minorplanetcenter.net/api/get-obs",
    ],
    "psv_source": f"mpc:{mpc['pulled_utc']}",
    "curation": {"psv": "none: the MPC's whole observation history; a local development mint, not a snapshot of record"},
    "mpc": mpc,
}, indent=2))
PY
partial=()
if [ -n "$objects" ]; then partial=(--partial); fi
python3 scripts/inputs.py manifest --tree "$out/tree" --provenance "$out/provenance.json" ${partial[@]+"${partial[@]}"}
python3 scripts/inputs.py summary --tree "$out/tree"
echo "Local mint complete in $out/tree (no upload: this script has no upload path)."
