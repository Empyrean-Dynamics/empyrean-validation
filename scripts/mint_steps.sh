#!/usr/bin/env bash
# The mint's PULL and CONVERSION steps, in one place: sourced by the manual `mint-inputs`
# workflow (.github/workflows/mint-inputs.yml) and by the local mint (scripts/mint_local.sh,
# `make mint-inputs`), so the two cannot drift. Run from the repository root.
#
# This file holds queries and conversions only. It has no upload, no pin, no manifest and no cloud
# call: those exist only in the workflow's assemble job, which holds the CI identity. The local
# mint sources this file and nothing that writes to a bucket (scripts/tests/test_mint_local_never_uploads.py
# fails on any such reference here or in the local script).
#
# Functions (each prints its own progress and returns non-zero on failure):
#   mint_sbdb     NAME CACHE_DIR
#   mint_horizons NAME SLUG CACHE_DIR CANARY_DIR TMP_DIR
#   mint_mpc      DESIGNATIONS_TSV OUT_DIR [PACE_SECONDS]
#
# MINT_HARNESS names the harness binary (default ./target/release/empyrean-validation).

MINT_HARNESS="${MINT_HARNESS:-./target/release/empyrean-validation}"

# One object's SBDB record, fetched live into an empty cache (sbdb/) by the engine's own client.
# The Horizons references do NOT come through the engine (mint_horizons), so JPL is not loaded
# twice and no engine Horizons file reaches the snapshot. --only takes a comma list, one name
# here, quoted because names carry spaces.
mint_sbdb() {
  local name="$1" cache="$2"
  "$MINT_HARNESS" plan --only "$name" --sbdb-only --cache-dir "$cache"
}

# One object's Horizons references, from the suite's own client.
# The mint list (this object's catalog epoch from its SBDB covariance block, its dt grid, the
# observers) drives the requests; the Sun is requested at this object's epochs. No `held`
# entries: a mint starts from an empty cache. Every epoch is sent as an MJD (TLIST_TYPE=MJD;
# Horizons quantizes a Julian-date input to a 40 us grid). Before any entry the client runs the
# resolution canary (two MJD instants 30 us apart; it fails by name unless Horizons resolves them
# within 1 us) and writes its measured value to --canary-report. Each response's header (frame,
# scale, units) and printed epoch (within the derived bound of the instant sent) are checked by
# name; an existing file is never overwritten.
mint_horizons() {
  local name="$1" slug="$2" cache="$3" canary="$4" tmp="$5"
  mkdir -p "$tmp/no-horizons" "$canary"
  "$MINT_HARNESS" mint-list \
    --sbdb-dir "$cache/sbdb" \
    --horizons-dir "$tmp/no-horizons" \
    --output "$tmp/mint-list.json" || return 1
  python3 scripts/horizons_mint.py requests --mint-list "$tmp/mint-list.json" \
    --only-object "$name" || return 1
  (
    set -o pipefail
    python3 scripts/horizons_mint.py mint --mint-list "$tmp/mint-list.json" \
      --only-object "$name" \
      --canary-report "$canary/canary-$slug.json" \
      --sealed-report "$canary/sealed-$slug.json" \
      --out "$cache/horizons" 2>&1 | tee "$tmp/mint-timing.txt"
  )
}

# Every catalog object's whole MPC observation history (ADES XML plus the 80-column records, one
# request) and, for the radar objects, JPL's sb_radar astrometry, written as PSVs with no date
# floor and no arc cut. Stdlib Python only (-I: no user site, no script-directory imports).
mint_mpc() {
  local designations="$1" out="$2" pace="${3:-1}"
  mkdir -p "$out"
  python3 -I scripts/mpc_mint.py pull \
    --objects "$designations" \
    --out "$out" \
    --report "$out/mpc-report.json" \
    --pace "$pace"
}
