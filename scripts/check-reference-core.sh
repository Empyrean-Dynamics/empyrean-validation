#!/usr/bin/env bash
# Guard: the reference core is the distribution's engine plus a test harness.
#
# The suite names its own reference empyrean-core ref (Cargo.toml,
# [package.metadata.empyrean-validation] reference-core-ref) because the
# `validate-core` runner at the distribution's own core tag is older than the
# suite's plan contract. That is allowed only while the reference ref is the
# distribution's tag plus a test-only runner: this script fails loudly unless
# the two refs differ in nothing but `Cargo.toml` (the harness pin) and
# `src/bin/` (the runner and its shared helpers). Anything else, a changed
# `src/` library file for instance, would make the reference a different engine
# from the one the distribution binds, and the comparison would stop meaning
# what the report says it means.
#
# Usage: check-reference-core.sh <core-checkout> <distribution-core-tag> <reference-ref>
# The checkout must already hold both refs (fetch-depth 0, tags fetched).
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "usage: check-reference-core.sh <core-checkout> <distribution-core-tag> <reference-ref>" >&2
  exit 2
fi
dir="$1"
dist="$2"
ref="$3"

for r in "$dist" "$ref"; do
  if ! git -C "$dir" rev-parse --verify --quiet "${r}^{commit}" >/dev/null; then
    echo "::error title=Reference core guard::ref '${r}' is not present in ${dir}; fetch both refs before the guard." >&2
    exit 1
  fi
done

dist_sha="$(git -C "$dir" rev-parse "${dist}^{commit}")"
ref_sha="$(git -C "$dir" rev-parse "${ref}^{commit}")"
echo "Distribution core: ${dist} (${dist_sha})"
echo "Reference core:    ${ref} (${ref_sha})"

changed="$(git -C "$dir" diff --name-only "$dist_sha" "$ref_sha")"
bad=""
while IFS= read -r f; do
  [ -z "$f" ] && continue
  case "$f" in
    Cargo.toml | src/bin/*) ;;
    *) bad="${bad}${f}"$'\n' ;;
  esac
done <<<"$changed"

echo "Files that differ (${dist} -> ${ref}):"
printf '%s\n' "${changed:-<none>}" | sed 's/^/  /'
echo "Cargo.toml diff (${dist} -> ${ref}):"
git -C "$dir" diff "$dist_sha" "$ref_sha" -- Cargo.toml | sed 's/^/  /'

if [ -n "$bad" ]; then
  {
    echo "::error title=Reference core is not the distribution's engine::${ref} differs from ${dist} outside src/bin/ and Cargo.toml. The reference core must be the distribution's engine plus a test-only runner, never a different engine. Files:"
    printf '%s' "$bad" | sed 's/^/  /'
  } >&2
  exit 1
fi

# Inside Cargo.toml only the harness pin may move: an engine dependency line
# (nolan, villeneuve, scott, hyperjet) or a [patch] section that changed would
# build a different engine under the same tag. Every added or removed line must
# be the `empyrean-validation = ...` dependency.
cargo_bad="$(git -C "$dir" diff -U0 "$dist_sha" "$ref_sha" -- Cargo.toml |
  grep -E '^[+-]' | grep -v -E '^(\+\+\+|---) ' |
  grep -v -E '^[+-]empyrean-validation = ' || true)"
if [ -n "$cargo_bad" ]; then
  {
    echo "::error title=Reference core is not the distribution's engine::${ref} changes Cargo.toml beyond the empyrean-validation harness pin, so it may build a different engine than ${dist}. Lines:"
    printf '%s\n' "$cargo_bad" | sed 's/^/  /'
  } >&2
  exit 1
fi
echo "Reference core OK: ${ref} differs from ${dist} only in src/bin/ and the Cargo.toml harness pin."
