#!/usr/bin/env bash
# Pre-tag check: the citation names this release and the day it is tagged.
#
# Run it on the commit you are about to tag. It reads that commit, not the
# working tree, and fails unless the tag, the Cargo.toml `[package]` version and
# the CITATION.cff `version:` are the same version, and CITATION.cff
# `date-released:` is the tag date (today in UTC unless a date is given). The
# build already holds the citation version to the crate version
# (tests/citation.rs); the tag and the date are known only here.
#
# Usage: check-citation.sh <tag> [<commit> [<YYYY-MM-DD>]]
#   e.g. scripts/check-citation.sh v0.12.0-rc.0
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 3 ]; then
  echo "usage: check-citation.sh <tag> [<commit> [<YYYY-MM-DD>]]" >&2
  exit 2
fi
tag="$1"
commit="${2:-HEAD}"
date="${3:-$(date -u +%F)}"
want="${tag#v}"

if ! sha="$(git rev-parse --verify --quiet "${commit}^{commit}")"; then
  echo "check-citation: '${commit}' is not a commit" >&2
  exit 2
fi

# The first `version = "..."` inside [package].
crate="$(git show "${sha}:Cargo.toml" | awk -F'"' '
  /^\[package\]/ { p = 1; next }
  /^\[/          { p = 0 }
  p && /^version[[:space:]]*=/ { print $2; exit }')"
# A top-level key starts at column 0; strip optional quotes.
field() {
  git show "${sha}:CITATION.cff" | sed -n "s/^$1:[[:space:]]*[\"']\{0,1\}\([^\"']*\)[\"']\{0,1\}[[:space:]]*\$/\1/p" | head -1
}
cff_version="$(field version)"
cff_date="$(field date-released)"

echo "commit:                     ${sha}"
echo "tag:                        ${tag}"
echo "Cargo.toml version:         ${crate:-<missing>}"
echo "CITATION.cff version:       ${cff_version:-<missing>}"
echo "CITATION.cff date-released: ${cff_date:-<missing>} (tag date ${date})"

fail=0
if [ "$want" != "$crate" ]; then
  echo "check-citation: tag ${tag} names ${want}, Cargo.toml says ${crate:-nothing}" >&2
  fail=1
fi
if [ "$want" != "$cff_version" ]; then
  echo "check-citation: CITATION.cff version is ${cff_version:-missing}, the release is ${want}" >&2
  fail=1
fi
if [ "$date" != "$cff_date" ]; then
  echo "check-citation: CITATION.cff date-released is ${cff_date:-missing}, the tag date is ${date}; land a one-line 'Set the citation release date for ${want}' commit and tag that" >&2
  fail=1
fi
if [ "$fail" -ne 0 ]; then
  exit 1
fi
echo "Citation OK"
