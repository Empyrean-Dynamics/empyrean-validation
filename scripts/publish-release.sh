#!/usr/bin/env bash
# Publish the per-release report: releases/v<version>/ is WRITE-ONCE, except for the one-time
# supersede the owner dispatches (validation.yml inputs supersede_release + errata).
#
#   - normal run, page absent    : the report and the files beside it (its data, the predict file, the
#                                  fit-scores residuals) are copied no-clobber.
#   - normal run, page present   : nothing is copied (a re-run never rewrites a published release).
#   - supersede, page present    : every top-level file of the old release is copied, no-clobber, to
#                                  releases/v<version>/superseded-<UTC date>/ (never deleted), then
#                                  the new page is written over the release. The old page stays
#                                  reachable; the new one carries the correction date and the errata.
#   - supersede, page absent     : refused (nothing to supersede).
#   - supersede, same-day archive exists : refused (a second supersede would need a new archive name,
#                                  and an archive is never overwritten).
#
# Inputs (environment): GCS_BUCKET, VERSION, RESULTS (the results dir), SUPERSEDE (true|false),
# SUPERSEDE_DATE (YYYY-MM-DD, UTC; validate_dispatch.py minted it), GCLOUD (default `gcloud`),
# GITHUB_OUTPUT (optional). Writes `release_written=true|false` to GITHUB_OUTPUT.
set -euo pipefail

GCLOUD="${GCLOUD:-gcloud}"
: "${GCS_BUCKET:?GCS_BUCKET unset}" "${VERSION:?VERSION unset}" "${RESULTS:?RESULTS unset}"
SUPERSEDE="${SUPERSEDE:-false}"
dest="${GCS_BUCKET}/releases/v${VERSION}"
page="${dest}/validation_report.html"

refuse() { echo "::error title=$1::$2" >&2; exit 1; }
emit() { if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "release_written=$1" >> "$GITHUB_OUTPUT"; fi; }

# The files the page fetches from beside itself. One the page names and this run did not write
# is a stop: a page published without its residuals draws an empty plot.
SIDECARS=(validation_report.predict.json validation_report.fits.json)
for f in validation_report.data.json "${SIDECARS[@]}"; do
  if [ ! -f "$RESULTS/$f" ] && grep -q -F "$f" "$RESULTS/validation_report.html" 2>/dev/null; then
    refuse "page_names_missing_sidecar" "validation_report.html names ${f} and ${RESULTS}/${f} does not exist; the page would fetch a file that is not published"
  fi
done

exists=0
if out="$("$GCLOUD" storage ls "$page" 2>&1)"; then
  exists=1
else
  case "$out" in
    *"matched no objects"*) ;;
    *) refuse "Per-release report" "could not tell whether ${page} exists: ${out}" ;;
  esac
fi

if [ "$SUPERSEDE" != "true" ]; then
  if [ "$exists" -eq 1 ]; then
    echo "::notice title=Per-release report exists::${page} is already published; releases/v${VERSION}/ is write-once, so nothing was copied."
    emit false
    exit 0
  fi
  "$GCLOUD" storage cp --no-clobber "$RESULTS/validation_report.data.json" "${dest}/validation_report.data.json"
  for f in "${SIDECARS[@]}"; do
    if [ -f "$RESULTS/$f" ]; then
      "$GCLOUD" storage cp --no-clobber "$RESULTS/$f" "${dest}/$f"
    fi
  done
  "$GCLOUD" storage cp --no-clobber "$RESULTS/validation_report.html" "$page"
  echo "Published the release report to ${page}"
  emit true
  exit 0
fi

# ── the one-time supersede ─────────────────────────────────────────
date="${SUPERSEDE_DATE:?SUPERSEDE_DATE unset}"
case "$date" in
  [0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]) ;;
  *) refuse "supersede_date_malformed" "SUPERSEDE_DATE must be YYYY-MM-DD, got '${date}'" ;;
esac
[ "$exists" -eq 1 ] || refuse "supersede_nothing_to_supersede" "${page} does not exist, so there is no published release to supersede"
archive="${dest}/superseded-${date}"
if "$GCLOUD" storage ls "${archive}/validation_report.html" >/dev/null 2>&1; then
  refuse "supersede_already_archived" "${archive}/ already holds a superseded page; an archive is never overwritten"
fi
if [ ! -f "$RESULTS/validation_report.predict.json" ]; then
  if "$GCLOUD" storage ls "${dest}/validation_report.predict.json" >/dev/null 2>&1; then
    refuse "supersede_would_leave_stale_predict" "${dest}/validation_report.predict.json exists but this run produced none; the new page would sit beside the old page's data"
  fi
fi
if [ ! -f "$RESULTS/validation_report.fits.json" ]; then
  if "$GCLOUD" storage ls "${dest}/validation_report.fits.json" >/dev/null 2>&1; then
    refuse "supersede_would_leave_stale_fits" "${dest}/validation_report.fits.json exists but this run produced none; the new page would sit beside the old page's residuals"
  fi
fi

# Archive every top-level object of the old release (a directory line ends in `/`).
files="$("$GCLOUD" storage ls "${dest}/")"
n=0
while IFS= read -r url; do
  case "$url" in
    "" | */) continue ;;
  esac
  "$GCLOUD" storage cp --no-clobber "$url" "${archive}/$(basename "$url")"
  n=$((n + 1))
done <<< "$files"
[ "$n" -gt 0 ] || refuse "supersede_archive_empty" "archived no file of ${dest}/"
"$GCLOUD" storage ls "${archive}/validation_report.html" >/dev/null 2>&1 \
  || refuse "supersede_archive_missing_page" "the old page is not at ${archive}/validation_report.html; the release is left as it was"

# Only now is the release overwritten.
"$GCLOUD" storage cp "$RESULTS/validation_report.data.json" "${dest}/validation_report.data.json"
for f in "${SIDECARS[@]}"; do
  if [ -f "$RESULTS/$f" ]; then
    "$GCLOUD" storage cp "$RESULTS/$f" "${dest}/$f"
  fi
done
"$GCLOUD" storage cp "$RESULTS/validation_report.html" "$page"
echo "Superseded ${page}: the old release is at ${archive}/ (${n} files), the new page is published."
emit true
