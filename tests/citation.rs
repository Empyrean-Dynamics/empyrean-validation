//! The citation names the release this tree validates.
//!
//! `CITATION.cff` is what GitHub's "Cite this repository" reads, and its
//! `version:` must be the crate version, which tracks the empyrean release the
//! suite validates. Nothing checked it, and the `v0.11.0` tag shipped citing
//! 0.8.1. The version moves with the version bump, in that commit, and this test
//! fails the build otherwise. `date-released:` is the day the release is tagged;
//! `scripts/check-citation.sh` checks it, with the version, before tagging.

use std::path::Path;

/// The value of a top-level `key:` in a CFF file: the first line that starts
/// with `key:` at column 0 (nested keys are indented), with surrounding quotes
/// removed.
fn top_level_field(text: &str, key: &str) -> Option<String> {
    let prefix = format!("{key}:");
    text.lines().find_map(|line| {
        line.strip_prefix(&prefix).map(|rest| {
            rest.trim()
                .trim_matches(|c| c == '"' || c == '\'')
                .to_string()
        })
    })
}

fn citation() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("CITATION.cff");
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

#[test]
fn citation_version_is_the_crate_version() {
    let version =
        top_level_field(&citation(), "version").expect("CITATION.cff has no top-level `version:`");
    assert_eq!(
        version,
        env!("CARGO_PKG_VERSION"),
        "CITATION.cff `version:` must equal the Cargo.toml version; set it in the version bump commit"
    );
}

#[test]
fn citation_release_date_is_a_calendar_date() {
    let date = top_level_field(&citation(), "date-released")
        .expect("CITATION.cff has no top-level `date-released:`");
    let parts: Vec<&str> = date.split('-').collect();
    let well_formed = parts.len() == 3
        && [4, 2, 2]
            .iter()
            .zip(&parts)
            .all(|(n, p)| p.len() == *n && p.bytes().all(|b| b.is_ascii_digit()));
    assert!(
        well_formed,
        "CITATION.cff `date-released:` must be YYYY-MM-DD, got {date:?}"
    );
}

#[test]
fn field_reader_takes_top_level_keys_only() {
    let text = "cff-version: 1.2.0\nreferences:\n  - version: 9.9.9\nversion: \"0.11.0\"\n";
    assert_eq!(
        top_level_field(text, "version").as_deref(),
        Some("0.11.0"),
        "`cff-version:` and an indented `version:` are not the release version"
    );
    assert_eq!(top_level_field("title: x\n", "version"), None);
}
