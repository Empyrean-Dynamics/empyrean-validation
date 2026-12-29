//! The adam-core Python channel was removed: the suite runs adam-core through its public Rust API
//! alone (tool id `adam-core-rust`). No tracked file under `src/`, `runners/`, `scripts/`,
//! `fixtures/`, `.github/` or the Makefile may name the removed channel's slug, flag, fields,
//! paths or Make names, apart from the reader of old result files (`src/schema.rs`, which names
//! the keys it drops) and this test.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The channel's per-row fields, each as `adam_core_<suffix>`.
const REMOVED_FIELD_SUFFIXES: [&str; 33] = [
    "vs_horizons_km",
    "separation_arcsec",
    "d_ra_arcsec",
    "d_dec_arcsec",
    "d_rho_km",
    "time_ms",
    "chi2",
    "reduced_chi2",
    "n_obs_used",
    "n_obs_rejected",
    "converged",
    "sigma_source",
    "pos_au",
    "force_model",
    "propagator",
    "epsilon",
    "adaptive_mode",
    "models",
    "profile",
    "sigma_fill",
    "n_obs_dropped_spacebased",
    "dropped_stations",
    "status_code",
    "iterations",
    "arc_length_days",
    "state_bcart_eq",
    "epoch_mjd_tdb",
    "cov",
    "timed_out",
    "wall_s",
    "native",
    "version",
    "settings",
];

/// Names that are the removed channel's alone: paths, scripts, Make names, the merge flag and the
/// shell `case` label of the workflow. Each is matched as a whole token: the next character is not
/// a letter, digit, `-` or `_`, so the Rust channel's `adam-core-rust` forms never match.
const REMOVED_TOKENS: [&str; 17] = [
    "runners/adam-core/",
    "run_adam_core",
    "adam_core_common",
    "write_versions.py",
    "count_fill_branches",
    "setup-adam-core",
    "run-adam-core",
    "validation_adam-core.json",
    "--adam-core",
    "ADAM_CORE_PY",
    "ADAM_CORE_VENV",
    "ADAM_CORE_OUT",
    "ADAM_CORE_DATA_DIR",
    "WITH_ADAM_CORE",
    "dirs=\"adam-core\"",
    "third-party/adam-core",
    "adam-core/de440.bsp",
];

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn tracked_files() -> Vec<PathBuf> {
    let out = Command::new("git")
        .args(["ls-files", "-z"])
        .current_dir(repo_root())
        .output()
        .expect("git must be available to list the tracked files");
    assert!(
        out.status.success(),
        "git ls-files: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
        .split(|b| *b == 0)
        .filter(|p| !p.is_empty())
        .map(|p| PathBuf::from(String::from_utf8_lossy(p).into_owned()))
        .collect()
}

fn in_scope(rel: &Path) -> bool {
    let s = rel.to_string_lossy();
    s == "Makefile"
        || ["src/", "runners/", "scripts/", "fixtures/", ".github/"]
            .iter()
            .any(|d| s.starts_with(d))
}

/// Each occurrence of `needle` in `text` whose next character does not continue a name.
fn token_hits<'a>(text: &'a str, needle: &str) -> Vec<&'a str> {
    let mut hits = Vec::new();
    let mut from = 0;
    while let Some(i) = text[from..].find(needle) {
        let end = from + i + needle.len();
        let next = text[end..].chars().next();
        let continues = needle
            .chars()
            .last()
            .is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '-')
            && next.is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '-');
        if !continues {
            let start = text[..from + i].rfind('\n').map_or(0, |n| n + 1);
            let stop = text[end..].find('\n').map_or(text.len(), |n| end + n);
            hits.push(&text[start..stop]);
        }
        from = end;
    }
    hits
}

#[test]
fn no_tracked_file_names_the_removed_adam_core_python_channel() {
    let root = repo_root();
    let mut needles: Vec<String> = REMOVED_TOKENS.iter().map(|s| s.to_string()).collect();
    needles.extend(
        REMOVED_FIELD_SUFFIXES
            .iter()
            .map(|s| format!("adam_core_{s}")),
    );
    let mut scanned = 0;
    let mut found = Vec::new();
    for rel in tracked_files() {
        let s = rel.to_string_lossy().into_owned();
        if !in_scope(&rel) || s == "src/schema.rs" || s == "tests/removed_adam_core_channel.rs" {
            continue;
        }
        let Ok(bytes) = std::fs::read(root.join(&rel)) else {
            continue; // deleted in the working tree, not yet committed
        };
        let Ok(text) = String::from_utf8(bytes) else {
            continue; // binary
        };
        scanned += 1;
        for needle in &needles {
            for line in token_hits(&text, needle) {
                found.push(format!("{s}: `{needle}` in `{}`", line.trim()));
            }
        }
    }
    assert!(scanned > 100, "the scan found only {scanned} files");
    assert!(
        found.is_empty(),
        "the removed adam-core Python channel is named again:\n{}",
        found.join("\n")
    );
}

#[test]
fn the_token_scan_tells_the_kept_channel_from_the_removed_one() {
    assert!(token_hits("make run-adam-core-rust", "run-adam-core").is_empty());
    assert!(token_hits("setup-adam-core-rust:", "setup-adam-core").is_empty());
    assert!(token_hits("--adam-core-rust x", "--adam-core").is_empty());
    assert!(token_hits("r.adam_core_rust_chi2", "adam_core_chi2").is_empty());
    assert!(token_hits("dirs=\"adam-core-rust\"", "dirs=\"adam-core\"").is_empty());
    assert_eq!(
        token_hits("make run-adam-core EXT_LEG=", "run-adam-core").len(),
        1
    );
    assert_eq!(token_hits("--adam-core $(OUT)", "--adam-core").len(), 1);
    assert_eq!(
        token_hits("r.adam_core_chi2 = 1", "adam_core_chi2").len(),
        1
    );
    assert_eq!(
        token_hits("x) dirs=\"adam-core\";", "dirs=\"adam-core\"").len(),
        1
    );
}
