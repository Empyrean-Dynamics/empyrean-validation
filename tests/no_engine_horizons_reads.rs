//! No Horizons reference is read through the engine.
//!
//! Validation contract rule 4: a reference is independent of the code under test. The sealed
//! Horizons references are read by the suite's own reader (`src/horizons_ref.rs`), never by the
//! empyrean wrapper's Horizons client, which expects its own convention for observer tables (a TDB
//! value sent labelled TT, bead empyrean-uod9g) and cannot read a correctly minted table. This scan
//! fails the build if a call to the engine's Horizons query or parse surface comes back in the
//! harness (`src/`) or the rust runner (`runners/rust/`).
//!
//! There is no exception. [`EXCEPTIONS`] is the one place a justified exception would be named
//! (path and reason); a test fails if it is not empty without a written reason.

use std::path::{Path, PathBuf};

/// Directories scanned: the harness and the rust runner.
const SCANNED: [&str; 2] = ["src", "runners/rust"];

/// The engine's Horizons surface: the wrapper's query functions, and any parse of a Horizons
/// response by the engine. (`query_sbdb` is not Horizons.)
const FORBIDDEN: [&str; 4] = [
    "query_horizons",
    "parse_horizons",
    "HorizonsClient",
    "horizons_ephemeris_query",
];

/// `(path, reason)` pairs for a justified exception. None.
const EXCEPTIONS: [(&str, &str); 0] = [];

const EXCLUDED_DIRS: [&str; 6] = ["target", ".venv", "build", "install", ".git", "results"];

fn sources(dir: &Path, root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        if p.is_dir() {
            if !EXCLUDED_DIRS.contains(&name.as_str()) {
                sources(&p, root, out);
            }
        } else if p.extension().and_then(|x| x.to_str()) == Some("rs") {
            out.push(p);
        }
    }
}

/// The code lines of `text` that name a forbidden call, as `(line number, line)`. A comment line
/// may name the thing it forbids; code may not.
fn offending_lines(text: &str) -> Vec<(usize, String)> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| {
            let t = l.trim_start();
            !t.starts_with("//") && FORBIDDEN.iter().any(|f| l.contains(f))
        })
        .map(|(i, l)| (i + 1, l.trim().to_string()))
        .collect()
}

#[test]
fn no_horizons_reference_is_read_through_the_engine() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for d in SCANNED {
        sources(&root.join(d), root, &mut files);
    }
    // A scan of nothing passes vacuously: it must have reached the places that read references.
    for must in [
        "src/plan.rs",
        "src/horizons_ref.rs",
        "src/bin/cli.rs",
        "runners/rust/src/runner.rs",
        "runners/rust/src/main.rs",
    ] {
        assert!(
            files.iter().any(|f| f.ends_with(must)),
            "the scan did not reach {must}"
        );
    }
    let mut hits = Vec::new();
    for f in &files {
        let rel = f
            .strip_prefix(root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        // This file names the patterns it forbids.
        if rel == "tests/no_engine_horizons_reads.rs" || EXCEPTIONS.iter().any(|(p, _)| *p == rel) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(f) else {
            continue;
        };
        for (n, l) in offending_lines(&text) {
            hits.push(format!("{rel}:{n}: {l}"));
        }
    }
    assert!(
        hits.is_empty(),
        "the engine's Horizons client is back in the harness or the rust runner; read the sealed \
         reference with `empyrean_validation::horizons_ref`:\n{}",
        hits.join("\n")
    );
}

/// The scan can fail: each forbidden call is caught on a code line that spells it, and a comment
/// that names it, and the SBDB client, are not.
#[test]
fn the_scan_catches_what_it_forbids() {
    for call in FORBIDDEN {
        let code = format!("    let r = empyrean::{call}(&[x], obs, &[t], None);");
        assert_eq!(offending_lines(&code).len(), 1, "{call}");
    }
    assert_eq!(
        offending_lines("use empyrean::{Epoch, query_horizons_vectors};").len(),
        1
    );
    assert!(
        offending_lines("    // the engine's query_horizons expects TDB sent as TT").is_empty()
    );
    assert!(offending_lines("/// not `query_horizons`: the suite's reader").is_empty());
    assert!(offending_lines("    empyrean::query_sbdb(&[q], Some(dir))").is_empty());
}

/// An exception needs a written reason.
#[test]
fn every_exception_carries_its_reason() {
    for (path, reason) in EXCEPTIONS {
        assert!(
            !reason.trim().is_empty(),
            "the exception for {path} has no reason"
        );
    }
}
