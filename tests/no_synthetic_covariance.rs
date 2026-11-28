//! No channel runner may make a covariance up.
//!
//! Since 2026-05-25 every propagation and ephemeris uncertainty row in the suite
//! started from a fixed synthetic covariance (1 km position sigma, 1 mm/s
//! velocity sigma, identical for every object), attached by every channel
//! runner. The owner ruled it unacceptable. Every uncertainty row now starts
//! from the object's own SBDB covariance (`empyrean_validation::seed`); this
//! scan fails the build if a synthetic or placeholder covariance constructor
//! comes back in any channel runner.
//!
//! The covariance-realism **synthetic lanes** (`runners/rust/src/synth.rs`,
//! `truth_check.rs`, `walk.rs`, and the harness's own `src/synthetic.rs`) are
//! openly labelled perfect-model experiments with known truth orbits; they are
//! excluded by path, and nothing from them feeds a row presented as a real
//! object's (they write their own result files, never the propagation /
//! ephemeris rows the gate judges).

use std::path::{Path, PathBuf};

/// Directories scanned: every channel runner and the harness source.
const SCANNED: [&str; 2] = ["runners", "src"];

/// Paths excluded: the synthetic (perfect-model) lanes, by path, and the build /
/// environment directories no source lives in.
const EXCLUDED_PATHS: [&str; 4] = [
    "runners/rust/src/synth.rs",
    "runners/rust/src/truth_check.rs",
    "runners/rust/src/walk.rs",
    "src/synthetic.rs",
];
const EXCLUDED_DIRS: [&str; 6] = ["target", ".venv", "build", "install", ".git", "results"];

/// A synthetic or placeholder covariance constructor, by name or by its
/// signature constants. Matched case-insensitively against each source line.
const FORBIDDEN: [&str; 12] = [
    "synthetic_cov",
    "synthetic_neo",
    "attach_synthetic",
    "attach_covariance",
    "typical-neo",
    "typical neo",
    "synthetic typical",
    "synthetic input cov",
    "synthetic prior",
    // The 1 km / 1 mm/s constants: sigma / (km per au) and the velocity form.
    "1.0 / 149_597_870",
    "1.0 / 149597870",
    "1e-6 / 149",
];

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
            continue;
        }
        let rel = p
            .strip_prefix(root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if EXCLUDED_PATHS.contains(&rel.as_str()) {
            continue;
        }
        if matches!(
            p.extension().and_then(|x| x.to_str()),
            Some("rs" | "c" | "h" | "py" | "sh")
        ) {
            out.push(p);
        }
    }
}

/// The lines of `text` naming a forbidden constructor, as `(line number, line)`.
fn offending_lines(text: &str) -> Vec<(usize, String)> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| {
            let l = l.to_ascii_lowercase();
            FORBIDDEN.iter().any(|f| l.contains(f))
        })
        .map(|(i, l)| (i + 1, l.trim().to_string()))
        .collect()
}

#[test]
fn no_channel_runner_makes_a_covariance_up() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for d in SCANNED {
        sources(&root.join(d), root, &mut files);
    }
    // The scan must have found the channels it guards: a scan of nothing passes
    // vacuously.
    for must in [
        "runners/rust/src/runner.rs",
        "runners/c/runner.c",
        "runners/c/drive.py",
        "runners/cli/src/main.rs",
        "runners/cli/drive.py",
        "runners/python/run.py",
    ] {
        assert!(
            files.iter().any(|f| f.ends_with(must)),
            "the scan did not reach {must}"
        );
    }
    let mut hits = Vec::new();
    for f in &files {
        // This file names the patterns it forbids.
        if f.ends_with("tests/no_synthetic_covariance.rs") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(f) else {
            continue;
        };
        for (n, l) in offending_lines(&text) {
            hits.push(format!(
                "{}:{n}: {l}",
                f.strip_prefix(root).unwrap().display()
            ));
        }
    }
    assert!(
        hits.is_empty(),
        "a synthetic or placeholder covariance constructor is back in a channel runner:\n{}",
        hits.join("\n")
    );
}

/// The scan can fail: each forbidden pattern is caught on a line that spells it,
/// and the covariance the suite does use is not.
#[test]
fn the_scan_catches_what_it_forbids_and_only_that() {
    for bad in [
        "fn synthetic_covariance() -> [[f64; 6]; 6] {",
        "static void synthetic_cov_tri(double tri[21]) {",
        "    pub attach_covariance: bool,",
        "// a typical-NEO covariance (1 km position sigma)",
        "let pos_var_au = (1.0 / 149_597_870.700_f64).powi(2);",
        "vel = (1e-6 / AU_KM * 86400.0) ** 2  # 1e-6 / 149597870.7",
        "fn synthetic_neo_orbit() -> Orbit {",
    ] {
        assert_eq!(offending_lines(bad).len(), 1, "should be caught: {bad}");
    }
    for ok in [
        "let seed = empyrean_validation::seed::load(q, dir)?;",
        "// the object's own SBDB covariance, at the covariance's own epoch",
        "pub synthetic: bool, // the synthetic-lane flag",
    ] {
        assert!(offending_lines(ok).is_empty(), "should pass: {ok}");
    }
}
