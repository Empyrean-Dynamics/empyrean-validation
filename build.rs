//! Reads the suite's reference core ref from this crate's own manifest, the one
//! committed place it is named (`[package.metadata.empyrean-validation]
//! reference-core-ref`), and compiles it into the report as
//! `EMPYREAN_VALIDATION_REFERENCE_CORE_REF`. The core channel's `validate-core`
//! runner is built from that ref (CI: `.github/actions/engine-setup`), so the
//! report can tell which runner wrote the core rows. A missing, empty or
//! duplicated table or key fails the build; there is no fallback.

use std::fs;

const TABLE: &str = "[package.metadata.empyrean-validation]";
const KEY: &str = "reference-core-ref";

fn main() {
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=build.rs");
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    let path = format!("{manifest_dir}/Cargo.toml");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let reference = reference_core_ref(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
    println!("cargo:rustc-env=EMPYREAN_VALIDATION_REFERENCE_CORE_REF={reference}");
}

/// The value of `reference-core-ref` in the one metadata table.
fn reference_core_ref(manifest: &str) -> Result<String, String> {
    let mut tables = 0;
    let mut in_table = false;
    let mut values: Vec<String> = Vec::new();
    for raw in manifest.lines() {
        let line = raw.trim();
        if line.starts_with('[') {
            in_table = line == TABLE;
            if in_table {
                tables += 1;
            }
            continue;
        }
        if !in_table {
            continue;
        }
        if let Some((k, v)) = line.split_once('=')
            && k.trim() == KEY
        {
            let v = v.trim();
            let v = v
                .strip_prefix('"')
                .and_then(|v| v.split_once('"'))
                .map(|(v, _)| v)
                .ok_or_else(|| format!("{KEY} is not a quoted string: {v}"))?;
            values.push(v.to_string());
        }
    }
    match (tables, values.as_slice()) {
        (0, _) => Err(format!("the table {TABLE} is missing")),
        (1, []) => Err(format!("{KEY} is missing from {TABLE}")),
        (1, [v]) if v.trim().is_empty() => Err(format!("{KEY} is empty")),
        (1, [v]) => Ok(v.clone()),
        (1, _) => Err(format!("{KEY} is named more than once in {TABLE}")),
        _ => Err(format!("the table {TABLE} is declared more than once")),
    }
}
