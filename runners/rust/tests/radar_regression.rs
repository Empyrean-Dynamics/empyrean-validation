//! The radar channel, end to end: the suite's multi-apparition Apophis fixture (dense 2004-2021
//! optical plus 50 JPL `sb_radar` records) must reach the engine through `ctx.read_ades`, the
//! same wrapper -> C-ABI -> empyrean-core path the python / c / cli channels use.
//!
//! This tests the suite, not the engine. Whether empyrean's optical+radar fit converges is the
//! engine's behaviour under test, and the report measures it. The runner's radar pass
//! (`runner.rs`, `radar determine FAIL: ...`) puts a failed fit on the page as a named
//! orbit-determination radar row, with the engine's reason. As a gate here, a non-convergence
//! would stop the run before the report could show it. On empyrean 0.11.0 this fit converges on
//! macOS arm64 and does not on Linux x86_64 (damping exhausted), with identical inputs and
//! kernels; the report shows whichever happens.
//!
//! It builds an engine context from the registered kernel set, so it sits behind the runner's
//! `kernel-tests` feature (never skipped, never `#[ignore]`d): `cargo test` in rust.yml runs without
//! the feature and without kernels, and `cargo test --features kernel-tests` runs it in the
//! validation prep job. With the feature on, a missing kernel set fails it by name (it used to
//! print `SKIP` and pass).
#![cfg(feature = "kernel-tests")]

use empyrean::{Context, DataDirOptions};

const APOPHIS_RADAR_PSV: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/psv-radar/Apophis.psv"
);

#[test]
fn apophis_optical_and_radar_records_flow_through_the_channel() {
    assert_eq!(
        std::env::var("EMPYREAN_OFFLINE").as_deref(),
        Ok("1"),
        "EMPYREAN_OFFLINE=1 is required: this test builds an engine context"
    );
    let ctx = Context::from_data_dir_with(
        None,
        DataDirOptions {
            refresh: false,
            ..DataDirOptions::default()
        },
    )
    .expect("the registered kernel set (EMPYREAN_DATA_DIR), strict offline");

    let psv = std::fs::read_to_string(APOPHIS_RADAR_PSV).expect("read Apophis radar fixture");
    let observations = ctx
        .read_ades(&psv)
        .expect("parse optical+radar PSV through the channel");

    // The fixture must actually carry radar, or the radar rows would silently degrade to an
    // optical-only fit.
    assert_eq!(
        observations.radar_len(),
        50,
        "expected 50 radar records to flow through ctx.read_ades"
    );
    assert!(
        observations.len() > 9000,
        "expected the dense multi-apparition optical arc"
    );
}
