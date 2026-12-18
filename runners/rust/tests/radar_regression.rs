//! End-to-end radar OD regression through the empyrean channel.
//!
//! Loads the suite's full multi-apparition Apophis fixture (9520 optical
//! 2004–2021 + 50 JPL `sb_radar` records) and runs `ctx.determine` — the same
//! wrapper → C-ABI → empyrean-core path the python / c / cli channels use.
//! In earlier engine releases, a cold IOD-seeded joint optical+radar fit on
//! this arc STALLED (`NotConverged`); the engine now seeds the joint fit from
//! an optical-only orbit so it converges. This test guards that fix end-to-end
//! across the distribution chain.
//!
//! It builds an engine context from the registered kernel set, so it sits behind the runner's
//! `kernel-tests` feature (never skipped, never `#[ignore]`d): `cargo test` in rust.yml runs without
//! the feature and without kernels, and `cargo test --features kernel-tests` runs it in the
//! validation prep job. With the feature on, a missing kernel set fails it by name (it used to
//! print `SKIP` and pass).
#![cfg(feature = "kernel-tests")]

use empyrean::{Context, DataDirOptions, ODConfig};

const APOPHIS_RADAR_PSV: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/psv-radar/Apophis.psv"
);

#[test]
fn apophis_optical_plus_radar_converges_through_channel() {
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

    // The fixture must actually carry radar, or this would silently degrade to
    // an optical-only fit and not exercise the seeding fix.
    assert_eq!(
        observations.radar_len(),
        50,
        "expected 50 radar records to flow through ctx.read_ades"
    );
    assert!(
        observations.len() > 9000,
        "expected the dense multi-apparition optical arc"
    );

    // The fit must converge (it stalled before the optical-first seeding fix).
    // determine is batch-first at 0.10; this fixture is one object, and
    // `into_single` refuses anything else rather than picking a fit.
    let result = ctx
        .determine(&observations, None, &ODConfig::default())
        .and_then(|batch| batch.into_single())
        .expect("optical+radar determine must converge through the channel");
    assert!(
        result.converged,
        "Apophis multi-apparition optical+radar fit must converge"
    );
}
