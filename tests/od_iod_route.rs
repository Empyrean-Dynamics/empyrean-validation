//! The one route to empyrean's own IOD state: `determine(&obs, None, &cfg)` with
//! `max_iterations: 0`, otherwise the same configuration as the fit.
//!
//! Measured (2026-12-17, empyrean 0.11.0, offline, registered kernel set): it is NOT a route.
//! On Apophis, Bennu, 2P/Encke, 103P/Hartley 2 (comets and NEOs) and the short arcs 2008 TC3 and
//! 2024 YR4 the call returns `Ok`, `converged = true` and `iterations` of 10, 10, 6, 10, 5 and 4,
//! the same counts as `max_iterations: 20`: the budget of 0 does not stop the correction (the
//! engine's `ODConfig` carries it through, but the fit that comes back is a converged fit, not the
//! IOD state). The suite therefore has no way to hand empyrean's IOD to a tool; GRSS and OrbFit
//! are given an IOD-sized random offset of JPL's orbit instead (`src/od_start.rs`). This test pins the fact on the two fastest objects, so a
//! release that makes `max_iterations: 0` return the IOD state fails it and the route can be used.
//!
//! Run: `EMPYREAN_OFFLINE=1 cargo test --features kernel-tests --test od_iod_route`.
#![cfg(feature = "kernel-tests")]

use empyrean::{ForceModelTier, ODConfig};
use std::path::Path;

#[cfg(feature = "kernel-tests")]
#[test]
fn max_iterations_zero_returns_a_converged_fit_not_the_iod_state() {
    assert_eq!(std::env::var("EMPYREAN_OFFLINE").as_deref(), Ok("1"));
    let ctx = empyrean::Context::from_data_dir_with(
        None,
        empyrean::DataDirOptions {
            refresh: false,
            ..empyrean::DataDirOptions::default()
        },
    )
    .unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for name in ["2008 TC3", "2024 YR4"] {
        let psv = std::fs::read_to_string(root.join("fixtures/psv").join(format!("{name}.psv")))
            .unwrap_or_else(|e| panic!("{name}: {e} (run `make fixtures`)"));
        let obs = ctx.read_ades(&psv).unwrap();
        let cfg = ODConfig {
            force_model: ForceModelTier::Standard,
            max_iterations: 0,
            ..ODConfig::default()
        };
        let d = ctx
            .determine(&obs, None, &cfg)
            .and_then(|b| b.into_single())
            .unwrap_or_else(|e| panic!("{name}: max_iterations 0 errored: {e}"));
        assert!(
            d.iterations > 0 && d.converged,
            "{name}: max_iterations 0 now returns iterations {} converged {}: the IOD route may \
             exist; read it, and hand GRSS and OrbFit their start through it",
            d.iterations,
            d.converged
        );
    }
}
