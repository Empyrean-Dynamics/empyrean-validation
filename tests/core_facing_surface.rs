//! Compile-time guard on the surface empyrean-core consumes.
//!
//! `empyrean-core`'s `validate` channel uses this crate as a LIBRARY, with
//! `default-features = false`. Core is released before the distribution, so the
//! library must not need the `empyrean` crate on that path. If an item core
//! uses grows an `empyrean::` dependency, or is moved behind the `distribution`
//! feature, the no-default-features build fails here, by name, instead of
//! quietly bringing the dependency back.
//!
//! The file is `cfg(not(feature = "distribution"))`: with the default feature on
//! it compiles to an empty test binary. CI runs it with
//! `cargo test --no-default-features --test core_facing_surface`.
//!
//! Core uses exactly: `schema::{InputCovariance, input_cov_source,
//! ValidationPlan, ValidationResult, uncertainty_modes, orbit_status,
//! test_types}`,
//! `seed::method_carries_covariance` and `compare::AU_KM`. The test also names
//! the catalog, the plan strip and the method and arm vocabulary, which core
//! reads through the plan.
//!
//! What this proves: each name below resolves with the feature off. What it does
//! not prove: that the behaviour of an item is unchanged (the schema and seed
//! unit tests do that), or that a name removed from this file is still
//! reachable. Removing a name from the guard weakens the guard; it does not fail
//! the build. The no-default-features library build is the check that catches a
//! leak into an item's body.

#![cfg(not(feature = "distribution"))]

use empyrean_validation::catalog;
use empyrean_validation::compare::AU_KM;
use empyrean_validation::plan::strip_to_plan;
use empyrean_validation::schema::{
    InputCovariance, ValidationPlan, ValidationResult, input_cov_source, orbit_status,
    test_types as tt, uncertainty_modes as um,
};
use empyrean_validation::seed::method_carries_covariance;

#[test]
fn core_facing_metric_helper_is_reachable() {
    // `compare::AU_KM`: the au to km scale. `black_box` keeps this a runtime
    // read, not a const assertion.
    assert!(std::hint::black_box(AU_KM).is_finite());
}

#[test]
fn core_facing_schema_types_are_reachable() {
    // `ValidationResult` (built via `empty`, with its `notes` field and
    // `propagation_uncertainty`) and the `ValidationPlan` alias: the row shape
    // the core channel emits and the plan it replays.
    let mut r = ValidationResult::empty();
    r.notes = "guard".to_string();
    r.propagation_uncertainty = Some(um::NONE_DETECTION_ON.to_string());
    let plan: ValidationPlan = vec![r];
    assert_eq!(plan.len(), 1);
}

#[test]
fn core_facing_input_covariance_is_nameable() {
    // `InputCovariance` is the seed a row carries; core names the type. Naming it
    // in a signature is enough to keep it on the surface.
    fn takes(_seed: Option<&InputCovariance>) {}
    takes(None);
}

#[test]
fn core_facing_input_cov_source_is_reachable() {
    // `schema::input_cov_source`: the provenance values a seeded row carries.
    let src = input_cov_source::sbdb("JPL 220");
    assert_eq!(input_cov_source::sbdb_orbit_id(&src), Some("JPL 220"));
    assert_ne!(
        input_cov_source::NONE,
        input_cov_source::NOT_RUN_NO_COVARIANCE
    );
}

#[test]
fn core_facing_seed_predicate_is_reachable() {
    // `seed::method_carries_covariance`: which methods start from a covariance.
    assert!(!method_carries_covariance(um::NONE));
    assert!(method_carries_covariance(um::FIRST_ORDER));
}

#[test]
fn core_facing_test_type_tags_are_reachable() {
    // Every test-type tag the core channel dispatches on.
    let _tags: [&str; 5] = [
        tt::PROPAGATION,
        tt::EPHEMERIS,
        tt::ORBIT_DETERMINATION,
        tt::ORBIT_DETERMINATION_TRANSPORT,
        tt::NON_GRAV_RECOVERY,
    ];
}

#[test]
fn core_facing_orbit_status_vocabulary_is_reachable() {
    // `orbit_status`: the per-orbit status tags a row reports.
    assert!(!orbit_status::COVARIANCE_ABSENT.is_empty());
}

#[test]
fn core_facing_uncertainty_vocabulary_is_reachable() {
    // The composite method and arm vocabulary a row's resolved method is
    // composed from: the method and arm tables, the two decomposers, `compose`.
    let _methods: [&str; 7] = um::METHODS;
    let _arms: [&str; 3] = um::ARMS;
    let tag = um::compose(um::FIRST_ORDER, um::DETECTION_ON);
    assert_eq!(um::method_of(&tag), Some(um::FIRST_ORDER));
    assert_eq!(um::arm_of(&tag), Some(um::DETECTION_ON));
    let _samples: u32 = um::MONTE_CARLO_SAMPLE_COUNT;
    let _seed: u64 = um::MONTE_CARLO_SEED;
}

#[test]
fn the_catalog_and_the_plan_strip_need_no_distribution() {
    assert!(!catalog::all_objects().is_empty());
    let (plan, _drops) = strip_to_plan(&[]).expect("an empty plan strips to an empty plan");
    assert!(plan.is_empty());
}
