//! Which g(r) law applies when JPL's SBDB record lists A terms and no g(r) parameters: decided by
//! measurement against the sealed Horizons vectors, never by class or designation.
//!
//! For every catalog object with an A term and no `ALN`/`R0`/`NM`/`NN`/`NK` in its record, the
//! engine propagates the catalog state (offline, the registered kernel set) from the catalog epoch
//! with JPL's A terms (and DT where the record has one) under (a) the Marsden water-ice law and
//! (b) the inverse-square law \\( g = (1\,\mathrm{au}/r)^2 \\), and each result is compared with the
//! sealed Horizons vector at every rung (plus and minus 5, 10 and 15 years) that the snapshot
//! holds. The law whose worst-rung distance is smaller is the one the data support; when both
//! are within [`INDISTINGUISHABLE_KM`] of Horizons, or of each other, the data do not separate
//! them and the test says so instead of choosing.
//!
//! Run: `EMPYREAN_OFFLINE=1 cargo test --features kernel-tests --test nongrav_law_measurement
//! -- --nocapture` (the table is printed).
#![cfg(feature = "kernel-tests")]

use std::path::Path;

use empyrean::{Epoch, ForceModelTier, Frame, Origin, PropagationConfig};
use empyrean_validation::{catalog, horizons_ref, jpl_fit, plan, seed};

/// Two laws within this many km of each other at every rung (a few metres) are not separated.
const INDISTINGUISHABLE_KM: f64 = 0.005;
const RUNGS_DAYS: [f64; 6] = [-5475.0, -3650.0, -1825.0, 1825.0, 3650.0, 5475.0];

struct Measure {
    object: String,
    /// Per rung: (dt, km from Horizons under water-ice, km under inverse-square).
    rungs: Vec<(f64, f64, f64)>,
}

fn measure() -> Vec<Measure> {
    assert_eq!(std::env::var("EMPYREAN_OFFLINE").as_deref(), Ok("1"));
    let ctx = empyrean::Context::from_data_dir_with(
        None,
        empyrean::DataDirOptions {
            refresh: false,
            ..empyrean::DataDirOptions::default()
        },
    )
    .expect("the registered kernel set");
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let sbdb = root.join("fixtures/sbdb");
    let hz = root.join("fixtures/horizons");
    let water = [
        seed::JPL_DEFAULT_ALN,
        seed::JPL_DEFAULT_R0,
        seed::JPL_DEFAULT_NM,
        seed::JPL_DEFAULT_NN,
        seed::JPL_DEFAULT_NK,
    ];
    let inverse_square = [1.0, 1.0, 2.0, 0.0, 0.0];
    let mut out = Vec::new();
    for obj in catalog::all_objects() {
        let ng = seed::load_nongrav(obj.sbdb_query, &sbdb).unwrap();
        let has_a = ng.a1 != 0.0 || ng.a2 != 0.0 || ng.a3 != 0.0;
        if !has_a || ng.g_defaulted.len() != 5 {
            continue;
        }
        let Some(sd) = seed::load(obj.sbdb_query, &sbdb).unwrap() else {
            continue;
        };
        assert!(
            plan::self_perturber_naif_ids(obj).is_empty(),
            "{}: a self-perturber needs its own exclusion list",
            obj.name
        );
        let start = |g: [f64; 5]| {
            let s =
                jpl_fit::catalog_state(&ctx, &sd, [ng.a1, ng.a2, ng.a3], Some(g), ng.dt).unwrap();
            let mut o = empyrean::Orbit::new(empyrean::CoordinateState {
                epoch: Epoch::from_mjd_tdb(sd.epoch_mjd_tdb),
                elements: s,
                covariance: None,
                representation: empyrean::Representation::Cartesian,
                frame: Frame::ICRF,
                origin: Origin::SSB,
            });
            o = o
                .with_nongrav(ng.a1, ng.a2, ng.a3)
                .with_g_function(g[0], g[1], g[2], g[3], g[4])
                .with_non_grav_dt(ng.dt);
            o
        };
        let mut rungs = Vec::new();
        for dt in RUNGS_DAYS {
            let target = sd.epoch_mjd_tdb + dt;
            let Ok(h) = horizons_ref::read_vectors(&hz, obj.horizons_command, target) else {
                continue;
            };
            let dist = |g: [f64; 5]| {
                let cfg = PropagationConfig {
                    force_model: ForceModelTier::Standard,
                    excluded_perturbers: Vec::new(),
                    frame: Frame::ICRF,
                    ..PropagationConfig::default()
                };
                let r = ctx
                    .propagate(&[start(g)], &[Epoch::from_mjd_tdb(target)], &cfg)
                    .unwrap();
                let p = r.states[0].position;
                ((p[0] - h.pos_au[0]).powi(2)
                    + (p[1] - h.pos_au[1]).powi(2)
                    + (p[2] - h.pos_au[2]).powi(2))
                .sqrt()
                    * empyrean_validation::compare::AU_KM
            };
            rungs.push((dt, dist(water), dist(inverse_square)));
        }
        out.push(Measure {
            object: obj.name.to_string(),
            rungs,
        });
    }
    out
}

/// `Some(true)` water-ice, `Some(false)` inverse-square, `None` the data do not separate them.
fn verdict(m: &Measure) -> Option<bool> {
    let sep = m
        .rungs
        .iter()
        .map(|r| (r.1 - r.2).abs())
        .fold(0.0, f64::max);
    let both_near = m
        .rungs
        .iter()
        .all(|r| r.1 < INDISTINGUISHABLE_KM && r.2 < INDISTINGUISHABLE_KM);
    if sep < INDISTINGUISHABLE_KM || both_near {
        return None;
    }
    let (w, i): (f64, f64) = m
        .rungs
        .iter()
        .fold((0.0, 0.0), |a, r| (a.0 + r.1, a.1 + r.2));
    Some(w < i)
}

#[test]
fn the_law_that_matches_horizons_is_chosen_by_measurement() {
    let ms = measure();
    assert!(!ms.is_empty(), "objects with A terms and no g(r)");
    println!("object | dt (d) | km from Horizons: water-ice | inverse-square");
    for m in &ms {
        for (dt, w, i) in &m.rungs {
            println!("{} | {dt:+.0} | {w:.4} | {i:.4}", m.object);
        }
        println!(
            "{} -> {}",
            m.object,
            match verdict(m) {
                Some(true) => "water-ice matches Horizons",
                Some(false) => "inverse-square matches Horizons",
                None => "the data do not separate the laws",
            }
        );
        assert!(!m.rungs.is_empty(), "{}: no sealed rung", m.object);
        // The suite's choice (`seed::JPL_DEFAULT_*`, the water-ice law, for a record that omits
        // g(r)) is the one the data support at every object, Toutatis included: the measurement
        // is what fails if a later snapshot says otherwise.
        assert_eq!(
            verdict(m),
            Some(true),
            "{}: the data do not support the water-ice default",
            m.object
        );
    }
}

/// The verdict function itself can fail: laws that match, or that Horizons cannot separate.
#[test]
fn the_verdict_separates_and_declines_to_choose() {
    let m = |rungs: Vec<(f64, f64, f64)>| Measure {
        object: "x".into(),
        rungs,
    };
    assert_eq!(
        verdict(&m(vec![(1.0, 0.1, 50.0), (2.0, 0.2, 90.0)])),
        Some(true)
    );
    assert_eq!(
        verdict(&m(vec![(1.0, 50.0, 0.1), (2.0, 90.0, 0.2)])),
        Some(false)
    );
    assert_eq!(verdict(&m(vec![(1.0, 0.001, 0.002)])), None);
    assert_eq!(verdict(&m(vec![(1.0, 7.0, 7.001)])), None);
}
