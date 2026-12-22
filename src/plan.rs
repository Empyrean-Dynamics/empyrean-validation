//! Canonical-plan generator.
//!
//! [`build_plan`] reads the [`crate::catalog`], queries JPL SBDB for
//! initial conditions and non-gravitational parameters, reads the sealed
//! Horizons references (state vectors and observer tables at every
//! `(object, dt)`) with the suite's own reader ([`crate::horizons_ref`], never
//! the engine's Horizons client), and emits a [`ValidationPlan`] (`Vec<ValidationResult>`
//! with `channel = "plan"`) that every replay channel consumes.
//!
//! # Inputs come from the pinned snapshot, never the network
//!
//! SBDB goes through the published `empyrean` crate's disk-cached client
//! (`cache_dir`-keyed); the Horizons references are read by
//! [`crate::horizons_ref`] from the snapshot's files directly. The suite points
//! both at the pinned inputs snapshot on disk (`fixtures/sbdb`,
//! `fixtures/horizons`) and seals the JPL and MPC hosts, so nothing reaches the
//! network. A reference that misses the snapshot
//! is a gap in the pinned inputs, not a transient outage: [`build_plan`] fails
//! the whole plan naming the object, the product and the lookup key (see
//! [`crate::inputs`]) rather than dropping the object, so a short reference can
//! never look complete.
//!
//! One absence is not a gap: Horizons itself declining an ephemeris before the start of an
//! object's span, sealed in the snapshot as the refusal ([`crate::horizons_ref::RefError::OutsideSpan`]).
//! The rows at that horizon (and observer) are dropped by name, for every tool alike
//! ([`crate::schema::NoReferenceRow`]); every other row of the object is planned as usual.
//!
//! # Plan row shape
//!
//! Every plan row carries:
//!
//! - **Test identity** (`object`, `population`, `epoch_mjd_tdb`, `dt_days`,
//!   `t_mjd_tdb`, `force_model`, `test_type`, `observer`, …)
//! - **Initial conditions** (`ic_*` — Cartesian state, A1/A2/A3, g(r) tuple,
//!   non-grav time-delay)
//! - **Reference values** (`ref_*` — Horizons truth at the target epoch)
//! - **Input covariance** (`input_cov_source`, `input_cov`): every row that runs
//!   an uncertainty method starts from the object's own JPL SBDB covariance in
//!   the pinned snapshot, with the state of the same solution and epoch
//!   ([`crate::seed`]); `input_cov_source` is `sbdb:<orbit_id>`. A `none` row
//!   carries source `none` and no covariance. The suite never makes a
//!   covariance up: an object whose SBDB record publishes none has its
//!   uncertainty rows planned but not run, with the reason "no published
//!   covariance"
//! - `channel = "plan"`
//! - All `emp_*` and channel-specific output fields nulled
//!
//! Replay channels overwrite `channel`, `timestamp`, and the `emp_*`
//! fields with their own results when consuming the plan.
//!
//! # Method-tag vocabulary
//!
//! Each row's `propagation_uncertainty` is a composite `<method>_<arm>` tag
//! (see [`crate::schema::uncertainty_modes`]): a method prefix — `none`,
//! `first_order`, `second_order`, `auto`, `sigma_point`, `monte_carlo`,
//! `gaussian_mixture` — and a detection/timing arm — `detection_on`,
//! `detection_off`, `detection_off_assist_default_like`. The canonical plan
//! carries the `detection_on` arm of every method ([`PLAN_UNCERTAINTY_AXES`]);
//! the `detection_off` / tolerance arms are derived from it by the `arm-plan`
//! CLI command for the two methods main benchmarked (`none`, `first_order`).
//!
//! A result file written before the composite vocabulary landed carries the
//! previous tag spellings (main's `f64_`-prefixed and sample-counted
//! Monte-Carlo names, or the widening's bare suffix-free method tags); the
//! report keys the method matrix on the tag, so those rows read as an unknown
//! method — "not produced" at every method cell — until the run is
//! regenerated. Re-run the plan and channels to refresh them.

#[cfg(feature = "distribution")]
use std::collections::HashMap;

#[cfg(feature = "distribution")]
use crate::horizons_ref::ObserverRef;

#[cfg(feature = "distribution")]
use crate::catalog::{DEFAULT_DT_DAYS, OBSERVER_CODES};
use crate::catalog::{ValidationObject, is_close_approach};
#[cfg(feature = "distribution")]
use crate::schema::NoReferenceRow;
#[cfg(feature = "distribution")]
use crate::schema::{ValidationPlan, ValidationResult};
use crate::schema::{channels, test_types, uncertainty_modes};

/// Plan-generation configuration.
#[derive(Debug, Clone)]
pub struct PlanConfig {
    /// Force-model tier names emitted on plan rows. Each tier produces
    /// its own row per (object, dt) combination.
    pub tiers: Vec<String>,
    /// When `true`, emit one prop+eph row per uncertainty method — the full
    /// engine method axis (`none`, first- and second-order, `auto`,
    /// sigma-point, Monte-Carlo, plus Gaussian-mixture on the close-approach
    /// objects), each under its `detection_on` arm — so the replay channels
    /// exercise every method. When `false`, only `none_detection_on` rows are
    /// emitted (benchmark mode for head-to-head comparison with external
    /// propagators that don't propagate covariance).
    /// The exact per-object method set is [`plan_methods_for_object`].
    pub uncertainty_axis: bool,
}

impl Default for PlanConfig {
    fn default() -> Self {
        Self {
            tiers: vec!["standard".to_string()],
            uncertainty_axis: true,
        }
    }
}

/// Build the canonical validation plan.
///
/// For every object in `objects`:
///
/// 1. Fetch its SBDB record (epoch + non-grav parameters).
/// 2. Fetch its Horizons IC at the SBDB epoch.
/// 3. For every `dt` in the object's grid (`obj.dt_days` or
///    [`DEFAULT_DT_DAYS`] as fallback), fetch Horizons vectors and an
///    ephemeris record from observer code [`OBSERVER_CODES`]`[0]`
///    (`W84` — CTIO 4m).
/// 4. Emit propagation plan rows for every `(object, dt, tier, method)` and
///    ephemeris plan rows for every `(object, observer, dt, method)`,
///    where `method` ranges over [`plan_methods_for_object`] (composed with
///    the `detection_on` arm) — the full uncertainty-method axis when
///    `config.uncertainty_axis` is true, `none` only otherwise.
/// 5. For objects with `skip_od == false`, emit one OD plan row per
///    tier.
///
/// Every row type carries `excluded_perturbers_naif` populated for
/// self-perturbers (NAIF id = 2_000_000 + asteroid number). A body must not
/// perturb itself whichever question the row asks — see
/// [`self_perturber_naif_ids`].
///
/// The inputs are read from the pinned snapshot (see the module docs): a
/// query that misses it fails the whole plan with a named error ([`Err`]),
/// rather than skipping the object, so the plan is either the full catalog or
/// an explicit failure naming the missing input.
///
/// Needs the `distribution` feature: the SBDB query client lives in
/// the `empyrean` wrapper.
#[cfg(feature = "distribution")]
pub fn fetch_sbdb_only(
    objects: &[&ValidationObject],
    sbdb_cache_dir: &std::path::Path,
) -> Result<usize, String> {
    use crate::inputs::{InputProduct, missing_input};
    // The mint legs fetch SBDB only: the Horizons references come from the suite's own client
    // (`scripts/horizons_mint.py`), never from the engine's, so JPL is not loaded twice and
    // nothing of the engine's Horizons client reaches the snapshot.
    let mut n = 0;
    for obj in objects {
        match empyrean::query_sbdb(&[obj.sbdb_query], Some(sbdb_cache_dir)) {
            Ok(b) if !b.orbits.is_empty() => n += 1,
            Ok(_) => {
                return Err(missing_input(
                    obj.name,
                    InputProduct::Sbdb,
                    obj.sbdb_query,
                    sbdb_cache_dir,
                    "SBDB query returned no orbits",
                ));
            }
            Err(e) => {
                return Err(missing_input(
                    obj.name,
                    InputProduct::Sbdb,
                    obj.sbdb_query,
                    sbdb_cache_dir,
                    &e.to_string(),
                ));
            }
        }
    }
    Ok(n)
}

/// Build the plan from the pinned inputs snapshot, and name every row it drops for want of a JPL
/// reference.
///
/// A horizon whose reference the snapshot seals as Horizons declining it
/// ([`RefError::OutsideSpan`]) has none of its rows planned, for any tool and any uncertainty
/// method: the second value names each of them, with Horizons' boundary
/// ([`NoReferenceRow`]). Every other horizon of the object is planned as usual, and the object's
/// orbit-determination rows are unaffected. The initial state at the catalog epoch cannot be
/// dropped: with no reference there the whole plan fails by name.
#[cfg(feature = "distribution")]
pub fn build_plan(
    objects: &[&ValidationObject],
    config: &PlanConfig,
    sbdb_cache_dir: &std::path::Path,
    horizons_cache_dir: &std::path::Path,
    engine: &dyn crate::adapter::Engine,
) -> Result<(ValidationPlan, Vec<NoReferenceRow>), String> {
    use crate::horizons_ref::{RefError, read_observer, read_vectors};
    use crate::inputs::{InputProduct, missing_input};
    let timestamp = chrono::Utc::now().to_rfc3339();
    let mut plan: ValidationPlan = Vec::new();
    let mut no_reference: Vec<NoReferenceRow> = Vec::new();

    eprintln!("Fetching initial conditions and reference values...");

    for obj in objects {
        // 1. JPL's non-gravitational model, read raw from the pinned SBDB record. The engine's
        //    SBDB reader is never consulted for a reference (its Marsden alpha is 0.1113, not
        //    JPL's 0.1112620426: bead empyrean-xm3k8).
        let jpl_ng = crate::seed::load_nongrav(obj.sbdb_query, sbdb_cache_dir).map_err(|e| {
            missing_input(
                obj.name,
                InputProduct::Sbdb,
                obj.sbdb_query,
                sbdb_cache_dir,
                &e,
            )
        })?;
        // The catalog epoch is the epoch SBDB publishes its state and covariance together (the
        // covariance block's), never the orbit-element epoch: every Horizons reference below is
        // built at it plus each dt. An object whose record publishes no covariance has no catalog
        // epoch and is refused by name.
        let seed = crate::seed::load(obj.sbdb_query, sbdb_cache_dir)
            .map_err(|e| format!("{}: SBDB covariance: {e}", obj.name))?;
        let epoch = match seed.as_ref() {
            Some(sd) => sd.epoch_mjd_tdb,
            None => {
                return Err(format!(
                    "{}: the SBDB record publishes no covariance, so the object has no catalog \
                     epoch; refused by name",
                    obj.name
                ));
            }
        };

        // 2. No initial state here. A row starts from the CATALOG state (JPL's SBDB state at the
        //    catalog epoch, converted by the engine), which `jpl_fit::apply_catalog_state` sets and
        //    refuses by name when it cannot; the plan never carries Horizons' vector as a row's start
        //    (it used to, until the caller overwrote it: a plan built and used without that step
        //    started every row from the reference it is compared with, review E14). Horizons is the
        //    reference at each horizon below, the dt = 0 one included.

        // JPL's Marsden terms, exactly as SBDB lists them (A1..A3, DT, ALN, R0, NM, NN, NK); a
        // g(r) parameter the record omits takes the Marsden water-sublimation constant
        // (`seed::JPL_DEFAULT_*`; JPL documents no default, the choice is measured).
        let (a1, a2, a3, g_alpha, g_r0, g_m, g_n, g_k, ng_dt) = (
            jpl_ng.a1,
            jpl_ng.a2,
            jpl_ng.a3,
            jpl_ng.g[0],
            jpl_ng.g[1],
            jpl_ng.g[2],
            jpl_ng.g[3],
            jpl_ng.g[4],
            jpl_ng.dt,
        );

        eprintln!(
            "  {}: catalog epoch={:.1} MJD TDB (a1={:.2e}, dt={:?})",
            obj.name, epoch, a1, ng_dt
        );

        // 3. Per-dt Horizons fetches.
        let dt_list = obj.dt_days.unwrap_or(DEFAULT_DT_DAYS);
        let mut horizons_vectors: HashMap<i64, ([f64; 3], [f64; 3])> = HashMap::new();
        // Sun's SSB state at each target epoch (Horizons command "10").
        // Carried on propagation rows so Sun-centered external tools
        // (OpenOrb's heliocentric orbit convention) can convert to/from the
        // plan's SSB frame without their own planetary ephemeris.
        let mut sun_vectors: HashMap<i64, ([f64; 3], [f64; 3])> = HashMap::new();
        for &dt in dt_list {
            let target = epoch + dt;
            match read_vectors(horizons_cache_dir, obj.horizons_command, target) {
                Ok(h) => {
                    horizons_vectors.insert(dt as i64, (h.pos_au, h.vel_au_d));
                }
                // Horizons declines here: no row of this horizon is planned, for any tool.
                Err(e @ RefError::OutsideSpan { .. }) => {
                    no_reference.push(NoReferenceRow {
                        object: obj.name.to_string(),
                        test_type: "propagation".to_string(),
                        dt_days: dt,
                        observer: None,
                        reason: e.no_reference_reason().unwrap_or_default(),
                    });
                    continue;
                }
                Err(e) => return Err(e.for_object(obj.name, InputProduct::HorizonsVectors)),
            }
            match read_vectors(horizons_cache_dir, "10", target) {
                Ok(h) => {
                    sun_vectors.insert(dt as i64, (h.pos_au, h.vel_au_d));
                }
                Err(e) => return Err(e.for_object(obj.name, InputProduct::HorizonsVectors)),
            }
        }

        // Ephemeris (RA/Dec) is observer-dependent (topocentric parallax /
        // light-time), so fetch it from every site in OBSERVER_CODES; the
        // report averages the pairwise sky-plane separation over the sites.
        // (Propagation state vectors above are observer-independent — one
        // per (object, dt) — so they are not looped over observers.)
        let mut horizons_ephemeris: HashMap<(&str, i64), ObserverRef> = HashMap::new();
        for &obs in OBSERVER_CODES {
            // The whole dt grid, epoch included: the rust runner queries and
            // validates the ephemeris at dt = 0 too, so the from-scratch plan
            // must carry every (observer, dt) to match the stripped reference.
            for &dt in dt_list {
                let target = epoch + dt;
                match read_observer(
                    engine,
                    horizons_cache_dir,
                    obj.horizons_command,
                    obs,
                    target,
                ) {
                    Ok(r) => {
                        horizons_ephemeris.insert((obs, dt as i64), r);
                    }
                    Err(e @ RefError::OutsideSpan { .. }) => {
                        no_reference.push(NoReferenceRow {
                            object: obj.name.to_string(),
                            test_type: "ephemeris".to_string(),
                            dt_days: dt,
                            observer: Some(obs.to_string()),
                            reason: e.no_reference_reason().unwrap_or_default(),
                        });
                    }
                    Err(e) => return Err(e.for_object(obj.name, InputProduct::HorizonsEphemeris)),
                }
            }
        }

        // The uncertainty-method axis for this object: every method on prop
        // and eph, with the Gaussian-mixture method added only for a
        // close-approach object (see [`plan_methods_for_object`]).
        let methods = plan_methods_for_object(obj, config.uncertainty_axis);

        // 4a. Propagation plan rows.
        for tier in &config.tiers {
            for &dt in dt_list {
                let Some(&(ref_pos, ref_vel)) = horizons_vectors.get(&(dt as i64)) else {
                    continue;
                };
                for &method in &methods {
                    let tag = uncertainty_modes::compose(method, uncertainty_modes::DETECTION_ON);
                    let mut row = propagation_plan_row(
                        obj,
                        epoch,
                        dt,
                        tier,
                        (a1, a2, a3, g_alpha, g_r0, g_m, g_n, g_k, ng_dt),
                        ref_pos,
                        ref_vel,
                        sun_vectors.get(&(dt as i64)).copied(),
                        Some(&tag),
                        &timestamp,
                    );
                    crate::seed::stamp(&mut row, method, seed.as_ref());
                    plan.push(row);
                }
            }
        }

        // 4b. Ephemeris plan rows (only the Standard tier — matches the
        // existing rust runner's behaviour where ephemeris validation
        // doesn't iterate force-model tiers).
        for &obs in OBSERVER_CODES {
            for &dt in dt_list {
                let Some(hor) = horizons_ephemeris.get(&(obs, dt as i64)) else {
                    continue;
                };
                for &method in &methods {
                    let tag = uncertainty_modes::compose(method, uncertainty_modes::DETECTION_ON);
                    let mut row = ephemeris_plan_row(
                        obj,
                        epoch,
                        dt,
                        obs,
                        (a1, a2, a3, g_alpha, g_r0, g_m, g_n, g_k, ng_dt),
                        hor,
                        Some(&tag),
                        &timestamp,
                    );
                    crate::seed::stamp(&mut row, method, seed.as_ref());
                    plan.push(row);
                }
            }
        }

        // 5. OD plan rows (the fit and its post-fit transport, each under the
        // object's method list — ruling 9). See [`od_plan_rows`].
        for tier in &config.tiers {
            plan.extend(od_plan_rows(obj, tier, config.uncertainty_axis, &timestamp));
        }

        // Radar OD plan rows: a second, optical+radar fit for every object
        // that has a radar-augmented fixture in `fixtures/psv-radar/`. Emitted
        // from the catalog's [`crate::catalog::RADAR_FIXTURE_OBJECTS`] list —
        // generated, never hand-added — so the paired row exists for exactly
        // the objects whose fixture carries a `<radar>` table. Every replay
        // channel loads the psv-radar fixture and folds its delay/Doppler
        // records into the same fit as the optical row, so the two rows differ
        // only by the observations, not the configuration.
        if crate::catalog::has_radar_fixture(obj.name) {
            for tier in &config.tiers {
                plan.push(od_radar_plan_row(obj, tier, &timestamp));
            }
        }
    }

    eprintln!("Plan: {} rows", plan.len());
    for n in &no_reference {
        eprintln!(
            "  dropped, no JPL reference: {} {} dt={}{}: {}",
            n.object,
            n.test_type,
            n.dt_days,
            n.observer
                .as_deref()
                .map(|o| format!(" observer {o}"))
                .unwrap_or_default(),
            n.reason
        );
    }
    Ok((plan, no_reference))
}

/// The uncertainty **methods** the plan emits for one object.
///
/// Returns bare method prefixes; the caller composes each with
/// [`uncertainty_modes::DETECTION_ON`] to form the row's composite tag, so the
/// emitted tags are exactly the [`PLAN_UNCERTAINTY_AXES`] whitelist (and every
/// row survives [`strip_to_plan`]).
///
/// Every object carries the deterministic and sampled methods; the Gaussian
/// mixture is added only for a close-approach object ([`is_close_approach`]),
/// because the engine splits a covariance into a mixture only at a close
/// approach — an
/// unsplit object delivers a single second-order Gaussian, which the
/// `second_order` row already covers. In benchmark mode
/// (`uncertainty_axis == false`) only the covariance-free `none` method is
/// emitted, matching the head-to-head external-propagator comparison.
pub fn plan_methods_for_object(
    obj: &ValidationObject,
    uncertainty_axis: bool,
) -> Vec<&'static str> {
    if !uncertainty_axis {
        return vec![uncertainty_modes::NONE];
    }
    let mut methods = vec![
        uncertainty_modes::NONE,
        uncertainty_modes::FIRST_ORDER,
        uncertainty_modes::SECOND_ORDER,
        uncertainty_modes::AUTO,
        uncertainty_modes::SIGMA_POINT,
        uncertainty_modes::MONTE_CARLO,
    ];
    if is_close_approach(obj.name) {
        methods.push(uncertainty_modes::GAUSSIAN_MIXTURE);
    }
    methods
}

/// The OD-seam plan rows for one object and force tier (ruling 9).
///
/// `skip_od` is purely advisory: self-perturbers are handled by the
/// `excluded_perturbers_naif` field the runner honors, not by dropping the row
/// from the plan, so every object gets its OD rows regardless of the flag. (The
/// flag predates the runner honoring exclusions; the plan tells the runner
/// which perturbers to exclude, the runner does the fit.)
///
/// The method axis rides TWO row kinds, each crossed with the object's method
/// list ([`plan_methods_for_object`]):
/// * the **fit** ([`test_types::ORBIT_DETERMINATION`]), tagged with the
///   requested method, and
/// * the **post-fit transport** of its covariance
///   ([`test_types::ORBIT_DETERMINATION_TRANSPORT`]), tagged with the method the
///   covariance is transported under.
///
/// The plan emits the full axis on both seams; the runner reports the engine's
/// outcome per method (a refusal-by-name is a row with a status, never a
/// dropped row). The leading **legacy untagged** fit row (method `None`) is
/// KEPT: tagging it would add a `propagation_uncertainty` key the pinned v0.7.0
/// consumer never saw, changing its bytes. It rides alongside the tagged rows,
/// so the `first_order` fit row reproduces its work; the follow-up
/// runner commit retires this untagged row once the runner reads the method tag
/// off the fit rows.
///
/// In benchmark mode (`uncertainty_axis == false`) only the legacy untagged fit
/// row is emitted — the method axis is off, as it is for prop/eph.
#[cfg(feature = "distribution")]
fn od_plan_rows(
    obj: &ValidationObject,
    tier: &str,
    uncertainty_axis: bool,
    timestamp: &str,
) -> Vec<ValidationResult> {
    let mut rows = vec![od_plan_row(
        obj,
        tier,
        test_types::ORBIT_DETERMINATION,
        None,
        timestamp,
    )];
    if uncertainty_axis {
        for &method in &plan_methods_for_object(obj, true) {
            let tag = uncertainty_modes::compose(method, uncertainty_modes::DETECTION_ON);
            rows.push(od_plan_row(
                obj,
                tier,
                test_types::ORBIT_DETERMINATION,
                Some(&tag),
                timestamp,
            ));
            rows.push(od_plan_row(
                obj,
                tier,
                test_types::ORBIT_DETERMINATION_TRANSPORT,
                Some(&tag),
                timestamp,
            ));
        }
    }
    rows
}

/// Build a single propagation plan row.
#[cfg(feature = "distribution")]
#[allow(clippy::too_many_arguments)]
fn propagation_plan_row(
    obj: &ValidationObject,
    epoch: f64,
    dt: f64,
    tier: &str,
    nongrav: (f64, f64, f64, f64, f64, f64, f64, f64, Option<f64>),
    ref_pos: [f64; 3],
    ref_vel: [f64; 3],
    sun: Option<([f64; 3], [f64; 3])>,
    uncertainty: Option<&str>,
    timestamp: &str,
) -> ValidationResult {
    let (a1, a2, a3, g_alpha, g_r0, g_m, g_n, g_k, ng_dt) = nongrav;
    let mut r = ValidationResult::empty();
    r.object = obj.name.to_string();
    r.population = obj.population.to_string();
    r.epoch_mjd_tdb = epoch;
    r.dt_days = dt;
    r.t_mjd_tdb = epoch + dt;
    r.force_model = tier.to_string();
    r.test_type = test_types::PROPAGATION.to_string();
    r.channel = channels::PLAN.to_string();
    // The start state is set by `jpl_fit::apply_catalog_state`, never here.
    r.ic_pos_au = None;
    r.ic_vel_au_d = None;
    r.ic_a1 = Some(a1);
    r.ic_a2 = Some(a2);
    r.ic_a3 = Some(a3);
    r.ic_g_alpha = Some(g_alpha);
    r.ic_g_r0 = Some(g_r0);
    r.ic_g_m = Some(g_m);
    r.ic_g_n = Some(g_n);
    r.ic_g_k = Some(g_k);
    r.ic_non_grav_dt = ng_dt;
    r.ref_pos_au = Some(ref_pos);
    r.ref_vel_au_d = Some(ref_vel);
    r.ref_sun_pos_au = sun.map(|(p, _)| p);
    r.ref_sun_vel_au_d = sun.map(|(_, v)| v);
    r.excluded_perturbers_naif = self_perturber_naif_ids(obj);
    r.propagation_uncertainty = uncertainty.map(|s| s.to_string());
    r.timestamp = timestamp.to_string();
    r.notes = obj.notes.to_string();
    r
}

/// Build a single ephemeris plan row.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "distribution")]
fn ephemeris_plan_row(
    obj: &ValidationObject,
    epoch: f64,
    dt: f64,
    obs_code: &str,
    nongrav: (f64, f64, f64, f64, f64, f64, f64, f64, Option<f64>),
    hor: &ObserverRef,
    uncertainty: Option<&str>,
    timestamp: &str,
) -> ValidationResult {
    let (a1, a2, a3, g_alpha, g_r0, g_m, g_n, g_k, ng_dt) = nongrav;
    let mut r = ValidationResult::empty();
    r.object = obj.name.to_string();
    r.population = obj.population.to_string();
    r.epoch_mjd_tdb = epoch;
    r.dt_days = dt;
    r.t_mjd_tdb = epoch + dt;
    r.force_model = "standard".to_string();
    r.test_type = test_types::EPHEMERIS.to_string();
    r.channel = channels::PLAN.to_string();
    r.observer = Some(obs_code.to_string());
    // The start state is set by `jpl_fit::apply_catalog_state`, never here.
    r.ic_pos_au = None;
    r.ic_vel_au_d = None;
    r.ic_a1 = Some(a1);
    r.ic_a2 = Some(a2);
    r.ic_a3 = Some(a3);
    r.ic_g_alpha = Some(g_alpha);
    r.ic_g_r0 = Some(g_r0);
    r.ic_g_m = Some(g_m);
    r.ic_g_n = Some(g_n);
    r.ic_g_k = Some(g_k);
    r.ic_non_grav_dt = ng_dt;
    r.ref_ra_rad = Some(hor.ra_deg.to_radians());
    r.ref_dec_rad = Some(hor.dec_deg.to_radians());
    r.ref_rho_au = Some(hor.rho_au);
    // The wrapper reports light time as a plain f64 with NaN for
    // unavailable; preserve the Option semantics of the plan schema.
    r.ref_light_time_d = (!hor.light_time_days.is_nan()).then_some(hor.light_time_days);
    r.excluded_perturbers_naif = self_perturber_naif_ids(obj);
    r.propagation_uncertainty = uncertainty.map(|s| s.to_string());
    r.timestamp = timestamp.to_string();
    r.notes = obj.notes.to_string();
    r
}

/// Build a single OD-seam plan row: the fit
/// ([`test_types::ORBIT_DETERMINATION`]) or the post-fit transport of its
/// covariance ([`test_types::ORBIT_DETERMINATION_TRANSPORT`]), optionally tagged
/// with a requested uncertainty method.
///
/// Epoch/dt/t are `0.0` placeholders the OD runner fills in: the fit epoch, and
/// the transport's target epoch, are known only at run time (the transport
/// derives its target from the paired orbit, exactly as the orbit-vs-orbit
/// transport leg does today). `uncertainty == None` is the legacy untagged OD
/// fit row kept for byte-identity.
#[cfg(feature = "distribution")]
fn od_plan_row(
    obj: &ValidationObject,
    tier: &str,
    test_type: &str,
    uncertainty: Option<&str>,
    timestamp: &str,
) -> ValidationResult {
    let mut r = ValidationResult::empty();
    r.object = obj.name.to_string();
    r.population = obj.population.to_string();
    r.epoch_mjd_tdb = 0.0; // filled in by the OD runner
    r.dt_days = 0.0;
    r.t_mjd_tdb = 0.0;
    r.force_model = tier.to_string();
    r.test_type = test_type.to_string();
    r.channel = channels::PLAN.to_string();
    r.excluded_perturbers_naif = self_perturber_naif_ids(obj);
    r.propagation_uncertainty = uncertainty.map(|s| s.to_string());
    r.timestamp = timestamp.to_string();
    r.notes = obj.notes.to_string();
    r
}

/// Build a single radar OD plan row.
///
/// Identical to [`od_plan_row`] apart from the `test_type`
/// ([`test_types::ORBIT_DETERMINATION_RADAR`]): the plan row is a fit request,
/// not a fit result, and carries no initial condition or reference — the
/// replay channel seeds itself from the object's `fixtures/psv-radar/` fixture,
/// which is the same optical arc as the optical row plus a `<radar>`
/// delay/Doppler table. The two rows therefore ask for the same fit under the
/// same configuration, differing only in the observation set they load, which
/// is exactly the apples-to-apples optical-vs-radar comparison the report
/// pairs.
#[cfg(feature = "distribution")]
fn od_radar_plan_row(obj: &ValidationObject, tier: &str, timestamp: &str) -> ValidationResult {
    let mut r = ValidationResult::empty();
    r.object = obj.name.to_string();
    r.population = obj.population.to_string();
    r.epoch_mjd_tdb = 0.0; // filled in by the OD runner
    r.dt_days = 0.0;
    r.t_mjd_tdb = 0.0;
    r.force_model = tier.to_string();
    r.test_type = test_types::ORBIT_DETERMINATION_RADAR.to_string();
    r.channel = channels::PLAN.to_string();
    r.excluded_perturbers_naif = self_perturber_naif_ids(obj);
    r.timestamp = timestamp.to_string();
    r.notes = obj.notes.to_string();
    r
}

/// Return the NAIF IDs to exclude from the perturber set for this object,
/// whatever the row measures. For SB441-N16 self-perturbers (population
/// `"Self-Perturber"`), this is the body's own NAIF id (asteroid id =
/// 2_000_000 + IAU number, as encoded in `mpc_designation`). For other
/// objects, empty.
///
/// This was applied to OD rows only, on the reasoning that self-pull is a
/// fitting problem — it converges the fit to junk fixed points (Pallas RMS
/// 8000″, Iris RMS 149″). It is not: a body cannot perturb itself in any
/// calculation. On a propagation or ephemeris row, leaving the body in its
/// own perturber set puts the engine's ephemeris-overlap short-circuit in
/// play, and that short-circuit resamples the body's own SPK instead of
/// integrating. So those rows never measured propagation at all.
///
/// Shared with the rust runner so the plan and the channel that fills it in
/// cannot disagree about which bodies come out of the force model.
pub fn self_perturber_naif_ids(obj: &ValidationObject) -> Vec<i32> {
    if obj.population != "Self-Perturber" {
        return Vec::new();
    }
    obj.mpc_designation
        .parse::<i32>()
        .map(|n| vec![2_000_000 + n])
        .unwrap_or_default()
}

// ── Plan contract (the strip) ───────────────────────────────────────────
//
// `make plan` derives the canonical plan from the rust channel's own output
// rather than re-querying JPL, so the plan inherits whatever field set the
// rust runner happened to emit. That coupling broke the `core` reference
// channel: empyrean-core pins the v0.7.0 schema, whose `ValidationResult` is
// `#[serde(deny_unknown_fields)]`, and the rust runner had since gained
// `emp_pos_cov_au2`, `emp_radec_cov_arcsec2`, and `source_version`. The core
// channel aborted on the unknown keys, which failed the empyrean matrix job,
// which skipped reduce / gate / publish entirely.
//
// The subtlety that makes a blacklist unfixable: the old strip NULLED the
// fields it wanted to remove. `deny_unknown_fields` rejects on key PRESENCE,
// not on value — `"emp_pos_cov_au2": null` fails exactly as hard as a
// populated one. Adding fields to a clear list could never have fixed it.
//
// So the contract is inverted: an explicit whitelist of keys the plan may
// carry, with everything else POPPED. A field added to the rust runner
// tomorrow cannot reach a pinned consumer, because reaching the plan now
// requires being named here.
//
// One deliberate exception: `input_cov_source` and `input_cov` (the object's own
// SBDB covariance every uncertainty row starts from) are carried, because every
// replay channel has to start from the same bits and the plan is the only thing
// it reads. The pinned consumer (`empyrean-core`'s `validate-core`) does not know
// them and denies unknown fields, so it cannot read an uncertainty plan row until
// it moves to a harness that does; its own copy of the suite's old made-up
// covariance has to go in the same move. That is a loud failure of the core leg,
// which is the point: the alternative was a core channel quietly running a
// covariance of its own making beside rows that carry the real one.

/// Plan-contract keys whose **values are carried through**: test identity,
/// initial conditions, the input covariance every uncertainty row starts from,
/// and the Horizons reference values every replay channel compares against.
pub const PLAN_CARRIED_KEYS: [&str; 32] = [
    // Test identity
    "object",
    "population",
    "epoch_mjd_tdb",
    "dt_days",
    "t_mjd_tdb",
    "force_model",
    "test_type",
    "channel",
    "observer",
    "propagation_uncertainty",
    "excluded_perturbers_naif",
    "timestamp",
    "notes",
    // Initial conditions
    "ic_pos_au",
    "ic_vel_au_d",
    "ic_a1",
    "ic_a2",
    "ic_a3",
    "ic_g_alpha",
    "ic_g_r0",
    "ic_g_m",
    "ic_g_n",
    "ic_g_k",
    "ic_non_grav_dt",
    // Input covariance: the object's own SBDB covariance and the state of the
    // same solution every uncertainty row starts from (`seed`), and the source
    // that names it. A replay channel runs the row from exactly these.
    "input_cov_source",
    "input_cov",
    // Horizons reference values
    "ref_pos_au",
    "ref_vel_au_d",
    "ref_ra_rad",
    "ref_dec_rad",
    "ref_rho_au",
    "ref_light_time_d",
];

/// Plan-contract keys that are **present but null**.
///
/// These carry no plan data — they are result slots a channel fills in. They
/// cannot simply be popped: the schema does not mark them `#[serde(default)]`,
/// on the pinned v0.7.0 shape or the current one, so a channel output derived
/// from a plan missing them would fail to deserialize on a *missing* key
/// instead of an unknown one. Present-and-null is the only value that
/// satisfies both halves of the contract.
pub const PLAN_CLEARED_KEYS: [&str; 23] = [
    "emp_vs_horizons_km",
    "emp_pos_au",
    "emp_time_ms",
    "separation_arcsec",
    "d_ra_arcsec",
    "d_dec_arcsec",
    "d_rho_km",
    "d_light_time_s",
    "n_obs_used",
    "od_iterations",
    "od_converged",
    "od_rms_ra_arcsec",
    "od_rms_dec_arcsec",
    "od_rms_combined_arcsec",
    "od_chi2",
    "od_reduced_chi2",
    "assist_vs_horizons_km",
    "emp_vs_assist_km",
    "assist_time_ms",
    "speed_ratio",
    "findorb_rms_residual",
    "findorb_n_obs_used",
    "findorb_n_obs_rejected",
];

/// The composite tags the canonical plan carries — the `detection_on` arm of
/// the full engine method axis.
///
/// A plan row's [`ValidationResult::propagation_uncertainty`] is a composite
/// `<method>_<arm>` tag (see [`uncertainty_modes`]); the canonical plan is the
/// `detection_on` arm of all seven methods — the only arm with an accuracy
/// signal and the grid every replay channel reproduces. The `detection_off` /
/// tolerance arms are derived from this grid *after* the strip, by the
/// `arm-plan` CLI command, for the methods main benchmarked (`none`,
/// `first_order`); they are not part of the canonical plan, so [`strip_to_plan`]
/// keeps only the `detection_on` arm here.
///
/// This stays a **whitelist**, not an open gate: a method the rust runner
/// might gain later is not on the plan's axis until its `detection_on` tag is
/// named here, so it cannot silently become an unreplayable row every channel
/// is asked — and fails — to match. The whitelist governs which *tags* may
/// appear; [`build_plan`] (via [`plan_methods_for_object`]) governs which
/// objects emit which of them — `gaussian_mixture` reaches the plan only for
/// the close-approach objects ([`crate::catalog::CLOSE_APPROACH_OBJECTS`]).
///
/// `None` (the legacy untagged OD fit row) is always in the plan.
pub const PLAN_UNCERTAINTY_AXES: [&str; 7] = [
    uncertainty_modes::NONE_DETECTION_ON,
    uncertainty_modes::FIRST_ORDER_DETECTION_ON,
    uncertainty_modes::SECOND_ORDER_DETECTION_ON,
    uncertainty_modes::AUTO_DETECTION_ON,
    uncertainty_modes::SIGMA_POINT_DETECTION_ON,
    uncertainty_modes::MONTE_CARLO_DETECTION_ON,
    uncertainty_modes::GAUSSIAN_MIXTURE_DETECTION_ON,
];

/// Test types no replay channel can reproduce, and so must never reach the
/// plan.
///
/// `orbit_determination_radar` used to sit here: the rust runner emitted the
/// rows, but nothing else could replay them, so a plan carrying them made the
/// gate unsatisfiable for a reason unrelated to any regression. It left the
/// list when the python and cli drivers grew radar arms that load the object's
/// `fixtures/psv-radar/` fixture and fold its `<radar>` delay/Doppler table
/// into the fit:
///
/// - `runners/python/run.py` dispatches the `orbit_determination_radar` row to
///   the wheel's radar-folding `read_ades` path, and
/// - `runners/cli/drive.py` points the CLI runner's `od` command at the
///   psv-radar fixture (the runner reads radar through `read_ades`).
///
/// The reference channel has not: empyrean-core's `validate-core` has no
/// optical+radar arm and writes the row back empty (empyrean-core #26 stops
/// writing it, in no tag yet). The strip keeps the row because the channels
/// that can replay it should, and the report shows every attempt; but the
/// summary drops the declined reference row from the pairing, so with no
/// reference row to pair against, no
/// channel's radar row is compared by the gate, and its floor stays scoped to
/// `rust` (`empyrean-s1ab`; remaining work: a radar arm in `validate-core`,
/// then move the floor onto the strict channels).
///
/// The machinery ([`PlanExclusion::RustOnlyTestType`], the
/// [`PlanDrops::rust_only_test_type`] counter) stays: it is the generic guard
/// for the *next* test type that lands rust-first, kept so re-blacklisting is a
/// one-line, visible act rather than a rebuild.
///
/// # Why a blacklist when [`PLAN_UNCERTAINTY_AXES`] is a whitelist
///
/// The polarity is opposite on purpose, because the dangerous direction is
/// opposite. A new *uncertainty axis* is rust-only by default — whitelisting
/// means it cannot silently become every channel's problem. A new *test type*
/// is meant to be replayed by everyone — blacklisting means a new one reaches
/// the plan and fails loudly in the channels that cannot yet run it, instead of
/// silently vanishing from the plan and taking a whole test axis with it. That
/// silent-axis-deletion is the exact defect this list exists to guard against.
///
/// `covariance_realism` is on this list deliberately (not as debt): the
/// walk-forward family is reference-channel-only by design in v1 — its windows
/// are driven by the window manifest, not by plan rows, and no replay channel
/// has a walk arm.
pub const PLAN_RUST_ONLY_TEST_TYPES: [&str; 1] = [test_types::COVARIANCE_REALISM];

/// Why a channel-result row was excluded from the plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanExclusion {
    /// Row sits on a rust-only uncertainty axis ([`PLAN_UNCERTAINTY_AXES`]).
    UncertaintyAxis,
    /// Row is a rust-only test type ([`PLAN_RUST_ONLY_TEST_TYPES`]).
    RustOnlyTestType,
}

/// Rows [`strip_to_plan`] dropped, counted by reason.
///
/// Counted rather than merely discarded so the caller can print *what* it
/// removed and *why* — a strip that silently shrinks the plan is
/// indistinguishable from a strip that ate a live axis.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlanDrops {
    /// Rows dropped by [`PLAN_UNCERTAINTY_AXES`].
    pub uncertainty_axis: usize,
    /// Rows dropped by [`PLAN_RUST_ONLY_TEST_TYPES`].
    pub rust_only_test_type: usize,
}

impl PlanDrops {
    /// Total rows dropped, across every reason.
    pub fn total(&self) -> usize {
        self.uncertainty_axis + self.rust_only_test_type
    }
}

impl std::fmt::Display for PlanDrops {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} rust-only uncertainty-axis + {} rust-only test-type rows dropped",
            self.uncertainty_axis, self.rust_only_test_type
        )
    }
}

/// Why the plan must not carry this row, or `None` if it belongs in the plan.
///
/// One predicate for both exclusion rules so the strip has a single decision
/// point: a new rule is a new arm here plus a new [`PlanDrops`] counter, never a
/// second filtering pass somewhere else in the pipeline.
fn plan_exclusion(row: &serde_json::Map<String, serde_json::Value>) -> Option<PlanExclusion> {
    let on_plan_axis = match row.get("propagation_uncertainty") {
        None | Some(serde_json::Value::Null) => true,
        Some(serde_json::Value::String(s)) => PLAN_UNCERTAINTY_AXES.contains(&s.as_str()),
        Some(_) => false,
    };
    if !on_plan_axis {
        return Some(PlanExclusion::UncertaintyAxis);
    }
    if let Some(serde_json::Value::String(tt)) = row.get("test_type")
        && PLAN_RUST_ONLY_TEST_TYPES.contains(&tt.as_str())
    {
        return Some(PlanExclusion::RustOnlyTestType);
    }
    None
}

/// The catalog's own note for the object a result row names (empty when the
/// row names no object or the catalog does not hold it).
fn catalog_note_for(row: &serde_json::Map<String, serde_json::Value>) -> &'static str {
    row.get("object")
        .and_then(|o| o.as_str())
        .map(catalog_note_of)
        .unwrap_or("")
}

/// The catalog's own note for an object by name (empty when the catalog does
/// not hold it). Every result row's `notes` begins with this text; a runner
/// appends its outcome after it.
pub(crate) fn catalog_note_of(object: &str) -> &'static str {
    crate::catalog::filter_by_name(&[object])
        .first()
        .map(|o| o.notes)
        .unwrap_or("")
}

/// Reduce one channel-result row to the plan contract: carried keys keep their
/// values (except `notes`, which is the catalog's own note), cleared keys
/// become `null`, everything else is popped.
fn strip_row_to_plan_contract(
    row: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    for key in PLAN_CARRIED_KEYS {
        // A carried key absent from the input stays absent rather than
        // materialising as null — the input row is the authority on what it
        // measured, and a fabricated key is the failure mode this whole
        // function exists to prevent.
        if let Some(v) = row.get(key) {
            out.insert(key.to_string(), v.clone());
        }
    }
    for key in PLAN_CLEARED_KEYS {
        out.insert(key.to_string(), serde_json::Value::Null);
    }
    // The plan row's `notes` is the catalog's own note for the object, never the
    // rust channel's outcome text. The rust runner appends what the engine did
    // ("uncertainty method second_order refused by the engine", "radar
    // determine FAIL: ...") to the note, and every channel that echoes the plan's
    // notes would then show the rust outcome as its own. An object the catalog
    // does not hold has no note: the empty string, not rust's text.
    out.insert(
        "notes".to_string(),
        serde_json::Value::String(catalog_note_for(row).to_string()),
    );
    out.insert(
        "channel".to_string(),
        serde_json::Value::String(channels::PLAN.to_string()),
    );
    serde_json::Value::Object(out)
}

/// Strip a channel-result JSON array down to the canonical plan.
///
/// Returns the plan rows and a [`PlanDrops`] breakdown of everything the strip
/// removed, by reason.
pub fn strip_to_plan(
    rows: &[serde_json::Value],
) -> Result<(Vec<serde_json::Value>, PlanDrops), String> {
    let mut out = Vec::with_capacity(rows.len());
    let mut drops = PlanDrops::default();
    for (i, row) in rows.iter().enumerate() {
        let obj = row
            .as_object()
            .ok_or_else(|| format!("row {i} is not a JSON object"))?;
        match plan_exclusion(obj) {
            Some(PlanExclusion::UncertaintyAxis) => {
                drops.uncertainty_axis += 1;
                continue;
            }
            Some(PlanExclusion::RustOnlyTestType) => {
                drops.rust_only_test_type += 1;
                continue;
            }
            None => {}
        }
        out.push(strip_row_to_plan_contract(obj));
    }
    Ok((out, drops))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog;
    use crate::catalog::{DEFAULT_DT_DAYS, OBSERVER_CODES};
    use crate::schema::ValidationResult;

    #[test]
    fn default_ephemeris_grid_includes_the_epoch_and_is_5x17() {
        // build_plan's ephemeris loops iterate OBSERVER_CODES × dt_list. The
        // from-scratch plan must cover dt = 0 (the epoch) at every site so its
        // ephemeris row count matches the stripped reference — 5 × 17 = 85 per
        // object. A `dt == 0` skip once dropped 5 rows/object and a sealed
        // offline run caught the resulting cache miss at observer W84, dt = 0.
        assert!(
            DEFAULT_DT_DAYS.contains(&0.0),
            "the default grid must include the epoch (dt = 0)"
        );
        assert_eq!(OBSERVER_CODES.len() * DEFAULT_DT_DAYS.len(), 85);
    }

    #[test]
    fn self_perturber_naif_ids_for_pallas() {
        let pallas = catalog::filter_by_name(&["Pallas"]);
        assert_eq!(pallas.len(), 1);
        // Pallas is asteroid 2 → NAIF 2_000_002.
        assert_eq!(self_perturber_naif_ids(pallas[0]), vec![2_000_002]);
    }

    #[test]
    fn self_perturber_naif_ids_for_iris() {
        let iris = catalog::filter_by_name(&["Iris"]);
        assert_eq!(iris.len(), 1);
        // Iris is asteroid 7 → NAIF 2_000_007.
        assert_eq!(self_perturber_naif_ids(iris[0]), vec![2_000_007]);
    }

    #[test]
    fn self_perturber_naif_ids_empty_for_neo() {
        let apophis = catalog::filter_by_name(&["Apophis"]);
        assert_eq!(apophis.len(), 1);
        assert!(self_perturber_naif_ids(apophis[0]).is_empty());
    }

    #[test]
    fn plan_config_default_emits_both_uncertainty_modes() {
        let cfg = PlanConfig::default();
        assert_eq!(cfg.tiers, vec!["standard".to_string()]);
        assert!(cfg.uncertainty_axis);
    }

    /// An engine with a fixed TDB - TT, standing in for the registered one (these tests read no
    /// kernel): the TT instant of a TDB epoch is `epoch - offset / 86400`.
    #[cfg(feature = "distribution")]
    struct FixedOffset(f64);
    #[cfg(feature = "distribution")]
    impl crate::adapter::Engine for FixedOffset {
        fn move_state(
            &self,
            _: f64,
            _: [f64; 6],
            _: (crate::jpl_fit::FitFrame, crate::jpl_fit::FitOrigin),
            _: (crate::jpl_fit::FitFrame, crate::jpl_fit::FitOrigin),
        ) -> Result<[f64; 6], String> {
            Err("no state moves here".into())
        }
        fn mjd_utc_of_tdb(&self, _: f64) -> Result<f64, String> {
            Err("no UTC here".into())
        }
        fn mjd_tdb_of_utc(&self, _: f64) -> Result<f64, String> {
            Err("no UTC here".into())
        }
        fn tdb_minus_tt_seconds(&self, _: f64) -> Result<f64, String> {
            Ok(self.0)
        }
    }

    /// `template` with the Julian date its first table row prints replaced by `jd` (the printed
    /// epoch is the only thing the reader ties to the key; the rest of a table is the template's).
    #[cfg(feature = "distribution")]
    fn with_printed_jd(template: &str, jd: &str) -> String {
        let (head, rest) = template.split_once("$$SOE\n").unwrap();
        let end = rest.find([' ', ',']).unwrap();
        format!("{head}$$SOE\n{jd}{}", &rest[end..])
    }

    #[cfg(feature = "distribution")]
    fn write_entry_file(dir: &std::path::Path, key: &str, result: &str) {
        let doc =
            serde_json::json!({"key": key, "response": {"result": result, "signature": null}});
        std::fs::write(
            dir.join(crate::inputs::cache_file_name(key)),
            doc.to_string(),
        )
        .unwrap();
    }

    /// A recorded table with its `Target body name` line naming `body`: the synthesized tables of
    /// these tests stand in for another object's, and the reader checks the printed body against the
    /// command asked for.
    #[cfg(feature = "distribution")]
    fn with_target(table: &str, body: &str) -> String {
        table
            .lines()
            .map(|l| {
                if l.trim_start().starts_with("Target body name:") {
                    format!("Target body name: {body}")
                } else {
                    l.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// 2020 CD3 with Horizons declining its two earliest horizons (the real refusals, sealed in the
    /// snapshot): for EVERY tool, no row at those horizons is planned, each is named with Horizons'
    /// boundary, and every other horizon and the object's orbit-determination rows are planned as
    /// usual. The references of the other horizons are synthesized from real tables with the
    /// printed epoch set to each key's own, in a temporary snapshot.
    #[cfg(feature = "distribution")]
    #[test]
    fn horizons_declining_a_horizon_drops_its_rows_by_name_and_only_those() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let obj = catalog::filter_by_name(&["2020 CD3"])[0];
        let sbdb = root.join("fixtures/sbdb");
        let epoch = crate::seed::load(obj.sbdb_query, &sbdb)
            .unwrap()
            .unwrap()
            .epoch_mjd_tdb;
        let text = |rel: &str| -> String {
            let raw = std::fs::read_to_string(root.join(rel)).unwrap();
            let doc: serde_json::Value = serde_json::from_str(&raw).unwrap();
            doc["response"]["result"].as_str().unwrap().to_string()
        };
        let vec_table = text("fixtures/known-answers/horizons/101955__55562.00000000.json");
        let obs_table = text("fixtures/known-answers/horizons/101955__500_2455562.5000000000.json");
        let vec_refusal =
            text("fixtures/known-answers/horizons-span/DES_2020_CD3__53439.00000000.json");
        let obs_refusal =
            text("fixtures/known-answers/horizons-span/DES_2020_CD3__W84_2453439.5000000000.json");
        let engine = FixedOffset(1.5e-3);
        let outside = [-5475.0, -3650.0];
        let tmp = tempfile::tempdir().unwrap();
        for &dt in DEFAULT_DT_DAYS {
            let target = epoch + dt;
            let refused = outside.contains(&dt);
            let vkey = crate::inputs::vectors_key(obj.horizons_command, target);
            let jd = format!("{:.9}", target + 2_400_000.5);
            write_entry_file(
                tmp.path(),
                &vkey,
                &if refused {
                    vec_refusal.clone()
                } else {
                    with_target(&with_printed_jd(&vec_table, &jd), "(2020 CD3)")
                },
            );
            if !refused {
                let skey = crate::inputs::vectors_key("10", target);
                write_entry_file(
                    tmp.path(),
                    &skey,
                    &with_target(&with_printed_jd(&vec_table, &jd), "Sun (10)"),
                );
            }
            let tt = crate::adapter::Engine::mjd_tt_of_tdb(&engine, target).unwrap();
            for obs in OBSERVER_CODES {
                let okey = format!(
                    "{}|{obs}|{}",
                    obj.horizons_command,
                    crate::inputs::jd_key_string(target)
                );
                let body = if refused {
                    obs_refusal.clone()
                } else {
                    with_target(
                        &with_printed_jd(&obs_table, &format!("{:.10}", tt + 2_400_000.5)),
                        "(2020 CD3)",
                    )
                };
                write_entry_file(tmp.path(), &okey, &body);
            }
        }
        let (plan, no_ref) =
            build_plan(&[obj], &PlanConfig::default(), &sbdb, tmp.path(), &engine).unwrap();
        // No row starts from Horizons' vector (review E14): the start state is the catalog's,
        // set afterwards by `apply_catalog_state`, which refuses by name what it cannot set.
        assert!(
            plan.iter()
                .filter(|r| r.test_type == "propagation" || r.test_type == "ephemeris")
                .all(|r| r.ic_pos_au.is_none() && r.ic_vel_au_d.is_none()),
            "a plan row was started from Horizons' vector"
        );

        // Named: one entry per (test type, horizon, observer): 2 vectors + 2 x 5 observer tables.
        assert_eq!(no_ref.len(), 2 + 2 * OBSERVER_CODES.len(), "{no_ref:?}");
        for n in &no_ref {
            assert_eq!(n.object, "2020 CD3");
            assert!(outside.contains(&n.dt_days), "{n:?}");
            assert!(
                n.reason.starts_with(crate::schema::NO_JPL_REFERENCE_PREFIX),
                "{n:?}"
            );
            let scale = if n.test_type == "propagation" {
                "TDB"
            } else {
                "TT"
            };
            assert!(
                n.reason
                    .ends_with(&format!("before 2014-12-31 23:59:07 {scale}")),
                "{n:?}"
            );
            assert_eq!(n.observer.is_some(), n.test_type == "ephemeris", "{n:?}");
        }
        // Dropped for every tool: the plan is what every tool replays, and holds no row there.
        let methods = plan_methods_for_object(obj, true).len();
        let kept = DEFAULT_DT_DAYS.len() - outside.len();
        let count = |tt: &str| plan.iter().filter(|r| r.test_type == tt).count();
        assert_eq!(count("propagation"), kept * methods);
        assert_eq!(count("ephemeris"), OBSERVER_CODES.len() * kept * methods);
        for r in plan
            .iter()
            .filter(|r| r.test_type == "propagation" || r.test_type == "ephemeris")
        {
            assert!(
                !outside.contains(&r.dt_days),
                "{} dt {}",
                r.test_type,
                r.dt_days
            );
        }
        // Everything else stays: the epoch's own rows, the other rungs, and the OD rows.
        assert!(
            plan.iter()
                .any(|r| r.test_type == "propagation" && r.dt_days == 0.0)
        );
        assert!(
            plan.iter()
                .any(|r| r.test_type == "propagation" && r.dt_days == -1825.0)
        );
        assert!(
            plan.iter()
                .any(|r| r.test_type == "propagation" && r.dt_days == 5475.0)
        );
        let od_expected: usize = PlanConfig::default()
            .tiers
            .iter()
            .map(|t| od_plan_rows(obj, t, true, "t").len())
            .sum();
        assert!(od_expected > 0);
        assert_eq!(
            plan.iter()
                .filter(|r| r.test_type != "propagation" && r.test_type != "ephemeris")
                .count(),
            od_expected + usize::from(crate::catalog::has_radar_fixture(obj.name))
        );

        // The control: with every reference present (no refusal) nothing is dropped, so the
        // counts above come from the refusals and nothing else.
        for &dt in &outside {
            let target = epoch + dt;
            let jd = format!("{:.9}", target + 2_400_000.5);
            write_entry_file(
                tmp.path(),
                &crate::inputs::vectors_key(obj.horizons_command, target),
                &with_target(&with_printed_jd(&vec_table, &jd), "(2020 CD3)"),
            );
            write_entry_file(
                tmp.path(),
                &crate::inputs::vectors_key("10", target),
                &with_target(&with_printed_jd(&vec_table, &jd), "Sun (10)"),
            );
            let tt = crate::adapter::Engine::mjd_tt_of_tdb(&engine, target).unwrap();
            for obs in OBSERVER_CODES {
                let okey = format!(
                    "{}|{obs}|{}",
                    obj.horizons_command,
                    crate::inputs::jd_key_string(target)
                );
                write_entry_file(
                    tmp.path(),
                    &okey,
                    &with_target(
                        &with_printed_jd(&obs_table, &format!("{:.10}", tt + 2_400_000.5)),
                        "(2020 CD3)",
                    ),
                );
            }
        }
        let (full, none) =
            build_plan(&[obj], &PlanConfig::default(), &sbdb, tmp.path(), &engine).unwrap();
        assert!(none.is_empty());
        assert_eq!(
            full.len(),
            plan.len() + (2 + 2 * OBSERVER_CODES.len()) * methods
        );
    }

    #[cfg(feature = "distribution")]
    #[test]
    fn propagation_plan_row_carries_test_identity_and_ic() {
        let obj = catalog::filter_by_name(&["Apophis"])[0];
        let r = propagation_plan_row(
            obj,
            61000.0,
            30.0,
            "standard",
            (5e-13, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None),
            [1.0, 0.0, 0.0],
            [0.0, 0.017, 0.0],
            Some(([-0.004, 0.0, 0.0], [0.0, 1e-6, 0.0])),
            Some(uncertainty_modes::NONE),
            "2026-04-29T00:00:00Z",
        );
        assert_eq!(r.ref_sun_pos_au, Some([-0.004, 0.0, 0.0]));
        assert_eq!(r.ref_sun_vel_au_d, Some([0.0, 1e-6, 0.0]));
        assert_eq!(r.object, "Apophis");
        assert_eq!(r.population, "NEO");
        assert_eq!(r.test_type, "propagation");
        assert_eq!(r.channel, "plan");
        assert_eq!(r.t_mjd_tdb, 61030.0);
        assert!(r.emp_pos_au.is_none());
        assert_eq!(r.propagation_uncertainty.as_deref(), Some("none"),);
        // Review E14: a plan row never carries Horizons' vector as its start; the catalog state is
        // set by `jpl_fit::apply_catalog_state` or the plan is refused.
        assert!(r.ic_pos_au.is_none() && r.ic_vel_au_d.is_none());
    }

    #[cfg(feature = "distribution")]
    #[test]
    fn od_plan_row_marks_self_perturbers() {
        let pallas = catalog::filter_by_name(&["Pallas"])[0];
        let r = od_plan_row(
            pallas,
            "standard",
            test_types::ORBIT_DETERMINATION,
            None,
            "ts",
        );
        assert_eq!(r.test_type, "orbit_determination");
        assert_eq!(r.excluded_perturbers_naif, vec![2_000_002]);
        // The legacy untagged fit row carries no method tag.
        assert!(r.propagation_uncertainty.is_none());
    }

    #[cfg(feature = "distribution")]
    #[test]
    fn od_radar_plan_row_is_the_radar_test_type() {
        // Apophis has a radar fixture; its radar plan row is a distinct test
        // type from the optical one but is otherwise the same fit request
        // (no IC, no reference — the channel seeds itself from the fixture).
        let apophis = catalog::filter_by_name(&["Apophis"])[0];
        let r = od_radar_plan_row(apophis, "standard", "ts");
        assert_eq!(r.test_type, test_types::ORBIT_DETERMINATION_RADAR);
        assert_eq!(r.channel, channels::PLAN);
        assert!(r.ic_pos_au.is_none());
        assert!(r.ref_pos_au.is_none());
    }

    #[test]
    fn radar_fixture_objects_get_a_paired_radar_plan_row() {
        // The generator emits exactly one radar OD row for each object that
        // has a radar fixture, and none for objects that do not — the pairing
        // is derived from the catalog, never hand-added.
        assert!(catalog::has_radar_fixture("Apophis"));
        assert!(!catalog::has_radar_fixture("Nysa"));
    }

    /// A body must not perturb itself on a propagation row either. Before
    /// this, prop/eph rows carried an empty exclusion set, which left the
    /// engine's ephemeris-overlap short-circuit in play and made the row a
    /// resample of the body's own SPK rather than an integration.
    #[cfg(feature = "distribution")]
    #[test]
    fn propagation_plan_row_marks_self_perturbers() {
        let pallas = catalog::filter_by_name(&["Pallas"])[0];
        let r = propagation_plan_row(
            pallas,
            61000.0,
            30.0,
            "standard",
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None),
            [1.0, 0.0, 0.0],
            [0.0, 0.017, 0.0],
            None,
            Some(uncertainty_modes::NONE),
            "ts",
        );
        assert_eq!(r.excluded_perturbers_naif, vec![2_000_002]);
    }

    #[cfg(feature = "distribution")]
    #[test]
    fn ephemeris_plan_row_marks_self_perturbers() {
        let pallas = catalog::filter_by_name(&["Pallas"])[0];
        let hor = ObserverRef {
            ra_deg: 10.0,
            dec_deg: -5.0,
            rho_au: 1.5,
            light_time_days: 0.01,
            epoch_offset_us: 0.0,
        };
        let r = ephemeris_plan_row(
            pallas,
            61000.0,
            30.0,
            "W84",
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None),
            &hor,
            Some(uncertainty_modes::NONE),
            "ts",
        );
        assert_eq!(r.excluded_perturbers_naif, vec![2_000_002]);
    }

    /// Objects that are not SB441-N16 perturbers keep the full force model
    /// on every row type.
    #[test]
    fn non_self_perturbers_exclude_nothing_on_any_row_type() {
        let apophis = catalog::filter_by_name(&["Apophis"])[0];
        assert!(self_perturber_naif_ids(apophis).is_empty());
    }

    #[test]
    fn plan_method_axis_is_seven_for_close_approach_six_otherwise() {
        let apophis = catalog::filter_by_name(&["Apophis"])[0]; // close approach
        let eros = catalog::filter_by_name(&["Eros"])[0]; // no splitting encounter
        let m_apophis = plan_methods_for_object(apophis, true);
        let m_eros = plan_methods_for_object(eros, true);

        // Non-close-approach: the six non-mixture methods, no Gaussian mixture.
        assert_eq!(m_eros.len(), 6, "non-CA object should get six methods");
        assert!(!m_eros.contains(&uncertainty_modes::GAUSSIAN_MIXTURE));
        for m in [
            uncertainty_modes::NONE,
            uncertainty_modes::FIRST_ORDER,
            uncertainty_modes::SECOND_ORDER,
            uncertainty_modes::AUTO,
            uncertainty_modes::SIGMA_POINT,
            uncertainty_modes::MONTE_CARLO,
        ] {
            assert!(m_eros.contains(&m), "non-CA object missing {m}");
        }
        // Close-approach: the same six plus the Gaussian mixture.
        assert_eq!(
            m_apophis.len(),
            7,
            "CA object should add the mixture method"
        );
        assert!(m_apophis.contains(&uncertainty_modes::GAUSSIAN_MIXTURE));

        // Every emitted method, composed with its detection_on arm, is on the
        // plan's whitelist (so it survives the strip into the plan the replay
        // channels consume).
        for &m in m_apophis.iter().chain(m_eros.iter()) {
            let tag = uncertainty_modes::compose(m, uncertainty_modes::DETECTION_ON);
            assert!(
                PLAN_UNCERTAINTY_AXES.contains(&tag.as_str()),
                "{tag} is not whitelisted"
            );
        }

        // Benchmark mode stays none-only on every object.
        assert_eq!(
            plan_methods_for_object(apophis, false),
            vec![uncertainty_modes::NONE]
        );
    }

    #[cfg(feature = "distribution")]
    #[test]
    fn od_rows_carry_both_kinds_under_every_method() {
        // Ruling 9: each object's OD seam carries the fit AND the post-fit
        // transport, each under the object's full method list, plus one legacy
        // untagged fit row kept for byte-identity.
        let apophis = catalog::filter_by_name(&["Apophis"])[0]; // close approach → 7 methods
        let eros = catalog::filter_by_name(&["Eros"])[0]; // no mixture → 6 methods
        for (obj, n_methods) in [(apophis, 7usize), (eros, 6usize)] {
            let rows = od_plan_rows(obj, "standard", true, "ts");
            // 1 legacy untagged fit + n_methods tagged fit + n_methods transport.
            assert_eq!(rows.len(), 1 + 2 * n_methods, "{} OD row count", obj.name);

            // Exactly one untagged legacy fit row.
            let legacy = rows
                .iter()
                .filter(|r| {
                    r.test_type == test_types::ORBIT_DETERMINATION
                        && r.propagation_uncertainty.is_none()
                })
                .count();
            assert_eq!(legacy, 1, "{} legacy untagged fit row", obj.name);

            // One tagged fit row and one transport row per method, under the
            // method's composite detection_on tag.
            for &m in &plan_methods_for_object(obj, true) {
                let tag = uncertainty_modes::compose(m, uncertainty_modes::DETECTION_ON);
                let fit = rows
                    .iter()
                    .filter(|r| {
                        r.test_type == test_types::ORBIT_DETERMINATION
                            && r.propagation_uncertainty.as_deref() == Some(tag.as_str())
                    })
                    .count();
                assert_eq!(fit, 1, "{}: one fit row for {tag}", obj.name);
                let transport = rows
                    .iter()
                    .filter(|r| {
                        r.test_type == test_types::ORBIT_DETERMINATION_TRANSPORT
                            && r.propagation_uncertainty.as_deref() == Some(tag.as_str())
                    })
                    .count();
                assert_eq!(transport, 1, "{}: one transport row for {tag}", obj.name);
            }

            // Every transport row carries the runner-filled epoch placeholders
            // (the transport's target epoch is derived at run time from the
            // paired orbit, exactly as the orbit-vs-orbit leg does today) and a
            // whitelisted method tag that survives the strip.
            for r in rows
                .iter()
                .filter(|r| r.test_type == test_types::ORBIT_DETERMINATION_TRANSPORT)
            {
                assert_eq!((r.epoch_mjd_tdb, r.dt_days, r.t_mjd_tdb), (0.0, 0.0, 0.0));
                let tag = r.propagation_uncertainty.as_deref().unwrap();
                assert!(
                    PLAN_UNCERTAINTY_AXES.contains(&tag),
                    "{tag} not whitelisted"
                );
            }
        }

        // Benchmark mode: only the legacy untagged fit row, no method axis — OD
        // collapses the same way prop/eph do when the axis is off.
        let rows = od_plan_rows(eros, "standard", false, "ts");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].test_type, test_types::ORBIT_DETERMINATION);
        assert!(rows[0].propagation_uncertainty.is_none());
    }

    #[cfg(feature = "distribution")]
    #[test]
    fn first_order_and_f64_rows_carry_no_new_method_fields() {
        // Byte-identity of the existing rows: the per-method output fields are
        // all Option + skip-if-none and unset on a first_order / f64 row, so
        // that row serializes without any of them — exactly its pre-widening
        // bytes. A leaked key would break the pinned consumers.
        let obj = catalog::filter_by_name(&["Apophis"])[0];
        let new_fields = [
            "resolved_method",
            "cov_kind",
            "cov_joint_width",
            "cov_tri",
            "orbit_delivered",
            "orbit_status",
            "mix_n_components_total",
            "mix_weight_delivered",
            "mix_n_failed",
            "mix_n_unresolved",
            "mix_n_curvature_refused",
            "mix_n_sky_linearization_refused",
        ];
        for method in [uncertainty_modes::FIRST_ORDER, uncertainty_modes::NONE] {
            let r = propagation_plan_row(
                obj,
                61000.0,
                30.0,
                "standard",
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None),
                [1.0, 0.0, 0.0],
                [0.0, 0.017, 0.0],
                None,
                Some(method),
                "ts",
            );
            let v = serde_json::to_value(&r).unwrap();
            let map = v.as_object().unwrap();
            for f in new_fields {
                assert!(!map.contains_key(f), "{method} row leaked new field {f}");
            }
        }

        // The legacy untagged OD fit row is kept byte-identical: the method
        // axis is carried by the *added* tagged rows, never by mutating this
        // one, so it must still serialize WITHOUT a `propagation_uncertainty`
        // key (and without any new method field). Tagging it would change its
        // bytes and break the pinned v0.7.0 consumer.
        let legacy_od = od_plan_row(obj, "standard", test_types::ORBIT_DETERMINATION, None, "ts");
        let v = serde_json::to_value(&legacy_od).unwrap();
        let map = v.as_object().unwrap();
        assert!(
            !map.contains_key("propagation_uncertainty"),
            "legacy OD row leaked a propagation_uncertainty key"
        );
        for f in new_fields {
            assert!(!map.contains_key(f), "legacy OD row leaked new field {f}");
        }
    }

    // ── Plan contract ───────────────────────────────────────────────
    //
    // The pinned consumer's schema, reconstructed as a deserialization
    // target. `empyrean-core` depends on `empyrean-validation` at tag v0.7.0,
    // whose `ValidationResult` is `#[serde(deny_unknown_fields)]` over
    // exactly these 70 keys — so this struct accepts precisely what that
    // consumer accepts and rejects precisely what it rejects. Verified
    // against `git show v0.7.0:src/schema.rs`.
    //
    // Every field is `Option<Value>` + `#[serde(default)]` on purpose: this
    // models the KEY contract, which is the axis `deny_unknown_fields`
    // enforces. Value shapes are the live schema's business.
    macro_rules! pinned_schema {
        ($name:ident { $($field:ident),* $(,)? }) => {
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            #[allow(dead_code)]
            struct $name {
                $( #[serde(default)] $field: Option<serde_json::Value>, )*
            }
        };
    }

    pinned_schema!(PinnedV070Result {
        object,
        population,
        epoch_mjd_tdb,
        dt_days,
        t_mjd_tdb,
        force_model,
        test_type,
        channel,
        observer,
        emp_vs_horizons_km,
        emp_pos_au,
        emp_time_ms,
        separation_arcsec,
        d_ra_arcsec,
        d_dec_arcsec,
        d_rho_km,
        d_light_time_s,
        ic_pos_au,
        ic_vel_au_d,
        ic_a1,
        ic_a2,
        ic_a3,
        ic_g_alpha,
        ic_g_r0,
        ic_g_m,
        ic_g_n,
        ic_g_k,
        ic_non_grav_dt,
        ref_pos_au,
        ref_vel_au_d,
        ref_ra_rad,
        ref_dec_rad,
        ref_rho_au,
        ref_light_time_d,
        n_obs_used,
        od_iterations,
        od_converged,
        od_rms_ra_arcsec,
        od_rms_dec_arcsec,
        od_rms_combined_arcsec,
        od_chi2,
        od_reduced_chi2,
        od_a1,
        od_a2,
        od_a3,
        od_a1_sigma,
        od_a2_sigma,
        od_a3_sigma,
        excluded_perturbers_naif,
        propagation_uncertainty,
        assist_vs_horizons_km,
        emp_vs_assist_km,
        assist_time_ms,
        speed_ratio,
        findorb_rms_residual,
        findorb_n_obs_used,
        findorb_n_obs_rejected,
        oorb_vs_horizons_km,
        emp_vs_oorb_km,
        oorb_time_ms,
        oorb_separation_arcsec,
        oorb_d_ra_arcsec,
        oorb_d_dec_arcsec,
        oorb_d_rho_km,
        orbfit_rms_arcsec,
        orbfit_n_obs_used,
        orbfit_n_obs_rejected,
        orbfit_time_ms,
        timestamp,
        notes,
    });

    /// A rust-channel result row carrying every current-schema field plus
    /// fields no schema has ever heard of.
    fn rust_row_with_unknown_fields(uncertainty: Option<&str>) -> serde_json::Value {
        let mut row = serde_json::to_value(ValidationResult {
            propagation_uncertainty: uncertainty.map(str::to_string),
            // Fields that exist today but NOT at v0.7.0 — the ones that
            // actually broke the core channel.
            emp_pos_cov_au2: Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            emp_radec_cov_arcsec2: Some([[1.0, 0.0], [0.0, 1.0]]),
            source_version: Some("empyrean-core 0.9.2".into()),
            ref_sun_pos_au: Some([1.0, 2.0, 3.0]),
            layup_chi2: Some(1.0),
            orbfit_error: Some("boom".into()),
            object: "Apophis".into(),
            population: "NEO".into(),
            test_type: test_types::PROPAGATION.into(),
            channel: channels::RUST.into(),
            force_model: "standard".into(),
            ic_pos_au: Some([1.0, 2.0, 3.0]),
            ref_pos_au: Some([1.0, 2.0, 3.0]),
            emp_pos_au: Some([9.0, 9.0, 9.0]),
            emp_time_ms: Some(42.0),
            ..ValidationResult::empty()
        })
        .unwrap();
        // …and fields from a hypothetical future runner, which is the case
        // the whitelist is really insuring against.
        let obj = row.as_object_mut().unwrap();
        obj.insert("emp_delta_v_budget_m_s".into(), serde_json::json!(7.0));
        obj.insert("some_future_field".into(), serde_json::json!({"a": 1}));
        row
    }

    /// The same row, retagged to a given test type and off the uncertainty
    /// axis entirely, so the test-type rule is exercised in isolation.
    fn rust_row_with_test_type(test_type: &str) -> serde_json::Value {
        let mut row = rust_row_with_unknown_fields(None);
        row.as_object_mut()
            .unwrap()
            .insert("test_type".into(), serde_json::json!(test_type));
        row
    }

    #[test]
    fn plan_from_rows_with_unknown_fields_deserializes_against_the_pinned_schema() {
        let rows = vec![rust_row_with_unknown_fields(Some(
            uncertainty_modes::NONE_DETECTION_ON,
        ))];
        let (plan, drops) = strip_to_plan(&rows).expect("strip");
        assert_eq!(drops.total(), 0);
        assert_eq!(plan.len(), 1);

        // The whole point: a v0.7.0 consumer can read this.
        let json = serde_json::to_string(&plan[0]).unwrap();
        serde_json::from_str::<PinnedV070Result>(&json).unwrap_or_else(|e| {
            panic!("plan row rejected by the pinned v0.7.0 schema: {e}\n{json}")
        });

        // …and so can the current one, which is stricter about value shapes.
        serde_json::from_str::<ValidationResult>(&json)
            .unwrap_or_else(|e| panic!("plan row rejected by the current schema: {e}\n{json}"));
    }

    #[test]
    fn strip_pops_unknown_keys_rather_than_nulling_them() {
        // The defect this replaces: the old strip set `field: None`, and
        // `deny_unknown_fields` rejects on key PRESENCE, so nulling could
        // never have fixed deserialization. Presence is the assertion.
        let rows = vec![rust_row_with_unknown_fields(None)];
        let (plan, _) = strip_to_plan(&rows).unwrap();
        let obj = plan[0].as_object().unwrap();
        for leaked in [
            "emp_pos_cov_au2",
            "emp_radec_cov_arcsec2",
            "source_version",
            "layup_chi2",
            "grss_chi2",
            "orbfit_error",
            "some_future_field",
            "emp_delta_v_budget_m_s",
        ] {
            assert!(
                !obj.contains_key(leaked),
                "{leaked} must be POPPED, not present-and-null"
            );
        }
        // Cleared keys are the exception — present, and null.
        for cleared in PLAN_CLEARED_KEYS {
            assert_eq!(
                obj.get(cleared),
                Some(&serde_json::Value::Null),
                "{cleared} must be present and null"
            );
        }
        // Carried keys keep their values; the channel tag is rewritten.
        assert_eq!(obj["object"], serde_json::json!("Apophis"));
        assert_eq!(obj["ic_pos_au"], serde_json::json!([1.0, 2.0, 3.0]));
        assert_eq!(obj["channel"], serde_json::json!(channels::PLAN));
    }

    /// A rust-channel row for `object` whose notes are `notes`, through the strip.
    fn stripped_note(object: &str, notes: &str) -> String {
        let mut row = rust_row_with_unknown_fields(None);
        let m = row.as_object_mut().unwrap();
        m.insert("object".into(), serde_json::json!(object));
        m.insert("notes".into(), serde_json::json!(notes));
        let (plan, _) = strip_to_plan(&[row]).unwrap();
        plan[0]["notes"].as_str().unwrap().to_string()
    }

    /// The plan's notes are the catalog's own, whatever the rust runner wrote.
    /// Mutation: restore `notes` as a plain carried key (no override) -> red.
    #[test]
    fn plan_notes_drop_a_refused_method_outcome_for_the_catalog_note() {
        let catalog_note = catalog::filter_by_name(&["Apophis"])[0].notes;
        assert!(!catalog_note.is_empty());
        let got = stripped_note(
            "Apophis",
            &format!("{catalog_note}; uncertainty method second_order refused by the engine"),
        );
        assert_eq!(got, catalog_note);
    }

    #[test]
    fn plan_notes_drop_a_radar_failure_for_the_catalog_note() {
        let catalog_note = catalog::filter_by_name(&["Apophis"])[0].notes;
        let got = stripped_note("Apophis", "radar determine FAIL: damping exhausted");
        assert_eq!(got, catalog_note);
    }

    #[test]
    fn plan_notes_are_empty_for_an_object_without_a_catalog_note() {
        assert_eq!(
            stripped_note("Not In The Catalog", "determine FAIL: boom"),
            ""
        );
        // A catalog object whose own note is empty gets the empty note too.
        if let Some(o) = catalog::all_objects()
            .into_iter()
            .find(|o| o.notes.is_empty())
        {
            assert_eq!(stripped_note(o.name, "refused by the engine"), "");
        }
    }

    #[test]
    fn cleared_keys_cover_every_key_the_schema_demands_be_present() {
        // Both the current schema and the pinned v0.7.0 one leave 50 fields
        // without `#[serde(default)]`, so a plan that popped one would make
        // every derived channel output fail to deserialize on a MISSING key.
        // Carried ∪ cleared must therefore cover them. This is what stops a
        // future tidy-up of the cleared list from breaking the other
        // direction.
        let (plan, _) = strip_to_plan(&[rust_row_with_unknown_fields(None)]).unwrap();
        let json = serde_json::to_string(&plan[0]).unwrap();
        serde_json::from_str::<ValidationResult>(&json).expect("no required key was popped");
    }

    #[test]
    fn every_engine_uncertainty_axis_reaches_the_plan() {
        // Before the per-method widening, only first_order/f64 were on the plan
        // axis and the other five engine methods were stripped as rust-only.
        // The plan is now the method contract: every engine method reaches the
        // plan so the replay channels reproduce it.
        for axis in PLAN_UNCERTAINTY_AXES {
            let (plan, drops) = strip_to_plan(&[rust_row_with_unknown_fields(Some(axis))]).unwrap();
            assert_eq!(plan.len(), 1, "{axis} should reach the plan");
            assert_eq!(drops.total(), 0, "{axis} was dropped");
        }
        // The whitelist's guard is intact: a method NOT on it — a future
        // rust-only axis — is still dropped under its own counter.
        let (plan, drops) =
            strip_to_plan(&[rust_row_with_unknown_fields(Some("future_method"))]).unwrap();
        assert!(plan.is_empty(), "an unknown axis leaked into the plan");
        assert_eq!(drops.uncertainty_axis, 1);
        assert_eq!(drops.rust_only_test_type, 0);
        // OD rows carry no uncertainty tag and are always in the plan.
        let (plan, drops) = strip_to_plan(&[rust_row_with_unknown_fields(None)]).unwrap();
        assert_eq!((plan.len(), drops.total()), (1, 0));
    }

    /// The reference runner's timing arm (`none_detection_off`) is rust-only: the strip drops it,
    /// so no replay channel and no external tool is asked to reproduce it, and the published plan
    /// still holds the `detection_on` grid alone. Mutation: add the arm to
    /// [`PLAN_UNCERTAINTY_AXES`] and it reaches the plan.
    #[test]
    fn the_detection_off_timing_arm_never_reaches_the_plan() {
        let arm = uncertainty_modes::NONE_DETECTION_OFF;
        assert!(!PLAN_UNCERTAINTY_AXES.contains(&arm));
        let (plan, drops) = strip_to_plan(&[rust_row_with_unknown_fields(Some(arm))]).unwrap();
        assert!(plan.is_empty(), "the timing arm leaked into the plan");
        assert_eq!(drops.uncertainty_axis, 1);
    }

    #[test]
    fn covariance_realism_is_the_only_rust_only_test_type() {
        // `empyrean-s1ab` is resolved: the radar OD axis is replayable by every
        // channel, so it is NOT rust-only. The walk-forward covariance-realism
        // family is reference-channel-only by design — its windows come from the
        // window manifest, not plan rows, and no replay channel has a walk arm —
        // so `covariance_realism` is the single rust-only test type. The strip
        // drops a covariance_realism row on the test-type axis and leaves every
        // replayable type (see `every_test_type_including_radar_reaches_the_plan`)
        // alone.
        assert_eq!(
            PLAN_RUST_ONLY_TEST_TYPES,
            [test_types::COVARIANCE_REALISM],
            "covariance_realism is the only rust-only test type",
        );
        let (plan, drops) =
            strip_to_plan(&[rust_row_with_test_type(test_types::COVARIANCE_REALISM)]).unwrap();
        assert!(
            plan.is_empty(),
            "a covariance_realism row must not reach the plan",
        );
        assert_eq!(drops.rust_only_test_type, 1);
        assert_eq!(drops.uncertainty_axis, 0);
    }

    #[test]
    fn all_seven_engine_methods_are_whitelisted_into_the_plan() {
        // The method contract named explicitly: each of the seven engine
        // methods, under its detection_on arm, must survive the strip into the
        // plan. Dropping one from PLAN_UNCERTAINTY_AXES regresses exactly here.
        for method in uncertainty_modes::METHODS {
            let tag = uncertainty_modes::compose(method, uncertainty_modes::DETECTION_ON);
            let (plan, drops) = strip_to_plan(&[rust_row_with_unknown_fields(Some(&tag))]).unwrap();
            assert_eq!(plan.len(), 1, "{tag} stripped out of the plan");
            assert_eq!(drops.uncertainty_axis, 0, "{tag} counted as a drop");
        }
        assert_eq!(PLAN_UNCERTAINTY_AXES.len(), 7);
    }

    #[test]
    fn rust_only_test_types_never_reach_the_plan() {
        // The radar OD rows the rust runner emits are unreplayable by every
        // other channel (empyrean-s1ab); a plan carrying them makes the gate
        // unsatisfiable. They must be dropped, and dropped under their OWN
        // counter so the strip's log says which rule removed them.
        for tt in PLAN_RUST_ONLY_TEST_TYPES {
            let (plan, drops) = strip_to_plan(&[rust_row_with_test_type(tt)]).unwrap();
            assert!(plan.is_empty(), "{tt} leaked into the plan");
            assert_eq!(drops.rust_only_test_type, 1);
            assert_eq!(drops.uncertainty_axis, 0);
        }
        // Every other test type still rides through. Pinned by name so adding
        // a test type to the blacklist is a deliberate, visible act — the
        // whole hazard of a plan strip is that it deletes an axis quietly. The
        // OD post-fit transport is here, not in the blacklist: ruling 9 puts
        // every method at that seam on every engine channel, so every channel
        // replays it.
        for tt in [
            test_types::PROPAGATION,
            test_types::EPHEMERIS,
            test_types::ORBIT_DETERMINATION,
            test_types::ORBIT_DETERMINATION_RADAR,
            test_types::ORBIT_DETERMINATION_TRANSPORT,
            test_types::NON_GRAV_RECOVERY,
            test_types::DT_RECOVERY,
            test_types::PHOTOMETRY_RECOVERY,
            test_types::THRUST_RECOVERY,
        ] {
            let (plan, drops) = strip_to_plan(&[rust_row_with_test_type(tt)]).unwrap();
            assert_eq!(plan.len(), 1, "{tt} should reach the plan");
            assert_eq!(drops.total(), 0, "{tt} was dropped");
        }
    }

    #[test]
    fn strip_counts_each_drop_reason_separately() {
        let rows = vec![
            rust_row_with_unknown_fields(Some("future_method_a")),
            rust_row_with_unknown_fields(Some("future_method_b")),
            rust_row_with_test_type(test_types::ORBIT_DETERMINATION_RADAR),
            rust_row_with_test_type(test_types::ORBIT_DETERMINATION),
        ];
        let (plan, drops) = strip_to_plan(&rows).unwrap();
        assert_eq!(plan.len(), 2, "both OD rows reach the plan");
        assert_eq!(drops.uncertainty_axis, 2);
        assert_eq!(drops.rust_only_test_type, 0);
        assert_eq!(drops.total(), 2);
    }

    /// The plan-contract keys the pinned v0.7.0 consumer (`empyrean-core`'s
    /// `validate-core`) does not know. They are the input covariance every
    /// uncertainty row starts from; carrying it is the point of the contract
    /// change, and it is a deliberate, named break of that consumer: it denies
    /// unknown fields, so it cannot read a plan whose rows carry them until it
    /// moves to a harness with them. Reading such a plan is a loud failure of
    /// the core leg, never a quiet run on a covariance of its own making.
    const KEYS_NEWER_THAN_THE_PINNED_CONSUMER: [&str; 2] = ["input_cov_source", "input_cov"];

    #[test]
    fn plan_contract_is_a_subset_of_the_pinned_schema() {
        // Belt and braces on the whitelist itself: a key added to
        // PLAN_CARRIED_KEYS that the pinned consumer does not know about
        // would reintroduce the original bug, and would only show up in the
        // deserialization test if some row happened to populate it. The one
        // exception is named: KEYS_NEWER_THAN_THE_PINNED_CONSUMER.
        let mut row = serde_json::Map::new();
        for k in PLAN_CARRIED_KEYS.iter().chain(PLAN_CLEARED_KEYS.iter()) {
            if KEYS_NEWER_THAN_THE_PINNED_CONSUMER.contains(k) {
                continue;
            }
            row.insert((*k).to_string(), serde_json::Value::Null);
        }
        let json = serde_json::to_string(&serde_json::Value::Object(row)).unwrap();
        serde_json::from_str::<PinnedV070Result>(&json).unwrap_or_else(|e| {
            panic!("a plan-contract key is unknown to the pinned v0.7.0 schema: {e}")
        });
    }

    /// The input covariance reaches the plan (every replay channel starts its
    /// uncertainty rows from it), is rejected by the pinned v0.7.0 consumer (the
    /// named break above), and is read by the current schema. Mutation: drop the
    /// two keys from `PLAN_CARRIED_KEYS` → the seed is stripped from the plan
    /// and every replay channel is left with nothing to start from → red.
    #[test]
    fn the_plan_carries_the_input_covariance_and_the_pinned_consumer_cannot_read_it() {
        let mut row =
            rust_row_with_unknown_fields(Some(uncertainty_modes::FIRST_ORDER_DETECTION_ON));
        let seed = serde_json::json!({
            "orbit_id": "220", "epoch_mjd_tdb": 59215.0,
            "elements": [0.7, 0.19, 3.3, 204.0, 126.6, 59100.5],
            "layout_present": 0, "width": 6, "tri": vec![1.0e-18; 21],
        });
        let obj = row.as_object_mut().unwrap();
        obj.insert("input_cov_source".into(), serde_json::json!("sbdb:220"));
        obj.insert("input_cov".into(), seed.clone());
        let (plan, _) = strip_to_plan(&[row]).expect("strip");
        assert_eq!(plan[0]["input_cov_source"], "sbdb:220");
        assert_eq!(plan[0]["input_cov"], seed);
        let json = serde_json::to_string(&plan[0]).unwrap();
        assert!(
            serde_json::from_str::<PinnedV070Result>(&json).is_err(),
            "the pinned v0.7.0 consumer must reject an uncertainty plan row until it moves"
        );
        serde_json::from_str::<ValidationResult>(&json)
            .unwrap_or_else(|e| panic!("the current schema must read it: {e}\n{json}"));
    }
}
