//! Shared row schema for every channel runner.
//!
//! [`ValidationResult`] is the per-row shape that every channel emits and
//! every consumer (report renderer, website, CI gate) deserializes. The
//! schema is intentionally flat — one struct, no tagged unions — because
//! the consumers (Python pandas, Rust serde, the website's TypeScript
//! types) all benefit from a uniform record layout that can be round-
//! tripped without an enum dispatch.
//!
//! # Field groups
//!
//! Fields fall into six conceptual groups, kept in struct order:
//!
//! 1. **Test identity** — `object`, `population`, `epoch_mjd_tdb`, `dt_days`,
//!    `t_mjd_tdb`, `force_model`, `test_type`, `channel`, `observer`.
//! 2. **Empyrean output** — `emp_*` and per-test-type metric fields
//!    (`separation_arcsec`, `d_ra_arcsec`, `d_dec_arcsec`, `d_rho_km`,
//!    `d_light_time_s`).
//! 3. **Initial conditions** — the SBDB / Horizons IC the channel started
//!    from. Carried on every row so non-network channels (python, c, cli)
//!    can replay a row without re-hitting Horizons.
//! 4. **Reference values** — Horizons truth at the target epoch.
//! 5. **OD-specific output** — `n_obs_used`, `od_*`, plus the
//!    `excluded_perturbers_naif` field that records which bodies were
//!    dropped from the force model during the fit.
//! 6. **Test-configuration tags + per-method output** —
//!    `propagation_uncertainty` is the requested uncertainty method (the
//!    seven-way method axis the plan carries), and the per-method output
//!    fields record what the engine actually delivered under it:
//!    `resolved_method`, the packed-joint covariance (`cov_kind`,
//!    `cov_joint_width`, `cov_tri`), the per-orbit outcome
//!    (`orbit_delivered`, `orbit_status`), and the Gaussian-mixture tallies
//!    (`mix_*`). Beside them, `input_cov_source` / `input_cov` say what an
//!    uncertainty row started from: always the object's own JPL SBDB covariance
//!    (`sbdb:<orbit_id>`), never one the suite made up, or `none` on the
//!    uncertainty-free `none` method.
//! 7. **External-reference comparisons** — ASSIST and find_orb fields,
//!    populated by the `merge-external` post-processing step.
//! 8. **Metadata** — `timestamp`, `notes`.
//!
//! # JSON conventions
//!
//! - `Option::None` fields are written as `null` *unless* they have
//!   `#[serde(skip_serializing_if = "Option::is_none")]` — applied only to
//!   the new optional fields (`ic_non_grav_dt`, `propagation_uncertainty`,
//!   `excluded_perturbers_naif`) so older JSON files round-trip cleanly.
//! - `#[serde(deny_unknown_fields)]` is enabled so a renamed or added field
//!   surfaces as a deserialization error rather than silent data loss.
//!   Schema changes require a coordinated PR across this crate and the
//!   consuming repos. They do not change this crate's version, which follows
//!   the empyrean release the suite validates (see the README, "Versioning").

use serde::{Deserialize, Serialize};

/// Serde adapter for `f64` fields that may be NaN. `serde_json` writes
/// non-finite floats as JSON `null` (NaN/Infinity aren't valid JSON
/// numbers) but the default deserializer rejects `null` → `f64`. This
/// adapter round-trips: NaN ↔ null, finite ↔ number.
pub mod f64_nan_null {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
        if v.is_finite() {
            s.serialize_f64(*v)
        } else {
            s.serialize_none()
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        let opt: Option<f64> = Deserialize::deserialize(d)?;
        Ok(opt.unwrap_or(f64::NAN))
    }
}

/// Same as [`f64_nan_null`] but for `[f64; 6]` arrays — each element
/// round-trips NaN ↔ null.
pub mod f64_array6_nan_null {
    use serde::{Deserialize, Deserializer, Serializer, ser::SerializeSeq};

    pub fn serialize<S: Serializer>(v: &[f64; 6], s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_seq(Some(6))?;
        for x in v.iter() {
            if x.is_finite() {
                seq.serialize_element(x)?;
            } else {
                seq.serialize_element(&Option::<f64>::None)?;
            }
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[f64; 6], D::Error> {
        let v: Vec<Option<f64>> = Deserialize::deserialize(d)?;
        if v.len() != 6 {
            return Err(serde::de::Error::invalid_length(v.len(), &"expected 6"));
        }
        let mut out = [0.0_f64; 6];
        for (i, o) in v.into_iter().enumerate() {
            out[i] = o.unwrap_or(f64::NAN);
        }
        Ok(out)
    }
}

/// Canonical channel names used in [`ValidationResult::channel`].
pub mod channels {
    /// Test plan — the canonical fixture every replay channel consumes.
    pub const PLAN: &str = "plan";
    /// Rust wrapper distribution channel (`empyrean::Context::propagate`).
    pub const RUST: &str = "rust";
    /// Python wheel distribution channel (`empyrean.propagate` via PyO3).
    pub const PYTHON: &str = "python";
    /// C ABI distribution channel (`libempyrean.dylib` via the C runner).
    pub const C: &str = "c";
    /// CLI binary distribution channel (`empyrean-cli-runner` per row).
    pub const CLI: &str = "cli";
    /// empyrean-core direct (no FFI / no wrapper).
    pub const CORE: &str = "core";
    /// ASSIST external propagator reference.
    pub const ASSIST: &str = "assist";
    /// find_orb external OD reference.
    pub const FINDORB: &str = "findorb";
    /// kete external NEO toolkit reference.
    pub const KETE: &str = "kete";
}

/// Canonical [`ValidationResult::test_type`] values.
pub mod test_types {
    /// Propagate IC to a target epoch; compare position to Horizons.
    pub const PROPAGATION: &str = "propagation";
    /// Generate an ephemeris at a target epoch from an observer; compare
    /// RA/Dec/range/light-time to Horizons.
    pub const EPHEMERIS: &str = "ephemeris";
    /// Run differential correction on a PSV fixture; compare fitted state
    /// + chi² + post-fit RMS across channels.
    pub const ORBIT_DETERMINATION: &str = "orbit_determination";
    /// Run differential correction on an optical+radar PSV fixture (the ADES
    /// `<radar>` delay/Doppler table folded into the fit) for objects that
    /// have radar astrometry. Emitted as a second OD row alongside the
    /// optical-only [`ORBIT_DETERMINATION`] row so the radar-tightened orbit
    /// is cross-checked against find_orb the same way.
    pub const ORBIT_DETERMINATION_RADAR: &str = "orbit_determination_radar";
    /// Run differential correction with `solve_for = StateAndNonGrav` on an
    /// object with a known SBDB non-gravitational signal (`ic_a2 != 0` — the
    /// Yarkovsky NEOs and the comets) and compare the **fitted** Marsden
    /// A1/A2/A3 (`od_a1/od_a2/od_a3` ± `od_a*_sigma`) to the JPL SBDB
    /// reference (`ic_a1/ic_a2/ic_a3`). Emitted as a second OD row alongside
    /// the optical-only [`ORBIT_DETERMINATION`] row. Guards non-grav
    /// *recovery* — distinct from [`ORBIT_DETERMINATION`], which only checks
    /// fitted state + χ² + RMS and so cannot see a silent drop to a
    /// gravity-only fit.
    pub const NON_GRAV_RECOVERY: &str = "non_grav_recovery";
    /// Run differential correction solving for the non-grav time delay DT
    /// (`solve_for` includes DT, on top of Marsden A1/A2/A3) on a comet
    /// with a known SBDB DT signal (67P = +45.689 d, 2I/Borisov =
    /// −65.130 d) and compare the fitted DT ± σ (`od_dt` ± `od_dt_sigma`,
    /// σ from the solved covariance's DT slot) across channels. Distinct
    /// from [`NON_GRAV_RECOVERY`]: guards DT *recovery* — a fit that
    /// silently dropped DT reads loudly as a missing `od_dt`.
    pub const DT_RECOVERY: &str = "dt_recovery";
    /// Run a post-OD photometric H/G fit on an object with reported
    /// magnitudes and compare the fitted H ± σ plus slopes (`od_h`,
    /// `od_g1`, `od_g2`) and the admitted model (`od_photometry_model`)
    /// across channels. Photometry is fit after the orbit is solved and
    /// never touches the state.
    pub const PHOTOMETRY_RECOVERY: &str = "photometry_recovery";
    /// Run differential correction solving for thrust Δv segments on an
    /// object with a known maneuver and compare the fitted Δv ± σ
    /// (`od_thrust_dv_m_per_s`) across channels. Scaffolded — the schema
    /// and core-reference replay exist, but there is no maneuvering-object
    /// fixture yet, so no channel emits these rows today.
    pub const THRUST_RECOVERY: &str = "thrust_recovery";
    /// Walk-forward covariance-realism family: fit an expanding window of an
    /// object's observations, predict the held-out observations' sky-plane
    /// position and uncertainty, extend the window by a night, repeat. One
    /// thin row per (object, window) on the `ci` profile carries the fit
    /// scalars (`dt_days` holds the **window index** — an ordinal, not days;
    /// `t_mjd_tdb` the cut instant); everything per-prediction lives in the
    /// prediction sidecars, never on rows. It backs the walk-forward covariance-
    /// realism family: per-night windows, predictions scored vs their covariance.
    pub const COVARIANCE_REALISM: &str = "covariance_realism";

    /// Transport the post-fit OD covariance to a target epoch under a
    /// requested uncertainty method, and compare the propagated joint across
    /// channels. One row per method (the OD method axis of ruling 9's
    /// post-fit-transport seam), carrying the method in
    /// [`ValidationResult::propagation_uncertainty`](super::ValidationResult::propagation_uncertainty).
    /// The target epoch/dt are
    /// `0.0` placeholders the runner fills in — the transport derives its
    /// target from the paired orbit at run time, exactly as the orbit-vs-orbit
    /// transport leg does today.
    ///
    /// This is a *propagate* of the fit's covariance, not a
    /// differential-correction fit, so it sits OUTSIDE
    /// [`ORBIT_DETERMINATION_FAMILY`] alongside propagation/ephemeris and
    /// carries a method tag the way those rows do (the fit rows'
    /// `propagation_uncertainty` is the requested fit method). It is **not** a
    /// [`crate::plan::PLAN_RUST_ONLY_TEST_TYPES`] row: ruling 9 puts every
    /// method at this seam on every channel, so every channel is handed it. At
    /// this pin the python, c and cli channels do not produce it
    /// ([`super::NOT_PRODUCED_AT_THIS_PIN`]); the core channel does.
    pub const ORBIT_DETERMINATION_TRANSPORT: &str = "orbit_determination_transport";

    /// Every canonical test type, in declaration order.
    ///
    /// The membership set for anything that accepts a test-type name from
    /// outside this crate — a `--min-rows` floor, a runner's `--test-type`
    /// flag. A name checked for syntax but never for membership turns a typo
    /// into "that axis was never exercised", which reads as a dead channel
    /// when the truth is a misspelling.
    pub const ALL: [&str; 10] = [
        PROPAGATION,
        EPHEMERIS,
        ORBIT_DETERMINATION,
        ORBIT_DETERMINATION_RADAR,
        NON_GRAV_RECOVERY,
        DT_RECOVERY,
        PHOTOMETRY_RECOVERY,
        THRUST_RECOVERY,
        COVARIANCE_REALISM,
        ORBIT_DETERMINATION_TRANSPORT,
    ];

    /// The orbit-determination family: every test type whose row comes from a
    /// differential-correction fit rather than a propagate / ephemeris call.
    ///
    /// Named as a set because "is this an OD row?" was being answered by
    /// `test_type not in (propagation, ephemeris)` in three places. That
    /// complement is a trap: it counts every future test type as OD, and it
    /// counts a *typo* as OD, so an assertion built on it can be satisfied by
    /// rows that are not orbit determination at all. Enumerate instead — a new
    /// test type then has to declare which side it is on.
    pub const ORBIT_DETERMINATION_FAMILY: [&str; 7] = [
        ORBIT_DETERMINATION,
        ORBIT_DETERMINATION_RADAR,
        NON_GRAV_RECOVERY,
        DT_RECOVERY,
        PHOTOMETRY_RECOVERY,
        THRUST_RECOVERY,
        COVARIANCE_REALISM,
    ];

    /// Is this the name of an orbit-determination test type?
    pub fn is_orbit_determination(test_type: &str) -> bool {
        ORBIT_DETERMINATION_FAMILY.contains(&test_type)
    }
}

/// `(channel, test_type)` pairs a replay channel does not produce at this pin,
/// by design.
///
/// The declaration is the replay runners' own: each skips these rows beside a
/// comment saying the channel does not produce them at this pin and the core
/// channel does (`runners/python/run.py`, `runners/c/drive.py`,
/// `runners/cli/drive.py`). This is its machine-readable form for the gate,
/// which requires a strict channel's row for every reference row of a test
/// type the channel produces and excuses exactly these pairs. A test checks
/// each listed runner still skips what is listed, so an entry cannot outlive
/// its skip.
pub const NOT_PRODUCED_AT_THIS_PIN: [(&str, &str); 3] = [
    (channels::PYTHON, test_types::ORBIT_DETERMINATION_TRANSPORT),
    (channels::C, test_types::ORBIT_DETERMINATION_TRANSPORT),
    (channels::CLI, test_types::ORBIT_DETERMINATION_TRANSPORT),
];

/// Does `channel` produce rows of `test_type` at this pin? False only for a
/// pair in [`NOT_PRODUCED_AT_THIS_PIN`].
pub fn channel_produces(channel: &str, test_type: &str) -> bool {
    !NOT_PRODUCED_AT_THIS_PIN.contains(&(channel, test_type))
}

/// The covariance an uncertainty row starts from: the object's own JPL SBDB
/// solution, as one consistent pair.
///
/// SBDB publishes a covariance **at its own epoch**, which is usually not the
/// epoch of the orbit elements it lists (Apophis: covariance at JD 2459215.5,
/// elements at JD 2461200.5). A covariance belongs to the elements of the
/// solution epoch, so the pair is read from the covariance's own block:
/// `covariance.elements` at `covariance.epoch` when SBDB lists them, and the
/// orbit elements when the two epochs are one. The engine's SBDB loader pairs
/// the matrix with the orbit-epoch elements instead (bead empyrean-enfvd), so
/// the suite does not take the pair from it.
///
/// The state is the engine's cometary representation (ecliptic J2000, Sun
/// centered); the matrix is the engine's packed joint over that state and the
/// solved non-gravitational axes, in the engine's own axis order.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InputCovariance {
    /// The SBDB orbit id this covariance and state belong to.
    pub orbit_id: String,
    /// Epoch of the covariance and of [`elements`](Self::elements), MJD TDB.
    pub epoch_mjd_tdb: f64,
    /// The solution's state at that epoch: cometary elements, ecliptic J2000,
    /// `[q (au), e, i (deg), node (deg), arg. of perihelion (deg),
    /// time of perihelion (MJD TDB)]`.
    pub elements: [f64; 6],
    /// The joint's axis-presence bitmask (which non-gravitational axes carry a
    /// column), as the engine reports it for this record.
    pub layout_present: u32,
    /// Joint width: 6 plus the number of present axes.
    pub width: u32,
    /// Packed lower triangle of the joint, \\(N(N+1)/2\\) doubles, in the
    /// units of the cometary state (au, deg, days) and the axes' own units.
    pub tri: Vec<f64>,
    /// SBDB's area-to-mass ratio AMRAT (m²/kg) when its solution fits one
    /// (Bennu), which the dynamics need beside the covariance's AMRAT axis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub srp_amrat: Option<f64>,
}

/// The prefix of the reason a row is dropped for want of a JPL reference: Horizons has no ephemeris
/// for the object at that instant (`RefError::OutsideSpan`, sealed in the snapshot). The report and
/// `ci-check` recognise dropped rows by it.
pub const NO_JPL_REFERENCE_PREFIX: &str = "no JPL reference: ";

/// The reason for a row Horizons declined: `no JPL reference: Horizons has no ephemeris for 2020 CD3
/// before 2014-12-31 23:59:07 TDB`. `boundary` is Horizons' own `2014-DEC-31 23:59:07.1839`; the
/// reason names it in ISO date order, to the whole second.
pub fn no_jpl_reference(target: &str, boundary: &str, scale: &str) -> String {
    const MONTHS: [&str; 12] = [
        "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
    ];
    // `YYYY-MON-DD HH:MM:SS.ffff`, validated by the reader that builds a boundary; an unexpected
    // shape is echoed as is rather than reformatted wrongly.
    let iso = (|| {
        let (date, time) = boundary.split_once(' ')?;
        let mut d = date.split('-');
        let (y, m, day) = (d.next()?, d.next()?, d.next()?);
        let month = MONTHS.iter().position(|x| *x == m)? + 1;
        Some(format!("{y}-{month:02}-{day} {}", time.split('.').next()?))
    })()
    .unwrap_or_else(|| boundary.to_string());
    format!("{NO_JPL_REFERENCE_PREFIX}Horizons has no ephemeris for {target} before {iso} {scale}")
}

/// A row dropped for want of a JPL reference, as the plan and the rust runner name it: Horizons
/// declined the ephemeris at that instant (a sealed `RefError::OutsideSpan`). One entry per
/// (object, test type, horizon, observer): the uncertainty methods and force models that would
/// have run at it are not listed separately. Read back from a dropped-row file
/// (`<output>.dropped.json`, whose entries carry further identity fields this ignores) by
/// [`no_reference_rows_in`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoReferenceRow {
    pub object: String,
    /// `propagation` (a Horizons vector) or `ephemeris` (an observer table).
    pub test_type: String,
    pub dt_days: f64,
    /// The observer of an ephemeris row; `None` for a propagation row.
    #[serde(default)]
    pub observer: Option<String>,
    /// Starts with [`NO_JPL_REFERENCE_PREFIX`] and names Horizons' boundary.
    pub reason: String,
}

/// The no-reference rows of dropped-row JSON files (the rust runner's `<output>.dropped.json`
/// shape: a list of objects with `object`, `test_type`, `dt_days`, `observer`, `reason`, and more
/// identity fields): every entry whose reason starts with [`NO_JPL_REFERENCE_PREFIX`], once per
/// (object, test type, horizon, observer), in object, test-type, horizon, observer order. Entries
/// dropped for another reason are not no-reference rows and are left alone. A file that is not such
/// a list is an error by name.
pub fn no_reference_rows_in(files: &[std::path::PathBuf]) -> Result<Vec<NoReferenceRow>, String> {
    let mut out: Vec<NoReferenceRow> = Vec::new();
    for f in files {
        let raw = std::fs::read_to_string(f).map_err(|e| format!("read {}: {e}", f.display()))?;
        let entries: Vec<serde_json::Value> = serde_json::from_str(&raw)
            .map_err(|e| format!("{} is not a list of dropped rows: {e}", f.display()))?;
        for (i, v) in entries.into_iter().enumerate() {
            let is_no_ref = v["reason"]
                .as_str()
                .is_some_and(|r| r.starts_with(NO_JPL_REFERENCE_PREFIX));
            if !is_no_ref {
                continue;
            }
            let row: NoReferenceRow = serde_json::from_value(v)
                .map_err(|e| format!("{}: entry {i}: not a no-reference row: {e}", f.display()))?;
            out.push(row);
        }
    }
    out.sort_by(|a, b| {
        a.object
            .cmp(&b.object)
            .then_with(|| a.test_type.cmp(&b.test_type))
            .then_with(|| a.dt_days.total_cmp(&b.dt_days))
            .then_with(|| a.observer.cmp(&b.observer))
    });
    out.dedup_by(|a, b| {
        a.object == b.object
            && a.test_type == b.test_type
            && a.dt_days == b.dt_days
            && a.observer == b.observer
    });
    Ok(out)
}

/// The reason of a propagation row whose Horizons vector is missing from the pinned snapshot with
/// no sealed Horizons refusal behind it: a gap in the inputs, not an engine refusal.
pub const SNAPSHOT_GAP_VECTOR: &str = "no Horizons vector at this epoch in the pinned snapshot";
/// The start of the reason of every row of an object the run could not load at all: one of its
/// inputs (its SBDB record, a Horizons vector or an observer table) is not in the pinned snapshot.
/// The rest of the reason names the object and the missing request keys.
pub const SNAPSHOT_GAP_OBJECT_PREFIX: &str = "the object's inputs are not in the pinned snapshot";
/// The same for an ephemeris row's Horizons observer table.
pub const SNAPSHOT_GAP_EPHEMERIS: &str =
    "no Horizons ephemeris at this site and epoch in the pinned snapshot";

/// Why the rust runner wrote a row to its dropped-row file, read off the reason.
///
/// The runner drops a row for four kinds of reason and a reader must not confuse them: Horizons has
/// no ephemeris there (counted against no tool), the object publishes no covariance (the row is
/// not run, by design), the pinned snapshot has a gap (the run is not the validation of record),
/// or the reference engine REFUSED the row (empyrean's own failure, counted against empyrean's
/// coverage and against no other tool). The last is the default: a reason this reader does not
/// recognise is an engine refusal, never silently another kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DroppedKind {
    NoJplReference,
    NotRunNoCovariance,
    SnapshotGap,
    EngineRefused,
}

/// The kind of a dropped row, from its reason.
pub fn dropped_kind(reason: &str) -> DroppedKind {
    if reason.starts_with(NO_JPL_REFERENCE_PREFIX) {
        DroppedKind::NoJplReference
    } else if reason == input_cov_source::NOT_RUN_NO_COVARIANCE {
        DroppedKind::NotRunNoCovariance
    } else if reason == SNAPSHOT_GAP_VECTOR
        || reason == SNAPSHOT_GAP_EPHEMERIS
        || reason.starts_with(SNAPSHOT_GAP_OBJECT_PREFIX)
    {
        DroppedKind::SnapshotGap
    } else {
        DroppedKind::EngineRefused
    }
}

/// A row the reference engine refused (or whose inputs the runner could not build), with the
/// engine's own reason. Identity is the harness-wide row key, so a refusal under one uncertainty
/// method is not folded into the refusal of another.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefusedRow {
    pub object: String,
    pub test_type: String,
    pub propagation_uncertainty: String,
    pub dt_days: f64,
    #[serde(default)]
    pub observer: Option<String>,
    pub force_model: String,
    pub reason: String,
}

/// Every dropped row of the dropped-row files, sorted into its kind. Nothing is left out: the
/// four counts add up to the entries read.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct DroppedRows {
    pub no_reference: Vec<NoReferenceRow>,
    pub engine_refused: Vec<RefusedRow>,
    pub snapshot_gaps: Vec<RefusedRow>,
    pub not_run_no_covariance: usize,
    /// Entries read, over all kinds (before the no-reference rows are deduplicated).
    pub n_entries: usize,
}

/// Read every entry of the dropped-row files (see [`no_reference_rows_in`] for the shape) and sort
/// it into its [`DroppedKind`]. A file that is not a list, or an entry that is not a row with an
/// object, test type, force model, horizon and reason, is an error by name.
pub fn dropped_rows_in(files: &[std::path::PathBuf]) -> Result<DroppedRows, String> {
    let mut out = DroppedRows::default();
    for f in files {
        let raw = std::fs::read_to_string(f).map_err(|e| format!("read {}: {e}", f.display()))?;
        let entries: Vec<serde_json::Value> = serde_json::from_str(&raw)
            .map_err(|e| format!("{} is not a list of dropped rows: {e}", f.display()))?;
        for (i, v) in entries.into_iter().enumerate() {
            let reason = v["reason"]
                .as_str()
                .ok_or_else(|| format!("{}: entry {i} has no string `reason`", f.display()))?
                .to_string();
            out.n_entries += 1;
            match dropped_kind(&reason) {
                DroppedKind::NoJplReference => {}
                DroppedKind::NotRunNoCovariance => {
                    out.not_run_no_covariance += 1;
                    continue;
                }
                kind => {
                    let row: RefusedRow = serde_json::from_value(v).map_err(|e| {
                        format!("{}: entry {i}: not a dropped row: {e}", f.display())
                    })?;
                    if kind == DroppedKind::SnapshotGap {
                        out.snapshot_gaps.push(row);
                    } else {
                        out.engine_refused.push(row);
                    }
                    continue;
                }
            }
            let row: NoReferenceRow = serde_json::from_value(v)
                .map_err(|e| format!("{}: entry {i}: not a no-reference row: {e}", f.display()))?;
            out.no_reference.push(row);
        }
    }
    out.no_reference.sort_by(|a, b| {
        a.object
            .cmp(&b.object)
            .then_with(|| a.test_type.cmp(&b.test_type))
            .then_with(|| a.dt_days.total_cmp(&b.dt_days))
            .then_with(|| a.observer.cmp(&b.observer))
    });
    out.no_reference.dedup_by(|a, b| {
        a.object == b.object
            && a.test_type == b.test_type
            && a.dt_days == b.dt_days
            && a.observer == b.observer
    });
    for rows in [&mut out.engine_refused, &mut out.snapshot_gaps] {
        rows.sort_by(|a, b| {
            a.object
                .cmp(&b.object)
                .then_with(|| a.test_type.cmp(&b.test_type))
                .then_with(|| a.propagation_uncertainty.cmp(&b.propagation_uncertainty))
                .then_with(|| a.force_model.cmp(&b.force_model))
                .then_with(|| a.dt_days.total_cmp(&b.dt_days))
                .then_with(|| a.observer.cmp(&b.observer))
        });
        rows.dedup();
    }
    Ok(out)
}

/// The values of [`ValidationResult::input_cov_source`].
///
/// A source is the object's own SBDB covariance (`sbdb:<orbit_id>`) or the
/// absence of one (`none`). There is deliberately no third kind: a made-up
/// covariance has no name here, so a row cannot carry one honestly.
pub mod input_cov_source {
    /// Nothing attached (a `none` row, and an object with no SBDB covariance).
    pub const NONE: &str = "none";
    /// The prefix of an SBDB source: `sbdb:<orbit_id>`.
    pub const SBDB_PREFIX: &str = "sbdb:";
    /// Why an uncertainty row of an object without a published covariance is
    /// not run (the dropped-row reason; the row is never run with a made-up
    /// covariance).
    pub const NOT_RUN_NO_COVARIANCE: &str = "no published covariance";

    /// The source string of an SBDB record's covariance.
    pub fn sbdb(orbit_id: &str) -> String {
        format!("{SBDB_PREFIX}{orbit_id}")
    }

    /// The SBDB orbit id a source names, `None` for any other source.
    pub fn sbdb_orbit_id(source: &str) -> Option<&str> {
        source.strip_prefix(SBDB_PREFIX).filter(|id| !id.is_empty())
    }
}

/// The [`ValidationResult::orbit_status`] vocabulary every channel writes, read
/// off the per-orbit outcome, so the same engine condition reads the same on
/// every channel:
///
/// - [`DELIVERED`](orbit_status::DELIVERED): the engine delivered the orbit.
///   A `none`-method row (no covariance requested) reads this too, off its
///   outcome, exactly like every other method (the rust reference's rule); a
///   delivered ephemeris entry reads this with or without a joint, since the
///   ephemeris seam has no withheld channel.
/// - [`COV_WITHHELD_ABSENT`](orbit_status::COV_WITHHELD_ABSENT): a propagation
///   row under a covariance-bearing method delivered its state but no
///   covariance (the propagated state carries no packed joint). The engine's
///   wording for why stays out of the status, so the spelling is one token on
///   every channel.
/// - `failed:<variant>`, with [`FAILED_PREFIX`](orbit_status::FAILED_PREFIX):
///   the engine declined the orbit; `<variant>` names its
///   `EMPYREAN_PROPAGATE_FAILURE_*` class.
///
/// A test checks the c and python runners, which cannot import these, spell
/// them exactly so.
pub mod orbit_status {
    /// The engine delivered the orbit.
    pub const DELIVERED: &str = "delivered";
    /// The reason carried by [`COV_WITHHELD_ABSENT`].
    pub const COVARIANCE_ABSENT: &str = "covariance_absent";
    /// A propagation row delivered its state but no covariance.
    pub const COV_WITHHELD_ABSENT: &str = "cov_withheld:covariance_absent";
    /// The prefix of a declined orbit's `failed:<variant>`.
    pub const FAILED_PREFIX: &str = "failed:";
}

/// Canonical [`ValidationResult::propagation_uncertainty`] values.
///
/// # Grammar
///
/// Every tag is composite: `<method>_<arm>`. The **method** prefix is exactly
/// one of the seven engine uncertainty methods ([`METHODS`]) and names the
/// covariance surface the engine delivers; the **arm** suffix is one of the
/// three detection/timing arms ([`ARMS`]) and names the detection / prebuilt
/// boundary the row's wall-clock is measured under. A method's propagated
/// *state* is identical across its arms — the arms differ only in what the
/// timer includes — so a `detection_off*` arm carries no independent accuracy
/// signal, only a timing.
///
/// [`method_of`] and [`arm_of`] split a tag back into its two parts, and
/// [`compose`] builds one. The split matches the method prefix against the
/// whole [`METHODS`] set and the remainder against the whole [`ARMS`] set — it
/// never guesses on a word boundary, so `second_order_detection_on` reads as
/// `second_order` + `detection_on`, never `second` + the rest — and refuses
/// (returns `None`) for any tag outside the vocabulary.
pub mod uncertainty_modes {
    // ── Method prefixes: the covariance surface the engine delivers ─────────
    /// Covariance stripped; pure f64 state-only propagation. Used to measure
    /// Jet1 overhead and to compare against external propagators that don't
    /// carry uncertainty. (Main's `f64` prefix.)
    pub const NONE: &str = "none";
    /// First-order covariance transport (Jet1 / STM). The input orbit carries
    /// a covariance, so the propagator dispatches to Jet1 integration. The
    /// production hot path because empyrean is uncertainty-first by design.
    pub const FIRST_ORDER: &str = "first_order";
    /// Second-order (Jet2 / state-transition-tensor) uncertainty: the
    /// propagated covariance carries the second-order curvature of the flow,
    /// compared as the about-nominal moment (central + δμδμᵀ).
    pub const SECOND_ORDER: &str = "second_order";
    /// Adaptive method: the engine resolves the rung per epoch from its own
    /// thresholds. The only method permitted a ladder — every other method
    /// runs its rung end to end and refuses by name rather than substitute.
    /// The row records what it resolved to in
    /// [`ValidationResult::resolved_method`](super::ValidationResult::resolved_method).
    pub const AUTO: &str = "auto";
    /// Sigma-point (deterministic unscented) uncertainty: the moment of a
    /// delivered set of sigma-point sample flights.
    pub const SIGMA_POINT: &str = "sigma_point";
    /// Monte-Carlo uncertainty: the sample moment of
    /// [`MONTE_CARLO_SAMPLE_COUNT`] seeded draws. The sample count and the seed
    /// ([`MONTE_CARLO_SEED`]) are fixed suite-wide schema constants; the tag
    /// carries no sample count in its spelling.
    pub const MONTE_CARLO: &str = "monte_carlo";
    /// Gaussian-mixture uncertainty: the engine κ-gates the object's own
    /// covariance and splits it into an adaptive mixture at a close approach.
    /// The plan emits this method only for the close-approach objects
    /// ([`crate::catalog::CLOSE_APPROACH_OBJECTS`]); an object with no close
    /// approach delivers a single second-order Gaussian, never a mixture. The
    /// row carries the moment-matched matrix plus the component count, the
    /// surviving mass, and the four refusal tallies.
    pub const GAUSSIAN_MIXTURE: &str = "gaussian_mixture";

    /// The seven method prefixes, in dispatch order — the vocabulary
    /// [`method_of`] and [`compose`] match a tag's prefix against.
    pub const METHODS: [&str; 7] = [
        NONE,
        FIRST_ORDER,
        SECOND_ORDER,
        AUTO,
        SIGMA_POINT,
        MONTE_CARLO,
        GAUSSIAN_MIXTURE,
    ];

    // ── Arm suffixes: the detection / prebuilt timing boundary ──────────────
    /// Per-step event detection ON (the production configuration). The plan
    /// emits every method under this arm; it is the only arm with an accuracy
    /// signal.
    pub const DETECTION_ON: &str = "detection_on";
    /// Per-step event detection (and dense output) OFF. The propagated state is
    /// bit-identical to the method's `detection_on` arm; only the wall-clock
    /// differs, so the measured cost is attributable to the detection pass
    /// alone. Run by the rust reference runner on the `none` method's propagation rows
    /// (never on the plan, so no replay channel runs it); the propagation timing card reads it.
    pub const DETECTION_OFF: &str = "detection_off";
    /// ASSIST-matched barebones arm: [`DETECTION_OFF`] on a force-model handle
    /// built ONCE per object outside the timer (only the propagate call timed —
    /// the like-for-like boundary against an ASSIST integrate call), with the
    /// integrator knobs villeneuve exposes matched to the ASSIST
    /// `assist_default` configuration (epsilon 1e-9, initial step 0.001 d,
    /// minimum step 0; encounter floor follows epsilon). Derived by `arm-plan`.
    pub const DETECTION_OFF_ASSIST_DEFAULT_LIKE: &str = "detection_off_assist_default_like";

    /// The three arm suffixes — the vocabulary [`arm_of`] and [`compose`] match
    /// a tag's suffix against.
    pub const ARMS: [&str; 3] = [
        DETECTION_ON,
        DETECTION_OFF,
        DETECTION_OFF_ASSIST_DEFAULT_LIKE,
    ];

    // ── Full tags main benchmarks: {none, first_order} × the arms ───────────
    // The two methods main timed, spelled out for the report and the external
    // merges. The other five methods carry only a `detection_on` arm, composed
    // with [`compose`]. Renamed from main's `f64_*` by prefix only.
    /// `none` state propagation, detection ON. Pairs against external
    /// single-particle propagators.
    pub const NONE_DETECTION_ON: &str = "none_detection_on";
    /// `none` state propagation, detection OFF — a timing partner of
    /// [`NONE_DETECTION_ON`] with a bit-identical state.
    pub const NONE_DETECTION_OFF: &str = "none_detection_off";
    /// `none` barebones arm matched to the ASSIST `assist_default` config.
    pub const NONE_DETECTION_OFF_ASSIST_DEFAULT_LIKE: &str =
        "none_detection_off_assist_default_like";
    /// `none` barebones arm matched to the ASSIST `assist_asteroid_institute`
    /// config (epsilon 1e-6, initial step 1e-6 d, minimum step 1e-9 d). A
    /// legacy external-comparison timing arm kept for the report's ASSIST
    /// backcompat fold; it is outside the composite [`ARMS`] vocabulary, so
    /// [`arm_of`] refuses it.
    pub const NONE_DETECTION_OFF_ASSIST_ASTEROID_INSTITUTE_LIKE: &str =
        "none_detection_off_assist_asteroid_institute_like";
    /// First-order covariance transport, detection ON. The production hot path.
    pub const FIRST_ORDER_DETECTION_ON: &str = "first_order_detection_on";
    /// First-order covariance transport, detection OFF — isolates the detection
    /// cost on the covariance-bearing path. Bit-identical transported state.
    pub const FIRST_ORDER_DETECTION_OFF: &str = "first_order_detection_off";
    /// The Jet1/STM counterpart of [`NONE_DETECTION_OFF_ASSIST_DEFAULT_LIKE`].
    pub const FIRST_ORDER_DETECTION_OFF_ASSIST_DEFAULT_LIKE: &str =
        "first_order_detection_off_assist_default_like";
    /// The Jet1/STM counterpart of
    /// [`NONE_DETECTION_OFF_ASSIST_ASTEROID_INSTITUTE_LIKE`]. Legacy arm,
    /// outside the composite vocabulary.
    pub const FIRST_ORDER_DETECTION_OFF_ASSIST_ASTEROID_INSTITUTE_LIKE: &str =
        "first_order_detection_off_assist_asteroid_institute_like";

    // The remaining five methods carry only the `detection_on` arm (they are
    // not part of the detection-cost timing benchmark, which main ran on
    // `none` and `first_order` alone). Spelled out so the plan's
    // [`crate::plan::PLAN_UNCERTAINTY_AXES`] whitelist is a `const` array.
    /// Second-order covariance transport, detection ON.
    pub const SECOND_ORDER_DETECTION_ON: &str = "second_order_detection_on";
    /// Adaptive uncertainty, detection ON.
    pub const AUTO_DETECTION_ON: &str = "auto_detection_on";
    /// Sigma-point uncertainty, detection ON.
    pub const SIGMA_POINT_DETECTION_ON: &str = "sigma_point_detection_on";
    /// Seeded Monte-Carlo uncertainty, detection ON. (Main spelled the sample
    /// count into this tag's prefix; the count is a schema constant now, so the
    /// tag does not carry it.)
    pub const MONTE_CARLO_DETECTION_ON: &str = "monte_carlo_detection_on";
    /// Gaussian-mixture uncertainty, detection ON (close-approach objects only).
    pub const GAUSSIAN_MIXTURE_DETECTION_ON: &str = "gaussian_mixture_detection_on";

    /// Sample count for the suite's seeded Monte-Carlo method, fixed
    /// suite-wide so a Monte-Carlo row is comparable across runs and
    /// channels. A schema constant carried by the [`MONTE_CARLO`] method, not
    /// spelled into its tag.
    pub const MONTE_CARLO_SAMPLE_COUNT: u32 = 100;
    /// The single fixed Monte-Carlo seed used suite-wide. A fixed seed makes
    /// a seeded Monte-Carlo row a cross-channel *bit* check as well as a
    /// moment check: the engine owns the RNG and the sample order, so one
    /// seed yields identical draws and therefore identical moments in every
    /// channel. The value is arbitrary but fixed — the ASCII bytes of
    /// `EMPYREAN` — so a drift in the draws reads as a defect, never as a new
    /// seed.
    pub const MONTE_CARLO_SEED: u64 = 0x454D_5059_5245_414E;

    /// Split a composite tag into `(method, arm)`, or `None` if `tag` is not a
    /// `<method>_<arm>` tag whose method is in [`METHODS`] and whose arm is in
    /// [`ARMS`]. No prefix guessing: the method must match a whole [`METHODS`]
    /// entry and the remainder a whole [`ARMS`] entry.
    fn split(tag: &str) -> Option<(&'static str, &'static str)> {
        for &method in &METHODS {
            if let Some(rest) = tag.strip_prefix(method)
                && let Some(arm_part) = rest.strip_prefix('_')
            {
                for &arm in &ARMS {
                    if arm_part == arm {
                        return Some((method, arm));
                    }
                }
            }
        }
        None
    }

    /// The method prefix of a composite tag, or `None` for any tag outside the
    /// vocabulary. See the [module grammar](self).
    pub fn method_of(tag: &str) -> Option<&'static str> {
        split(tag).map(|(method, _)| method)
    }

    /// The arm suffix of a composite tag, or `None` for any tag outside the
    /// vocabulary. See the [module grammar](self).
    pub fn arm_of(tag: &str) -> Option<&'static str> {
        split(tag).map(|(_, arm)| arm)
    }

    /// Build the composite tag `<method>_<arm>`. The caller is responsible for
    /// passing a real method and arm (the row builders pass [`METHODS`] /
    /// [`ARMS`] constants); [`method_of`] / [`arm_of`] invert it.
    pub fn compose(method: &str, arm: &str) -> String {
        format!("{method}_{arm}")
    }
}

/// One row in the validation result table.
///
/// Every channel runner emits a `Vec<ValidationResult>` as JSON. The plan
/// generator emits the same shape with `channel = "plan"` and `emp_*` /
/// channel-specific fields set to `None` — see [`channels::PLAN`].
///
/// The schema is contract-tight: `#[serde(deny_unknown_fields)]` rejects
/// JSON files that carry fields this crate version does not know about.
/// When you add a field, update every consumer in the same PR cycle. Adding a
/// field does not bump this crate's version: the version follows the empyrean
/// distribution the suite validates, and moves only when the suite tracks a new
/// empyrean release (README, "Versioning").
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ValidationResult {
    // ── Test identity ───────────────────────────────────────────────
    /// Object name. Matches [`crate::catalog`] entries.
    pub object: String,
    /// Population tag (`NEO`, `Comet`, `Self-Perturber`, …) used by the
    /// report's per-population grouping.
    pub population: String,
    /// IC epoch (MJD TDB) the channel propagated from.
    pub epoch_mjd_tdb: f64,
    /// Days from `epoch_mjd_tdb` to `t_mjd_tdb`. Negative for past tests.
    pub dt_days: f64,
    /// Target epoch the channel propagated / generated ephemeris at, or
    /// the OD fit's output epoch.
    pub t_mjd_tdb: f64,
    /// Force-model tier name (e.g., `"approximate"`, `"basic"`,
    /// `"standard"`). Lowercase string matching the upstream enum's serde.
    pub force_model: String,
    /// One of [`test_types::PROPAGATION`], [`test_types::EPHEMERIS`],
    /// [`test_types::ORBIT_DETERMINATION`].
    pub test_type: String,
    /// One of the [`channels`] string constants.
    pub channel: String,
    /// MPC observer code for ephemeris rows; `None` for propagation / OD.
    pub observer: Option<String>,

    // ── Empyrean output ─────────────────────────────────────────────
    /// Position diff vs Horizons reference (km). Propagation rows.
    pub emp_vs_horizons_km: Option<f64>,
    /// Empyrean output Cartesian position (AU, ICRF, SSB-centered).
    /// Propagation + OD rows.
    pub emp_pos_au: Option<[f64; 3]>,
    /// Propagated position 3×3 covariance (AU², ICRF, SSB-centered) — the
    /// position block of Empyrean's STM-propagated 6×6. Lets the report show
    /// the propagation offset as a Mahalanobis distance
    /// \\(d = \sqrt{\Delta r^\top C^{-1} \Delta r}\\) instead of raw km.
    /// Populated only on `first_order` propagation rows (Empyrean is
    /// the only tool that propagates a covariance). The input covariance is the
    /// object's own SBDB covariance ([`input_cov_source`](Self::input_cov_source)),
    /// so `d` is measured against the propagated envelope of the published
    /// solution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emp_pos_cov_au2: Option<[[f64; 3]; 3]>,
    /// Empyrean's first-order 6×6 state transition matrix \\(\Phi(t, t_0)\\),
    /// row-major, `matrix[i][j] = ∂(out_i)/∂(in_j)` so that
    /// \\(C_\text{out} = \Phi\,C_\text{in}\,\Phi^\top\\). Components are ordered
    /// `[x, y, z, vx, vy, vz]` in AU and AU/day, ICRF equatorial, SSB-centered —
    /// the same units, ordering and frame as [`assist_stm`](Self::assist_stm),
    /// so the two are directly comparable element-for-element. This is the exact
    /// dual-number (nolan Jet1) Jacobian the engine carries on its covariance
    /// path — the same chain that produces [`emp_pos_cov_au2`](Self::emp_pos_cov_au2)
    /// (its top-left 3×3 is that covariance's Φ block). Populated only on the
    /// `first_order_detection_on` / `first_order_detection_off` propagation rows
    /// (the Jet1/STM path); `None` on every f64, OD, or ephemeris row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emp_stm: Option<[[f64; 6]; 6]>,
    /// Wall-clock per row (ms). Best-of `n_timing_runs`.
    pub emp_time_ms: Option<f64>,
    /// Angular separation vs Horizons (arcsec). Ephemeris rows.
    pub separation_arcsec: Option<f64>,
    /// dRA·cos(δ) vs Horizons (arcsec). Ephemeris rows.
    pub d_ra_arcsec: Option<f64>,
    /// dDec vs Horizons (arcsec). Ephemeris rows.
    pub d_dec_arcsec: Option<f64>,
    /// Sky-plane 2×2 covariance in (RA·cosδ, Dec) arcsec² — the input
    /// covariance mapped through the ephemeris Jacobian
    /// \\(C_\text{radec} = J\,C_\text{in}\,J^\top\\) (RA row/col scaled by
    /// cosδ to match `d_ra_arcsec`). Lets the report show the sky-plane offset
    /// as a Mahalanobis distance instead of raw mas. Populated only on
    /// `first_order` ephemeris rows; the input covariance is the object's own SBDB
    /// covariance, as for [`emp_pos_cov_au2`](Self::emp_pos_cov_au2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emp_radec_cov_arcsec2: Option<[[f64; 2]; 2]>,
    /// Range diff vs Horizons (km). Ephemeris rows.
    pub d_rho_km: Option<f64>,
    /// Light-time diff vs Horizons (s). Ephemeris rows.
    pub d_light_time_s: Option<f64>,
    /// Empyrean's own sky position as the channel delivered it (radians, ICRF
    /// equatorial). Ephemeris rows. The channel writes these and no difference;
    /// the harness computes `separation_arcsec`, `d_ra_arcsec`, `d_dec_arcsec`,
    /// `d_rho_km` and `d_light_time_s` from them against the `ref_*` values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emp_ra_rad: Option<f64>,
    /// Empyrean's declination as delivered (radians). See [`emp_ra_rad`](Self::emp_ra_rad).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emp_dec_rad: Option<f64>,
    /// Empyrean's observer-target range as delivered (au). See [`emp_ra_rad`](Self::emp_ra_rad).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emp_rho_au: Option<f64>,
    /// Empyrean's one-way light time as delivered (days). See [`emp_ra_rad`](Self::emp_ra_rad).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emp_light_time_d: Option<f64>,

    // ── Initial conditions ──────────────────────────────────────────
    /// Initial-condition Cartesian state (SSB ICRF) so non-network
    /// channels (python, c, cli) can reproduce this row without
    /// re-hitting Horizons.
    pub ic_pos_au: Option<[f64; 3]>,
    /// IC velocity (AU/day, ICRF, SSB-centered).
    pub ic_vel_au_d: Option<[f64; 3]>,
    /// Marsden A1 non-grav coefficient (or 0 if not provided / asteroid).
    pub ic_a1: Option<f64>,
    /// Marsden A2 non-grav coefficient.
    pub ic_a2: Option<f64>,
    /// Marsden A3 non-grav coefficient.
    pub ic_a3: Option<f64>,
    /// Marsden g(r) parameters from SBDB (or 0 if not provided / asteroid).
    pub ic_g_alpha: Option<f64>,
    /// g(r) reference distance r0 (AU).
    pub ic_g_r0: Option<f64>,
    /// g(r) m exponent.
    pub ic_g_m: Option<f64>,
    /// g(r) n exponent.
    pub ic_g_n: Option<f64>,
    /// g(r) k exponent.
    pub ic_g_k: Option<f64>,
    /// SBDB non-grav time-delay (days). `None` for asteroids and
    /// short-period comets without a fitted delay; populated for
    /// Jupiter-family comets (67P = +45.689 d) and 2I/Borisov (-65.130 d).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ic_non_grav_dt: Option<f64>,

    // ── Reference (Horizons) values at the target epoch ─────────────
    /// Horizons truth Cartesian position (AU, ICRF, SSB-centered).
    pub ref_pos_au: Option<[f64; 3]>,
    /// Horizons truth velocity (AU/day).
    pub ref_vel_au_d: Option<[f64; 3]>,
    /// Horizons truth RA (rad).
    pub ref_ra_rad: Option<f64>,
    /// Horizons truth Dec (rad).
    pub ref_dec_rad: Option<f64>,
    /// Horizons truth observer-target range (AU).
    pub ref_rho_au: Option<f64>,
    /// Horizons truth one-way light time (days).
    pub ref_light_time_d: Option<f64>,
    /// Sun's SSB position at the target epoch (AU, ICRF). Propagation rows.
    /// Lets observer-/Sun-centered external tools (OpenOrb's heliocentric
    /// orbit convention) convert to and from the plan's SSB frame without
    /// their own planetary-ephemeris query.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_sun_pos_au: Option<[f64; 3]>,
    /// Sun's SSB velocity at the target epoch (AU/day, ICRF). Propagation
    /// rows. The velocity matters as much as the position: feeding an SSB
    /// velocity to a heliocentric integrator is a ~12 m/s error → a
    /// semi-major-axis bias → ~10⁶ km/yr of along-track drift.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_sun_vel_au_d: Option<[f64; 3]>,

    // ── JPL SBDB OD-fit reference ───────────────────────────────────
    // JPL's own reported orbit-solution quality for this object, read
    // from the SBDB `orbit` block (the same solution Horizons propagates,
    // so Horizons + SBDB are one "JPL" source of truth). Populated on OD
    // rows by `merge-external --jpl-sbdb-cache`. All `skip_serializing_if
    // = is_none`, so the on-disk contract is byte-unchanged until a JPL
    // merge fills them.
    /// SBDB normalized (weighted, dimensionless) RMS of the fit residuals
    /// — `sqrt(mean((residual/σ)²))`. NOT an arcsec RMS; ≈ √(reduced χ²).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_od_rms_normalized: Option<f64>,
    /// Reduced χ² implied by the SBDB normalized RMS (`rms²`). Comparable
    /// to layup's `layup_reduced_chi2` (drops the k-dof correction).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_od_reduced_chi2: Option<f64>,
    /// SBDB `n_obs_used` — optical observations used in the JPL fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_od_n_obs_used: Option<u32>,
    /// SBDB `n_del_obs_used` — radar delay (range) measurements used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_od_n_del_obs_used: Option<u32>,
    /// SBDB `n_dop_obs_used` — radar Doppler (range-rate) measurements used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_od_n_dop_obs_used: Option<u32>,
    /// SBDB `data_arc` — observed-arc span in days.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_od_data_arc_days: Option<u32>,
    /// SBDB `condition_code` — MPC orbit-uncertainty parameter (0 best, 9 worst).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_od_condition_code: Option<u8>,
    /// SBDB `soln_date` — date the JPL solution was computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_od_soln_date: Option<String>,
    /// SBDB `pe_used` — planetary ephemeris of the JPL fit (e.g. DE441).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_od_pe_used: Option<String>,
    /// SBDB `sb_used` — small-body perturber set of the JPL fit (e.g. SB441-N16).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_od_sb_used: Option<String>,

    // ── OD-specific output ──────────────────────────────────────────
    /// Observation count after rejection. Populated when
    /// `test_type == "orbit_determination"`.
    pub n_obs_used: Option<u32>,
    /// DC iteration count to convergence.
    pub od_iterations: Option<u32>,
    /// Whether the differential corrector reached strict convergence.
    pub od_converged: Option<bool>,
    /// The engine's fit-acceptability judgement (`AcceptabilityReport::fit_acceptable`):
    /// the AND of the post-fit quality gates. Kept apart from the raw
    /// [`od_converged`](Self::od_converged) flag, so a fit that converged but
    /// is not acceptable reads as exactly that. `None` when the channel
    /// reported no verdict.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_fit_acceptable: Option<bool>,
    /// Post-fit RMS of RA residuals (arcsec).
    pub od_rms_ra_arcsec: Option<f64>,
    /// Post-fit RMS of Dec residuals (arcsec).
    pub od_rms_dec_arcsec: Option<f64>,
    /// Combined RA·cosδ + Dec residual RMS (arcsec). Matches the
    /// find_orb / OrbFit `rms` reporting convention — directly
    /// comparable to `findorb_rms_residual`.
    pub od_rms_combined_arcsec: Option<f64>,
    /// Post-fit chi-squared.
    pub od_chi2: Option<f64>,
    /// Reduced chi-squared (`chi2 / (N - k)`).
    pub od_reduced_chi2: Option<f64>,

    // ── Non-grav recovery output ────────────────────────────────────
    // Populated only on `non_grav_recovery` rows: the fitted Marsden
    // coefficients from a `StateAndNonGrav` fit, each with its 1σ from the
    // diagonal of the fitted 9×9 covariance. `None` (not 0, not NaN) when
    // the fit did not actually solve non-grav (e.g. a silent fall-back to a
    // 6-param state-only fit, signalled by `has_covariance_9x9 == 0`) — so a
    // missing σ reads loudly as "non-grav not recovered" in the report.
    /// Fitted Marsden A1 (radial), AU/day².
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_a1: Option<f64>,
    /// Fitted Marsden A2 (transverse ≈ Yarkovsky), AU/day².
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_a2: Option<f64>,
    /// Fitted Marsden A3 (normal), AU/day².
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_a3: Option<f64>,
    /// The g(r) constants `(alpha, r0, m, n, k)` the fit was MADE under, recorded on a
    /// fit that solved for non-grav terms, beside `od_a1` to `od_a3` (all-zero is the
    /// engine's inverse-square law). The fitted A-terms mean nothing without them: JPL's
    /// Marsden g(r) and inverse-square differ about 60 times at 3 au.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_g_alpha: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_g_r0: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_g_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_g_n: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_g_k: Option<f64>,
    /// The non-grav time delay DT (days) the fit was made under, recorded with the g(r)
    /// constants; absent beside recorded constants means the fit had no DT.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_fit_dt: Option<f64>,
    /// 1σ on the fitted A1, √(C₉ₓ₉[6][6]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_a1_sigma: Option<f64>,
    /// 1σ on the fitted A2, √(C₉ₓ₉[7][7]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_a2_sigma: Option<f64>,
    /// 1σ on the fitted A3, √(C₉ₓ₉[8][8]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_a3_sigma: Option<f64>,

    // Populated only on `dt_recovery` rows: the fitted non-grav time
    // delay DT and its 1σ from the solved covariance's DT slot. `None`
    // (not 0/NaN) when the fit did not actually solve DT — a missing σ
    // reads loudly as "DT not recovered".
    /// Fitted non-grav time delay DT (days).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_dt: Option<f64>,
    /// 1σ on the fitted DT (days), √(C[dt_slot][dt_slot]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_dt_sigma: Option<f64>,

    // Populated only on `photometry_recovery` rows: the fitted H/G
    // parameters ± 1σ (from the 3×3 photometric covariance) plus the
    // admitted model. `None` when photometry did not run or fit.
    /// Fitted absolute magnitude H (mag).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_h: Option<f64>,
    /// 1σ on the fitted H (mag).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_h_sigma: Option<f64>,
    /// Fitted first slope parameter (G / G12 / G1 by model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_g1: Option<f64>,
    /// 1σ on the fitted first slope.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_g1_sigma: Option<f64>,
    /// Fitted second slope parameter (G2 for HG1G2; `None` otherwise).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_g2: Option<f64>,
    /// 1σ on the fitted second slope.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_g2_sigma: Option<f64>,
    /// Photometric model actually fitted (`honly`/`hg`/`hg12`/`hg1g2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_photometry_model: Option<String>,
    /// Reduced χ² of the photometric fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_photometry_reduced_chi2: Option<f64>,

    // Populated only on `thrust_recovery` rows: fitted thrust Δv per
    // segment (m/s, integration-frame components) ± 1σ. Empty when no
    // thrust was recovered. Scaffolded — no fixture emits these yet.
    /// Fitted thrust Δv per segment (m/s, integration-frame components).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub od_thrust_dv_m_per_s: Vec<[f64; 3]>,
    /// Per-component 1σ on the fitted thrust Δv (m/s), same layout as
    /// [`od_thrust_dv_m_per_s`](Self::od_thrust_dv_m_per_s).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub od_thrust_dv_sigma_m_per_s: Vec<[f64; 3]>,

    /// NAIF IDs of perturbers excluded from the force model during this
    /// OD fit. Populated for SB441-N16 self-perturbers (so the body's
    /// own gravity does not act on itself during integration). Empty
    /// for all other rows.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded_perturbers_naif: Vec<i32>,

    // ── Solve-for dispositions (0.10 engine line) ───────────────────
    //
    // What the fit *did* with each parameter axis, not what was asked of
    // it. Under `solve_for = Auto` the request and the outcome differ by
    // design, so a channel that recorded only its config could not tell a
    // fit that escalated to non-grav from one that did not.
    //
    // The distinction these carry is not cosmetic: an axis the fit
    // **considered** already has its uncertainty inside the delivered
    // covariance, while an axis held **fixed** contributed nothing. The
    // same covariance means different things under the two, so a σ
    // compared across channels is only comparable when the dispositions
    // match. Cross-channel disagreement here is a real finding even when
    // every number agrees.
    //
    // Each is `"fixed"`, `"solved"`, or `"considered"`; `None` on rows
    // from a channel that does not marshal dispositions, which reads as
    // "not reported" rather than as "fixed".
    /// Disposition of the Marsden A1/A2/A3 block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_disposition_marsden: Option<String>,
    /// Disposition of the non-grav time delay DT.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_disposition_dt: Option<String>,
    /// Disposition of the SRP AMRAT.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_disposition_amrat: Option<String>,
    /// Disposition of each **declared** thrust Δv segment, positional
    /// with the orbit's declared segments. Empty when the fit declared
    /// none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub od_disposition_thrust: Vec<String>,
    /// The solve-for parameter set the fit ran at, as the engine
    /// resolved it (`"state_only"` / `"state_and_nongrav"` / `"auto"` /
    /// `"explicit"`). Under `Auto` this is the width actually used, not
    /// the width requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_solve_for_used: Option<String>,

    /// Non-fatal conditions the fit reported about itself — chiefly
    /// supplied covariance it deliberately did not use.
    ///
    /// Carried as the engine's own strings rather than a count, because
    /// the content is what matters: a dropped prior cross term changes
    /// how the σ for that slot should be read. Empty on a fit that used
    /// everything it was given, which is the common case.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub od_warnings: Vec<String>,

    /// Width of the fitted joint covariance, i.e. the `6+P` of the
    /// \\((6+P) \times (6+P)\\) the fit delivered. `None` when the
    /// channel reported no joint; `6` for a state-only fit.
    ///
    /// The shape is validated, not the entries: this records that the
    /// joint crossed the boundary at the width the dispositions imply,
    /// which is the property that silently regresses when a marshaling
    /// layer drops a block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_joint_covariance_width: Option<u32>,

    /// The fit's own epoch (MJD TDB): where the posterior stands. Equal to
    /// the delivered orbit's epoch unless the date asked lay outside the
    /// data and the orbit is the engine's flight of the posterior to it
    /// ([`od_delivery`](Self::od_delivery) `"transported"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_fit_epoch_mjd_tdb: Option<f64>,
    /// How the orbit was delivered at the date asked: `"solved"` (the fit
    /// solved there) or `"transported"` (the engine flew the posterior
    /// there). `None` when the channel did not report it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_delivery: Option<String>,
    /// The method tag of a transported delivery's row
    /// (`first_order`, `second_order`, `sigma_point`, `monte_carlo`,
    /// `gaussian_mixture`), as the engine resolved it. `None` on a solved
    /// delivery.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_transport_method: Option<String>,
    /// Why an `auto` transport carries the method it does: the engine's
    /// own statement of the row verdict, the destruction probability or the
    /// component verdict that climbed it. `None` under an explicit method and on a
    /// solved delivery.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_transport_auto_basis: Option<String>,
    /// The body each published possible destruction belongs to (the
    /// engine's origin name), parallel to
    /// [`od_destruction_epochs_mjd_tdb`](Self::od_destruction_epochs_mjd_tdb) and
    /// [`od_destruction_probabilities`](Self::od_destruction_probabilities).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub od_destruction_bodies: Vec<String>,
    /// The epoch (MJD TDB) of each published possible destruction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub od_destruction_epochs_mjd_tdb: Vec<f64>,
    /// The destruction probability of the posterior (the probability
    /// that the object was destroyed, below the loss surface, at the encounter)
    /// at each published encounter, as villeneuve states it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub od_destruction_probabilities: Vec<f64>,
    /// The bound beside each [`od_destruction_probabilities`](Self::od_destruction_probabilities)
    /// entry, parallel to it: the destruction probability over every perigee
    /// of a capture, on which the engine decides. The estimate counts each
    /// capture once by its largest perigee probability; the two are equal past no
    /// capture. Empty on a file written before the bound existed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub od_destruction_probabilities_upper: Vec<f64>,
    /// First moment of the delivered row less its nominal (the state
    /// part), when the delivered row is a sampled one whose mean is not
    /// its nominal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_covariance_mean_offset: Option<[f64; 6]>,

    /// The residual half of the fit verdict
    /// (`AcceptabilityReport::residuals_acceptable`):
    /// [`od_fit_acceptable`](Self::od_fit_acceptable) is this AND
    /// [`od_kept_coverage_ok`](Self::od_kept_coverage_ok).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_residuals_acceptable: Option<bool>,
    /// Whether the rows the fit kept represent enough of the arc
    /// (`AcceptabilityReport::kept_coverage_ok`): `false` when a whole
    /// stretch of the arc was abandoned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_kept_coverage_ok: Option<bool>,
    /// The fraction of the arc the kept rows represent
    /// (`AcceptabilityReport::kept_coverage_value`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_kept_coverage_value: Option<f64>,
    /// The threshold the coverage is judged against
    /// (`AcceptabilityReport::kept_coverage_threshold`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_kept_coverage_threshold: Option<f64>,
    /// What the captured-object selection tried and delivered
    /// (`ODResult::non_grav_selection`), as one statement: the capture
    /// check's verdict, the model delivered and each candidate's outcome.
    /// `None` when the fit ran no selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_non_grav_selection: Option<String>,
    /// \\(C_R A/m\\) of a delivered radial fit (`ODResult::cr_area_to_mass`),
    /// m^2/kg: the product of the radiation-pressure coefficient and the
    /// area-to-mass ratio, not the area-to-mass ratio. `None` when the fit
    /// delivered no radial solution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_cr_area_to_mass: Option<f64>,
    /// One standard deviation of
    /// [`od_cr_area_to_mass`](Self::od_cr_area_to_mass), m^2/kg.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_cr_area_to_mass_sigma: Option<f64>,

    // ── Test-configuration axis ─────────────────────────────────────
    /// The uncertainty method **requested** for this row. One of the
    /// [`uncertainty_modes`] tags — the seven-way method axis the plan carries
    /// (`none`, `first_order`, `second_order`, `auto`,
    /// `sigma_point`, `monte_carlo`,
    /// `gaussian_mixture`). Set on every propagation and ephemeris
    /// row, on the method-tagged OD fit rows
    /// ([`test_types::ORBIT_DETERMINATION`]), and on the post-fit transport
    /// rows ([`test_types::ORBIT_DETERMINATION_TRANSPORT`]) — the OD fit method
    /// and the method its post-fit covariance is transported under,
    /// respectively. `None` only on the one legacy untagged OD fit row the plan
    /// keeps per object for byte-identity with the pinned consumer. What
    /// actually ran is [`resolved_method`](Self::resolved_method).
    ///
    /// **OD fit row outcome under a method.** The engine's `ODConfig` carries an
    /// `uncertainty_method`, and the fit is first-order by construction, so each
    /// channel runs the fit under the tag's method with a config that differs
    /// from the legacy fit's by that field alone (config parity) and records:
    /// - `first_order` / `auto` → the delivered fit, with
    ///   [`resolved_method`](Self::resolved_method) (the resolved kind composed
    ///   with the row's arm — `auto` resolves to first order today),
    ///   [`cov_kind`](Self::cov_kind), [`cov_joint_width`](Self::cov_joint_width)
    ///   and [`cov_tri`](Self::cov_tri) off the fitted joint, and
    ///   [`orbit_delivered`](Self::orbit_delivered) `= true`;
    /// - `none` → the same first-order fit published covariance-free (the
    ///   per-method joint fields stay `None`), mirroring a `none` propagation
    ///   row;
    /// - `second_order` / `sigma_point` / `monte_carlo` / `gaussian_mixture` →
    ///   [`orbit_delivered`](Self::orbit_delivered) `= false` with the engine's
    ///   refusal text by name in [`orbit_status`](Self::orbit_status) and the
    ///   method named in `notes` — the fit is refused rather than silently
    ///   downgraded to a first-order posterior under the method's name.
    ///
    /// The `first_order` fit is bit-identical to the legacy untagged fit (same
    /// config, default method); the legacy untagged row keeps its meaning and
    /// the report labels it legacy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub propagation_uncertainty: Option<String>,

    // ── Input covariance (what an uncertainty row starts from) ──────
    //
    /// Where this row's INPUT covariance came from: `sbdb:<orbit_id>` (the
    /// object's own JPL SBDB covariance, orbit id from the pinned snapshot's
    /// record) on every propagation and ephemeris row that runs an uncertainty
    /// method, `none` on a `none` row (nothing attached). Nothing else is a
    /// valid value: the suite never makes a covariance up
    /// ([`input_cov_source`](crate::schema::input_cov_source)). `ci-check` fails
    /// an uncertainty row whose source is missing, synthetic, or not the
    /// snapshot's orbit id, and the cross-channel compare fails a pair whose
    /// two sources differ. `None` on OD rows (their covariance is the fit's own)
    /// and on rows of an older run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_cov_source: Option<String>,
    /// The seed itself, so a replay channel starts from the same bits the rust
    /// channel did: the SBDB solution's covariance and the state it belongs to.
    /// Present exactly when [`input_cov_source`](Self::input_cov_source) is
    /// `sbdb:<orbit_id>`. See [`InputCovariance`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_cov: Option<InputCovariance>,

    // ── Per-method uncertainty output (0.10 engine line) ────────────
    //
    // The widened method axis (every object swept under every engine
    // uncertainty method) delivers more than a single 6×6: a packed joint
    // whose `kind` tags how it was computed, a per-orbit delivery outcome,
    // and — for a Gaussian mixture — the component tallies. Every field is
    // `Option` and omitted when `None`, so a first-order / f64 row serializes
    // exactly its pre-0.10 bytes. `None` at plan time (the plan is the
    // request; these are what a channel fills in).
    //
    /// What method actually ran. Equal to
    /// [`propagation_uncertainty`](Self::propagation_uncertainty) for every
    /// explicit method — the no-silent-substitution invariant — while under
    /// [`uncertainty_modes::AUTO`] it is the rung the engine resolved to at
    /// this epoch. `None` on rows that carry no method and at plan time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_method: Option<String>,
    /// Packed-joint `kind` discriminant, travelling with the covariance so
    /// the report never shows a covariance without its method
    /// (`linear` = 1, `second_order` = 2, `mixture` = 3, …; the engine owns
    /// the mapping).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_kind: Option<u8>,
    /// Packed-joint width \\(N\\) = state width + present parameters. The 6×6
    /// moment view stays in [`emp_pos_cov_au2`](Self::emp_pos_cov_au2); this
    /// records the joint the engine actually delivered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_joint_width: Option<u32>,
    /// Packed lower triangle of the joint covariance — \\(N(N+1)/2\\) doubles
    /// in lower-triangular order, the full-precision carrier behind the
    /// collapsed moment views.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_tri: Option<Vec<f64>>,
    /// Whether the engine delivered an orbit for this row. The sole delivery
    /// discriminator is the per-orbit outcome channel, never a state count,
    /// so a withheld or failed orbit stays one row with a status rather than
    /// a dropped row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbit_delivered: Option<bool>,
    /// The per-orbit outcome as a string: `delivered`, `failed:<variant>`, or
    /// `cov_withheld:covariance_absent` — one vocabulary for every channel,
    /// [`orbit_status`](crate::schema::orbit_status). Keeps a refusal visible by name instead of
    /// collapsing into a blank cell. On an OD fit row refused for its
    /// uncertainty method (`second_order` / `sigma_point` / `monte_carlo` /
    /// `gaussian_mixture`) it carries the engine's refusal text verbatim, which
    /// names the method, with [`orbit_delivered`](Self::orbit_delivered)
    /// `= false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbit_status: Option<String>,
    /// Retained mixture component count (`gaussian_mixture` rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mix_n_components_total: Option<u32>,
    /// Surviving mixture mass; \\(< 1\\) when components were dropped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mix_weight_delivered: Option<f64>,
    /// Mixture components that failed outright.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mix_n_failed: Option<u32>,
    /// Mixture components left unresolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mix_n_unresolved: Option<u32>,
    /// Mixture components the engine refused on curvature grounds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mix_n_curvature_refused: Option<u32>,
    /// Mixture components the engine refused to linearize on the sky.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mix_n_sky_linearization_refused: Option<u32>,
    /// The weight of every member that flew and resolved its encounter,
    /// the zone-missed ones included (the denominator of a target-plane
    /// mixture's impact probability).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mix_weight_flown: Option<f64>,
    /// Members that never reached the close-approach zone the split was
    /// taken at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mix_n_zone_missed: Option<u32>,
    /// The retained split depth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mix_retained_depth: Option<u8>,
    /// The value the splitter acted on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mix_split_criterion: Option<f64>,

    // ── Destruction probability (propagation rows) ─────────────────
    /// The best estimate of the destruction probability of the delivered
    /// row (the probability that the object was destroyed, its uncertainty
    /// below the loss surface, at the encounter named by the largest bound
    /// on the row; each capture counted once by its largest perigee
    /// probability). Every statement the engine made rides `notes`; this and the
    /// fields below carry the one with the largest bound. `None` when the
    /// engine stated no destruction probability for the row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destruction_probability: Option<f64>,
    /// The bound beside
    /// [`destruction_probability`](Self::destruction_probability): the
    /// destruction probability over every perigee of a capture, on which the
    /// engine decides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destruction_probability_upper: Option<f64>,
    /// The onset (MJD TDB) of the rows the statement qualifies: the first
    /// perigee of a capture at which the bound is too large, which can
    /// precede the perigee the statement names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destruction_onset_mjd_tdb: Option<f64>,
    /// How many perigees of the capture the statement counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destruction_n_perigees: Option<u32>,
    /// `Some(true)` when the engine could not measure the destruction
    /// probability at a perigee of a captured object (the method has no disc
    /// there): the row's destruction probability is unknown, never zero. Rides
    /// beside the numbers above, which a measured statement on the same row may fill.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destruction_probability_not_measured: Option<bool>,

    // ── External-reference comparisons ──────────────────────────────
    /// |ASSIST − Horizons| in km. ASSIST is an independent N-body
    /// propagator (Holman et al. 2023, REBOUND + IAS15 + DE441 +
    /// SB441-N16). Populated by `merge-external` from the ASSIST
    /// runner's output.
    pub assist_vs_horizons_km: Option<f64>,
    /// |empyrean − ASSIST| in km.
    pub emp_vs_assist_km: Option<f64>,
    /// ASSIST wall-clock per row (ms) — integrate call only, forces built
    /// outside the timer (the like-for-like partner of the detection-off,
    /// prebuilt-system empyrean arms).
    pub assist_time_ms: Option<f64>,
    /// ASSIST whole-call wall-clock per row (ms): the [`assist_time_ms`]
    /// boundary plus the per-row setup that timer excludes (Simulation
    /// creation, `assist.Extras` binding, adding the particle) — everything
    /// from the start of the row through the end of `sim.integrate`. The
    /// ephemeris object stays outside both timers, matching empyrean's
    /// context. Gives `none_detection_on` (whole `propagate()` call) a
    /// symmetric partner. Populated by `merge-external`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assist_call_time_ms: Option<f64>,
    /// ASSIST's variational-particle 6×6 STM \\(\Phi(t, t_0)\\), folded by
    /// `merge-external` from the ASSIST channel onto the matching
    /// `first_order_detection_on` row (keyed on object + dt + uncertainty). Same
    /// row-major layout, `[x, y, z, vx, vy, vz]` AU / AU-day ordering, and ICRF /
    /// SSB frame as [`emp_stm`](Self::emp_stm), so the two are compared
    /// element-for-element. ASSIST integrates six REBOUND first-order variational
    /// particles seeded with unit state perturbations (Holman et al. 2023). The
    /// shadows see gravity only — ASSIST's non-grav `additional_forces` is not
    /// applied to them — so for an active body (a1/a2/a3 ≠ 0) this is a
    /// gravity-only approximation of Empyrean's full-Jacobian STM. This ASSIST
    /// run uses REBOUND's library-default IAS15 truncation tolerance (1e-9).
    /// `None` when no ASSIST STM row matched.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assist_stm: Option<[[f64; 6]; 6]>,
    /// Reference 6×6 STM from an ASSIST **single-particle** central finite
    /// difference — propagate the nominal state, then re-propagate with each of
    /// the six state components perturbed by ±δ, and form
    /// \\(\Phi_{ij} \approx [x_i(x_0+\delta e_j) - x_i(x_0-\delta e_j)]/2\delta\\).
    /// This is the method-independent ground truth for the STM: it uses only the
    /// forward propagator, no variational machinery, so it validates both
    /// Empyrean's [`emp_stm`](Self::emp_stm) and ASSIST's variational
    /// [`assist_stm`](Self::assist_stm). Same row-major layout / units / frame as
    /// `emp_stm`. Its own numerical floor (step-size convergence at δ vs δ/10) is
    /// ~1e-8. Folded by `merge-external --core-fd-stm` onto the representative
    /// subset only; `None` elsewhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fd_stm: Option<[[f64; 6]; 6]>,
    /// ASSIST's variational-particle 6×6 STM computed with the runner's variational
    /// path corrected (`add_variation(order=1, testparticle=0)` plus zero-padded
    /// `particle_params` for the shadow particles). Distinct from
    /// [`assist_stm`](Self::assist_stm), which was produced by the pre-fix runner
    /// (the degenerate free-particle matrix). Compared against
    /// [`fd_stm`](Self::fd_stm) it agrees to the finite-difference floor in every
    /// regime. Folded on the same representative subset; `None` elsewhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub var_stm_fixed: Option<[[f64; 6]; 6]>,
    /// `empyrean_time_ms / assist_time_ms`.
    pub speed_ratio: Option<f64>,
    /// find_orb post-fit residual RMS (arcsec). find_orb is an
    /// independent OD package (Bill Gray / Project Pluto).
    pub findorb_rms_residual: Option<f64>,
    /// find_orb observation count after rejection.
    pub findorb_n_obs_used: Option<u32>,
    /// find_orb observation count rejected.
    pub findorb_n_obs_rejected: Option<u32>,
    // find_orb propagation + ephemeris reference: the plan's initial conditions
    // propagated by find_orb with no fit (`fo -v`), as every other tool's.
    /// |find_orb − Horizons| in km. Propagation rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findorb_vs_horizons_km: Option<f64>,
    /// |empyrean − find_orb| in km. Propagation rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emp_vs_findorb_km: Option<f64>,
    /// find_orb angular separation vs Horizons (arcsec). Ephemeris rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findorb_separation_arcsec: Option<f64>,
    /// find_orb dRA·cos(δ) vs Horizons (arcsec). Ephemeris rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findorb_d_ra_arcsec: Option<f64>,
    /// find_orb dDec vs Horizons (arcsec). Ephemeris rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findorb_d_dec_arcsec: Option<f64>,
    /// find_orb range diff vs Horizons (km). Ephemeris rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findorb_d_rho_km: Option<f64>,
    /// find_orb wall clock (ms): one `fo` process, start-up included, per fit and per
    /// propagation or ephemeris row (it has no library interface).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findorb_time_ms: Option<f64>,
    /// kete wall clock per row (ms). In-process (Rust core).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_time_ms: Option<f64>,
    /// jorbit wall clock per row (ms). In-process but JAX: dominated by a
    /// ~1 s per-call JIT/dispatch floor in this per-row replay harness.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jorbit_time_ms: Option<f64>,

    // ── OpenOrb (oorb) external reference ───────────────────────────
    // Propagation + ephemeris reference. Independent Fortran
    // implementation (Granvik et al. — University of Helsinki).
    // Populated by `merge-external` from the OpenOrb runner's output.
    /// |OpenOrb − Horizons| in km (propagation rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oorb_vs_horizons_km: Option<f64>,
    /// |empyrean − OpenOrb| in km (propagation rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emp_vs_oorb_km: Option<f64>,
    /// OpenOrb wall-clock per row (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oorb_time_ms: Option<f64>,
    /// OpenOrb angular separation vs Horizons (ephemeris rows, arcsec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oorb_separation_arcsec: Option<f64>,
    /// OpenOrb dRA·cos(Dec) vs Horizons (ephemeris rows, arcsec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oorb_d_ra_arcsec: Option<f64>,
    /// OpenOrb dDec vs Horizons (ephemeris rows, arcsec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oorb_d_dec_arcsec: Option<f64>,
    /// OpenOrb d|range| vs Horizons (ephemeris rows, km).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oorb_d_rho_km: Option<f64>,

    // ── OrbFit external reference ───────────────────────────────────
    // OD reference. Canonical implementation of CMC2003 χ²-with-
    // hysteresis rejection (OrbFit Consortium, University of Pisa /
    // IAU Minor Planet Center; Federica Spoto et al.). Populated by
    // `merge-external` from the OrbFit runner's output.
    /// OrbFit post-fit weighted RMS (arcsec). Read from the `.rwo`
    /// header's `RMSast` field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_rms_arcsec: Option<f64>,
    /// OrbFit observation count after rejection (SEL=1 in `.rwo`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_n_obs_used: Option<u32>,
    /// OrbFit observation count rejected (SEL=0 in `.rwo`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_n_obs_rejected: Option<u32>,
    /// OrbFit wall-clock per row (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_time_ms: Option<f64>,
    /// OrbFit per-object failure message (e.g. neofit2.x encounter-
    /// propagation overflow on an impact-terminated arc). Distinguishes
    /// "attempted and failed" from "never attempted" (both leave the
    /// numeric fields `None`); a failed fit must stay visible in the
    /// merged report, never collapse into a blank.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_error: Option<String>,
    /// What kind of failure [`orbfit_error`](Self::orbfit_error) is, when the runner names
    /// one: `no_start` (the harness drew no usable start, so OrbFit was never run, and the arc
    /// is not attempted). Absent on every other failure, a fit that ran, and on data from
    /// before the runner wrote it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_error_kind: Option<String>,

    // ── layup external reference ────────────────────────────────────
    // OD reference. Independent orbit fitter (Smithsonian / CfA; Matthew
    // Holman et al.), MIT-licensed, ASSIST-backed (DE441 + SB441-N16 —
    // the same dynamical model the ASSIST propagation channel uses).
    // Populated by `merge-external` from the layup runner's output.
    //
    // layup reports a χ² (`csq`) and its degrees of freedom (`ndof`),
    // NOT an arcsec post-fit residual RMS, so — unlike
    // `findorb_rms_residual` / `orbfit_rms_arcsec` — the OD-quality
    // quantities to fold are χ² and reduced χ² (≈1 for a good fit).
    // Fabricating an arcsec RMS from χ² would require the per-observation
    // weights layup does not emit, so none is reported here. Note `csq`
    // depends on each tool's observation weighting / debiasing / error
    // model, so it is not strictly apples-to-apples with `od_chi2`;
    // reduced χ² (≈1) is the more tool-agnostic comparison.
    /// layup post-fit χ² (`csq` from the orbitfit output). Compare to
    /// empyrean's `od_chi2`, modulo each tool's weighting/error model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_chi2: Option<f64>,
    /// layup reduced χ² (`csq / ndof`). Compare to `od_reduced_chi2`;
    /// ≈1 for a statistically consistent fit, and the most tool-agnostic
    /// of the OD-quality metrics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_reduced_chi2: Option<f64>,
    /// layup fittable-observation count (`nobs_fit`). Comparable to
    /// `n_obs_used`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_n_obs_used: Option<u32>,
    /// Whether layup's fit was well-conditioned and converged
    /// (`flag == 0` in the orbitfit output). Comparable to `od_converged`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_converged: Option<bool>,
    /// layup's raw `flag` for the fit (0 converged; see `layup_flag_name`). The
    /// whole-arc `layup_chi2` is meaningful only for the flags that say a fit of the
    /// arc converged (0, 2, 6, 9); for any other flag it is a failed candidate's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_flag: Option<i32>,
    /// layup's own constant name for `layup_flag` (`FLAG_NO_ROOT_CONVERGED`), looked
    /// up in the installed package by the runner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_flag_name: Option<String>,
    /// One line on what `layup_flag` means, from layup's source comments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_flag_meaning: Option<String>,
    /// layup wall-clock per fit (ms). This is cold-subprocess time (one
    /// `layup-orbitfit` process per object), so it is dominated by layup's
    /// per-process startup — import/JIT/SPICE-kernel/ASSIST init — not the
    /// fit kernel. NOT comparable to `emp_time_ms` (warm, in-process); see
    /// the runner's design note. Not folded into a `speed_ratio` for that
    /// reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_time_ms: Option<f64>,

    // ── adam-core external reference ────────────────────────────────
    // Propagation + ephemeris + OD reference. The released adam-core 0.8.0 run
    // through its public Rust crates: adam_core for OD, observers, SPICE and
    // time, adam_assist 0.7.0 for ASSIST propagation, every file from the
    // `adam-core-rust/` folder of the third-party tool set. Populated by
    // `merge-external` from runners/adam-core-rust. The field names keep the
    // `adam_core_rust_` prefix: published result files carry it.
    /// adam-core propagated position vs JPL Horizons (km).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_vs_horizons_km: Option<f64>,
    /// adam-core ephemeris angular separation from Horizons (arcsec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_separation_arcsec: Option<f64>,
    /// adam-core ephemeris RA offset from Horizons, cos(dec) applied (arcsec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_d_ra_arcsec: Option<f64>,
    /// adam-core ephemeris Dec offset from Horizons (arcsec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_d_dec_arcsec: Option<f64>,
    /// adam-core ephemeris range offset from Horizons (km).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_d_rho_km: Option<f64>,
    /// adam-core wall clock per row (ms): per call for
    /// propagation/ephemeris, per `run_od` for OD.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_time_ms: Option<f64>,
    /// adam-core post-fit chi-square (CORE_OD_V1, after the suite's sigma fill).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_chi2: Option<f64>,
    /// adam-core reduced chi-square.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_reduced_chi2: Option<f64>,
    /// adam-core observations used by the fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_n_obs_used: Option<u32>,
    /// adam-core observations rejected by its cmc2003 outlier stage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_n_obs_rejected: Option<u32>,
    /// Whether adam-core's refinement converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_converged: Option<bool>,
    /// Observations counted per sigma source on an OD row, as for `adam_core_rust_sigma_source`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_sigma_source: Option<std::collections::BTreeMap<String, serde_json::Value>>,

    // ── tool versions and settings (every external tool) ────────────
    // Tool id -> version string, and tool id -> {setting -> value}, folded by
    // `merge-external` from each runner's own record. Values are exactly what the
    // runner recorded; a setting the run did not record is absent, and the report
    // shows that as "not recorded".
    /// Tool id -> the version the runner recorded for that tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_versions: Option<std::collections::BTreeMap<String, String>>,
    /// Tool id -> the runner's own provenance stamps for this row (`timestamp`, `source_version`),
    /// carried under the tool's name rather than exempted: a runner-owned value is the tool's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_run:
        Option<std::collections::BTreeMap<String, std::collections::BTreeMap<String, String>>>,
    /// Tool id -> its recorded settings (name -> value, all strings).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_settings:
        Option<std::collections::BTreeMap<String, std::collections::BTreeMap<String, String>>>,
    /// Tool id -> the named reason that tool produced no result for this row (a
    /// self-perturber its force model cannot leave out, a refused or failed fit,
    /// an unsupported term), in the tool runner's own words, folded from the
    /// runner's `<prefix>_unsupported`. A row a tool did not run stays visible with
    /// its reason; it never collapses into a blank.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_unsupported: Option<std::collections::BTreeMap<String, String>>,

    // ── GRSS external reference ─────────────────────────────────────
    // Propagation + ephemeris + OD reference. GRSS — the Gauss-Radau
    // Small-body Simulator (Makadia et al.; github.com/rahil-makadia/grss)
    // — is an independent C++ propagation/OD core with a Python interface,
    // run in its own venv and never linked into empyrean. It is the widest
    // external reference in the suite: the only one that covers all three
    // axes AND, with find_orb, one of only two that ingests radar
    // astrometry. Populated by `merge-external` from the GRSS runner's
    // output (`--grss`, plus `--grss-radar` for its radar pass).
    /// |GRSS − Horizons| in km (propagation rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_vs_horizons_km: Option<f64>,
    /// |empyrean − GRSS| in km (propagation rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emp_vs_grss_km: Option<f64>,
    /// GRSS wall-clock per row (ms). In-process (C++ core behind pybind11),
    /// so comparable to `kete_time_ms` in kind; on OD rows it is the whole
    /// least-squares fit and NOT comparable to a per-row propagation time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_time_ms: Option<f64>,
    /// GRSS angular separation vs Horizons (ephemeris rows, arcsec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_separation_arcsec: Option<f64>,
    /// GRSS dRA·cos(Dec) vs Horizons (ephemeris rows, arcsec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_d_ra_arcsec: Option<f64>,
    /// GRSS dDec vs Horizons (ephemeris rows, arcsec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_d_dec_arcsec: Option<f64>,
    /// GRSS d|range| vs Horizons (ephemeris rows, km).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_d_rho_km: Option<f64>,
    /// GRSS combined post-fit RA·cosδ + Dec residual RMS (arcsec) — the
    /// find_orb / OrbFit convention, directly comparable to
    /// `od_rms_combined_arcsec` and `findorb_rms_residual`. NOT GRSS's own
    /// `unweighted_rms`, which mixes arcsec with µs and Hz whenever radar
    /// is in the fit and is therefore not an angular RMS at all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_rms_arcsec: Option<f64>,
    /// GRSS post-fit χ². Same caveat as `layup_chi2`: χ² depends on each
    /// tool's weighting / debiasing / error model, so reduced χ² is the
    /// more tool-agnostic comparison.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_chi2: Option<f64>,
    /// GRSS reduced χ² (`χ² / (n_measurements − n_fit)`). Compare to
    /// `od_reduced_chi2` / `layup_reduced_chi2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_reduced_chi2: Option<f64>,
    /// Whether GRSS's least-squares reached its convergence test.
    /// Comparable to `od_converged` / `layup_converged`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_converged: Option<bool>,
    /// GRSS accepted optical observation count. Comparable to
    /// `n_obs_used` / `findorb_n_obs_used`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_n_obs_used: Option<u32>,
    /// GRSS rejected optical observation count (auto + forced).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_n_obs_rejected: Option<u32>,
    /// Observations GRSS could not ingest at all, excluded before the fit —
    /// a star catalog outside its ADES table, or an off-Earth observation
    /// whose observer position the fixture does not carry. Distinct from
    /// `grss_n_obs_rejected`, which is an outlier decision GRSS made from
    /// the residuals: this count is astrometry GRSS never saw, and it is
    /// reported so a GRSS fit over fewer observations than empyrean's or
    /// find_orb's cannot read as a cleaner fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_n_obs_unsupported: Option<u32>,
    /// GRSS post-fit radar **delay** residual RMS (µs). New axis: no other
    /// channel in the suite reports a radar residual.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_rms_delay_us: Option<f64>,
    /// GRSS post-fit radar **Doppler** residual RMS (Hz).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_rms_doppler_hz: Option<f64>,
    /// GRSS accepted radar delay (range) measurements. Pairs directly with
    /// JPL's own [`ref_od_n_del_obs_used`](Self::ref_od_n_del_obs_used).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_n_delay_used: Option<u32>,
    /// GRSS accepted radar Doppler (range-rate) measurements. Pairs with
    /// JPL's [`ref_od_n_dop_obs_used`](Self::ref_od_n_dop_obs_used).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_n_doppler_used: Option<u32>,
    /// 1σ position uncertainty from GRSS's fitted 6×6 covariance (km),
    /// √(tr C_pos). The optical-vs-optical+radar ratio is the radar
    /// tightening for that object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_sigma_pos_km: Option<f64>,
    /// A known, quantified difference between GRSS's force model and the
    /// plan's, on a row that DID produce a valid GRSS measurement. Distinct
    /// from [`grss_error`](Self::grss_error), which means the row produced
    /// nothing: conflating the two would either hide a real number or invent a
    /// failure. Today it carries the Marsden non-grav time delay `DT` — GRSS's
    /// `NongravParameters` has no DT term, so the plan's `ic_non_grav_dt`
    /// cannot be applied and the five objects that carry one (67P,
    /// 103P/Hartley 2, 46P/Wirtanen, 2I/Borisov, 3I/ATLAS) are compared under a
    /// different force model — and, on radar OD rows, the surface-bounce
    /// (`com=0`) records fitted at `radius=0` because the plan carries no body
    /// radius.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_model_note: Option<String>,
    /// The start GRSS's fit was given: GRSS cannot start from observations alone, so it is
    /// started from an IOD-sized random offset of JPL's orbit (seed, draw index, achieved offsets;
    /// [`crate::od_start`]). `None` on a row that is not an orbit-determination fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_od_start: Option<crate::od_start::OdStartUsed>,
    /// GRSS per-row failure message. Distinguishes "attempted and failed"
    /// from "never attempted" (both leave the numeric fields `None`), for
    /// the same reason [`orbfit_error`](Self::orbfit_error) exists: a fit
    /// that ran and did not converge must stay visible in the merged
    /// report, never collapse into a blank.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_error: Option<String>,
    /// What kind of failure `grss_error` is, on an orbit-determination fit: `no_start`
    /// (the harness drew no start for the object), `no_input` (a plan row, fixture or
    /// sidecar record the fit needs is missing), `crashed` (the fit process died on a signal
    /// or exited with no result), `timeout`, `exception` (the fit raised) or `not_converged`.
    /// Absent on data from before the runner wrote it: such an error is shown under its own
    /// first line, never relabelled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_error_kind: Option<String>,
    /// Whether GRSS's fit was told no A term, so it is gravity-only (OD rows; absent on
    /// data from before the runner wrote the model, which is not read as gravity-only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_od_nongrav_gravity_only: Option<bool>,
    /// The A1, A2, A3 (au/day squared) GRSS's fit ended with: the fitted value of an
    /// estimated term, 0.0 for a held one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_od_nongrav_a: Option<[f64; 3]>,
    /// The g(r) constants `(alpha, r0, m, n, k)` of GRSS's fitted model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_od_nongrav_g: Option<[f64; 5]>,
    /// Whether GRSS's fit modelled the non-gravitational delay DT: false (GRSS has no
    /// delay term).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_od_nongrav_dt_modelled: Option<bool>,

    // ── runner fields the merge used to drop ─────────────────────────
    // Every field below is one a runner wrote and `merge-external` once discarded
    // (kete's and jorbit's accuracy, every tool's fitted orbit, the arms' failure
    // reasons). `merge-external` now fails on any runner field no merge reads, so
    // a new runner field needs its schema field here first. Runner key -> schema
    // field is the same name, except find_orb's `fo_` prefix (`findorb_`) and
    // ASSIST's unprefixed keys (`assist_`).

    // adam-core
    /// adam-core propagated position at `t_mjd_tdb` (au), ICRF
    /// equatorial, SSB-centred (propagation rows). `adam_core_rust_vs_horizons_km`
    /// is its distance to `ref_pos_au`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_pos_au: Option<[f64; 3]>,
    /// adam-core's own label for the force model it ran, on every row it
    /// ran (e.g. `planets+SB441-n16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_force_model: Option<String>,
    /// adam-core propagator label with its integrator settings, as the
    /// runner recorded it (e.g. `adam_assist 0.7.0 (eps=1e-06, adaptive_mode=1)`).
    /// Written on OD rows only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_propagator: Option<String>,
    /// Observations parsed from the arc's ADES PSV by adam-core's Rust reader (OD
    /// rows), before any are dropped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_n_obs_parsed: Option<u32>,
    /// adam-core OD profile name (e.g. `CORE_OD_V1`); OD rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_profile: Option<String>,
    /// Name of the shared public sigma-fill model that supplied missing per-
    /// observation sigmas (`Veres2017SigmaFill`); the counts are in
    /// `adam_core_rust_sigma_source`. OD rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_sigma_fill: Option<String>,
    /// Observations at space-based stations dropped before the fit, counted and
    /// never silent; OD rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_n_obs_dropped_spacebased: Option<u32>,
    /// MPC codes of the space-based stations whose observations were dropped; OD
    /// rows where any were.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_dropped_stations: Option<Vec<String>>,
    /// The fit's `status_code` as adam-core reports it, kept as the string the
    /// runner wrote; OD rows where a fit ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_status_code: Option<String>,
    /// Iterations the fit ran; OD rows where a fit ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_iterations: Option<u32>,
    /// Length of the fitted observation arc (days); OD rows where a fit ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_arc_length_days: Option<f64>,
    /// Fitted state `[x, y, z, vx, vy, vz]` at `adam_core_rust_epoch_mjd_tdb`:
    /// barycentric (SSB) Cartesian, ICRF equatorial, au and au/day.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_state_bcart_eq: Option<[f64; 6]>,
    /// Epoch of the fitted state, MJD TDB (the fit's epoch converted through adam-
    /// core's own time scales).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_epoch_mjd_tdb: Option<f64>,
    /// 6x6 covariance of the fitted state, in the same frame and units as
    /// `adam_core_rust_state_bcart_eq` (au and au/day).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_cov: Option<[[f64; 6]; 6]>,
    /// The object's OD run hit the runner's wall-clock cap and was stopped; the row
    /// names the cap in `tool_unsupported`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_timed_out: Option<bool>,
    /// Wall clock of the whole per-object OD run (s): process start, data loading
    /// and the fit. `adam_core_rust_time_ms` is the `run_od` call alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam_core_rust_wall_s: Option<f64>,

    // ASSIST standalone arm rows
    /// Marsden A1 the arm propagated with (au/day^2; 0 when the object carries
    /// none), from the plan's `ic_a1`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assist_a1: Option<f64>,
    /// Marsden A2 the arm propagated with (au/day^2; 0 when none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assist_a2: Option<f64>,
    /// Marsden A3 the arm propagated with (au/day^2; 0 when none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assist_a3: Option<f64>,
    /// Whether the object carries a non-gravitational acceleration the arm applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assist_has_nongrav: Option<bool>,
    /// The Horizons position the arm's `assist_vs_horizons_km` is measured against
    /// (au, ICRF, SSB-centred), as the runner looked it up.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assist_horizons_pos_au: Option<[f64; 3]>,
    /// The ASSIST configuration the arm ran (e.g. `assist_default`); the six arms
    /// are three configurations by variational off/on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assist_config: Option<String>,
    /// REBOUND version the arm ran under.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assist_rebound_version: Option<String>,
    /// `FAIL` on an arm row the runner stopped at its wall-clock cap; absent on a
    /// row that ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assist_status: Option<String>,
    /// Why an arm row failed (`walltime_cap_exceeded`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assist_fail_reason: Option<String>,
    /// Seconds the failed arm ran before it was stopped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assist_fail_elapsed_s: Option<f64>,
    /// The wall-clock cap (s) the failed arm hit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assist_fail_cap_s: Option<f64>,

    // find_orb OD fit
    /// find_orb's own orbital-element report for the fit, as it writes it:
    /// heliocentric, ecliptic J2000, epoch and elements with their sigmas,
    /// `rms_residual`, `weighted_rms_residual`, `n_resids`, H, G, MOIDs. Passed
    /// through unconverted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findorb_elements: Option<std::collections::BTreeMap<String, serde_json::Value>>,
    /// Fitted state `[x, y, z, vx, vy, vz]` as find_orb's `covar.json` writes it:
    /// heliocentric, ecliptic J2000, au and au/day, at `findorb_epoch_jd_tt`. Not
    /// rotated or re-centred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findorb_state_vector: Option<[f64; 6]>,
    /// find_orb's 6x6 covariance (`covar.json` `covar`), passed through unconverted
    /// with the state vector's frame and units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findorb_covariance_6x6: Option<[[f64; 6]; 6]>,
    /// Epoch of the fitted state, JD TT as find_orb writes it (six decimals, about
    /// 0.09 s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findorb_epoch_jd_tt: Option<f64>,
    /// Observations find_orb listed in its residual table, used or not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findorb_n_obs_total: Option<u32>,
    /// find_orb's weighted RMS residual (dimensionless, in units of the
    /// observations' sigmas); `findorb_rms_residual` is the unweighted one in
    /// arcsec.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findorb_weighted_rms_residual: Option<f64>,
    /// Why find_orb produced no solution for the row; absent on a row that fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findorb_error: Option<String>,

    // GRSS
    /// GRSS position (au, ICRF, SSB-centred): at `t_mjd_tdb` on propagation rows,
    /// the fitted state at `grss_epoch_mjd_tdb` on OD rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_pos_au: Option<[f64; 3]>,
    /// GRSS velocity (au/day), same frame, epoch and rows as `grss_pos_au`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_vel_au_d: Option<[f64; 3]>,
    /// Epoch of GRSS's fitted state, MJD TDB (OD rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_epoch_mjd_tdb: Option<f64>,
    /// Least-squares iterations GRSS ran (OD rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_iterations: Option<u32>,
    /// GRSS's dimensionless weighted RMS, about the square root of chi-square over
    /// the number of observations (OD rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_weighted_rms: Option<f64>,
    /// GRSS post-fit RMS of the RA residual times cos(Dec) (arcsec; OD rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_rms_ra_arcsec: Option<f64>,
    /// GRSS post-fit RMS of the Dec residual (arcsec; OD rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_rms_dec_arcsec: Option<f64>,

    // kete
    /// kete position at `t_mjd_tdb` (au), ICRF equatorial, SSB-centred; on OD rows
    /// the fitted orbit propagated to that epoch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_pos_au: Option<[f64; 3]>,
    /// kete propagated position vs JPL Horizons (km). Compare to
    /// `emp_vs_horizons_km`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_vs_horizons_km: Option<f64>,
    /// kete ephemeris angular separation from Horizons (arcsec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_separation_arcsec: Option<f64>,
    /// kete ephemeris RA offset from Horizons, cos(dec) applied (arcsec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_d_ra_arcsec: Option<f64>,
    /// kete ephemeris Dec offset from Horizons (arcsec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_d_dec_arcsec: Option<f64>,
    /// kete ephemeris range offset from Horizons (km).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_d_rho_km: Option<f64>,
    /// Whether kete's orbit fit converged (OD rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_converged: Option<bool>,
    /// kete post-fit RMS of the RA residual times cos(Dec) over the observations it
    /// kept (arcsec; OD rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_rms_ra_arcsec: Option<f64>,
    /// kete post-fit RMS of the Dec residual over the observations it kept (arcsec;
    /// OD rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_rms_dec_arcsec: Option<f64>,
    /// kete combined RA·cosδ + Dec residual RMS (arcsec), the find_orb / OrbFit
    /// convention, comparable to `od_rms_combined_arcsec` and `grss_rms_arcsec`:
    /// the square root of the mean of the two squared RMS values. Derived by the
    /// merge, not written by the runner; kete's RA and Dec residuals come in pairs
    /// (one of each per observation kept), so the unweighted mean is exact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_rms_arcsec: Option<f64>,
    /// kete's own reduced weighted RMS of the fit (OD rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_rms_weighted: Option<f64>,
    /// Data rows in the arc's pinned PSV (OD rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_n_records: Option<u32>,
    /// PSV rows that became kete observations (OD rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_n_obs_ingested: Option<u32>,
    /// PSV rows kete's ingestion did not turn into observations, by reason (reason
    /// -> count; OD rows where any).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_dropped: Option<std::collections::BTreeMap<String, u32>>,
    /// Observations kete kept after its outlier rejection (OD rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_n_obs_used: Option<u32>,
    /// Epoch kete fitted at, MJD TDB, before the fitted state was propagated to
    /// `t_mjd_tdb` for `kete_pos_au` (OD rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_fit_epoch_mjd_tdb: Option<f64>,
    /// Why an OD row has no kete fit; absent on a row that fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_error: Option<String>,

    // jorbit
    /// jorbit propagated position at `t_mjd_tdb` (au), the frame of `ref_pos_au`
    /// (the difference to it is `jorbit_vs_horizons_km`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jorbit_pos_au: Option<[f64; 3]>,
    /// jorbit propagated position vs JPL Horizons (km). Compare to
    /// `emp_vs_horizons_km`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jorbit_vs_horizons_km: Option<f64>,
    /// jorbit ephemeris angular separation from Horizons (arcsec; geocentric
    /// observer 500 only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jorbit_separation_arcsec: Option<f64>,
    /// jorbit ephemeris RA offset from Horizons, cos(dec) applied (arcsec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jorbit_d_ra_arcsec: Option<f64>,
    /// jorbit ephemeris Dec offset from Horizons (arcsec).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jorbit_d_dec_arcsec: Option<f64>,

    // layup
    /// layup's fitted state `[x, y, z, vx, vy, vz]` at `layup_epoch_mjd_tdb`:
    /// barycentric Cartesian, equatorial, au and au/day.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_state_bcart_eq: Option<[f64; 6]>,
    /// Epoch of layup's fitted state, MJD TDB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_epoch_mjd_tdb: Option<f64>,
    /// Levenberg-Marquardt iterations layup ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_niter: Option<u32>,
    /// The IOD / fit method layup reported (e.g. `orbit_fit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_method: Option<String>,
    /// The non-gravitational terms layup's adaptive ladder adopted (`A1`, `A2`,
    /// `A3` -> value); empty for a gravity-only fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_nongrav_adopted: Option<std::collections::BTreeMap<String, f64>>,
    /// Observations counted per sigma source, as the runner measured them:
    /// reported, filled and the fill level of each filled sigma.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_sigma_source: Option<std::collections::BTreeMap<String, serde_json::Value>>,
    /// Why a layup OD row failed (exit tail or timeout); absent on a row that fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_error: Option<String>,

    // OpenOrb
    /// A named difference between OpenOrb's force model and the plan's (it applies
    /// no non-gravitational acceleration), carried on the row it applies to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oorb_model_note: Option<String>,

    // OrbFit
    /// OrbFit's fitted position at `orbfit_epoch_mjd_tdb` (au): ICRF, heliocentric
    /// (OrbFit's native origin).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_orbit_pos_au: Option<[f64; 3]>,
    /// OrbFit's fitted velocity (au/day), same frame and epoch as
    /// `orbfit_orbit_pos_au`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_orbit_vel_au_d: Option<[f64; 3]>,
    /// OrbFit's fit epoch, the arc-weighted centre; OrbFit reports MJD TDT, treated
    /// as TDB (a sub-millisecond offset).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_epoch_mjd_tdb: Option<f64>,
    /// OrbFit's fitted 6x6 Cartesian covariance in OrbFit's native ecliptic J2000
    /// frame (the state is rotated to ICRF, the covariance is emitted verbatim).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_covariance_6x6: Option<[[f64; 6]; 6]>,
    /// Observations submitted to OrbFit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_n_obs_total: Option<u32>,
    /// Whether the non-gravitational option file was used for the fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_is_nongrav: Option<bool>,
    /// The values on the `NGR` record of OrbFit's post-fit file, in the record's
    /// order; present only when the non-gravitational fit ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_nongrav_a: Option<Vec<f64>>,
    /// The astrometric error model OrbFit weighted with (e.g. `gaiaDR2_mix`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_error_model: Option<String>,
    /// NAIF ids of the AST17 bodies neofit left out of the object's forces (an
    /// object that is itself one of them).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_left_out_naif: Option<Vec<i32>>,
    /// How the plan's SSB-centred initial state was re-centred to seed OrbFit
    /// (heliocentric, Sun from the registered DE440).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_seed_origin: Option<String>,
    /// The start OrbFit's fit was given, as [`grss_od_start`](Self::grss_od_start).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_od_start: Option<crate::od_start::OdStartUsed>,

    /// The fit epoch as OrbFit writes it, MJD TT (its `TDT` line);
    /// `orbfit_epoch_mjd_tdb` is the same epoch converted to TDB. New runner
    /// output: the 0.11.0 data carry the TT value under the TDB name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_epoch_mjd_tt: Option<f64>,

    /// `TDB` on a row whose `orbfit_epoch_mjd_tdb` really is TDB; absent on 0.11.0
    /// rows, whose value is TT.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_epoch_scale: Option<String>,

    /// Frame of `orbfit_covariance_6x6`: `icrf` when the runner rotated it with the
    /// state; absent on 0.11.0 rows, whose covariance is in OrbFit's ecliptic
    /// J2000.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbfit_covariance_frame: Option<String>,

    /// layup's 6x6 covariance of its fitted state, same frame, origin and units as
    /// `layup_state_bcart_eq` (barycentric Cartesian equatorial, au and au/day),
    /// from orbitfit's 36 `cov_i_j` columns. New runner output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_cov_bcart_eq: Option<[[f64; 6]; 6]>,

    /// GRSS's 6x6 state covariance (the leading block of its fit covariance), same
    /// frame, epoch and units as `grss_pos_au` / `grss_vel_au_d`; OD rows. New
    /// runner output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_cov: Option<[[f64; 6]; 6]>,

    /// kete's fitted position at its own fit epoch `kete_od_fit_epoch_mjd_tdb` (au, in
    /// the frame `kete_od_fit_frame` about the origin `kete_od_fit_origin`; OD rows),
    /// as kete holds it. A row without those labels is a 0.11.0 row, written ICRF
    /// about the SSB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_fit_pos_au: Option<[f64; 3]>,
    /// The frame of kete's fitted state and covariance: `icrf` or `ecliptic_j2000`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_fit_frame: Option<String>,
    /// The origin of kete's fitted state: `ssb` or `sun`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_fit_origin: Option<String>,

    /// kete's fitted velocity at its fit epoch (au/day), same frame as
    /// `kete_od_fit_pos_au`. New runner output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_fit_vel_au_d: Option<[f64; 3]>,

    /// kete's 6x6 covariance of its fitted state, when its result carries one, same
    /// frame and units as `kete_od_fit_pos_au`. New runner output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_fit_cov: Option<[[f64; 6]; 6]>,

    /// Whether kete's fit was told no A term, so it is gravity-only (OD rows; absent on
    /// data from before the runner wrote the model, which is not read as gravity-only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_nongrav_gravity_only: Option<bool>,
    /// The A1, A2, A3 (au/day squared) kete's fit ended with, as its fit result holds
    /// them: the fitted value of a freed term, 0.0 for a held one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_nongrav_a: Option<[f64; 3]>,
    /// The g(r) constants `(alpha, r0, m, n, k)` of kete's fitted model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_nongrav_g: Option<[f64; 5]>,
    /// Whether kete's fit modelled the non-gravitational delay DT: false (its delay is
    /// 0.0 and the runner never estimates DT).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kete_od_nongrav_dt_modelled: Option<bool>,

    /// The frame, origin and units of `findorb_state_vector` as the OD runner
    /// states them (heliocentric ecliptic J2000, au and au/day). New runner output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub findorb_state_frame: Option<String>,

    /// The frame and origin of GRSS's fitted state (`grss_pos_au`, `grss_vel_au_d`) as the OD
    /// runner labels it (`icrf/ssb`); the harness checks it against GRSS's contract.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grss_state_frame: Option<String>,
    /// The same for layup's fitted state (`layup_state_bcart_eq`; `icrf/ssb`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layup_state_frame: Option<String>,

    // ── fitted orbits against JPL ───────────────────────────────────
    /// Tool id -> that tool's fitted orbit scored against JPL's solution at the
    /// tool's own fit epoch (see [`FitVsJpl`]). Written by `merge-external` on
    /// the reference channel's plain orbit-determination row of each object;
    /// `empyrean` is one of the tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_vs_jpl: Option<std::collections::BTreeMap<String, FitVsJpl>>,

    // ── Metadata ────────────────────────────────────────────────────
    /// Version of the tool/engine the emitting channel actually exercised,
    /// carried for provenance so a merged report (and the archived per-channel
    /// JSONs) records exactly which code produced each row. Each channel stamps
    /// its OWN version — the rust channel the empyrean-core/villeneuve/scott/
    /// nolan engine string, the python channel the `empyrean` wheel version, the
    /// external channels their respective tool versions. `None` where a channel
    /// has not (yet) been taught to stamp itself (e.g. the core channel). The
    /// `default` keeps older channel JSONs (and `Value`-based external merges)
    /// deserializing; `skip_serializing_if` keeps rows that never set it
    /// byte-identical to the pre-provenance schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_version: Option<String>,
    /// ISO 8601 timestamp at row creation.
    pub timestamp: String,
    /// Free-form notes (e.g., known close approaches, IOD pathologies).
    pub notes: String,
}

/// One tool's fitted orbit compared with JPL's own solution (see
/// [`crate::jpl_fit`]) at one common epoch: JPL's covariance epoch, the same for
/// every tool. The tool's fitted state, and its covariance where it has one, are
/// carried there from its own fit epoch by the engine's first-order propagation
/// under the tool's own fitted non-gravitational model; JPL's solution is read at
/// its own epoch, so it is not propagated at all.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FitVsJpl {
    /// The epoch the comparison is made at, MJD TDB: JPL's covariance epoch. For a
    /// position-only check (kete, 0.11.0 data) it is the plan epoch the tool's
    /// position is at, with JPL propagated to it, and `position_only` says so.
    pub epoch_mjd_tdb: f64,
    /// The tool's own fit epoch, MJD TDB, from which its fit was carried.
    pub fit_epoch_mjd_tdb: f64,
    /// The distance between the tool's position and JPL's at the comparison epoch,
    /// km: the headline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset_km: Option<f64>,
    /// Degrees of freedom of the sigma scores: 6 for a full state, 3 for a
    /// position-only check.
    pub k: u8,
    /// \\(\\sqrt{d^2/k}\\) with \\(d^2 = \\Delta^\\top \\Sigma_\\text{JPL}^{-1} \\Delta\\): the
    /// distance of the tool's fit from JPL's solution in JPL's own sigma. `None`
    /// where JPL's matrix at that epoch is not positive definite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_jpl: Option<f64>,
    /// The symmetric metric, \\(\\sqrt{d^2_\\text{combined}/6}\\) with
    /// \\(\\Sigma_\\text{fit} + \\Sigma_\\text{JPL}\\); only where the tool supplied a
    /// usable covariance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_combined: Option<f64>,
    /// Whether this is a position-only check (`k` = 3).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub position_only: bool,
    /// How the tool's fit was carried to the comparison epoch: its own fitted
    /// non-gravitational model (`gravity only`, `fitted A-terms`, `fits A2`,
    /// `adopted A-terms`).
    pub treatment: String,
    /// For a position-only check at the plan epoch: empyrean's own offset from JPL
    /// at that same epoch, so the tool's band is like for like with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empyrean_offset_km: Option<f64>,
    /// Whether JPL's solution of this object fits non-gravitational terms.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub jpl_nongrav: bool,
    /// What the score could not use (a corrupt covariance, no covariance), in
    /// words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// The layup `flag` values that say a fit of the whole arc converged: 0, and the
/// converged-with-a-warning 2 (reduced chi-square above threshold), 6 (degenerate
/// covariance) and 9 (implausible orbit). For any other flag the chi-square layup
/// writes is a failed candidate's on the primary interval, not a fit of the arc.
pub const LAYUP_WHOLE_ARC_FIT_FLAGS: [i32; 4] = [0, 2, 6, 9];

/// The adam-core channel: the public Rust API (tool id `adam-core-rust`, fields
/// `adam_core_rust_*`; the page shows it as plain `adam-core`).
pub const ADAM_CORE_TOOL: (&str, &str) = ("adam-core-rust", "adam_core_rust");

/// The tool id of the adam-core channel that was removed: the Python package. Result files saved
/// while it existed carry its `adam_core_*` fields and an `adam-core` entry in the per-tool maps.
pub const REMOVED_ADAM_CORE_TOOL: &str = "adam-core";

/// Whether `key` is one of the removed Python-package channel's row fields: `adam_core_` and not
/// the kept channel's `adam_core_rust_`.
fn is_removed_adam_core_field(key: &str) -> bool {
    key.starts_with("adam_core_") && !key.starts_with("adam_core_rust_")
}

/// find_orb's geocentric velocity from the runs in which it propagated its own fit: a field no row
/// carries now.
const REMOVED_FINDORB_FIELD: &str = "findorb_geo_vel_au_d";

/// Remove the removed adam-core (Python package) channel from result rows read as JSON: every
/// `adam_core_*` field that is not `adam_core_rust_*`, and the `adam-core` entry of the per-tool
/// maps (`tool_versions`, `tool_run`, `tool_settings`, `tool_unsupported`, `fit_vs_jpl`); and
/// find_orb's removed geocentric velocity ([`REMOVED_FINDORB_FIELD`]). Returns
/// the number of rows that changed. A key of any other name is left in place, so the typed read
/// that follows still refuses it.
pub fn drop_removed_fields(rows: &mut [serde_json::Value]) -> usize {
    const PER_TOOL_MAPS: [&str; 5] = [
        "tool_versions",
        "tool_run",
        "tool_settings",
        "tool_unsupported",
        "fit_vs_jpl",
    ];
    let mut changed = 0;
    for row in rows {
        let Some(obj) = row.as_object_mut() else {
            continue;
        };
        let before = obj.len();
        obj.retain(|k, _| !is_removed_adam_core_field(k) && k != REMOVED_FINDORB_FIELD);
        let mut touched = obj.len() != before;
        for map in PER_TOOL_MAPS {
            if let Some(m) = obj.get_mut(map).and_then(|v| v.as_object_mut()) {
                touched |= m.remove(REMOVED_ADAM_CORE_TOOL).is_some();
            }
        }
        changed += usize::from(touched);
    }
    changed
}

/// Read a result file's rows. The one reader of `Vec<ValidationResult>` files: rows saved while the
/// adam-core Python channel existed are read with that channel's keys dropped
/// ([`drop_removed_fields`]), one line on stderr gives the number of rows it was done
/// for, and a key of any other name that the schema does not know is an error.
pub fn read_result_rows(raw: &str) -> Result<Vec<ValidationResult>, serde_json::Error> {
    let mut rows: Vec<serde_json::Value> = serde_json::from_str(raw)?;
    let n = drop_removed_fields(&mut rows);
    if n > 0 {
        eprintln!(
            "  dropped fields this version no longer has (the adam-core Python package's channel, \
             find_orb's geocentric velocity) from {n} rows"
        );
    }
    serde_json::from_value(serde_json::Value::Array(rows))
}

/// Mutable access to the adam-core channel's folded fields.
pub struct AdamCoreFieldsMut<'a> {
    pub vs_horizons_km: &'a mut Option<f64>,
    pub separation_arcsec: &'a mut Option<f64>,
    pub d_ra_arcsec: &'a mut Option<f64>,
    pub d_dec_arcsec: &'a mut Option<f64>,
    pub d_rho_km: &'a mut Option<f64>,
    pub time_ms: &'a mut Option<f64>,
    pub chi2: &'a mut Option<f64>,
    pub reduced_chi2: &'a mut Option<f64>,
    pub n_obs_used: &'a mut Option<u32>,
    pub n_obs_rejected: &'a mut Option<u32>,
    pub converged: &'a mut Option<bool>,
    pub sigma_source: &'a mut Option<std::collections::BTreeMap<String, serde_json::Value>>,
}

/// A copy of the adam-core channel's scalar fields, for the report.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AdamCoreFields {
    pub vs_horizons_km: Option<f64>,
    pub separation_arcsec: Option<f64>,
    pub time_ms: Option<f64>,
    pub chi2: Option<f64>,
    pub reduced_chi2: Option<f64>,
    pub n_obs_used: Option<u32>,
    pub converged: Option<bool>,
}

/// The layup runner keeps the last three lines of orbitfit's output, joined with " | ", and cuts
/// the whole to this many characters (`runners/layup/run_layup.py`).
pub const LAYUP_ERROR_CAP_CHARS: usize = 400;

/// What find_orb's runner records a propagation or an ephemeris row to start from, under
/// `tool_settings["findorb"]["propagation_start"]` (`runners/findorb/findorb_common.py`,
/// `PROPAGATION_START`).
pub const FINDORB_PROPAGATION_START: &str = "the catalog state (fo -v), no fit";

/// Clear find_orb's propagation and ephemeris offsets on every row that does not record that they
/// start from the catalog state. Result files saved before 2026-12-25 carry offsets of an orbit
/// find_orb had fitted itself, which is not what the other tools' offsets measure. Returns the number
/// of rows changed; idempotent.
pub fn withhold_findorb_fit_propagations(rows: &mut [ValidationResult]) -> usize {
    let mut n = 0;
    for r in rows.iter_mut() {
        let from_state = r
            .tool_settings
            .as_ref()
            .and_then(|t| t.get("findorb")?.get("propagation_start"))
            .is_some_and(|s| s == FINDORB_PROPAGATION_START);
        if from_state || !r.has_findorb_propagation_offsets() {
            continue;
        }
        r.findorb_vs_horizons_km = None;
        r.emp_vs_findorb_km = None;
        r.findorb_separation_arcsec = None;
        r.findorb_d_ra_arcsec = None;
        r.findorb_d_dec_arcsec = None;
        r.findorb_d_rho_km = None;
        n += 1;
    }
    n
}

impl ValidationResult {
    /// Whether the row carries any of find_orb's propagation or ephemeris offsets.
    #[must_use]
    pub fn has_findorb_propagation_offsets(&self) -> bool {
        self.findorb_vs_horizons_km.is_some()
            || self.emp_vs_findorb_km.is_some()
            || self.findorb_separation_arcsec.is_some()
            || self.findorb_d_ra_arcsec.is_some()
            || self.findorb_d_dec_arcsec.is_some()
            || self.findorb_d_rho_km.is_some()
    }

    /// find_orb used under half of the observations it was given (the 50% coverage
    /// floor): its placeholder-orbit fallback, not a fit. The one rule every place
    /// that counts, scores or shows a find_orb fit reads.
    #[must_use]
    pub fn findorb_under_coverage_floor(&self) -> bool {
        self.findorb_coverage()
            .is_some_and(|(used, total)| total > 0 && f64::from(used) / f64::from(total) < 0.5)
    }

    /// `(used, used + rejected)` observations find_orb recorded, when it recorded both.
    #[must_use]
    pub fn findorb_coverage(&self) -> Option<(u32, u32)> {
        match (self.findorb_n_obs_used, self.findorb_n_obs_rejected) {
            (Some(used), Some(rejected)) => Some((used, used + rejected)),
            _ => None,
        }
    }

    /// Why find_orb's result on this row is not a fit, when it is under the coverage
    /// floor: the reason the convergence cell, the card and the RMS table all give. The
    /// text before the colon is the category the card groups objects by.
    #[must_use]
    pub fn findorb_placeholder_reason(&self) -> Option<String> {
        if !self.findorb_under_coverage_floor() {
            return None;
        }
        let (used, total) = self.findorb_coverage()?;
        Some(format!(
            "placeholder orbit: find_orb used {used}/{total} observations ({:.1}%), below the \
             50% coverage floor, so it returned its placeholder-orbit fallback rather than a fit",
            100.0 * f64::from(used) / f64::from(total)
        ))
    }

    /// find_orb's own error on this row, as the page shows it: the runner's text whole,
    /// less the trailing pointer to a log the page does not carry. `Some` means find_orb
    /// ran on the arc and produced no solution.
    #[must_use]
    pub fn findorb_failure_reason(&self) -> Option<String> {
        let e = self.findorb_error.as_deref()?.trim();
        let shown = e.strip_suffix("(see log above)").map_or(e, str::trim_end);
        // An error that is nothing but the pointer keeps its text.
        Some(if shown.is_empty() { e } else { shown }.to_string()).filter(|t| !t.is_empty())
    }

    /// Why find_orb's result on this row is not a fit, when it is not: its own error
    /// (it ran and produced no solution) or the placeholder-orbit fallback under the
    /// coverage floor. The one reason every cell, count and table gives.
    #[must_use]
    pub fn findorb_no_fit_reason(&self) -> Option<String> {
        self.findorb_failure_reason()
            .or_else(|| self.findorb_placeholder_reason())
    }

    /// Whether find_orb ran on this arc: it wrote a fit, an observation count or an
    /// error. A row with none of the three was never handed to find_orb.
    #[must_use]
    pub fn findorb_attempted(&self) -> bool {
        self.findorb_rms_residual.is_some()
            || self.findorb_n_obs_used.is_some()
            || self.findorb_error.is_some()
    }

    /// Whether find_orb's result on this row is a fit: it wrote a post-fit RMS, wrote
    /// no error and was not under the coverage floor. The one rule every place that
    /// counts, scores or shows a find_orb fit reads.
    #[must_use]
    pub fn findorb_is_a_fit(&self) -> bool {
        self.findorb_rms_residual.is_some() && self.findorb_no_fit_reason().is_none()
    }

    /// layup's error as the page shows it, everywhere it is shown: the run's name
    /// (`orbitfit exit 1`) and the exception its traceback ends on, never a traceback
    /// frame. A `raise Name("message` piece reads `Name: message`. The text ends in "…"
    /// where the runner cut it at [`LAYUP_ERROR_CAP_CHARS`].
    #[must_use]
    pub fn layup_error_shown(&self) -> Option<String> {
        let e = self.layup_error.as_deref()?;
        let line = e.lines().next().unwrap_or("").trim();
        let cut = e.chars().count() >= LAYUP_ERROR_CAP_CHARS;
        let shown = match line.rsplit_once(" | ") {
            Some((head, last)) => {
                let run = head.split(':').next().unwrap_or(head).trim();
                let last = last.trim();
                let exception = match last.strip_prefix("raise ") {
                    Some(raised) => {
                        // `raise X(...) from e` names its cause after the call; the message is
                        // the call's argument.
                        let raised = raised
                            .rsplit_once(") from ")
                            .map_or(raised, |(call, _)| call);
                        match raised.split_once('(') {
                            Some((name, msg)) => {
                                // A string prefix (f"", r"", b"") is source, not message.
                                let msg = msg
                                    .strip_prefix(['f', 'r', 'b', 'F', 'R', 'B'])
                                    .filter(|m| m.starts_with(['"', '\'']))
                                    .unwrap_or(msg);
                                format!(
                                    "{}: {}",
                                    name.trim(),
                                    msg.trim_start_matches(['"', '\''])
                                        .trim_end_matches([')', '"', '\''])
                                )
                            }
                            None => raised.to_string(),
                        }
                    }
                    None => last.to_string(),
                };
                format!("{run}: {exception}")
            }
            None => line.to_string(),
        };
        Some(if cut {
            format!("{}\u{2026}", shown.trim_end())
        } else {
            shown
        })
    }

    /// Whether GRSS's result on this row is a fit: it recorded convergence and no
    /// error. A row with an RMS but no convergence flag is not read as a fit.
    #[must_use]
    pub fn grss_is_a_fit(&self) -> bool {
        self.grss_error.is_none() && self.grss_converged == Some(true)
    }

    /// Whether kete's result on this row is a fit: it recorded convergence and no
    /// error (an error beside a converged flag is not a fit).
    #[must_use]
    pub fn kete_is_a_fit(&self) -> bool {
        self.kete_od_error.is_none() && self.kete_od_converged == Some(true)
    }

    /// Whether layup's chi-square on this row is a fit of the whole arc. A row
    /// carrying layup's flag answers by [`LAYUP_WHOLE_ARC_FIT_FLAGS`]; a row from
    /// before the flag was recorded is a fit unless layup said it did not converge.
    #[must_use]
    pub fn layup_chi2_is_a_fit(&self) -> bool {
        match self.layup_flag {
            Some(f) => LAYUP_WHOLE_ARC_FIT_FLAGS.contains(&f),
            None => self.layup_converged != Some(false),
        }
    }

    /// layup's chi-square as the report presents it: the number only where the flag
    /// says a fit of the whole arc converged, otherwise `None`.
    #[must_use]
    pub fn layup_chi2_shown(&self) -> Option<f64> {
        self.layup_chi2.filter(|_| self.layup_chi2_is_a_fit())
    }

    /// layup's reduced chi-square under the same rule as [`Self::layup_chi2_shown`].
    #[must_use]
    pub fn layup_reduced_chi2_shown(&self) -> Option<f64> {
        self.layup_reduced_chi2
            .filter(|_| self.layup_chi2_is_a_fit())
    }

    /// The adam-core channel's folded fields, mutably.
    pub fn adam_core_fields_mut(&mut self) -> AdamCoreFieldsMut<'_> {
        AdamCoreFieldsMut {
            vs_horizons_km: &mut self.adam_core_rust_vs_horizons_km,
            separation_arcsec: &mut self.adam_core_rust_separation_arcsec,
            d_ra_arcsec: &mut self.adam_core_rust_d_ra_arcsec,
            d_dec_arcsec: &mut self.adam_core_rust_d_dec_arcsec,
            d_rho_km: &mut self.adam_core_rust_d_rho_km,
            time_ms: &mut self.adam_core_rust_time_ms,
            chi2: &mut self.adam_core_rust_chi2,
            reduced_chi2: &mut self.adam_core_rust_reduced_chi2,
            n_obs_used: &mut self.adam_core_rust_n_obs_used,
            n_obs_rejected: &mut self.adam_core_rust_n_obs_rejected,
            converged: &mut self.adam_core_rust_converged,
            sigma_source: &mut self.adam_core_rust_sigma_source,
        }
    }

    /// A copy of the adam-core channel's scalar fields.
    pub fn adam_core_fields(&self) -> AdamCoreFields {
        AdamCoreFields {
            vs_horizons_km: self.adam_core_rust_vs_horizons_km,
            separation_arcsec: self.adam_core_rust_separation_arcsec,
            time_ms: self.adam_core_rust_time_ms,
            chi2: self.adam_core_rust_chi2,
            reduced_chi2: self.adam_core_rust_reduced_chi2,
            n_obs_used: self.adam_core_rust_n_obs_used,
            converged: self.adam_core_rust_converged,
        }
    }

    /// The reason `tool` (its id, e.g. `kete`, `adam-core-rust`) recorded for not
    /// producing a result on this row, if it recorded one.
    pub fn unsupported_by(&self, tool: &str) -> Option<&str> {
        self.tool_unsupported
            .as_ref()
            .and_then(|m| m.get(tool))
            .map(String::as_str)
    }

    /// Construct a row with all `Option` fields set to `None` and
    /// `Vec` fields empty. Convenient for tests; production code should
    /// use the channel-specific runner builders that fill in test
    /// identity, IC, ref values, etc.
    pub fn empty() -> Self {
        Self {
            object: String::new(),
            population: String::new(),
            epoch_mjd_tdb: 0.0,
            dt_days: 0.0,
            t_mjd_tdb: 0.0,
            force_model: String::new(),
            test_type: String::new(),
            channel: String::new(),
            observer: None,
            emp_vs_horizons_km: None,
            emp_pos_au: None,
            emp_pos_cov_au2: None,
            emp_stm: None,
            emp_time_ms: None,
            separation_arcsec: None,
            d_ra_arcsec: None,
            d_dec_arcsec: None,
            emp_radec_cov_arcsec2: None,
            d_rho_km: None,
            d_light_time_s: None,
            ic_pos_au: None,
            ic_vel_au_d: None,
            ic_a1: None,
            ic_a2: None,
            ic_a3: None,
            ic_g_alpha: None,
            ic_g_r0: None,
            ic_g_m: None,
            ic_g_n: None,
            ic_g_k: None,
            ic_non_grav_dt: None,
            ref_pos_au: None,
            ref_vel_au_d: None,
            ref_ra_rad: None,
            ref_dec_rad: None,
            ref_rho_au: None,
            ref_light_time_d: None,
            ref_sun_pos_au: None,
            ref_sun_vel_au_d: None,
            ref_od_rms_normalized: None,
            ref_od_reduced_chi2: None,
            ref_od_n_obs_used: None,
            ref_od_n_del_obs_used: None,
            ref_od_n_dop_obs_used: None,
            ref_od_data_arc_days: None,
            ref_od_condition_code: None,
            ref_od_soln_date: None,
            ref_od_pe_used: None,
            ref_od_sb_used: None,
            n_obs_used: None,
            od_iterations: None,
            od_converged: None,
            od_fit_acceptable: None,
            od_rms_ra_arcsec: None,
            od_rms_dec_arcsec: None,
            od_rms_combined_arcsec: None,
            od_chi2: None,
            od_reduced_chi2: None,
            od_a1: None,
            od_a2: None,
            od_a3: None,
            od_g_alpha: None,
            od_g_r0: None,
            od_g_m: None,
            od_g_n: None,
            od_g_k: None,
            od_fit_dt: None,
            od_a1_sigma: None,
            od_a2_sigma: None,
            od_a3_sigma: None,
            od_dt: None,
            od_dt_sigma: None,
            od_h: None,
            od_h_sigma: None,
            od_g1: None,
            od_g1_sigma: None,
            od_g2: None,
            od_g2_sigma: None,
            od_photometry_model: None,
            od_photometry_reduced_chi2: None,
            od_thrust_dv_m_per_s: Vec::new(),
            od_thrust_dv_sigma_m_per_s: Vec::new(),
            excluded_perturbers_naif: Vec::new(),
            od_disposition_marsden: None,
            od_disposition_dt: None,
            od_disposition_amrat: None,
            od_disposition_thrust: Vec::new(),
            od_solve_for_used: None,
            od_warnings: Vec::new(),
            od_joint_covariance_width: None,
            od_fit_epoch_mjd_tdb: None,
            od_delivery: None,
            od_transport_method: None,
            od_transport_auto_basis: None,
            od_destruction_bodies: Vec::new(),
            od_destruction_epochs_mjd_tdb: Vec::new(),
            od_destruction_probabilities: Vec::new(),
            od_destruction_probabilities_upper: Vec::new(),
            od_covariance_mean_offset: None,
            od_residuals_acceptable: None,
            od_kept_coverage_ok: None,
            od_kept_coverage_value: None,
            od_kept_coverage_threshold: None,
            od_non_grav_selection: None,
            od_cr_area_to_mass: None,
            od_cr_area_to_mass_sigma: None,
            propagation_uncertainty: None,
            input_cov_source: None,
            input_cov: None,
            resolved_method: None,
            cov_kind: None,
            cov_joint_width: None,
            cov_tri: None,
            orbit_delivered: None,
            orbit_status: None,
            mix_n_components_total: None,
            mix_weight_delivered: None,
            mix_n_failed: None,
            mix_n_unresolved: None,
            mix_n_curvature_refused: None,
            mix_n_sky_linearization_refused: None,
            mix_weight_flown: None,
            mix_n_zone_missed: None,
            mix_retained_depth: None,
            mix_split_criterion: None,
            destruction_probability: None,
            destruction_probability_upper: None,
            destruction_onset_mjd_tdb: None,
            destruction_n_perigees: None,
            destruction_probability_not_measured: None,
            assist_vs_horizons_km: None,
            emp_vs_assist_km: None,
            assist_time_ms: None,
            assist_call_time_ms: None,
            assist_stm: None,
            fd_stm: None,
            var_stm_fixed: None,
            speed_ratio: None,
            findorb_rms_residual: None,
            findorb_n_obs_used: None,
            findorb_n_obs_rejected: None,
            findorb_vs_horizons_km: None,
            emp_vs_findorb_km: None,
            findorb_separation_arcsec: None,
            findorb_d_ra_arcsec: None,
            findorb_d_dec_arcsec: None,
            findorb_d_rho_km: None,
            findorb_time_ms: None,
            kete_time_ms: None,
            jorbit_time_ms: None,
            oorb_vs_horizons_km: None,
            emp_vs_oorb_km: None,
            oorb_time_ms: None,
            oorb_separation_arcsec: None,
            oorb_d_ra_arcsec: None,
            oorb_d_dec_arcsec: None,
            oorb_d_rho_km: None,
            orbfit_rms_arcsec: None,
            orbfit_n_obs_used: None,
            orbfit_n_obs_rejected: None,
            orbfit_time_ms: None,
            orbfit_error: None,
            orbfit_error_kind: None,
            layup_chi2: None,
            layup_reduced_chi2: None,
            layup_n_obs_used: None,
            layup_converged: None,
            layup_flag: None,
            layup_flag_name: None,
            layup_flag_meaning: None,
            layup_time_ms: None,
            adam_core_rust_vs_horizons_km: None,
            adam_core_rust_separation_arcsec: None,
            adam_core_rust_d_ra_arcsec: None,
            adam_core_rust_d_dec_arcsec: None,
            adam_core_rust_d_rho_km: None,
            adam_core_rust_time_ms: None,
            adam_core_rust_chi2: None,
            adam_core_rust_reduced_chi2: None,
            adam_core_rust_n_obs_used: None,
            adam_core_rust_n_obs_rejected: None,
            adam_core_rust_converged: None,
            adam_core_rust_sigma_source: None,
            tool_versions: None,
            tool_settings: None,
            tool_run: None,
            tool_unsupported: None,
            emp_ra_rad: None,
            emp_dec_rad: None,
            emp_rho_au: None,
            emp_light_time_d: None,
            grss_vs_horizons_km: None,
            emp_vs_grss_km: None,
            grss_time_ms: None,
            grss_separation_arcsec: None,
            grss_d_ra_arcsec: None,
            grss_d_dec_arcsec: None,
            grss_d_rho_km: None,
            grss_rms_arcsec: None,
            grss_chi2: None,
            grss_reduced_chi2: None,
            grss_converged: None,
            grss_n_obs_used: None,
            grss_n_obs_rejected: None,
            grss_n_obs_unsupported: None,
            grss_rms_delay_us: None,
            grss_rms_doppler_hz: None,
            grss_n_delay_used: None,
            grss_n_doppler_used: None,
            grss_sigma_pos_km: None,
            grss_model_note: None,
            grss_od_start: None,
            grss_error: None,
            grss_error_kind: None,
            grss_od_nongrav_gravity_only: None,
            grss_od_nongrav_a: None,
            grss_od_nongrav_g: None,
            grss_od_nongrav_dt_modelled: None,
            orbfit_epoch_mjd_tt: None,
            orbfit_epoch_scale: None,
            orbfit_covariance_frame: None,
            layup_cov_bcart_eq: None,
            grss_cov: None,
            kete_od_fit_pos_au: None,
            kete_od_fit_frame: None,
            kete_od_fit_origin: None,
            kete_od_fit_vel_au_d: None,
            kete_od_fit_cov: None,
            kete_od_nongrav_gravity_only: None,
            kete_od_nongrav_a: None,
            kete_od_nongrav_g: None,
            kete_od_nongrav_dt_modelled: None,
            findorb_state_frame: None,
            grss_state_frame: None,
            layup_state_frame: None,
            fit_vs_jpl: None,
            adam_core_rust_pos_au: None,
            adam_core_rust_force_model: None,
            adam_core_rust_propagator: None,
            adam_core_rust_n_obs_parsed: None,
            adam_core_rust_profile: None,
            adam_core_rust_sigma_fill: None,
            adam_core_rust_n_obs_dropped_spacebased: None,
            adam_core_rust_dropped_stations: None,
            adam_core_rust_status_code: None,
            adam_core_rust_iterations: None,
            adam_core_rust_arc_length_days: None,
            adam_core_rust_state_bcart_eq: None,
            adam_core_rust_epoch_mjd_tdb: None,
            adam_core_rust_cov: None,
            adam_core_rust_timed_out: None,
            adam_core_rust_wall_s: None,
            assist_a1: None,
            assist_a2: None,
            assist_a3: None,
            assist_has_nongrav: None,
            assist_horizons_pos_au: None,
            assist_config: None,
            assist_rebound_version: None,
            assist_status: None,
            assist_fail_reason: None,
            assist_fail_elapsed_s: None,
            assist_fail_cap_s: None,
            findorb_elements: None,
            findorb_state_vector: None,
            findorb_covariance_6x6: None,
            findorb_epoch_jd_tt: None,
            findorb_n_obs_total: None,
            findorb_weighted_rms_residual: None,
            findorb_error: None,
            grss_pos_au: None,
            grss_vel_au_d: None,
            grss_epoch_mjd_tdb: None,
            grss_iterations: None,
            grss_weighted_rms: None,
            grss_rms_ra_arcsec: None,
            grss_rms_dec_arcsec: None,
            kete_pos_au: None,
            kete_vs_horizons_km: None,
            kete_separation_arcsec: None,
            kete_d_ra_arcsec: None,
            kete_d_dec_arcsec: None,
            kete_d_rho_km: None,
            kete_od_converged: None,
            kete_od_rms_ra_arcsec: None,
            kete_od_rms_dec_arcsec: None,
            kete_od_rms_arcsec: None,
            kete_od_rms_weighted: None,
            kete_od_n_records: None,
            kete_od_n_obs_ingested: None,
            kete_od_dropped: None,
            kete_od_n_obs_used: None,
            kete_od_fit_epoch_mjd_tdb: None,
            kete_od_error: None,
            jorbit_pos_au: None,
            jorbit_vs_horizons_km: None,
            jorbit_separation_arcsec: None,
            jorbit_d_ra_arcsec: None,
            jorbit_d_dec_arcsec: None,
            layup_state_bcart_eq: None,
            layup_epoch_mjd_tdb: None,
            layup_niter: None,
            layup_method: None,
            layup_nongrav_adopted: None,
            layup_sigma_source: None,
            layup_error: None,
            oorb_model_note: None,
            orbfit_orbit_pos_au: None,
            orbfit_orbit_vel_au_d: None,
            orbfit_epoch_mjd_tdb: None,
            orbfit_covariance_6x6: None,
            orbfit_n_obs_total: None,
            orbfit_is_nongrav: None,
            orbfit_nongrav_a: None,
            orbfit_error_model: None,
            orbfit_left_out_naif: None,
            orbfit_seed_origin: None,
            orbfit_od_start: None,
            source_version: None,
            timestamp: String::new(),
            notes: String::new(),
        }
    }
}

/// A canonical test plan — `Vec<ValidationResult>` with `channel = "plan"`
/// on every row and channel-specific output fields nulled.
///
/// This is a type alias rather than a wrapper struct because the wire
/// shape is just a `Vec<ValidationResult>` — there is no plan-specific
/// metadata that could not be carried on the rows themselves. The
/// alias gives the consumer a way to spell "I want the plan" without
/// committing to a wrapper.
pub type ValidationPlan = Vec<ValidationResult>;

/// Canonical [`CapturedOrbit::source`] values.
pub mod orbit_sources {
    /// Orbit fitted by empyrean's OD channel (this crate's OD runner).
    pub const EMPYREAN_OD: &str = "empyrean_od";
    /// Orbit fitted by find_orb (Bill Gray / Project Pluto).
    pub const FINDORB: &str = "findorb";
    /// Orbit published by JPL Small-Body Database.
    pub const SBDB: &str = "sbdb";
}

/// Per-object orbit + 6×6 covariance snapshot, emitted as a sidecar
/// to [`ValidationResult`] for the orbit-comparison panel.
///
/// Each tool that produces a fitted (or published) orbit + covariance
/// — empyrean OD, find_orb, JPL SBDB — emits one [`CapturedOrbit`] record
/// per object. The orbit-comparison kernel consumes these to compare
/// the empyrean fit to find_orb and to SBDB in Keplerian element space at a
/// common epoch.
///
/// Each record carries the orbit in three coordinate views:
/// 1. **Native** — the representation the tool produced (Cartesian for
///    the fit + find_orb; Cometary for SBDB).
/// 2. **Sun-centered ICRF Cartesian** — the common interchange basis,
///    used by the propagation step when transporting an orbit from one
///    tool's native epoch to another.
/// 3. **Sun-centered ecliptic-J2000 Keplerian** — the comparison basis;
///    Mahalanobis distance and σ-ratios are computed here.
///
/// All three views share the same epoch (`epoch_mjd_tdb`); the
/// covariance is transformed through the Jacobian via
/// `empyrean::Context::transform`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CapturedOrbit {
    /// Object name (matches [`crate::catalog::ValidationObject::name`]).
    pub object: String,
    /// Source tool. One of [`orbit_sources::EMPYREAN_OD`],
    /// [`orbit_sources::FINDORB`], [`orbit_sources::SBDB`].
    pub source: String,
    /// Optional source-tool version tag (e.g., engine version,
    /// find_orb build date, SBDB orbit solution name like "JPL#256").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_version: Option<String>,
    /// Epoch shared by all three coordinate views (MJD TDB).
    pub epoch_mjd_tdb: f64,
    /// Native representation: `"cartesian"`, `"cometary"`, or `"keplerian"`.
    pub native_repr: String,
    /// Native frame: `"icrf"` or `"ecliptic_j2000"`.
    pub native_frame: String,
    /// Native origin NAIF ID (10 = Sun, 0 = SSB).
    pub native_origin_naif: i32,
    /// Native state vector (6 elements). Element order matches the
    /// representation: Cartesian = `[x, y, z, vx, vy, vz]` (AU, AU/day);
    /// Cometary = `[q, e, i, Ω, ω, T_p]` (AU, —, deg, deg, deg, MJD TDB);
    /// Keplerian = `[a, e, i, Ω, ω, M]` (AU, —, deg, deg, deg, deg).
    pub native_state: [f64; 6],
    /// Native 6×6 covariance (units paired with `native_state`).
    /// `None` if the source did not provide one.
    pub native_cov_6x6: Option<[[f64; 6]; 6]>,
    /// State in Sun-centered ICRF Cartesian (AU, AU/day).
    pub state_cart_icrf_sun: [f64; 6],
    /// 6×6 covariance in Sun-centered ICRF Cartesian. `None` if the
    /// native covariance was absent.
    pub cov_cart_icrf_sun_6x6: Option<[[f64; 6]; 6]>,
    /// State in Sun-centered ecliptic-J2000 Keplerian
    /// (a [AU], e, i [deg], Ω [deg], ω [deg], M [deg]).
    pub state_kep_ecliptic_sun: [f64; 6],
    /// 6×6 covariance in Sun-centered ecliptic-J2000 Keplerian
    /// (units paired with `state_kep_ecliptic_sun`).
    pub cov_kep_ecliptic_sun_6x6: Option<[[f64; 6]; 6]>,
}

impl CapturedOrbit {
    /// Construct with default-zero fields. Tests / partial fixtures
    /// should fill specific fields after construction.
    pub fn empty(object: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            object: object.into(),
            source: source.into(),
            source_version: None,
            epoch_mjd_tdb: 0.0,
            native_repr: String::new(),
            native_frame: String::new(),
            native_origin_naif: 0,
            native_state: [0.0; 6],
            native_cov_6x6: None,
            state_cart_icrf_sun: [0.0; 6],
            cov_cart_icrf_sun_6x6: None,
            state_kep_ecliptic_sun: [0.0; 6],
            cov_kep_ecliptic_sun_6x6: None,
        }
    }
}

/// Per-object, per-reference orbit comparison. Emitted by the
/// orbit-comparison kernel; consumed by the report panel.
///
/// Each row compares the fitted orbit + covariance to one
/// reference (SBDB or find_orb) in Keplerian element space at one
/// common epoch. The same (object, reference) pair may produce
/// multiple rows: one per common-epoch choice (the fit epoch,
/// reference's native epoch).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OrbitComparison {
    /// Object name.
    pub object: String,
    /// Reference tool. One of [`orbit_sources::SBDB`],
    /// [`orbit_sources::FINDORB`].
    pub reference: String,
    /// Common epoch all states are propagated to (MJD TDB).
    pub common_epoch_mjd_tdb: f64,
    /// Whose native epoch is the common epoch: `"fit"`, `"sbdb"`,
    /// or `"findorb"`.
    pub common_epoch_source: String,
    /// Comparison representation (currently always `"keplerian"`).
    pub repr: String,
    /// The fitted state at common epoch (Keplerian).
    pub state_fit: [f64; 6],
    /// Reference's state at common epoch (Keplerian).
    pub state_ref: [f64; 6],
    /// `state_fit - state_ref` (element-wise; angle elements
    /// wrapped to `(-180°, 180°]`).
    pub delta: [f64; 6],
    /// Per-element 1σ from the fit covariance diagonal. Per-element
    /// NaNs (when the source has no covariance) round-trip as JSON
    /// `null`.
    #[serde(with = "f64_array6_nan_null")]
    pub sigma_fit: [f64; 6],
    /// Per-element 1σ from reference's covariance diagonal.
    #[serde(with = "f64_array6_nan_null")]
    pub sigma_ref: [f64; 6],
    /// `Δᵀ Σ_fit⁻¹ Δ` — is the reference inside the fit's ellipsoid?
    /// NaN (round-trip as `null`) when Σ_fit is not SPD or missing.
    #[serde(with = "f64_nan_null")]
    pub mahalanobis_d2_fit_metric: f64,
    /// `Δᵀ Σ_ref⁻¹ Δ` — is the fit inside the reference's ellipsoid?
    #[serde(with = "f64_nan_null")]
    pub mahalanobis_d2_ref_metric: f64,
    /// `Δᵀ (Σ_fit + Σ_ref)⁻¹ Δ` — symmetric consistency metric.
    #[serde(with = "f64_nan_null")]
    pub mahalanobis_d2_combined_metric: f64,
    /// `Σ_k (Δ_k / σ_combined,k)²` — sum of squared marginal z-scores.
    /// Compare to [`Self::mahalanobis_d2_combined_metric`]: when the
    /// joint d² ≫ marginal d², off-diagonal correlation in the joint
    /// covariance (not any single marginal) is driving the
    /// discrepancy — the "correlation" pathology signature. When
    /// joint d² ≈ marginal d², the discrepancy is element-by-element.
    #[serde(with = "f64_nan_null")]
    pub mahalanobis_d2_marginal: f64,
    /// `√(d²_combined / 6)` — 6-DOF χ-equivalent sigma.
    #[serde(with = "f64_nan_null")]
    pub sigma_equiv_combined: f64,
    /// Sorted-descending eigenvalues of `Σ_fit` (Cartesian ICRF about the SSB, unscaled: the
    /// position block is au², the velocity block (au/day)², mixed in one spectrum, and the record's
    /// notes say so). Same units as `sigma_fit²`.
    #[serde(with = "f64_array6_nan_null")]
    pub eigenvalues_fit: [f64; 6],
    /// Sorted-descending eigenvalues of `Σ_ref`.
    #[serde(with = "f64_array6_nan_null")]
    pub eigenvalues_ref: [f64; 6],
    /// Principal-axis rotation between `Σ_fit` and `Σ_ref` in
    /// degrees: `arccos(|v₁_fit · v₁_ref|)` where v₁ is the
    /// eigenvector of the largest eigenvalue. Small angle means
    /// ellipsoids are aligned; a large angle with similar eigenvalue
    /// spectra is the "rotation" pathology signature.
    #[serde(with = "f64_nan_null")]
    pub principal_axis_rotation_deg: f64,
    /// `det(Σ_fit) / det(Σ_ref)` — overall ellipsoid volume ratio.
    /// Retained for backward compatibility; the eigenvalue spectra
    /// above are more interpretable.
    #[serde(with = "f64_nan_null")]
    pub cov_volume_ratio: f64,
    /// Free-form notes (e.g., propagation method, epoch handling).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

#[cfg(test)]
mod tests {
    #[test]
    fn no_reference_rows_are_read_from_dropped_files_by_their_reason() {
        let dir = tempfile::tempdir().unwrap();
        let reason = no_jpl_reference("2020 CD3", "2014-DEC-31 23:59:07.1839", "TDB");
        assert_eq!(
            reason,
            "no JPL reference: Horizons has no ephemeris for 2020 CD3 before 2014-12-31 23:59:07 TDB"
        );
        let f = dir.path().join("dropped.json");
        // The runner's entries carry more identity fields (ignored), repeat per uncertainty
        // method (deduplicated), and other reasons (not read).
        let entry = |method: &str, why: &str| {
            serde_json::json!({
                "object": "2020 CD3", "test_type": "propagation", "dt_days": -5475.0,
                "observer": null, "propagation_uncertainty": method, "force_model": "standard",
                "reason": why,
            })
        };
        std::fs::write(
            &f,
            serde_json::json!([
                entry("none_detection_on", &reason),
                entry("first_order_detection_on", &reason),
                entry("none_detection_on", "no published covariance"),
            ])
            .to_string(),
        )
        .unwrap();
        let rows = no_reference_rows_in(&[f.clone(), f.clone()]).unwrap();
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!(
            (rows[0].object.as_str(), rows[0].dt_days),
            ("2020 CD3", -5475.0)
        );
        assert_eq!(rows[0].reason, reason);
        assert!(no_reference_rows_in(&[]).unwrap().is_empty());
        std::fs::write(&f, "{}").unwrap();
        assert!(
            no_reference_rows_in(&[f])
                .unwrap_err()
                .contains("not a list")
        );
    }

    /// Review E3: every entry of a dropped-row file is sorted into its kind, none is left out, and
    /// an unrecognised reason is an engine refusal (the default), never another kind.
    #[test]
    fn every_dropped_entry_is_sorted_into_a_kind_and_none_is_lost() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("dropped.json");
        let entry = |object: &str, why: &str, dt: f64| {
            serde_json::json!({
                "object": object, "test_type": "propagation", "dt_days": dt,
                "observer": null, "propagation_uncertainty": "none", "force_model": "standard",
                "reason": why,
            })
        };
        let no_ref = no_jpl_reference("2020 CD3", "2014-DEC-31 23:59:07.1839", "TDB");
        std::fs::write(
            &f,
            serde_json::json!([
                entry("2020 CD3", &no_ref, -5475.0),
                entry("Eros", "no published covariance", 30.0),
                entry("Bennu", SNAPSHOT_GAP_VECTOR, 365.0),
                entry("Apophis", "empyrean FAIL (step size underflow)", 365.0),
                entry("Apophis", "empyrean FAIL (step size underflow)", 365.0),
                entry("Didymos", "something the reader has never seen", 730.0),
            ])
            .to_string(),
        )
        .unwrap();
        let d = dropped_rows_in(std::slice::from_ref(&f)).unwrap();
        assert_eq!(d.n_entries, 6);
        assert_eq!(d.no_reference.len(), 1);
        assert_eq!(d.not_run_no_covariance, 1);
        assert_eq!(d.snapshot_gaps.len(), 1);
        assert_eq!(d.snapshot_gaps[0].object, "Bennu");
        // The repeated refusal is one row; the unknown reason is an engine refusal.
        let named: Vec<&str> = d.engine_refused.iter().map(|r| r.object.as_str()).collect();
        assert_eq!(named, ["Apophis", "Didymos"], "{d:?}");
        assert_eq!(dropped_kind("anything else"), DroppedKind::EngineRefused);
        // A malformed entry is an error by name, not a skipped row.
        std::fs::write(
            &f,
            serde_json::json!([{"object": "X", "reason": "boom"}]).to_string(),
        )
        .unwrap();
        assert!(
            dropped_rows_in(std::slice::from_ref(&f))
                .unwrap_err()
                .contains("not a dropped row")
        );
        std::fs::write(&f, serde_json::json!([{"object": "X"}]).to_string()).unwrap();
        assert!(
            dropped_rows_in(&[f])
                .unwrap_err()
                .contains("no string `reason`")
        );
    }

    /// An object the run could not load (a missing SBDB record or Horizons vector) is named in the
    /// dropped-row file with the object and the missing request, and the reader files it as a
    /// snapshot gap that the report and ci-check name, never as an engine refusal. Mutation: drop
    /// the prefix arm of `dropped_kind` (the entries become engine refusals).
    #[test]
    fn an_object_dropped_for_a_missing_input_is_read_back_as_a_named_snapshot_gap() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("x.dropped.json");
        let reason = format!(
            "{SNAPSHOT_GAP_OBJECT_PREFIX}: Bennu (Bennu: SBDB record not in the pinned inputs snapshot (request `Bennu` under fixtures/sbdb))"
        );
        let entry = |dt: f64| {
            serde_json::json!({
                "object": "Bennu", "test_type": "propagation",
                "propagation_uncertainty": "none_detection_on", "dt_days": dt,
                "observer": null, "force_model": "standard", "reason": reason,
            })
        };
        std::fs::write(
            &f,
            serde_json::json!([entry(30.0), entry(60.0)]).to_string(),
        )
        .unwrap();
        let d = dropped_rows_in(&[f]).unwrap();
        assert_eq!(d.engine_refused.len(), 0, "{d:?}");
        assert_eq!(d.snapshot_gaps.len(), 2);
        assert!(
            d.snapshot_gaps[0].reason.contains("Bennu")
                && d.snapshot_gaps[0].reason.contains("request `Bennu`")
        );
        assert_eq!(dropped_kind(&reason), DroppedKind::SnapshotGap);
    }

    use super::*;

    #[test]
    fn uncertainty_vocabulary_composes_and_refuses() {
        use uncertainty_modes as um;

        // The vocabulary is seven method prefixes × three arm suffixes.
        assert_eq!(um::METHODS.len(), 7);
        assert_eq!(um::ARMS.len(), 3);
        assert_eq!(
            um::METHODS,
            [
                "none",
                "first_order",
                "second_order",
                "auto",
                "sigma_point",
                "monte_carlo",
                "gaussian_mixture",
            ]
        );
        assert_eq!(
            um::ARMS,
            [
                "detection_on",
                "detection_off",
                "detection_off_assist_default_like",
            ]
        );

        // compose → split round-trips for every pair in the vocabulary.
        for &method in &um::METHODS {
            for &arm in &um::ARMS {
                let tag = um::compose(method, arm);
                assert_eq!(um::method_of(&tag), Some(method), "method_of({tag})");
                assert_eq!(um::arm_of(&tag), Some(arm), "arm_of({tag})");
            }
        }

        // Named full-tag constants agree with the composed spelling.
        assert_eq!(
            um::NONE_DETECTION_ON,
            um::compose(um::NONE, um::DETECTION_ON)
        );
        assert_eq!(
            um::FIRST_ORDER_DETECTION_OFF_ASSIST_DEFAULT_LIKE,
            um::compose(um::FIRST_ORDER, um::DETECTION_OFF_ASSIST_DEFAULT_LIKE)
        );

        // No prefix guessing: a multi-word method is never read as its first
        // word, and the whole tag must be `<method>_<arm>`.
        assert_eq!(
            um::method_of("second_order_detection_on"),
            Some("second_order")
        );
        assert_eq!(
            um::arm_of("second_order_detection_on"),
            Some("detection_on")
        );

        // Refusals — anything outside the vocabulary splits to None.
        for bad in [
            "",
            "none",                    // bare method, no arm
            "detection_on",            // bare arm, no method
            "second",                  // a method's first word only
            "none_",                   // empty arm
            "none_detection_sideways", // unknown arm
            "cubic_detection_on",      // unknown method
            // The legacy asteroid-institute arm is outside the composite
            // vocabulary (kept only as a named constant for the report).
            "none_detection_off_assist_asteroid_institute_like",
        ] {
            assert_eq!(um::method_of(bad), None, "method_of({bad}) must refuse");
            assert_eq!(um::arm_of(bad), None, "arm_of({bad}) must refuse");
        }
        // Main's retired spellings must also refuse. Built from pieces so the
        // literal does not appear in-tree (the tag-grep gate forbids it).
        for bad in [
            ["f64", "detection_on"].join("_"),
            ["monte_carlo", "100", "detection_on"].join("_"),
        ] {
            assert_eq!(um::method_of(&bad), None, "method_of({bad}) must refuse");
            assert_eq!(um::arm_of(&bad), None, "arm_of({bad}) must refuse");
        }
    }

    #[test]
    fn every_test_type_is_classified_exactly_once() {
        // ALL and the propagation/ephemeris + OD-family split must stay in
        // lockstep. A new test type added to the module but not to ALL is
        // invisible to every membership check; one added to ALL but to
        // neither side of the split is a row nothing knows how to count.
        for tt in test_types::ALL {
            let od = test_types::ORBIT_DETERMINATION_FAMILY.contains(&tt);
            // The non-fit side: propagate/ephemeris calls plus the post-fit
            // transport, which propagates the OD covariance and so is a
            // propagate, not a differential-correction fit — it stays out of
            // the OD family for the same reason prop/eph do.
            let not_a_fit = matches!(
                tt,
                test_types::PROPAGATION
                    | test_types::EPHEMERIS
                    | test_types::ORBIT_DETERMINATION_TRANSPORT
            );
            assert!(
                od ^ not_a_fit,
                "{tt} is in neither or both of \
                 (propagation/ephemeris/orbit_determination_transport) and \
                 ORBIT_DETERMINATION_FAMILY"
            );
        }
        assert_eq!(
            test_types::ALL.len(),
            // + 3: propagation, ephemeris, orbit_determination_transport — the
            // three non-fit test types outside ORBIT_DETERMINATION_FAMILY.
            test_types::ORBIT_DETERMINATION_FAMILY.len() + 3,
            "a test type is missing from ALL"
        );
    }

    #[test]
    fn makefile_od_test_type_list_matches_the_schema() {
        // The Makefile's plan assertion runs under a bare python3 on the
        // external matrix legs — no cargo, no built harness — so it cannot
        // import ORBIT_DETERMINATION_FAMILY and carries its own copy. Check
        // the copy instead of trusting it: a test type added here and not
        // there silently drops out of the assertion that guards the OD axis.
        let makefile =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Makefile")).unwrap();
        let line = makefile
            .lines()
            .find(|l| l.starts_with("OD_TEST_TYPES :="))
            .expect("Makefile defines OD_TEST_TYPES");
        let listed: Vec<&str> = line
            .split_once(":=")
            .unwrap()
            .1
            .trim()
            .split(',')
            .map(str::trim)
            .collect();
        assert_eq!(listed, test_types::ORBIT_DETERMINATION_FAMILY.to_vec());
    }

    #[test]
    fn not_produced_pairs_match_the_runners_skips() {
        // The replay runners carry this declaration as code: each skips the
        // rows of a test type it does not produce. Check every listed pair
        // against its runner's skip (`== "<test_type>":`, then `continue`;
        // the runner's row account counts a plan row with no row as
        // skipped), so a runner that starts producing the test type cannot
        // stay excused from the gate.
        let runner = |ch: &str| match ch {
            channels::PYTHON => "runners/python/run.py",
            channels::C => "runners/c/drive.py",
            channels::CLI => "runners/cli/drive.py",
            other => panic!("{other} has no replay runner"),
        };
        for (ch, tt) in NOT_PRODUCED_AT_THIS_PIN {
            let path = format!("{}/{}", env!("CARGO_MANIFEST_DIR"), runner(ch));
            let src = std::fs::read_to_string(&path).unwrap();
            let lines: Vec<&str> = src.lines().map(str::trim).collect();
            let skips = lines.windows(2).any(|w| {
                w[0].starts_with("if ")
                    && w[0].ends_with(&format!("== \"{tt}\":"))
                    && w[1] == "continue"
            });
            assert!(
                skips,
                "{path} no longer skips {tt}; drop ({ch}, {tt}) from the list"
            );
        }
        assert!(!channel_produces(
            channels::PYTHON,
            test_types::ORBIT_DETERMINATION_TRANSPORT
        ));
        assert!(channel_produces(
            channels::CORE,
            test_types::ORBIT_DETERMINATION_TRANSPORT
        ));
        assert!(channel_produces(channels::PYTHON, test_types::EPHEMERIS));
    }

    #[test]
    fn orbit_status_vocabulary_is_spelled_alike_by_every_runner() {
        // The withheld status is the prefix plus its one reason.
        assert_eq!(
            orbit_status::COV_WITHHELD_ABSENT,
            format!("cov_withheld:{}", orbit_status::COVARIANCE_ABSENT)
        );
        // The c and python runners cannot import these constants, so check
        // their spellings in the source: every `cov_withheld` reason they can
        // write is the one reason, and the c runner writes the whole status.
        let read = |rel: &str| {
            std::fs::read_to_string(format!("{}/{rel}", env!("CARGO_MANIFEST_DIR"))).unwrap()
        };
        let c = read("runners/c/runner.c");
        let n_withheld = c.matches("\"cov_withheld:").count();
        assert!(n_withheld > 0, "runner.c writes a withheld status");
        assert_eq!(
            c.matches(&format!("\"{}\"", orbit_status::COV_WITHHELD_ABSENT))
                .count(),
            n_withheld,
            "runner.c writes a cov_withheld status other than the vocabulary's"
        );
        let py = read("runners/python/run.py");
        let reasons: Vec<&str> = py
            .lines()
            .filter_map(|l| l.trim().strip_prefix("withheld = \""))
            .map(|rest| rest.trim_end_matches('"'))
            .collect();
        assert!(!reasons.is_empty(), "run.py assigns a withheld reason");
        for r in reasons {
            assert_eq!(r, orbit_status::COVARIANCE_ABSENT, "run.py withheld reason");
        }
    }

    #[test]
    fn empty_round_trips_through_json() {
        let r = ValidationResult::empty();
        let s = serde_json::to_string(&r).unwrap();
        let r2: ValidationResult = serde_json::from_str(&s).unwrap();
        assert_eq!(r, r2);
    }

    #[test]
    fn skip_serializing_options_omits_nulls_for_added_fields() {
        // The three fields tagged with skip_serializing_if must NOT
        // appear in the JSON when they are at their default value, so
        // older JSON files (written before the field existed) round-
        // trip cleanly through this type without the parser objecting
        // to "missing" keys. `deny_unknown_fields` would otherwise
        // require the writer to omit the key.
        let r = ValidationResult::empty();
        let s = serde_json::to_string(&r).unwrap();
        assert!(
            !s.contains("ic_non_grav_dt"),
            "ic_non_grav_dt should be omitted"
        );
        assert!(
            !s.contains("propagation_uncertainty"),
            "propagation_uncertainty should be omitted",
        );
        assert!(
            !s.contains("excluded_perturbers_naif"),
            "excluded_perturbers_naif should be omitted",
        );
    }

    #[test]
    fn layup_fields_round_trip_and_omit_when_none() {
        // Populated layup fields must survive a JSON round-trip, and the
        // skip_serializing_if attributes must omit them entirely when None
        // (so the default JSON contract the app/website consume is unchanged
        // until a WITH_LAYUP merge actually populates them).
        let none = ValidationResult::empty();
        let s_none = serde_json::to_string(&none).unwrap();
        for key in [
            "layup_chi2",
            "layup_reduced_chi2",
            "layup_n_obs_used",
            "layup_converged",
            "layup_flag",
            "layup_flag_name",
            "layup_flag_meaning",
            "layup_time_ms",
        ] {
            assert!(!s_none.contains(key), "{key} must be omitted when None");
        }

        let mut r = ValidationResult::empty();
        r.test_type = "orbit_determination".into();
        r.layup_chi2 = Some(41.7);
        r.layup_reduced_chi2 = Some(1.03);
        r.layup_n_obs_used = Some(4135);
        r.layup_converged = Some(true);
        r.layup_flag = Some(3);
        r.layup_flag_name = Some("FLAG_NO_ROOT_CONVERGED".into());
        r.layup_flag_meaning = Some("none converged".into());
        r.layup_time_ms = Some(1234.5);
        let s = serde_json::to_string(&r).unwrap();
        assert!(s.contains("layup_chi2"));
        let r2: ValidationResult = serde_json::from_str(&s).unwrap();
        assert_eq!(r, r2);
    }

    #[test]
    fn source_version_round_trips_and_omits_when_none() {
        // Provenance field contract, three ways:
        //   1. None is omitted entirely (skip_serializing_if), so rows that
        //      never stamp it stay byte-identical to the pre-provenance schema.
        //   2. A stamped value survives a serialize -> deserialize round trip.
        //   3. An "old" JSON written before this field existed (no
        //      `source_version` key at all) deserializes cleanly to None via
        //      serde default, even under deny_unknown_fields — this is what
        //      keeps historical channel JSONs and the core channel (which does
        //      not yet stamp) loading through the same `validate report` path.
        let none = ValidationResult::empty();
        let s_none = serde_json::to_string(&none).unwrap();
        assert!(
            !s_none.contains("source_version"),
            "source_version must be omitted when None",
        );

        let mut r = ValidationResult::empty();
        r.channel = "rust".into();
        r.source_version =
            Some("empyrean-core 0.9.0\nvilleneuve 1.20.2\nscott 1.15.0\nnolan 0.9.2".into());
        let s = serde_json::to_string(&r).unwrap();
        assert!(s.contains("source_version"));
        let r2: ValidationResult = serde_json::from_str(&s).unwrap();
        assert_eq!(r, r2);
        assert_eq!(r2.source_version, r.source_version);

        // An old JSON with the full known field set but NO source_version key.
        let old = r#"{
            "object": "Apophis", "population": "NEO",
            "epoch_mjd_tdb": 0.0, "dt_days": 0.0, "t_mjd_tdb": 0.0,
            "force_model": "standard", "test_type": "propagation",
            "channel": "core", "observer": null,
            "emp_vs_horizons_km": null, "emp_pos_au": null, "emp_time_ms": null,
            "separation_arcsec": null, "d_ra_arcsec": null, "d_dec_arcsec": null,
            "d_rho_km": null, "d_light_time_s": null,
            "ic_pos_au": null, "ic_vel_au_d": null,
            "ic_a1": null, "ic_a2": null, "ic_a3": null,
            "ic_g_alpha": null, "ic_g_r0": null, "ic_g_m": null,
            "ic_g_n": null, "ic_g_k": null,
            "ref_pos_au": null, "ref_vel_au_d": null,
            "ref_ra_rad": null, "ref_dec_rad": null,
            "ref_rho_au": null, "ref_light_time_d": null,
            "n_obs_used": null, "od_iterations": null, "od_converged": null,
            "od_rms_ra_arcsec": null, "od_rms_dec_arcsec": null,
            "od_rms_combined_arcsec": null,
            "od_chi2": null, "od_reduced_chi2": null,
            "assist_vs_horizons_km": null, "emp_vs_assist_km": null,
            "assist_time_ms": null, "speed_ratio": null,
            "findorb_rms_residual": null, "findorb_n_obs_used": null,
            "findorb_n_obs_rejected": null,
            "timestamp": "", "notes": ""
        }"#;
        let loaded: ValidationResult =
            serde_json::from_str(old).expect("old JSON without source_version must load");
        assert_eq!(loaded.source_version, None);
    }

    #[test]
    fn unknown_field_is_rejected() {
        // Trip-wire: a JSON file with an extra field must error rather
        // than silently dropping it. This is what catches schema drift
        // between this crate and a consumer.
        let s = r#"{
            "object": "Apophis", "population": "NEO",
            "epoch_mjd_tdb": 0.0, "dt_days": 0.0, "t_mjd_tdb": 0.0,
            "force_model": "standard", "test_type": "propagation",
            "channel": "rust", "observer": null,
            "emp_vs_horizons_km": null, "emp_pos_au": null, "emp_time_ms": null,
            "separation_arcsec": null, "d_ra_arcsec": null, "d_dec_arcsec": null,
            "d_rho_km": null, "d_light_time_s": null,
            "ic_pos_au": null, "ic_vel_au_d": null,
            "ic_a1": null, "ic_a2": null, "ic_a3": null,
            "ic_g_alpha": null, "ic_g_r0": null, "ic_g_m": null,
            "ic_g_n": null, "ic_g_k": null,
            "ref_pos_au": null, "ref_vel_au_d": null,
            "ref_ra_rad": null, "ref_dec_rad": null,
            "ref_rho_au": null, "ref_light_time_d": null,
            "n_obs_used": null, "od_iterations": null, "od_converged": null,
            "od_rms_ra_arcsec": null, "od_rms_dec_arcsec": null,
            "od_rms_combined_arcsec": null,
            "od_chi2": null, "od_reduced_chi2": null,
            "assist_vs_horizons_km": null, "emp_vs_assist_km": null,
            "assist_time_ms": null, "speed_ratio": null,
            "findorb_rms_residual": null, "findorb_n_obs_used": null,
            "findorb_n_obs_rejected": null,
            "timestamp": "", "notes": "",
            "frobnicate": 42
        }"#;
        let result: Result<ValidationResult, _> = serde_json::from_str(s);
        assert!(result.is_err(), "unknown field should be rejected");
    }

    /// A result row saved while the adam-core Python channel existed carries its `adam_core_*`
    /// fields and an `adam-core` entry in the per-tool maps. Reading it drops them, counts the rows
    /// it did that for, and keeps the Rust channel's own fields and entries.
    #[test]
    fn rows_with_the_removed_adam_core_channel_are_read_with_its_keys_dropped_and_counted() {
        let mut kept = ValidationResult::empty();
        kept.adam_core_rust_chi2 = Some(1.5);
        kept.tool_versions = Some(
            [
                ("adam-core-rust".to_string(), "0.8.0".to_string()),
                ("kete".to_string(), "3.3.0".to_string()),
            ]
            .into(),
        );
        let mut old = serde_json::to_value(&kept).unwrap();
        let o = old.as_object_mut().unwrap();
        o.insert("adam_core_vs_horizons_km".into(), serde_json::json!(0.27));
        o.insert(
            "adam_core_cov".into(),
            serde_json::json!(vec![vec![1.0; 6]; 6]),
        );
        o.insert("adam_core_models".into(), serde_json::json!(["C51"]));
        o["tool_versions"]["adam-core"] = serde_json::json!("0.8.0");
        o.insert(
            "tool_unsupported".into(),
            serde_json::json!({"adam-core": "self-perturber", "layup": "self-perturber"}),
        );
        let clean = serde_json::to_value(&kept).unwrap();
        let raw = serde_json::to_string(&[old.clone(), clean.clone(), old]).unwrap();

        let rows = read_result_rows(&raw).expect("old keys are dropped, not refused");
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].adam_core_rust_chi2, Some(1.5));
        let versions = rows[0].tool_versions.as_ref().unwrap();
        assert_eq!(
            versions.keys().collect::<Vec<_>>(),
            ["adam-core-rust", "kete"]
        );
        assert_eq!(rows[0].unsupported_by("layup"), Some("self-perturber"));
        assert_eq!(rows[0].unsupported_by(REMOVED_ADAM_CORE_TOOL), None);
        assert_eq!(
            rows[1], kept,
            "a row without the old keys is read unchanged"
        );

        let mut values: Vec<serde_json::Value> = serde_json::from_str(&raw).unwrap();
        assert_eq!(drop_removed_fields(&mut values), 2);
        assert_eq!(drop_removed_fields(&mut values), 0, "idempotent");
    }

    /// Only the removed channel's keys are dropped: an unknown key of any other name, the Rust
    /// channel's prefix included, is still refused by the typed read.
    #[test]
    fn a_row_with_some_other_unknown_key_is_still_refused_beside_the_old_adam_core_keys() {
        for key in ["frobnicate", "adam_core_rust_no_such_field", "adamcore_x"] {
            let mut row = serde_json::to_value(ValidationResult::empty()).unwrap();
            row["adam_core_vs_horizons_km"] = serde_json::json!(0.27);
            row[key] = serde_json::json!(1);
            let raw = serde_json::to_string(&[row]).unwrap();
            let err = read_result_rows(&raw).expect_err(key);
            assert!(err.to_string().contains(key), "{key}: {err}");
        }
    }

    #[test]
    fn channel_constants_match_existing_jsons() {
        // Cross-check the constants against the values written by the
        // existing channel runners. If anyone renames a channel, this
        // test wedges the rename until every consumer is updated.
        assert_eq!(channels::RUST, "rust");
        assert_eq!(channels::PYTHON, "python");
        assert_eq!(channels::C, "c");
        assert_eq!(channels::CLI, "cli");
        assert_eq!(channels::CORE, "core");
        assert_eq!(channels::ASSIST, "assist");
        assert_eq!(channels::FINDORB, "findorb");
        assert_eq!(channels::KETE, "kete");
        assert_eq!(channels::PLAN, "plan");
    }

    // ── Solve-for dispositions (0.10 engine line) ───────────────────

    /// A row from before these fields existed must still deserialize.
    ///
    /// Every archived channel JSON in `results/` predates them, and the
    /// report reads those files with the current schema. `deny_unknown_fields`
    /// makes the reverse direction strict, so the `#[serde(default)]` on
    /// each new field is the only thing keeping old runs readable.
    #[test]
    fn rows_without_solve_metadata_still_deserialize() {
        let mut row = ValidationResult::empty();
        row.object = "Apophis".to_string();
        row.test_type = test_types::ORBIT_DETERMINATION.to_string();
        let json = serde_json::to_string(&row).unwrap();
        // Absent from the wire entirely, not present-and-null.
        assert!(
            !json.contains("od_disposition_marsden"),
            "an unset disposition must not be serialized: {json}"
        );
        assert!(!json.contains("od_warnings"), "{json}");
        assert!(!json.contains("od_joint_covariance_width"), "{json}");
        let back: ValidationResult = serde_json::from_str(&json).unwrap();
        assert_eq!(back.od_disposition_marsden, None);
        assert_eq!(back.od_joint_covariance_width, None);
        assert!(back.od_warnings.is_empty());
    }

    /// Populated dispositions round-trip by value, including the
    /// three-state distinction the fields exist to carry.
    #[test]
    fn solve_metadata_round_trips() {
        let mut row = ValidationResult::empty();
        row.od_disposition_marsden = Some("solved".to_string());
        row.od_disposition_dt = Some("considered".to_string());
        row.od_disposition_amrat = Some("fixed".to_string());
        row.od_disposition_thrust = vec!["solved".to_string(), "considered".to_string()];
        row.od_solve_for_used = Some("state_and_nongrav".to_string());
        row.od_warnings = vec!["dropped a supplied prior cross term".to_string()];
        row.od_joint_covariance_width = Some(9);

        let json = serde_json::to_string(&row).unwrap();
        let back: ValidationResult = serde_json::from_str(&json).unwrap();
        assert_eq!(back.od_disposition_marsden.as_deref(), Some("solved"));
        // `considered` must survive as itself: collapsing it to either
        // `solved` or `fixed` would change what the row's σ means.
        assert_eq!(back.od_disposition_dt.as_deref(), Some("considered"));
        assert_eq!(back.od_disposition_amrat.as_deref(), Some("fixed"));
        assert_eq!(back.od_disposition_thrust, vec!["solved", "considered"]);
        assert_eq!(back.od_solve_for_used.as_deref(), Some("state_and_nongrav"));
        assert_eq!(back.od_warnings.len(), 1);
        assert_eq!(back.od_joint_covariance_width, Some(9));
    }

    /// The new fields must stay out of the plan contract.
    ///
    /// `empyrean-core` pins an older schema and deserializes the plan with
    /// `deny_unknown_fields`; a field that reached a plan row would break
    /// the reference channel outright. The whitelist is what prevents it,
    /// so assert the exclusion rather than trusting it.
    #[test]
    fn solve_metadata_is_not_carried_into_the_plan() {
        for key in [
            "od_disposition_marsden",
            "od_disposition_dt",
            "od_disposition_amrat",
            "od_disposition_thrust",
            "od_solve_for_used",
            "od_warnings",
            "od_joint_covariance_width",
        ] {
            assert!(
                !crate::plan::PLAN_CARRIED_KEYS.contains(&key),
                "{key} must not be in the plan contract — empyrean-core pins \
                 an older schema and denies unknown fields"
            );
            assert!(
                !crate::plan::PLAN_CLEARED_KEYS.contains(&key),
                "{key} must not be a cleared plan key either"
            );
        }
    }

    // ── Per-method uncertainty axis (0.10 engine line) ──────────────

    /// The method tags are a wire contract shared with the engine and the
    /// report; a rename here must wedge until every consumer is updated. The
    /// Monte-Carlo sample count and seed are separate schema constants — the
    /// tag carries no number.
    #[test]
    fn uncertainty_mode_constants_match_canonical_tags() {
        use uncertainty_modes::*;
        assert_eq!(NONE, "none");
        assert_eq!(FIRST_ORDER, "first_order");
        assert_eq!(SECOND_ORDER, "second_order");
        assert_eq!(AUTO, "auto");
        assert_eq!(SIGMA_POINT, "sigma_point");
        assert_eq!(MONTE_CARLO, "monte_carlo");
        assert_eq!(GAUSSIAN_MIXTURE, "gaussian_mixture");
        // The sample count and seed ride the schema, not the tag: fixed
        // suite-wide so a Monte-Carlo row stays comparable across runs.
        assert_eq!(MONTE_CARLO_SAMPLE_COUNT, 100);
        // The seed is a single fixed suite-wide value (the ASCII of EMPYREAN).
        assert_eq!(MONTE_CARLO_SEED, 0x454D_5059_5245_414E);
    }

    /// The method vocabulary is exactly the seven methods, and the plan's axis
    /// ([`crate::plan::PLAN_UNCERTAINTY_AXES`]) is their `detection_on` arm, in
    /// the plan's own order. Re-adding the old covariance suffix or a sample
    /// count to a method, or dropping one, turns this red.
    #[test]
    fn uncertainty_mode_vocabulary_is_exactly_the_seven_plan_tags() {
        use uncertainty_modes as um;
        // In the plan's axis order: state-only first, then the covariance
        // methods, the adaptive method, the sampled methods, and the mixture.
        let methods = [
            um::NONE,
            um::FIRST_ORDER,
            um::SECOND_ORDER,
            um::AUTO,
            um::SIGMA_POINT,
            um::MONTE_CARLO,
            um::GAUSSIAN_MIXTURE,
        ];
        assert_eq!(methods, um::METHODS);
        // The plan's whitelist is those seven methods under the detection_on
        // arm, in the same order — no tag lives outside the plan's axis.
        assert_eq!(crate::plan::PLAN_UNCERTAINTY_AXES.len(), methods.len());
        for (axis, method) in crate::plan::PLAN_UNCERTAINTY_AXES
            .iter()
            .zip(methods.iter())
        {
            assert_eq!(*axis, um::compose(method, um::DETECTION_ON).as_str());
        }
    }

    /// Populated per-method output fields must survive a JSON round-trip, and
    /// each must be omitted entirely when `None` so a first-order / f64 row
    /// keeps its pre-0.10 bytes.
    #[test]
    fn method_output_fields_round_trip_and_omit_when_none() {
        let none = ValidationResult::empty();
        let s_none = serde_json::to_string(&none).unwrap();
        for key in [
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
        ] {
            assert!(!s_none.contains(key), "{key} must be omitted when None");
        }

        let mut r = ValidationResult::empty();
        r.test_type = test_types::PROPAGATION.into();
        r.propagation_uncertainty = Some(uncertainty_modes::GAUSSIAN_MIXTURE.into());
        r.resolved_method = Some("mixture".into());
        r.cov_kind = Some(3);
        r.cov_joint_width = Some(6);
        r.cov_tri = Some(vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        r.orbit_delivered = Some(true);
        r.orbit_status = Some("delivered".into());
        r.mix_n_components_total = Some(3);
        r.mix_weight_delivered = Some(0.79);
        r.mix_n_failed = Some(0);
        r.mix_n_unresolved = Some(0);
        r.mix_n_curvature_refused = Some(1);
        r.mix_n_sky_linearization_refused = Some(0);
        let s = serde_json::to_string(&r).unwrap();
        assert!(s.contains("resolved_method"));
        assert!(s.contains("mix_n_sky_linearization_refused"));
        let r2: ValidationResult = serde_json::from_str(&s).unwrap();
        assert_eq!(r, r2);
    }

    /// The destruction-probability bound, onset and not-measured fields are optional on read
    /// (a file written before them reads with each empty) and omitted when
    /// empty (those bytes are unchanged), and a populated row round-trips.
    #[test]
    fn destruction_probability_bound_fields_read_old_files_and_round_trip() {
        let none = ValidationResult::empty();
        let s_none = serde_json::to_string(&none).unwrap();
        for key in [
            "od_destruction_probabilities_upper",
            "\"destruction_probability\"",
            "destruction_probability_upper",
            "destruction_onset_mjd_tdb",
            "destruction_n_perigees",
            "destruction_probability_not_measured",
        ] {
            assert!(!s_none.contains(key), "{key} must be omitted when empty");
        }
        // An old file has none of the keys and still reads, each empty.
        let old: ValidationResult = serde_json::from_str(&s_none).unwrap();
        assert!(old.od_destruction_probabilities_upper.is_empty());
        assert_eq!(old.destruction_probability_upper, None);
        assert_eq!(old.destruction_probability_not_measured, None);

        let mut r = ValidationResult::empty();
        r.od_destruction_probabilities = vec![0.139];
        r.od_destruction_probabilities_upper = vec![0.506];
        r.destruction_probability = Some(0.139);
        r.destruction_probability_upper = Some(0.506);
        r.destruction_onset_mjd_tdb = Some(61000.125);
        r.destruction_n_perigees = Some(5);
        r.destruction_probability_not_measured = Some(true);
        let s = serde_json::to_string(&r).unwrap();
        for key in [
            "od_destruction_probabilities_upper",
            "destruction_onset_mjd_tdb",
            "destruction_n_perigees",
        ] {
            assert!(s.contains(key), "{key}");
        }
        let r2: ValidationResult = serde_json::from_str(&s).unwrap();
        assert_eq!(r, r2);
    }

    /// The fit-verdict, transport, destruction and mixture-detail fields are
    /// channel outputs, not plan inputs: none may be carried into the plan or be
    /// a cleared plan key.
    #[test]
    fn engine_verdict_fields_are_not_carried_into_the_plan() {
        let keys = [
            "od_fit_acceptable",
            "od_fit_epoch_mjd_tdb",
            "od_delivery",
            "od_transport_method",
            "od_transport_auto_basis",
            "od_destruction_bodies",
            "od_destruction_epochs_mjd_tdb",
            "od_destruction_probabilities",
            "od_destruction_probabilities_upper",
            "od_covariance_mean_offset",
            "od_residuals_acceptable",
            "od_kept_coverage_ok",
            "od_kept_coverage_value",
            "od_kept_coverage_threshold",
            "od_non_grav_selection",
            "od_cr_area_to_mass",
            "od_cr_area_to_mass_sigma",
            "mix_weight_flown",
            "mix_n_zone_missed",
            "mix_retained_depth",
            "mix_split_criterion",
            "destruction_probability",
            "destruction_probability_upper",
            "destruction_onset_mjd_tdb",
            "destruction_n_perigees",
            "destruction_probability_not_measured",
        ];
        assert_eq!(keys.len(), 26);
        for key in keys {
            assert!(
                !crate::plan::PLAN_CARRIED_KEYS.contains(&key),
                "{key} must not be in the plan contract"
            );
            assert!(
                !crate::plan::PLAN_CLEARED_KEYS.contains(&key),
                "{key} must not be a cleared plan key either"
            );
        }
    }

    /// The per-method output fields are channel outputs, not plan inputs; they
    /// must stay out of the plan contract. `empyrean-core` pins an older schema
    /// and deserializes the plan with `deny_unknown_fields`, so a field that
    /// reached a plan row would break the reference channel outright.
    #[test]
    fn method_output_fields_are_not_carried_into_the_plan() {
        for key in [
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
        ] {
            assert!(
                !crate::plan::PLAN_CARRIED_KEYS.contains(&key),
                "{key} must not be in the plan contract"
            );
            assert!(
                !crate::plan::PLAN_CLEARED_KEYS.contains(&key),
                "{key} must not be a cleared plan key either"
            );
        }
    }

    /// find_orb's own error is a ran-but-no-fit arc with its text as the reason, the pointer
    /// to a log the page does not carry dropped and nothing else cut; a row with an RMS and an
    /// error is not a fit; a row with neither a fit, a count nor an error was never handed to it.
    /// layup's error reads as its run and exception, never a traceback frame, and says where the
    /// runner cut it. The shapes are run 7's: orbitfit's last three output lines joined with
    /// " | " and cut at 400 characters. Mutations: show the first piece instead of the last, or
    /// drop the "…", and an assert fails.
    #[test]
    fn a_layup_error_shows_its_exception_and_where_the_runner_cut_it() {
        let mut r = ValidationResult::empty();
        assert_eq!(r.layup_error_shown(), None);
        let frame = format!(
            "  File \"/home/runner/work/{}/layup/utilities/data_processing_utilities.py\", line 633, in create_chunks",
            "x/".repeat(109)
        );
        let full = format!(
            "orbitfit exit 1: {frame} |     raise ValueError(\"At least one object has more rows than the max allowed number of rows\")"
        );
        let stored: String = full.chars().take(LAYUP_ERROR_CAP_CHARS).collect();
        // The runner's cut lands inside the message, as on run 7.
        assert!(full.chars().count() > LAYUP_ERROR_CAP_CHARS);
        assert!(
            stored.contains("raise ValueError(\"At least one object has more rows")
                && !stored.contains("number of rows"),
            "{stored}"
        );
        r.layup_error = Some(stored);
        let shown = r.layup_error_shown().unwrap();
        assert!(
            shown.starts_with("orbitfit exit 1: ValueError: At least one object has more rows"),
            "{shown}"
        );
        assert!(shown.ends_with('\u{2026}'), "the runner cut it: {shown}");
        assert!(
            !shown.contains("File \"") && !shown.contains("/home/"),
            "{shown}"
        );
        // An uncut error with an exception line keeps it whole, with no "…".
        r.layup_error = Some(
            "orbitfit exit 1:   File \"a.py\", line 729, in send |     raise ConnectionError(e) | \
             requests.exceptions.ConnectionError: HTTPSConnectionPool(host='ssd.jpl.nasa.gov', port=443)"
                .to_string(),
        );
        assert_eq!(
            r.layup_error_shown().as_deref(),
            Some(
                "orbitfit exit 1: requests.exceptions.ConnectionError: \
                 HTTPSConnectionPool(host='ssd.jpl.nasa.gov', port=443)"
            )
        );
        // A string prefix and a `from` cause are source, not message.
        r.layup_error = Some(
            "orbitfit exit 1:   File \"a.py\", line 9, in f |     raise RuntimeError(f\"no rows for {name}\") from e"
                .to_string(),
        );
        assert_eq!(
            r.layup_error_shown().as_deref(),
            Some("orbitfit exit 1: RuntimeError: no rows for {name}")
        );
        // An error with no traceback is shown as written.
        r.layup_error = Some("orbitfit exit 1: ValueError: too many rows".to_string());
        assert_eq!(
            r.layup_error_shown().as_deref(),
            Some("orbitfit exit 1: ValueError: too many rows")
        );
    }

    /// Mutation: drop `findorb_failure_reason` from `findorb_no_fit_reason` and the first assert
    /// fails.
    #[test]
    fn a_find_orb_error_is_no_fit_with_its_own_reason() {
        let mut r = ValidationResult::empty();
        assert!(!r.findorb_attempted() && !r.findorb_is_a_fit());
        r.findorb_error = Some("find_orb produced no solution (see log above)".to_string());
        assert_eq!(
            r.findorb_no_fit_reason().as_deref(),
            Some("find_orb produced no solution")
        );
        assert!(r.findorb_attempted() && !r.findorb_is_a_fit());
        // An error beside an RMS is still no fit.
        r.findorb_rms_residual = Some(0.4);
        assert!(!r.findorb_is_a_fit());
        // Text that is only the pointer is kept; text with the pointer mid-way is verbatim.
        r.findorb_error = Some("(see log above)".to_string());
        assert_eq!(
            r.findorb_failure_reason().as_deref(),
            Some("(see log above)")
        );
        r.findorb_error = Some("exit 2 (see log above) then more".to_string());
        assert_eq!(
            r.findorb_failure_reason().as_deref(),
            Some("exit 2 (see log above) then more")
        );
        // No error, an RMS and coverage over the floor: a fit.
        r.findorb_error = None;
        r.findorb_n_obs_used = Some(90);
        r.findorb_n_obs_rejected = Some(10);
        assert!(r.findorb_is_a_fit());
    }

    /// A file saved when find_orb propagated its own fit has those offsets cleared; a row that
    /// records the catalog state as its start keeps them; time and fit fields are never touched.
    /// Mutation: make the function a no-op and the first assert fails.
    #[test]
    fn find_orbs_offsets_count_only_where_the_row_starts_from_the_catalog_state() {
        let mk = |start: Option<&str>| {
            let mut r = ValidationResult::empty();
            r.test_type = "propagation".into();
            r.findorb_vs_horizons_km = Some(3.5e8);
            r.emp_vs_findorb_km = Some(1.0);
            r.findorb_separation_arcsec = Some(2.0);
            r.findorb_time_ms = Some(12.0);
            r.findorb_rms_residual = Some(0.3);
            if let Some(s) = start {
                let kv = [("propagation_start".to_string(), s.to_string())].into();
                r.tool_settings = Some([("findorb".to_string(), kv)].into());
            }
            r
        };
        let mut rows = vec![
            mk(None),
            mk(Some("its own fit")),
            mk(Some(FINDORB_PROPAGATION_START)),
        ];
        assert_eq!(withhold_findorb_fit_propagations(&mut rows), 2);
        for r in &rows[..2] {
            assert!(!r.has_findorb_propagation_offsets(), "{r:?}");
            assert_eq!(r.findorb_time_ms, Some(12.0), "time spent is real");
            assert_eq!(r.findorb_rms_residual, Some(0.3));
        }
        assert!(rows[2].has_findorb_propagation_offsets());
        assert_eq!(withhold_findorb_fit_propagations(&mut rows), 0);
        // The runner writes the same words.
        let src = include_str!("../runners/findorb/findorb_common.py");
        assert!(src.contains(&format!(
            "PROPAGATION_START = \"{FINDORB_PROPAGATION_START}\""
        )));
    }
}
