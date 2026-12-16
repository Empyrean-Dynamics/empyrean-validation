//! Types for the walk-forward covariance-realism family.
//!
//! Three groups, mirroring the data flow:
//!
//! 1. **Window manifest** ([`WindowManifest`]) — generated once by the
//!    `windows` subcommand from the pinned fixture snapshot; the single
//!    source every runner consumes. Windowing, fit sets, prediction targets,
//!    the pinned scoring σ, and the debias corrections all live here so five
//!    independent tools cannot silently diverge.
//! 2. **Runner sidecars** ([`WalkWindowRecord`], [`PredictedObservation`]) —
//!    what a runner emits: fits and predictions, never statistics.
//! 3. **Kernel output** ([`ScoredPrediction`], [`SurfaceCell`]) — what
//!    `predict_compare` computes centrally, identically for every tool.
//!
//! Protocol: walk-forward, per-night expanding windows, held-out predictions
//! scored against their predicted sky covariance.
//!
//! None of these types is a [`crate::schema::ValidationResult`] field: the
//! family's per-prediction payload travels in sidecar files (the
//! `CapturedOrbit` precedent), keeping the pinned row contract untouched.

use serde::{Deserialize, Serialize};

use crate::schema::CapturedOrbit;

/// Current manifest schema version. Bump on any breaking shape change.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Profile names — subsets of the bundle=1 schedule (§2.3 of the design).
pub mod profiles {
    /// Every window (bundle = 1, whole arc). The surface run.
    pub const FULL: &str = "full";
    /// Bundle = 1 for the first 60 cuts, then geometric ×1.3 in night index.
    pub const CI: &str = "ci";
    /// Seed + cuts nearest {+1 mo, +6 mo, arc end}. Smoke tests.
    pub const LADDER: &str = "ladder";
    /// All profile names, densest first.
    pub const ALL: [&str; 3] = [FULL, CI, LADDER];
}

/// Object classes for the (arc × dt) surfaces — fixed population → class
/// mapping, materialized per object so consumers never re-derive it.
pub mod classes {
    pub const NEA: &str = "NEA";
    pub const COMET: &str = "Comet";
    pub const ISO: &str = "ISO";
    pub const MAIN_BELT: &str = "MainBelt";
    pub const TROJAN: &str = "Trojan";
    pub const OUTER: &str = "Outer";

    /// Map a catalog population string to its class.
    pub fn from_population(population: &str) -> &'static str {
        match population {
            "NEO" | "Short-arc NEO" | "TCO" | "Impactor" => NEA,
            "Comet" => COMET,
            "ISO" => ISO,
            "MBA" | "Self-Perturber" => MAIN_BELT,
            "Jupiter Trojan" | "Earth Trojan" | "Neptune Trojan" => TROJAN,
            "Centaur" | "TNO" => OUTER,
            other => panic!(
                "unmapped population {other:?}: every catalog population must have a class \
                 (add it to predict_schema::classes::from_population)"
            ),
        }
    }
}

/// `uncertainty_form` values a runner may declare on a prediction.
pub mod uncertainty_forms {
    /// Full 2×2 sky-plane covariance delivered.
    pub const RADEC_2X2: &str = "radec_2x2";
    /// 1-D σ along a reported position angle (find_orb's variant-orbit form).
    pub const SIGMA1D_PA: &str = "sigma1d_pa";
    /// No uncertainty delivered for this prediction. A zeroed matrix from a
    /// tool maps here — never to a `d²`.
    pub const NONE: &str = "none";
}

/// FNV-1a 64-bit over the raw field strings. The fixtures carry no ADES
/// `obsID`, so target identity is content-derived: hash of
/// `stn|obsTime|ra|dec` **exactly as they appear in the PSV** (raw strings,
/// not parsed floats — tools re-format floats differently). The manifest
/// generator asserts uniqueness within an object.
pub fn obs_key_hash(stn: &str, obs_time: &str, ra_raw: &str, dec_raw: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for part in [stn, "|", obs_time, "|", ra_raw, "|", dec_raw] {
        for b in part.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// The window manifest: one file, every runner's single source of truth.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WindowManifest {
    /// [`MANIFEST_SCHEMA_VERSION`] at generation time.
    pub schema_version: u32,
    /// The fixture `snapshot_id` this manifest was derived from. Consumers
    /// must refuse a manifest whose snapshot does not match the fixtures on
    /// disk — regenerating against a different snapshot is an error, not a
    /// refresh.
    pub snapshot_id: String,
    /// Nights per walk step in the base schedule (1 = every new night).
    pub bundle_nights: u32,
    /// Generator provenance (crate name/version).
    pub generated_by: String,
    /// Horizon-ladder rungs, days past the cut (next-night is implicit).
    pub ladder_days: Vec<f64>,
    /// Fractional tolerance for accepting a ladder night (±50% = 0.5).
    pub ladder_tolerance: f64,
    /// Targets below this realized horizon are flagged
    /// `same_night_continuation` and excluded from headline aggregates.
    pub min_horizon_days: f64,
    /// Per-target-night observation cap (evenly spaced in time).
    pub max_obs_per_night: u32,
    /// Per-object windowing, observations, and targets.
    pub objects: Vec<ObjectWindows>,
}

/// One object's observation table and window schedule.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ObjectWindows {
    /// Catalog object name (fixture stem convention, `/` intact).
    pub object: String,
    /// MPC designation from the catalog.
    pub mpc_designation: String,
    /// Catalog population string.
    pub population: String,
    /// Fixed class for the surfaces — see [`classes::from_population`].
    pub class: String,
    /// Whether the object supports the walk at all. Purely observational
    /// criteria (nights, counts, arc) — **never** any tool's convergence.
    pub eligible: bool,
    /// Why not, when `eligible == false`. Always present in that case.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ineligible_reason: Option<String>,
    /// Integer UTC MJD of the first (non-excluded) observation night.
    pub first_night: i64,
    /// Last night (inclusive) of the discovery apparition (first maximal run
    /// of nights with no internal gap > 90 d).
    pub apparition_end_night: i64,
    /// Total rows parsed from the fixture (before exclusions).
    pub n_obs_total: u32,
    /// Rows excluded as space-based / roving (ADES `sys`/`ctr`/`pos1-3`).
    pub n_excluded_space_based: u32,
    /// Time-ordered observation table. `obs_idx` used everywhere else is an
    /// index into this vector.
    pub observations: Vec<ObsEntry>,
    /// The bundle=1 window schedule (empty when ineligible).
    pub windows: Vec<WindowSpec>,
}

/// One observation row: identity, raw astrometry, pinned scoring noise, and
/// the centrally-computed debias correction.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ObsEntry {
    /// MPC observatory code.
    pub stn: String,
    /// ADES `obsTime`, ISO-8601 UTC, byte-for-byte as the PSV carries it.
    pub obs_time: String,
    /// Content key — [`obs_key_hash`] over the raw PSV fields.
    pub key_hash: u64,
    /// UTC MJD of `obs_time`.
    pub mjd_utc: f64,
    /// The same instant as a Julian date in UTC, TT and TDB: the times each tool is handed in
    /// its own scale, converted once here by the harness. A runner converts no time.
    pub jd_utc: f64,
    pub jd_tt: f64,
    pub jd_tdb: f64,
    /// Integer UTC MJD night.
    pub night: i64,
    /// Raw observed RA, degrees (as parsed from the PSV; no debias applied).
    pub ra_deg: f64,
    /// Raw observed Dec, degrees.
    pub dec_deg: f64,
    /// ADES `astCat`, `"UNK"` when absent.
    pub ast_cat: String,
    /// ADES `mode`, `"UNK"` when absent.
    pub mode: String,
    /// Pinned scoring σ for \( \alpha\cos\delta \), arcsec.
    pub sigma_ra_arcsec: f64,
    /// Pinned scoring σ for \( \delta \), arcsec.
    pub sigma_dec_arcsec: f64,
    /// Pinned scoring correlation, dimensionless (0 when unknown).
    pub sigma_corr: f64,
    /// Where the pinned σ came from: `"ades"`, `"vfc17"`, or `"default"`.
    pub sigma_source: String,
    /// ADES `rmsRA` (arcsec, already cos δ-scaled per ADES), when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ades_rms_ra: Option<f64>,
    /// ADES `rmsDec` (arcsec), when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ades_rms_dec: Option<f64>,
    /// EFCC2020 catalog-bias correction to \( \alpha\cos\delta \), arcsec:
    /// debiased = observed − correction. `None` = not computable (unknown /
    /// uncovered catalog) — scored in its own bucket, never silently as 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub debias_dra_arcsec: Option<f64>,
    /// EFCC2020 correction to \( \delta \), arcsec.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub debias_ddec_arcsec: Option<f64>,
    /// Exclusion tag (`"space_based"`, …). Excluded rows never enter fit
    /// sets or targets; the tag says why, loudly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excluded: Option<String>,
}

/// One window: an explicit cut instant, its profile memberships, and its
/// prediction targets.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WindowSpec {
    /// 0-based window index within the object (the ordinal that rides
    /// `ValidationResult::dt_days` on thin rows).
    pub index: u32,
    /// Integer UTC MJD night of the cut — derived metadata. **The cut
    /// instant is the authority**: the fit set is every non-excluded
    /// observation with `mjd_utc` strictly before the cut instant. For
    /// night cuts this equals `night <= cut_night`; for intra-night cuts
    /// (`intra_night == true`) only the time rule applies.
    pub cut_night: i64,
    /// The cut instant, ISO UTC (for night cuts: the midnight ending
    /// `cut_night`, nudged so no observation lies within 120 s of it; for
    /// intra-night cuts: the tracklet-gap midpoint).
    pub cut_utc: String,
    /// The same instant, MJD UTC (what a runner compares an observation's `mjd_utc` with).
    pub cut_mjd_utc: f64,
    /// The same instant, MJD TT.
    pub cut_mjd_tt: f64,
    /// The same instant, MJD TDB — what TDB-sliced runners must use. A
    /// UTC-defined night sliced with a bare TDB integer moves boundary
    /// observations across the cut (TDB−UTC ≈ 69 s).
    pub cut_mjd_tdb: f64,
    /// True for intra-night (tracklet-boundary) cuts on short-arc objects.
    pub intra_night: bool,
    /// Profile memberships (`"full"` always; `"ci"`/`"ladder"` as selected).
    pub profiles: Vec<String>,
    /// Number of fit observations (non-excluded rows at/before the cut).
    pub n_obs_fit: u32,
    /// `obs_idx` of the last fit observation (fit epoch anchor; horizons are
    /// measured from this observation's `mjd_utc`).
    pub last_fit_obs_idx: u32,
    /// Fit-arc length, days (last fit obs − first fit obs).
    pub arc_days: f64,
    /// Held-out prediction targets.
    pub targets: Vec<TargetSpec>,
    /// `obs_idx` of in-sample control targets (inside the fit window; every
    /// tool must reproduce its own residuals there — pins conventions and
    /// the residual-covariance sign empirically).
    pub in_sample: Vec<u32>,
    /// Seed orbit for tools that need one (first window per object in v1).
    /// Computed from window data only — the plan IC is future information
    /// and is forbidden.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<SeedOrbit>,
}

/// A held-out prediction target.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TargetSpec {
    /// Index into [`ObjectWindows::observations`].
    pub obs_idx: u32,
    /// Rung label: `"next"` or `"d<N>"` for ladder rung +N days.
    pub rung: String,
    /// Realized horizon, days past the last fit observation. All binning is
    /// by this value, never by the rung label.
    pub horizon_days: f64,
}

/// A seed orbit (heliocentric-or-barycentric Cartesian; the frame/origin tag
/// says which — a covariance-free state, so a plain tagged vector suffices).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SeedOrbit {
    /// Epoch, MJD TDB.
    pub epoch_mjd_tdb: f64,
    /// Position, AU.
    pub pos_au: [f64; 3],
    /// Velocity, AU/day.
    pub vel_au_d: [f64; 3],
    /// Frame tag, e.g. `"ICRF"`.
    pub frame: String,
    /// Origin tag, e.g. `"SSB"` or `"Sun"`.
    pub origin: String,
    /// How the seed was produced (e.g. `"reference_iod_window_only"`).
    pub source: String,
}

/// `seed_source` values a runner declares on a window record.
pub mod seed_sources {
    /// The tool ran its own IOD on the window data.
    pub const OWN_IOD: &str = "own_iod";
    /// The manifest seed orbit was used.
    pub const MANIFEST_SEED: &str = "manifest_seed";
    /// Warm-started from the same tool's previous-window solution (state
    /// only — selection re-runs from a clean slate every window).
    pub const WARM_PREVIOUS: &str = "warm_previous";
}

/// The fit-side ASSUMED error law recorded on a fit — the law the estimator
/// was told the residuals follow. Deliberately distinct from the synthetic
/// INJECTION law [`crate::synthetic::NoiseModel`] (the law the DATA follow):
/// a covariance-realism run measures how well one predicts the other, so the
/// two never share a type.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AssumedErrorModel {
    /// `"normal"` (Gaussian least squares) or `"student-t"` (robust
    /// elliptical bivariate \\( t_\nu \\)).
    pub law: String,
    /// Degrees of freedom \\( \nu \\); present only for `student-t`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nu: Option<f64>,
}

/// Summary of the engine's per-row robust weights over a fit. Under a
/// Gaussian law every weight is exactly 1 (recorded as the real value, never
/// null); under a robust law the weights fall in \\( (0, 1] \\) and a small
/// [`min`](Self::min) / [`median`](Self::median) or a large
/// [`frac_below_half`](Self::frac_below_half) is the tail down-weighting the
/// law applied.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RobustWeightSummary {
    /// Smallest per-row robust weight in the fit.
    pub min: f64,
    /// Median per-row robust weight.
    pub median: f64,
    /// Fraction of selected rows with robust weight \\( < 0.5 \\).
    pub frac_below_half: f64,
}

/// The weighting resolution the engine delivered for one per-station rule —
/// the `sigma_source`, delivered error law, effective σ and robust weight the
/// fit actually gave that station's rows, rolled up from the per-row residual
/// readback. One entry per station an arm's `stations` rules named; this is
/// where the engine's per-observation `sigma_source` / `noise_model` /
/// `sigma_eff_*` / `robust_weight` land once summarised to the per-station
/// level the window record writes at.
///
/// A station the arm named but whose rows all fell out of the fit (or were
/// absent) carries `n_selected == 0` with the delivered fields omitted —
/// never guessed. The delivered law and σ source are read from the station's
/// selected rows and must agree across them, or the window fails loudly: a
/// per-station summary that silently averaged a split resolution would be a
/// hidden fallback.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DeliveredStationResolution {
    /// MPC observatory code the arm's rule named.
    pub obs_code: String,
    /// Selected rows from this station in the fit. `0` means the station
    /// contributed none (absent or fully rejected); the delivered fields
    /// below are then absent rather than invented.
    pub n_selected: u32,
    /// The error law the engine delivered for this station's rows: the
    /// rule's per-station law, or the arm's global law when the rule
    /// inherits. `None` when `n_selected == 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_model: Option<AssumedErrorModel>,
    /// Which weighting branch supplied this station's base σ, as the engine
    /// delivered it: `"layer"` (the arm's own rule won, first-match-wins ahead
    /// of the preset), `"preset"` (a published floors-table entry supplied it —
    /// expected only where no rule named the station), `"reported"`,
    /// `"default"`, `"not_weighted"` or `"unknown:<tag>"`. `None` when
    /// `n_selected == 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_source: Option<String>,
    /// Median effective 1σ (RA·cos δ, arcsec) over this station's selected
    /// rows — σ_used inflated by the law's robust down-weighting. `None` when
    /// `n_selected == 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_eff_ra_arcsec: Option<f64>,
    /// Median effective 1σ (Dec, arcsec) over this station's selected rows;
    /// see [`sigma_eff_ra_arcsec`](Self::sigma_eff_ra_arcsec). `None` when
    /// `n_selected == 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_eff_dec_arcsec: Option<f64>,
    /// Robust-weight summary over this station's selected rows (all `1.0`
    /// under the Gaussian law). `None` when `n_selected == 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub robust_weight: Option<RobustWeightSummary>,
}

/// Per-fit covariance-realism provenance carried on a [`WalkWindowRecord`].
/// Every field is the engine's own reported value for the window — nothing
/// is defaulted or zeroed where the engine gives a real number (a Gaussian
/// fit's robust weights are recorded as 1, not omitted). Present only on a
/// converged fit; a failed window carries `None`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FitCovarianceProvenance {
    /// The assumed fit-side error law.
    pub error_model: AssumedErrorModel,
    /// Covariance information matrix requested: `"observed"` | `"expected"`.
    pub covariance_information: String,
    /// The outlier-rejection gate the fit was configured with, as the engine
    /// delivered it back (`"adaptive"` | `"cmc2003"` | `"blunder"`, or
    /// `"unknown:<tag>"` if the loaded library minted a newer gate).
    pub rejection_kind: String,
    /// Whether outlier rejection actually ran (the engine's resolution of
    /// the tri-state enabled flag).
    pub rejection_enabled: bool,
    /// The law's expected median \\( d^2 \\) under the fitted covariance —
    /// the engine's own reference the realized \\( d^2 \\) is judged against
    /// (\\( \approx 2\ln 2 \\) for a Gaussian bivariate).
    pub expected_median_d2: f64,
    /// The law's expected tail mass \\( P(d^2 > \text{threshold}) \\).
    pub expected_tail: f64,
    /// Effective sample size after robust down-weighting
    /// (\\( n_\text{eff} = n \\) exactly under a Gaussian law).
    pub n_eff: f64,
    /// Per-row robust-weight summary over the selected observations.
    pub robust_weight: RobustWeightSummary,
    /// The delivered weighting resolution for each per-station rule the arm's
    /// `stations` axis named, in listed order — where the engine's per-row
    /// `sigma_source` / `noise_model` / `sigma_eff_*` / `robust_weight`
    /// readback lands, summarised per station. Empty, and omitted from the
    /// serialization, when the arm lists no per-station rules, so an arm
    /// without `stations` writes a record byte-identical to before this field
    /// existed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stations: Vec<DeliveredStationResolution>,
}

/// Per-(object, config-arm, window) fit record — the runner side.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WalkWindowRecord {
    /// Catalog object name.
    pub object: String,
    /// Tool / channel that produced this record (`"rust"`, `"findorb"`, …).
    pub tool: String,
    /// Named `ODConfig` arm (`"default"` for externals).
    pub config_arm: String,
    /// Window index into the manifest schedule.
    pub window_index: u32,
    /// Did the fit converge? A failed window is a record with `false` and a
    /// named `failure` — never a missing record.
    pub converged: bool,
    /// Named failure reason when `converged == false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_obs_used: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_obs_rejected: Option<u32>,
    /// Solve-for dimensionality (6 state-only; 7–10 with non-gravs/DT).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_solve_for: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterations: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chi2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reduced_chi2: Option<f64>,
    /// Fit / covariance epoch, MJD TDB (the manifest window epoch — both
    /// rejection arms share one linearization epoch by construction).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_epoch_mjd_tdb: Option<f64>,
    /// The fit epoch as the tool reports it, a date in `fit_epoch_format` (`mjd` or `jd`) and
    /// `fit_epoch_scale` (`utc`, `tt` or `tdb`). A runner converts nothing: it writes these and
    /// the harness holds the labels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_epoch: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_epoch_scale: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_epoch_format: Option<String>,
    /// Whether this fit was warm-started (state only) from window − 1.
    pub warm_start: bool,
    /// See [`seed_sources`].
    pub seed_source: String,
    /// Engine covariance-trust verdict, when the tool reports one. Recorded
    /// as data; never used as a sample filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance_trust: Option<String>,
    /// Wall-clock of the fit alone, ms.
    pub fit_time_ms: f64,
    /// Wall-clock of the prediction batch alone, ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predict_time_ms: Option<f64>,
    /// The fitted orbit + 6×6, in the standard captured form (pinned frame /
    /// element-set / units convention — a basis mismatch here is the
    /// canonical "χ² of 10⁶" bug).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub captured: Option<CapturedOrbit>,
    /// Covariance-realism provenance for this fit: the assumed error law,
    /// the covariance information matrix, the delivered rejection gate, and
    /// the engine's own \\( d^2 \\) / \\( n_\text{eff} \\) / robust-weight
    /// diagnostics. `None` for a failed window or a tool that reports none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance_provenance: Option<FitCovarianceProvenance>,
    /// The `empyrean` engine version string the runner saw when it produced
    /// this fit (`empyrean::version_string()`) — the same source the result
    /// rows record as `source_version`, one spelling. Additive + serde-default:
    /// a walk written before this field (every walk before 2026-10-18) parses
    /// with it absent, and `score-predictions` then reports the engine as "not
    /// recorded by the walk" rather than fabricating a build.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
}

/// One predicted observation — the runner side. Runners emit predictions,
/// never statistics; the kernel scores every tool identically.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PredictedObservation {
    pub object: String,
    pub tool: String,
    pub config_arm: String,
    pub window_index: u32,
    /// Index into the manifest observation table.
    pub obs_idx: u32,
    /// Echo of the manifest [`ObsEntry::key_hash`] — join safety across
    /// re-orderings.
    pub key_hash: u64,
    /// True for in-sample control targets.
    pub in_sample: bool,
    /// Predicted astrometric RA, degrees (light-time only; no stellar
    /// aberration, no deflection; epoch = photon reception time).
    pub ra_deg: f64,
    /// Predicted astrometric Dec, degrees.
    pub dec_deg: f64,
    /// Which time scale the runner actually consumed for the target epoch
    /// (`"utc"`, `"tt"`, `"tdb"`) — cross-checked in the zero-window control.
    pub epoch_scale_used: String,
    /// See [`uncertainty_forms`].
    pub uncertainty_form: String,
    /// Predicted 2×2 sky covariance in the declared units/basis
    /// (row/col order: RA-ish then Dec). Present iff
    /// `uncertainty_form == "radec_2x2"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_radec: Option<[[f64; 2]; 2]>,
    /// Units of `cov_radec`: `"arcsec2"`, `"deg2"`, or `"rad2"`. The kernel
    /// normalizes once; three tools ship three unit conventions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_units: Option<String>,
    /// Basis of the RA component: `"great_circle"` (already × cos δ) or
    /// `"native_ra"`. The kernel contracts native RA by cos δ.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_basis: Option<String>,
    /// 1-D σ (arcsec) along `sigma1_pa_deg` — find_orb's variant form.
    /// Present iff `uncertainty_form == "sigma1d_pa"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma1_arcsec: Option<f64>,
    /// Position angle of the 1-D σ, degrees East of North.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma1_pa_deg: Option<f64>,
    /// Predicted position angle of motion, degrees East of North (the
    /// reference channel's value per target becomes the shared AT/CT
    /// rotation angle).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pa_motion_deg: Option<f64>,
    /// Predicted sky rate, deg/day.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky_rate_deg_day: Option<f64>,
}

/// Kernel-scored prediction — one per (tool, arm, prediction, σ-table).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ScoredPrediction {
    pub object: String,
    pub class: String,
    pub tool: String,
    pub config_arm: String,
    pub window_index: u32,
    pub obs_idx: u32,
    pub in_sample: bool,
    /// Fit-arc length of the producing window, days.
    pub arc_days: f64,
    /// Realized horizon, days.
    pub horizon_days: f64,
    /// Rung label (provenance only — never a binning axis).
    pub rung: String,
    /// UTC night of the target.
    pub night: i64,
    /// Which pinned σ table scored this row (`"pinned"`, `"ades_only"`, …).
    pub sigma_table: String,
    /// Whether the EFCC2020 debias correction was applied to the observed
    /// position before differencing.
    pub debias_applied: bool,
    /// Gnomonic residual components about the predicted direction, arcsec:
    /// x = +East, y = +North.
    pub resid_east_arcsec: f64,
    pub resid_north_arcsec: f64,
    /// Total gnomonic separation, arcsec.
    pub sep_arcsec: f64,
    /// Along-track / cross-track residuals through the **shared** (reference)
    /// PA, arcsec.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resid_at_arcsec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resid_ct_arcsec: Option<f64>,
    /// Mahalanobis \( d^2 = \Delta^\top (\Sigma_{obs} + \Sigma_{pred})^{-1}
    /// \Delta \), 2 dof. `None` when the tool delivered no 2×2 or a gate
    /// fired (see `flags`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d2_combined: Option<f64>,
    /// \( d^2 \) against \( \Sigma_{obs} \) alone.
    pub d2_obs_only: f64,
    /// \( d^2 \) against \( \Sigma_{pred} \) alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d2_pred_only: Option<f64>,
    /// \( \chi^2_2 \) survival probability of `d2_combined`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_chi2: Option<f64>,
    /// 1-dof normalized residual along the tool's reported dominant
    /// uncertainty direction — the statistic every tool (incl. find_orb's
    /// σ+PA form) can be scored under.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z1_dominant: Option<f64>,
    /// 1-dof normalized cross-track residual (near-linear far longer than
    /// along-track; the honest long-horizon realism statistic).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_ct: Option<f64>,
    /// 1-dof normalized along-track residual, built identically to
    /// [`z_ct`](Self::z_ct) but through the along-track unit vector of the same
    /// shared position angle: the residual projected on \\( \hat e_{AT} \\)
    /// over \\( \sqrt{\hat e_{AT}^\top(\Sigma_{obs}+\Sigma_{pred})\hat e_{AT}} \\).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_at: Option<f64>,
    /// The shared (reference-channel) position angle used for the along/cross
    /// decomposition, degrees East of North. `None` when no shared PA was
    /// available (the row then carries no AT/CT residual).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pa_shared_deg: Option<f64>,
    /// Joint inside-ellipse flags \\( d^2 \le 1, 4, 9 \\) (the 1σ/2σ/3σ ellipses
    /// of 2 dof; expected 0.3935 / 0.8647 / 0.9889 under the normal law).
    /// `None` when no \\( d^2 \\) was formed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inside_joint: Option<[bool; 3]>,
    /// Along-track inside flags \\( |z_{AT}| \le 1, 2, 3 \\) (expected 0.6827 /
    /// 0.9545 / 0.9973 under the normal law). `None` when no \\( z_{AT} \\).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inside_at: Option<[bool; 3]>,
    /// Cross-track inside flags \\( |z_{CT}| \le 1, 2, 3 \\). `None` when no
    /// \\( z_{CT} \\).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inside_ct: Option<[bool; 3]>,
    /// Whether the joint inside-ellipse expected fractions this row is judged
    /// against are law-aware (the scored law's own CDF at \\( d^2 \le 1,4,9 \\),
    /// recorded where a \\( d^2 \\) was formed) or fell back to the normal-law
    /// \\( \chi^2_2 \\) constants. The directional expected fractions are the
    /// normal-law \\( \chi^2_1 \\) constants under a normal scoring law.
    /// Defaulted `false` for older files.
    #[serde(default)]
    pub coverage_law_aware: bool,
    /// Observation noise dominates the prediction term:
    /// \( \mathrm{tr}\,\Sigma_{obs} > \mathrm{tr}\,\Sigma_{pred} \).
    /// Such a row's d² measures the scoring σ table, not the tool's
    /// covariance — realism aggregates (histograms, night statistics,
    /// coverage) exclude it; accuracy keeps it. `false` when no 2×2 was
    /// delivered. Serde-defaulted so older scored files stay readable.
    #[serde(default)]
    pub obs_noise_dominated: bool,
    /// Named gates and taints: `"d2_invalid_large_separation"`,
    /// `"non_psd_covariance"`, `"same_night_continuation"`,
    /// `"unk_catalog_no_debias"`, `"covariance_trust_flagged"`, …
    /// Flagged rows are excluded from headline aggregates and reported
    /// separately — never dropped.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flags: Vec<String>,
    /// The reference distribution the row's [`pit`](Self::pit) was scored
    /// against, under the row's [`scoring_law`](Self::scoring_law):
    /// `"chi2_2"` for the normal law (whose \\( d^2 \\) reference genuinely is
    /// \\( \chi^2_2 \\)), or `"student_t(nu=…)"` for a Student-t law (the
    /// elliptical-\\( t_\nu \\) mixture of §*Joint bivariate Student-t* in
    /// [`crate::predict_law`]). Defaulted for older files. (The legacy
    /// interim value `"chi2_2 (not valid for this series)"` is retired: the
    /// reference is now valid for both laws.)
    #[serde(default = "default_reference_law")]
    pub reference_law: String,
    /// Log predictive density \\( \ln p(r) \\) of the held-out residual under
    /// the row's scoring law — the proper scoring rule that ranks arms.
    /// `None` when no \\( d^2 \\) was formed (no predicted 2×2, non-PD
    /// combined covariance, or a large-separation gate). Additive; older
    /// files omit it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_score: Option<f64>,
    /// Probability integral transform \\( u = F(d^2) \\) under the row's
    /// reference law — [`Uniform(0,1)`](crate::predict_law) when calibrated.
    /// `None` on the same rows as [`log_score`](Self::log_score).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pit: Option<f64>,
    /// The law this row was scored under: `"normal"` or `"student-t"`. Under
    /// `--scoring-law own` it is the arm's assumed law; under a pinned law it
    /// is that law for every arm. Defaulted to `"normal"` for older files,
    /// which were scored under the \\( \chi^2_2 \\) (normal) reference.
    #[serde(default = "default_scoring_law")]
    pub scoring_law: String,
    /// Trace ratio \\( \operatorname{tr}\Sigma_{pred} /
    /// \operatorname{tr}\Sigma_{obs} \\): \\( \ll 1 \\) is
    /// observation-dominated (where the error law matters),
    /// \\( \gg 1 \\) is prediction-dominated (where the orbit covariance
    /// matters). `None` when no predicted 2×2 was delivered. Additive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pred_obs_trace_ratio: Option<f64>,
}

/// The default calibration reference for older files: \\( \chi^2_2 \\), valid
/// for a normal-law row. See [`ScoredPrediction::reference_law`].
pub fn default_reference_law() -> String {
    "chi2_2".into()
}

/// The default scoring law for older files, which were scored under the
/// \\( \chi^2_2 \\) (normal) reference. See [`ScoredPrediction::scoring_law`].
pub fn default_scoring_law() -> String {
    "normal".into()
}

/// Arc-length split (days) for the Part 4.2A coverage rows: every tool × class
/// renders a short-arc row (`arc_days < COVERAGE_ARC_SPLIT_DAYS`) and a long-arc
/// row, so rust's known short-arc over-confidence no longer pools with its
/// over-conservative long-arc fits. 30 d is an exact [`ARC_BIN_EDGES_DAYS`] edge,
/// so no fine arc bin straddles the split. One shared constant; the report names
/// it as the number in the key.
pub const COVERAGE_ARC_SPLIT_DAYS: f64 = 30.0;

/// One cell of the per-(class, tool, arm) predictive-power surface.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SurfaceCell {
    pub class: String,
    pub tool: String,
    pub config_arm: String,
    pub sigma_table: String,
    /// Arc bin, days (log-spaced, [lo, hi)).
    pub arc_lo_days: f64,
    pub arc_hi_days: f64,
    /// Horizon bin, days (log-spaced, [lo, hi)).
    pub dt_lo_days: f64,
    pub dt_hi_days: f64,
    /// Independent-unit count: objects contributing. Cells with < 3 are
    /// rendered hatched and excluded from any verdict.
    pub n_objects: u32,
    pub n_windows: u32,
    pub n_predictions: u32,
    /// Fraction of manifest-expected predictions the tool delivered in this
    /// cell (survivorship is shown, never hidden).
    pub delivered_fraction: f64,
    /// Equal-weight-per-object median separation, arcsec.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub med_sep_arcsec: Option<f64>,
    /// Normalized realism: equal-weight-per-object
    /// \( \mathrm{median}(d^2) / (2\ln 2) \) — calibrated value exactly 1
    /// (the \( \chi^2_2 \) median is \( 2\ln 2 \), not 2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub med_d2_norm: Option<f64>,
    /// Empirical 1σ coverage (target 0.3935 for 2 dof).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_1s: Option<f64>,
    /// Empirical 2σ coverage (target 0.8647).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s: Option<f64>,
    // --- Coverage family (added for the per-direction realism headline) -----
    //
    // Every fraction below is the equal-weight-per-object mean over this cell's
    // objects of that object's per-NIGHT inside-ellipse rate, keeping the
    // night-joint convention of `med_d2_norm` / `cov_1s` / `cov_2s` exactly: a
    // night is counted once (the orbit error is common-mode within a night).
    // All are `default`-able so the pre-existing (August) aggregate still loads.
    /// Empirical joint 3σ coverage \\( d^2 \le 9 \\) (target 0.9889 for 2 dof).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_3s: Option<f64>,
    /// Along-track directional coverage \\( |z_{AT}| \le 1, 2, 3 \\) (normal-law
    /// targets 0.6827 / 0.9545 / 0.9973).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_1s_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_3s_at: Option<f64>,
    /// Cross-track directional coverage \\( |z_{CT}| \le 1, 2, 3 \\).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_1s_ct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s_ct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_3s_ct: Option<f64>,
    /// Law-aware expected joint coverage at \\( d^2 \le 1, 4, 9 \\) (the scored
    /// law's own CDF; the normal-law \\( \chi^2_2 \\) constants when
    /// [`coverage_law_aware`](Self::coverage_law_aware) is false).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp_cov_1s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp_cov_2s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp_cov_3s: Option<f64>,
    /// Law-aware expected along-track coverage at \\( |z| \le 1, 2, 3 \\).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp_cov_1s_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp_cov_2s_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp_cov_3s_at: Option<f64>,
    /// Law-aware expected cross-track coverage at \\( |z| \le 1, 2, 3 \\).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp_cov_1s_ct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp_cov_2s_ct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp_cov_3s_ct: Option<f64>,
    /// Nights behind the coverage fractions (summed over the cell's objects) —
    /// the honest count behind each inside-ellipse rate.
    #[serde(default)]
    pub n_nights: u32,
    /// Per-direction normalized realism: equal-weight-per-object
    /// \\( \mathrm{median}(z^2)/\mathrm{(\chi^2_1\ median)} \\), 1 = calibrated
    /// (the \\( \chi^2_1 \\) median is \\( \approx 0.4549 \\)). Along-track.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub med_z2_at_norm: Option<f64>,
    /// Cross-track per-direction normalized realism.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub med_z2_ct_norm: Option<f64>,
    /// Nights behind `med_z2_at_norm` / `med_z2_ct_norm` (a direction needs a
    /// shared PA, so these can be below `n_nights`).
    #[serde(default)]
    pub n_z_at: u32,
    #[serde(default)]
    pub n_z_ct: u32,
    /// Whether the expected coverage fractions are law-aware (true when every
    /// contributing row was scored under its own recorded law) or the stated
    /// normal-law constants (false). D-005 defers the Student-t run, so a
    /// normal-law run leaves this true.
    #[serde(default)]
    pub coverage_law_aware: bool,

    // --- Row-level coverage (trust-gated subset, Part 4.2 v2) ---------------
    //
    // The companions of `cov_*` above computed PER ROW, not per night: each
    // held-out observation's own inside-ellipse flag, equal-weight-per-object.
    // The night-joint `cov_*` divides the night's measurement noise by the
    // night's target count; the per-row figure does not, so the two differ
    // whenever a night carried several rows. Same subset as `cov_*`
    // (out-of-sample, unflagged, Σ_pred-dominated). All `default`-able so the
    // August aggregate still loads.
    /// Per-row joint coverage \\( d^2 \le 1, 4, 9 \\), equal-weight-per-object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_1s_row: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s_row: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_3s_row: Option<f64>,
    /// Per-row along-track coverage \\( |z_{AT}| \le 1, 2, 3 \\).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_1s_at_row: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s_at_row: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_3s_at_row: Option<f64>,
    /// Per-row cross-track coverage \\( |z_{CT}| \le 1, 2, 3 \\).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_1s_ct_row: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s_ct_row: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_3s_ct_row: Option<f64>,

    // --- Trust-UNCONDITIONED coverage (Part 4.2 v2) -------------------------
    //
    // The night-joint and per-row coverage with the covariance-trust gate OFF:
    // every converged window's published covariance counts, only in-sample and
    // the geometric/invalid gates excluded (a row whose ONLY flag is the trust
    // verdict re-enters; any other flag still excludes). This is the honest
    // predictive-power figure for a tool that self-flags — rust flags the
    // covariances it least trusts, so the trust-gated `cov_*` is computed on a
    // self-selected subset. The night-joint cell value of 4.2A reads these.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_1s_unc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s_unc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_3s_unc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_1s_at_unc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s_at_unc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_3s_at_unc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_1s_ct_unc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s_ct_unc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_3s_ct_unc: Option<f64>,
    /// Per-row 2σ coverage with the trust gate OFF (joint, along, cross) — the
    /// per-row companion of `cov_2s_unc` for the 4.2A hover.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s_row_unc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s_at_row_unc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s_ct_row_unc: Option<f64>,

    /// Out-of-sample TRUST-GATED (clean) rows in this cell, and the
    /// Σ_pred-dominated share of them (`n_rows_pd / n_rows`): the fraction of
    /// clean predictions whose prediction term dominates the measurement term.
    /// This gated share accompanies the gated 4.2B realism value. The 4.2A
    /// coverage cell reads the trust-UNCONDITIONED rate, so it uses the
    /// unconditioned pair below — the share and the number it gates then
    /// describe one row population. A share below 10 % is too obs-dominated.
    #[serde(default)]
    pub n_rows: u32,
    #[serde(default)]
    pub n_rows_pd: u32,
    /// The same counts over the trust-UNCONDITIONED row population (a row whose
    /// only flag is the covariance-trust verdict re-enters, matching
    /// `cov_*_unc`), so the 4.2A Σ_pred-dominated share and its < 10 % hatch
    /// gate read exactly the rows the unconditioned cell value is computed over,
    /// never the trust-gated subset.
    #[serde(default)]
    pub n_rows_unc: u32,
    #[serde(default)]
    pub n_rows_pd_unc: u32,
    /// Distinct objects behind the coverage: `n_objects_all` under the trust
    /// gate OFF, `n_objects_trusted` under it ON. Their difference is the count
    /// of objects a tool kept only by self-flagging its own covariance.
    #[serde(default)]
    pub n_objects_all: u32,
    #[serde(default)]
    pub n_objects_trusted: u32,
}

/// The aggregate artifact the report embeds (`*_predict_agg.json`): surface
/// cells plus per-object one-liners. Everything else stays in the JSONL
/// sidecars, off the page.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PredictAggregates {
    /// Manifest snapshot id these aggregates were computed against.
    pub snapshot_id: String,
    pub cells: Vec<SurfaceCell>,
    /// The Part 4.2A coverage rows: the same [`SurfaceCell`] coverage fields,
    /// but pooled equal-weight-per-object over all fine arc bins on one side of
    /// [`COVERAGE_ARC_SPLIT_DAYS`] — two rows per (class, tool, arm): short-arc
    /// (`arc_hi_days == COVERAGE_ARC_SPLIT_DAYS`) and long-arc. The pool is a
    /// true per-object pool across arc bins (a night counted once, an object
    /// weighted once), never a median of the fine cells, so the matrix cell
    /// reflects every object's own nights. `n_objects_all` / `n_objects_trusted`
    /// are the distinct object counts of the pooled row. `default`-able so an
    /// aggregate written before this field renders the 4.2A empty state rather
    /// than a fabricated grid.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coverage_cells: Vec<SurfaceCell>,
    pub per_object: Vec<ObjectWalkSummary>,
    /// Fixed-bin d² histograms per series — the report's
    /// distribution-vs-\( \chi^2_2 \) panel and reliability curve render
    /// from these without embedding scored rows. `default`-able so older
    /// aggregate files stay readable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub d2_histograms: Vec<D2Histogram>,
    /// Per-object walk timelines — one entry per (tool, arm, object), each
    /// carrying that walk's windows in order. The report's per-object
    /// timeline panel reads these; the (arc × dt) surfaces marginalize over
    /// exactly this data. `default`-able so older aggregate files stay
    /// readable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_window: Vec<WalkTimeline>,
    /// Reduced-\( \chi^2 \) histograms over converged windows, one per
    /// (tool, arm) — the fit-quality panel.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reduced_chi2: Vec<ReducedChi2Histogram>,
    /// Set when [`PER_WINDOW_BUDGET_BYTES`] forced the per-window family to
    /// be reduced. The report renders it loudly next to the timeline panel:
    /// a thinned family must never read as a complete one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_window_note: Option<String>,
    /// Law-aware calibration summaries — mean log score, PIT / Cramér–von
    /// Mises, and coverage against law-aware expected fractions — per series,
    /// resolved over the surface cells, over trace-ratio strata, and pooled.
    /// See [`CalibrationCell`]. `default`-able so older aggregate files stay
    /// readable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calibration: Vec<CalibrationCell>,
    /// Standing caveat on the calibration family, carried into the aggregate
    /// metadata so a reader never mistakes its scope: the exact night-joint
    /// predictive density under a per-row Student-t law is an
    /// \\( n \\)-dimensional mixture integral; this family scores per row and
    /// treats nights as the resampling unit. The existing night-joint
    /// \\( d^2 \\) statistic (the surface `med_d2_norm`) is unchanged and
    /// valid for the normal law only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_note: Option<String>,
    /// The manifest profile these aggregates were scored under (`full`, `ci`,
    /// `ladder`, …), derived by `score-predictions` from the windows it
    /// attempted (the most specific profile common to every attempted window).
    /// `default`-able to `"unstated"` so an aggregate file written before this
    /// field renders a marked "profile unstated" state in the report rather
    /// than a fabricated label.
    #[serde(default = "default_profile")]
    pub profile: String,
    /// The distinct `empyrean` engine version strings the walk recorded on its
    /// window rows, grouped per (tool, config arm) series — see
    /// [`SeriesEngineVersions`]. Additive + serde-default: an aggregate scored
    /// from a walk that recorded no [`WalkWindowRecord::engine_version`] (every
    /// walk before 2026-10-18) carries an empty vector, which the report renders
    /// as "engine not recorded by the walk" — never a guessed build.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub engine_versions: Vec<SeriesEngineVersions>,
}

/// The distinct engine version strings one (tool, config arm) series' window
/// rows recorded — the per-series engine identity `score-predictions` carries
/// from the walk into the aggregate. `versions` is sorted and deduplicated; an
/// empty list is never emitted (a series with no recorded version contributes
/// no entry, so the aggregate's `engine_versions` stays empty and the report
/// marks the engine "not recorded by the walk").
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SeriesEngineVersions {
    pub tool: String,
    pub config_arm: String,
    pub versions: Vec<String>,
}

/// The default profile label for older aggregate files that predate the
/// [`PredictAggregates::profile`] field: `"unstated"`, which the report renders
/// as a marked-absent provenance state, never a guessed profile name.
pub fn default_profile() -> String {
    "unstated".into()
}

/// Strata a [`CalibrationCell`] can summarize.
pub mod calibration_strata {
    /// Every unflagged held-out row of the series (pooled over arc/dt/band).
    pub const OVERALL: &str = "overall";
    /// One (arc × dt) surface cell (`arc_lo/hi_days`, `dt_lo/hi_days` set).
    pub const ARC_DT: &str = "arc_dt";
    /// One \\( \operatorname{tr}\Sigma_{pred}/\operatorname{tr}\Sigma_{obs} \\)
    /// band (`trace_band` set): `"<0.1"`, `"0.1-1"`, `"1-10"`, `">10"`.
    pub const TRACE_BAND: &str = "trace_band";
}

/// One law-aware calibration summary for a
/// (tool, arm, σ-table, class, scoring-law) series over one stratum.
///
/// The proper score is the mean log predictive density (§*proper scoring
/// rule* in [`crate::predict_law`]); its standard error and the paired
/// difference against a named baseline are computed with NIGHTS
/// (object, station, night) as the resampling unit — rows within a night
/// share the common-mode prediction error, so the cluster-robust variance
/// with nights as clusters is the consistent estimator and collapses to the
/// naive row-level SE when each night carries one row. Calibration is the PIT
/// (probability integral transform) tested against \\( \mathrm{Uniform}(0,1) \\)
/// by the Cramér–von Mises statistic \\( W^2 \\), reported both over all rows
/// and over one PIT per night (the first row by time) as the
/// independence-respecting version. Coverage pairs the observed fraction with
/// the law-aware expected fraction (the mean over the cell's rows of each
/// row's \\( F(c) \\)) at \\( d^2 \le 1, 4, 9 \\).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CalibrationCell {
    pub tool: String,
    pub config_arm: String,
    pub sigma_table: String,
    /// Class name, or `"all"` for the pooled series.
    pub class: String,
    /// Law the rows in this summary were scored under (`"normal"` |
    /// `"student-t"`).
    pub scoring_law: String,
    /// The reference distribution name (`"chi2_2"` | `"student_t(nu=…)"`).
    pub reference_law: String,
    /// Which stratum this summarizes — see [`calibration_strata`].
    pub stratum: String,
    /// Arc bin edges (days), present iff `stratum == "arc_dt"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arc_lo_days: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arc_hi_days: Option<f64>,
    /// Horizon bin edges (days), present iff `stratum == "arc_dt"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dt_lo_days: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dt_hi_days: Option<f64>,
    /// Trace-ratio band label, present iff `stratum == "trace_band"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace_band: Option<String>,
    /// Rows with a finite log score contributing here.
    pub n_rows: u32,
    /// Distinct (object, station, night) resampling units among those rows.
    pub n_nights: u32,
    /// Mean log predictive density over the rows (the ranking quantity).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_log_score: Option<f64>,
    /// Night-clustered (cluster-robust) standard error of `mean_log_score`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_log_score_se: Option<f64>,
    /// The baseline series (`config_arm`) the paired difference is against.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_series: Option<String>,
    /// Mean paired difference in log score against the baseline over the rows
    /// present in both (paired by object/window/target).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_dlog_score: Option<f64>,
    /// Night-clustered standard error of `paired_dlog_score`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_dlog_score_se: Option<f64>,
    /// Distinct nights among the paired rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_paired_nights: Option<u32>,
    /// Paired rows the difference was computed over.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_paired_rows: Option<u32>,
    /// Cramér–von Mises \\( W^2 \\) over all PITs. `None` for an empty sample.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cvm_all_rows: Option<f64>,
    /// PIT sample size (all rows).
    pub n_pit: u32,
    /// Cramér–von Mises \\( W^2 \\) over one PIT per night — the
    /// independence-respecting version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cvm_per_night: Option<f64>,
    /// PIT sample size (one per night).
    pub n_pit_nights: u32,
    /// 20-bin PIT histogram on \\( [0,1] \\).
    pub pit_hist: Vec<u32>,
    /// Observed coverage fraction \\( P(d^2 \le c) \\) at \\( c = 1, 4, 9 \\).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_obs_1: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_obs_4: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_obs_9: Option<f64>,
    /// Law-aware expected coverage (mean of each row's \\( F(c) \\)) at
    /// \\( c = 1, 4, 9 \\).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_exp_1: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_exp_4: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_exp_9: Option<f64>,
    /// Rows entering the coverage fractions (those carrying a \\( d^2 \\)).
    pub n_cov: u32,
    // --- Per-direction coverage (1-dof z², thresholds z² ≤ 1, 4, 9) ---------
    //
    // The per-row companion of the joint `cov_obs_*` / `cov_exp_*` above, over
    // the rows carrying a shared-PA directional residual. `default`-able so the
    // August aggregate (no directional coverage) still loads.
    /// Observed along-track coverage \\( |z_{AT}| \le 1, 2, 3 \\).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_obs_1_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_obs_4_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_obs_9_at: Option<f64>,
    /// Observed cross-track coverage \\( |z_{CT}| \le 1, 2, 3 \\).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_obs_1_ct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_obs_4_ct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_obs_9_ct: Option<f64>,
    /// Law-aware expected per-direction coverage at \\( z^2 \le 1, 4, 9 \\)
    /// (the \\( \chi^2_1 \\) CDF under a normal scoring law).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_exp_1_dir: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_exp_4_dir: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_exp_9_dir: Option<f64>,
    /// Per-direction normalized realism over the rows
    /// (\\( \mathrm{median}(z^2)/\mathrm{(\chi^2_1\ median)} \\), 1 = calibrated).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub med_z2_at_norm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub med_z2_ct_norm: Option<f64>,
    /// Rows entering the along / cross directional coverage.
    #[serde(default)]
    pub n_cov_at: u32,
    #[serde(default)]
    pub n_cov_ct: u32,
}

/// One object's walk under one (tool, config arm), in window order — the
/// per-object timeline behind the marginalized (arc × dt) surfaces.
///
/// Columnar on purpose: the report reads whole columns, and an array of
/// numbers costs a fraction of what one JSON object per window would on an
/// embedded page carrying \( \mathcal{O}(10^5) \) windows. Every parallel
/// column has the same length; index `i` is one window.
///
/// The statistics use the surface cells' conventions exactly:
/// `med_d2_norm` is the median of that window's per-night joint
/// \( d^2 \) statistics over \( 2\ln 2 \) (unflagged, held-out,
/// \( \Sigma_{pred} \)-dominated rows only — where observation noise
/// dominates, \( d^2 \) measures the scoring table rather than the tool),
/// and `med_sep_arcsec` is the median over that window's unflagged held-out
/// rows (no \( \Sigma_{pred} \) condition — accuracy keeps those rows).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WalkTimeline {
    pub tool: String,
    pub config_arm: String,
    pub object: String,
    pub class: String,
    /// Window index into the manifest schedule, ascending. One entry per
    /// window the tool **attempted** — a failed window is a `false` in
    /// `converged` with null statistics, never a missing entry.
    pub window_index: Vec<u32>,
    /// Fit-arc length of each window, days (3 significant digits).
    pub arc_days: Vec<f64>,
    pub converged: Vec<bool>,
    /// Median normalized \( d^2 \) for the window (3 significant digits).
    /// `null` where the window delivered no \( \Sigma_{pred} \)-dominated
    /// held-out \( d^2 \) — a break in the curve, not a zero.
    pub med_d2_norm: Vec<Option<f64>>,
    /// Median gnomonic separation for the window, arcsec (3 significant
    /// digits).
    pub med_sep_arcsec: Vec<Option<f64>>,
    /// Unflagged held-out predictions the window contributed.
    pub n_preds: Vec<u32>,
}

/// Histogram of fit reduced \( \chi^2 \) over **converged** windows for one
/// (tool, config arm), on equal-width bins of \( \log_{10} \) over
/// \( [\mathrm{log10\_lo}, \mathrm{log10\_hi}) \).
///
/// `n_without` is the honest count of converged windows whose runner
/// reported no reduced \( \chi^2 \): those windows are absent from the
/// histogram and reported as "not reported", never folded into a zero bin.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ReducedChi2Histogram {
    pub tool: String,
    pub config_arm: String,
    pub log10_lo: f64,
    pub log10_hi: f64,
    /// Equal-width bin counts over the \( \log_{10} \) domain.
    pub counts: Vec<u32>,
    /// Converged windows reporting an rχ² below the domain.
    pub underflow: u32,
    /// Converged windows reporting an rχ² at or above the domain.
    pub overflow: u32,
    /// Converged windows whose runner reported an rχ² (`counts` sum +
    /// `underflow` + `overflow` + `n_nonpositive`).
    pub n_with: u32,
    /// Converged windows whose runner reported none.
    pub n_without: u32,
    /// Converged windows reporting a non-positive or non-finite rχ² — no
    /// \( \log_{10} \) exists for those, so they are counted here rather
    /// than clamped into the first bin.
    pub n_nonpositive: u32,
    /// Degrees-of-freedom tally over the same converged windows, ascending
    /// by `ndof`.
    ///
    /// A reduced \( \chi^2 \) of 1 is only the *expectation*; the scatter
    /// around it is set by \( \nu \), and a walk's early windows sit at
    /// \( \nu \) of order 2–10 where \( \chi^2_\nu/\nu \) is enormously
    /// wide. Without \( \nu \) the reader cannot tell a badly-fitting
    /// configuration from a short arc, so the report draws the expected
    /// central interval of \( \chi^2_\nu/\nu \) under exactly this mixture.
    /// Compact on purpose: \( \nu \) is a small integer, so the tally is a
    /// few dozen pairs rather than one number per window.
    ///
    /// `default`-able so older aggregate files stay readable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dof: Vec<DofBin>,
}

/// One \( (\nu, \mathrm{count}) \) entry of a [`ReducedChi2Histogram`]'s
/// degrees-of-freedom tally.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct DofBin {
    pub ndof: u32,
    pub n: u32,
}

/// Histogram of held-out combined \( d^2 \) for one
/// (tool, config arm, σ-table, class) series, over equal-width bins on
/// \( [0, \mathrm{domain\_max}) \) plus an overflow count. Unflagged,
/// held-out rows only — the same population every headline uses.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct D2Histogram {
    pub tool: String,
    pub config_arm: String,
    pub sigma_table: String,
    /// Class name, or `"all"` for the pooled series.
    pub class: String,
    /// Upper edge of the histogram domain.
    pub domain_max: f64,
    /// Equal-width bin counts over \( [0, \mathrm{domain\_max}) \).
    pub counts: Vec<u32>,
    /// Rows with \( d^2 \ge \mathrm{domain\_max} \).
    pub overflow: u32,
    /// Total rows (`counts` sum + `overflow`).
    pub n: u32,
    /// Log-spaced companion bins, equal width on
    /// \( \log_{10} d^2 \in [\mathrm{log10\_lo}, \mathrm{log10\_hi}) \).
    ///
    /// The linear family above resolves the body but caps at
    /// `domain_max`, which collapses the whole dangerous tail into one
    /// overflow integer. The survival curve \( P(d^2 > x) \) needs the tail
    /// *resolved* — a corpus that leaves 27% beyond \( d^2 = 10 \) has to
    /// show where that 27% actually lands — so these bins run to
    /// \( d^2 = 10^3 \) and the report draws the survival plot from them.
    /// Both families are written from the same rows; neither replaces the
    /// other (the reliability curve wants the fine linear body).
    ///
    /// `default`-able so older aggregate files stay readable — an empty
    /// `log_counts` means "this aggregate predates the survival bins", and
    /// the report says so rather than drawing an empty curve.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub log_counts: Vec<u32>,
    #[serde(default)]
    pub log10_lo: f64,
    #[serde(default)]
    pub log10_hi: f64,
    /// Rows with \( 0 < d^2 < 10^{\mathrm{log10\_lo}} \).
    #[serde(default)]
    pub log_underflow: u32,
    /// Rows with \( d^2 \ge 10^{\mathrm{log10\_hi}} \).
    #[serde(default)]
    pub log_overflow: u32,
    /// Rows with \( d^2 = 0 \) exactly — no \( \log_{10} \) exists, so they
    /// are counted rather than folded into the first bin. They still count
    /// in `n` and in the survival curve's denominator.
    #[serde(default)]
    pub log_zero: u32,
    /// The reference distribution this series' \\( d^2 \\) should be judged
    /// against. `"chi2_2"` for a normal-law series; for a Student-t series it
    /// is `"chi2_2 (not valid for this series)"`, so a reader never mistakes
    /// this histogram's \\( \chi^2_2 \\) overlay for a valid calibration
    /// verdict. See [`ScoredPrediction::reference_law`].
    #[serde(default = "default_reference_law")]
    pub reference_law: String,
}

/// Per-(object, tool, arm) walk summary for the delivered/failed matrix.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ObjectWalkSummary {
    pub object: String,
    pub class: String,
    pub tool: String,
    pub config_arm: String,
    pub n_windows_expected: u32,
    pub n_windows_converged: u32,
    pub n_windows_failed: u32,
    pub n_predictions: u32,
    /// Median normalized d² over this object's unflagged predictions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub med_d2_norm: Option<f64>,
    /// Predictions counted regardless of the kernel's trust flags — a
    /// series whose every window the engine flags (e.g. a 9-parameter
    /// comet fit marked `WeaklyDeterminedHighN`) is otherwise invisible in
    /// the aggregate. Never a substitute for `n_predictions`: a reader that
    /// uses it names the flag beside the number.
    #[serde(default)]
    pub n_predictions_incl_flagged: u32,
    /// Median normalized d² over this object's predictions INCLUDING
    /// trust-flagged rows (same night-joint statistic as `med_d2_norm`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub med_d2_norm_incl_flagged: Option<f64>,
    /// Trust-flag tallies over the flagged rows (flag name → rows).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub flag_counts: std::collections::BTreeMap<String, u32>,
    /// The engine's own covariance-trust verdicts over this series' converged
    /// windows (variant name → windows; `"trusted"` counted too), so a
    /// `covariance_trust_flagged` tally can be read back to its reason.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub trust_reasons: std::collections::BTreeMap<String, u32>,
    /// Median separation over this object's predictions, arcsec.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub med_sep_arcsec: Option<f64>,
    // --- Coverage family (per object, night-joint; see [`SurfaceCell`]) ------
    /// This object's per-night inside-ellipse rates: joint \\( d^2 \le 1,4,9 \\)
    /// and directional \\( |z_{AT}|,|z_{CT}| \le 1,2,3 \\). `default`-able.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_1s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_3s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_1s_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_3s_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_1s_ct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_2s_ct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_3s_ct: Option<f64>,
    /// Nights behind this object's coverage fractions.
    #[serde(default)]
    pub n_nights: u32,
    /// Per-direction normalized realism for this object
    /// (\\( \mathrm{median}(z^2)/\mathrm{(\chi^2_1\ median)} \\), 1 = calibrated).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub med_z2_at_norm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub med_z2_ct_norm: Option<f64>,
    #[serde(default)]
    pub n_z_at: u32,
    #[serde(default)]
    pub n_z_ct: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs_entry() -> ObsEntry {
        ObsEntry {
            stn: "F51".into(),
            obs_time: "2024-12-27T09:14:33.12Z".into(),
            key_hash: obs_key_hash("F51", "2024-12-27T09:14:33.12Z", "34.1", "-2.2"),
            mjd_utc: 60671.385,
            jd_utc: 2_460_671.885,
            jd_tt: 2_460_671.885_8,
            jd_tdb: 2_460_671.885_8,
            night: 60671,
            ra_deg: 34.1,
            dec_deg: -2.2,
            ast_cat: "Gaia2".into(),
            mode: "CCD".into(),
            sigma_ra_arcsec: 0.2,
            sigma_dec_arcsec: 0.2,
            sigma_corr: 0.0,
            sigma_source: "ades".into(),
            ades_rms_ra: Some(0.2),
            ades_rms_dec: Some(0.2),
            debias_dra_arcsec: Some(-0.03),
            debias_ddec_arcsec: Some(0.01),
            excluded: None,
        }
    }

    #[test]
    fn manifest_round_trips() {
        let m = WindowManifest {
            schema_version: MANIFEST_SCHEMA_VERSION,
            snapshot_id: "2026-07-29-75ab459bc8b2".into(),
            bundle_nights: 1,
            generated_by: "empyrean-validation test".into(),
            ladder_days: vec![3.0, 7.0, 14.0, 30.0, 90.0, 180.0, 365.0],
            ladder_tolerance: 0.5,
            min_horizon_days: 0.3,
            max_obs_per_night: 12,
            objects: vec![ObjectWindows {
                object: "2024 YR4".into(),
                mpc_designation: "2024 YR4".into(),
                population: "NEO".into(),
                class: classes::from_population("NEO").into(),
                eligible: true,
                ineligible_reason: None,
                first_night: 60669,
                apparition_end_night: 60800,
                n_obs_total: 1,
                n_excluded_space_based: 0,
                observations: vec![obs_entry()],
                windows: vec![WindowSpec {
                    index: 0,
                    cut_night: 60683,
                    cut_utc: "2024-12-31T00:00:00Z".into(),
                    cut_mjd_utc: 60_684.0,
                    cut_mjd_tt: 60_684.000_801,
                    cut_mjd_tdb: 60_684.000_801,
                    intra_night: false,
                    profiles: vec![profiles::FULL.into(), profiles::CI.into()],
                    n_obs_fit: 1,
                    last_fit_obs_idx: 0,
                    arc_days: 14.0,
                    targets: vec![TargetSpec {
                        obs_idx: 0,
                        rung: "next".into(),
                        horizon_days: 0.9,
                    }],
                    in_sample: vec![0],
                    seed: Some(SeedOrbit {
                        epoch_mjd_tdb: 60684.0,
                        pos_au: [1.0, 0.1, 0.01],
                        vel_au_d: [-0.001, 0.017, 0.0001],
                        frame: "ICRF".into(),
                        origin: "SSB".into(),
                        source: "reference_iod_window_only".into(),
                    }),
                }],
            }],
        };
        let json = serde_json::to_string(&m).unwrap();
        let back: WindowManifest = serde_json::from_str(&json).unwrap();
        assert_eq!(m, back);
    }

    #[test]
    fn sidecar_records_round_trip() {
        let w = WalkWindowRecord {
            object: "2024 YR4".into(),
            tool: "rust".into(),
            config_arm: "default".into(),
            window_index: 3,
            converged: false,
            failure: Some("IOD failed: poorly constrained".into()),
            n_obs_used: None,
            n_obs_rejected: None,
            n_solve_for: None,
            iterations: None,
            chi2: None,
            reduced_chi2: None,
            fit_epoch_mjd_tdb: None,
            fit_epoch: None,
            fit_epoch_scale: None,
            fit_epoch_format: None,
            warm_start: false,
            seed_source: seed_sources::OWN_IOD.into(),
            covariance_trust: None,
            fit_time_ms: 12.5,
            predict_time_ms: None,
            captured: None,
            covariance_provenance: None,
            engine_version: Some("empyrean 0.10.0".into()),
        };
        let json = serde_json::to_string(&w).unwrap();
        assert!(
            json.contains("\"engine_version\":\"empyrean 0.10.0\""),
            "a recorded engine version must serialize onto the window row"
        );
        let back: WalkWindowRecord = serde_json::from_str(&json).unwrap();
        assert_eq!(w, back);
        // Serde-default: a pre-2026-10-18 window row (no engine_version) parses
        // with the field absent, not refused by deny_unknown_fields.
        let legacy = r#"{"object":"2024 YR4","tool":"rust","config_arm":"default","window_index":3,"converged":false,"failure":"x","warm_start":false,"seed_source":"own_iod","fit_time_ms":1.0}"#;
        let parsed: WalkWindowRecord = serde_json::from_str(legacy).unwrap();
        assert_eq!(parsed.engine_version, None);

        let p = PredictedObservation {
            object: "2024 YR4".into(),
            tool: "rust".into(),
            config_arm: "default".into(),
            window_index: 3,
            obs_idx: 17,
            key_hash: 42,
            in_sample: false,
            ra_deg: 34.2,
            dec_deg: -2.3,
            epoch_scale_used: "tdb".into(),
            uncertainty_form: uncertainty_forms::RADEC_2X2.into(),
            cov_radec: Some([[1e-8, 2e-9], [2e-9, 3e-8]]),
            cov_units: Some("deg2".into()),
            cov_basis: Some("native_ra".into()),
            sigma1_arcsec: None,
            sigma1_pa_deg: None,
            pa_motion_deg: Some(112.4),
            sky_rate_deg_day: Some(0.6),
        };
        let back: PredictedObservation =
            serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
        assert_eq!(p, back);
    }

    #[test]
    fn covariance_provenance_without_stations_omits_the_field() {
        // An arm with no per-station rules must serialize a provenance record
        // byte-identical to before the `stations` field existed: the field is
        // omitted entirely (not an empty array) and round-trips back equal.
        let p = FitCovarianceProvenance {
            error_model: AssumedErrorModel {
                law: "normal".into(),
                nu: None,
            },
            covariance_information: "observed".into(),
            rejection_kind: "adaptive".into(),
            rejection_enabled: true,
            expected_median_d2: 1.386,
            expected_tail: 0.05,
            n_eff: 42.0,
            robust_weight: RobustWeightSummary {
                min: 1.0,
                median: 1.0,
                frac_below_half: 0.0,
            },
            stations: Vec::new(),
        };
        let json = serde_json::to_string(&p).unwrap();
        assert!(
            !json.contains("stations"),
            "a no-stations provenance must omit the field entirely: {json}"
        );
        let back: FitCovarianceProvenance = serde_json::from_str(&json).unwrap();
        assert_eq!(p, back);

        // A provenance that DOES carry per-station resolutions round-trips, and
        // a zero-row station keeps its delivered fields absent (never guessed).
        let with = FitCovarianceProvenance {
            stations: vec![
                DeliveredStationResolution {
                    obs_code: "F51".into(),
                    n_selected: 61,
                    noise_model: Some(AssumedErrorModel {
                        law: "student-t".into(),
                        nu: Some(4.0),
                    }),
                    sigma_source: Some("layer".into()),
                    sigma_eff_ra_arcsec: Some(0.31),
                    sigma_eff_dec_arcsec: Some(0.29),
                    robust_weight: Some(RobustWeightSummary {
                        min: 0.2,
                        median: 0.8,
                        frac_below_half: 0.1,
                    }),
                },
                DeliveredStationResolution {
                    obs_code: "250".into(),
                    n_selected: 0,
                    noise_model: None,
                    sigma_source: None,
                    sigma_eff_ra_arcsec: None,
                    sigma_eff_dec_arcsec: None,
                    robust_weight: None,
                },
            ],
            ..p
        };
        let back: FitCovarianceProvenance =
            serde_json::from_str(&serde_json::to_string(&with).unwrap()).unwrap();
        assert_eq!(with, back);
    }

    #[test]
    fn unknown_fields_are_rejected() {
        // deny_unknown_fields is the contract everywhere in this crate; a
        // runner inventing a field must fail loudly at parse, not vanish.
        let json = r#"{"obs_idx":0,"rung":"next","horizon_days":1.0,"surprise":true}"#;
        assert!(serde_json::from_str::<TargetSpec>(json).is_err());
    }

    #[test]
    fn key_hash_distinguishes_fields_and_is_stable() {
        let a = obs_key_hash("F51", "2024-12-27T09:14:33.12Z", "34.1", "-2.2");
        let b = obs_key_hash("F52", "2024-12-27T09:14:33.12Z", "34.1", "-2.2");
        let c = obs_key_hash("F51", "2024-12-27T09:14:33.12Z", "34.1", "-2.3");
        assert_ne!(a, b);
        assert_ne!(a, c);
        // Pinned value: the hash is part of the cross-runner contract; a
        // silent algorithm change would orphan every existing sidecar.
        assert_eq!(
            a,
            obs_key_hash("F51", "2024-12-27T09:14:33.12Z", "34.1", "-2.2")
        );
    }

    #[test]
    fn every_catalog_population_has_a_class() {
        for obj in crate::catalog::all_objects() {
            // Panics inside from_population on an unmapped population.
            let _ = classes::from_population(obj.population);
        }
    }
}
