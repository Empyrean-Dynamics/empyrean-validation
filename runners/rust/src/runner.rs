//! Validation runner: propagate orbits and compare to JPL Horizons.
//!
//! Channel: rust, going through the empyrean safe wrapper (same C ABI
//! that python / c / cli ride) — so Section 09 fidelity diffs reflect
//! only binding-translation drift, not propagator-path drift.
//!
//! # Uncertainty-method axis and cross-channel reproducibility
//!
//! Every (object, tier, dt) propagation and every (object, site, dt)
//! ephemeris row is swept under the engine's uncertainty methods — see
//! [`build_uncertainty_axes`]. Under the *same* method, these rows are
//! reproducible across channels as follows:
//!
//! - `none`, `first_order`, `second_order` and
//!   `sigma_point` are **deterministic**: identical inputs give
//!   identical outputs, so a same-method cross-channel diff is expected to
//!   be zero within the suite's `1e-10` fidelity band (SPICE-backed
//!   magnitudes stay band-compared, never bit-pinned).
//! - `monte_carlo` is **seeded** with the single suite-wide
//!   `MONTE_CARLO_SEED`. The engine owns the RNG and the sample order, so a
//!   fixed seed makes the sample moment bit-reproducible across runs and
//!   channels too — a bit check as well as a moment check.
//! - `gaussian_mixture` (close-approach objects only) is
//!   **deterministic**: the engine splits the object's own covariance with
//!   no RNG, and this runner compares the moment-collapsed covariance it
//!   returns.
//! - `auto` is bit-reproducible once the resolved rung agrees; the rung the
//!   engine resolved to is recorded per row in `resolved_method`, so the
//!   cross-channel compare keys on the outcome rather than the request.
//!
//! No row this runner emits is moment-only — every swept method above is
//! deterministic or seeded.
//!
//! ## Ephemeris sky covariance
//!
//! The published ephemeris sky covariance is the engine's own delivered
//! per-method covariance on every row that carries one ([`published_sky_covariance`]).
//! The harness no longer projects an input covariance of its own through the
//! ephemeris Jacobian: the input is the object's SBDB covariance, in cometary
//! elements at its own epoch, and no covariance of the suite's making exists to
//! project.
//!
//! ## 0.11 per-method products, and what the 0.11 wrapper still does not carry
//!
//! Bound to the local `empyrean 0.11.0` distribution (an uncommitted path
//! override — see the README's "Local development overrides"), this runner
//! reads the per-method products off the wrapper rather than recomputing them:
//!
//! - **Propagation rows** carry the delivered packed joint (`cov_kind`, the
//!   wire discriminant via [`cov_kind_wire`]; `cov_joint_width`; `cov_tri`, the
//!   packed lower triangle), the per-orbit delivery outcome
//!   (`orbit_delivered` / `orbit_status` off `outcomes[0]` — the sole
//!   discriminator, never a row count), and, on a row the engine split, the
//!   six Gaussian-mixture tallies off the retained-component status table (see
//!   [`populate_mixture_tallies`]). The 6×6 the harness compares is still the
//!   wrapper's state covariance.
//! - **Ephemeris rows** carry the delivered sky covariance as one packed joint
//!   — the per-row covariance home the engine carries beside the bare 6×6 —
//!   read off the entry's own `joint`: `cov_kind` (the wire discriminant via
//!   [`cov_kind_wire`]), `cov_joint_width`, `cov_tri` (the packed lower
//!   triangle), and `resolved_method` (the joint's kind composed with the row's
//!   arm, `None` on a covariance-free row). They also carry the per-orbit
//!   outcome (`outcomes[0]`) and, on a row the engine derived as a mixture, the
//!   six pre-retention Gaussian-mixture tallies off the entry's `mixture_tally`
//!   (absent → unset, never a fabricated zero). The published sky 2×2 the
//!   harness compares is the delivered covariance ([`published_sky_covariance`]).
//!   See [`read_eph_products`].
//! - **OD transport rows** (`orbit_determination_transport`) carry, per method,
//!   the post-fit transport of the fitted covariance, reading the same wrapper
//!   products (delivered packed joint, resolved kind, per-orbit outcome,
//!   mixture tallies, position moment view) through the same shared readback the
//!   propagation sweep uses ([`read_prop_products`]) — the delivered per-state
//!   packed joint, which the wrapper carries for every kind, so a sampling
//!   method (SigmaPoint / MonteCarlo), whose sample covariance lives on the
//!   propagated state, delivers its joint here exactly as the sweep's sampling
//!   rows do. The post-fit transport covariance rides every method (design
//!   ruling 9): propagating the fitted covariance runs SecondOrder / SigmaPoint
//!   / MonteCarlo / GaussianMixture even where the fit itself refuses them, so
//!   each produces a joint on the OD seam here. The plan
//!   row carries no transport target, so the transport is taken at the FIT
//!   EPOCH (dt = 0) and named so in `notes`; the dispatch and delivered kinds
//!   are real while the cross-method numeric diagnostic is degenerate at a zero
//!   offset (design ruling 13). See [`od_transport_rows`].
//! - **OD fit rows** (`orbit_determination`, method-tagged) run the fit itself
//!   under each method via `ODConfig.uncertainty_method`, a config that differs
//!   from the legacy fit's by that one field (config parity). The fit is
//!   first-order by construction, so `first_order` / `auto` deliver (their joint
//!   and resolved kind read off the `DetermineResult` — `auto` resolves to first
//!   order), `none` publishes the same fit covariance-free, and every richer
//!   method (`second_order` / `sigma_point` / `monte_carlo` /
//!   `gaussian_mixture`) is refused by the engine by name, carried in
//!   `orbit_status` with `orbit_delivered = false`. The `first_order`-tagged fit
//!   is bit-identical to the legacy untagged fit. See [`od_fit_method_rows`].
//!
//! One gap at this pin, recorded by name rather than back-filled — one product
//! the 0.11 wrapper does **not** expose on the **propagation / OD** seam:
//!
//! - **Pre-retention mixture tallies on the propagation and OD rows.** For
//!   those rows the wrapper exposes only the retained-component status table, so
//!   the mixture tallies there count retained components; the core channel reads
//!   villeneuve's pre-aggregated tallies (which count sub-Gaussians before
//!   retention). A cross-channel compare attributes that difference to the
//!   wrapper surface, not physics. (The ephemeris rows carry the engine's
//!   pre-retention `mixture_tally` directly, so they do not share this gap.)

use std::collections::HashMap;
use std::time::Instant;

use empyrean::{
    Context, CoordinateState, CovarianceKind, EphemerisConfig, EphemerisEntry, Epoch,
    ForceModelTier, Frame, ODConfig, Orbit, Origin, PropagationConfig, Representation,
    UncertaintyMethod,
};
use empyrean_validation::catalog::{
    DEFAULT_DT_DAYS, FORCE_MODEL_TIERS, ValidationObject, is_close_approach,
};
use empyrean_validation::horizons_ref::ObserverRef;
use empyrean_validation::orbit_compare::compare_orbits;
use empyrean_validation::schema::{
    CapturedOrbit, OrbitComparison, ValidationResult, orbit_sources,
};

use crate::rows::{DroppedRow, RepsOverride, RowId, RowSelection};

/// Runner config.
pub struct ValidateConfig {
    pub tiers: Vec<String>,
    pub n_timing_runs: usize,
    /// Sweep the full uncertainty-method axis. Every method but `none`
    /// starts from the object's own SBDB covariance
    /// ([`empyrean_validation::seed`]): the propagator dispatches to Jet1
    /// (STM-bearing) integration, the production hot path. Set to false to
    /// run only the `none` method, which attaches no covariance at all and
    /// exercises the f64-only path (the like-for-like timing against external
    /// propagators that do not propagate uncertainty).
    pub uncertainty_axis: bool,
    /// Compute only these rows (a CI reference leg). `None` computes every
    /// candidate row of the selected objects.
    pub select: Option<RowSelection>,
    /// Per-row timing repetitions that replace the default (the heavy row's
    /// three timing repetitions run on three legs, one each).
    pub reps_override: RepsOverride,
}

/// The timing protocol every tool in the report shares: one untimed warm-up per process and call
/// kind (propagation, ephemeris, orbit determination), on the first object, then every call timed ONCE, with only the engine call inside
/// the timer. There is no best-of-N. Empyrean's rows are never timed under contention: objects run
/// one after another, so the engine's own parallelism is the only parallelism in a timed call.
pub const TIMED_CALLS: usize = 1;

impl ValidateConfig {
    /// The protocol refuses a run that would time a row more than once: `--n-timing-runs` other
    /// than 1 or a repetition override (the schedule never writes one for this runner).
    pub fn check_protocol(&self) -> Result<(), String> {
        if self.n_timing_runs != TIMED_CALLS {
            return Err(format!(
                "n_timing_runs is {}: the timing protocol times every call once (best-of-N is not part of it)",
                self.n_timing_runs
            ));
        }
        if !self.reps_override.is_empty() {
            return Err(
                "a repetition override was given: the timing protocol times every call once"
                    .to_string(),
            );
        }
        Ok(())
    }
}

impl Default for ValidateConfig {
    fn default() -> Self {
        Self {
            tiers: FORCE_MODEL_TIERS.iter().map(|s| s.to_string()).collect(),
            n_timing_runs: TIMED_CALLS,
            uncertainty_axis: true,
            select: None,
            reps_override: RepsOverride::default(),
        }
    }
}

fn tier_from_str(s: &str) -> ForceModelTier {
    match s {
        "approximate" => ForceModelTier::Approximate,
        "basic" => ForceModelTier::Basic,
        // Standard is the v0.7.0 facade default. "Full" was the legacy
        // default but is excluded in v0.7.0; map it to Standard.
        _ => ForceModelTier::Standard,
    }
}

/// The resolved uncertainty method to report for a propagation row: the
/// tag of the covariance **kind the engine delivered** at the compared
/// epoch, for every row that carried a covariance.
///
/// On an `auto` row this names the rung auto resolved to. On an explicit
/// method it equals the requested method when the engine honoured the
/// request — the engine runs the requested rung end to end and refuses by
/// name rather than substitute (the no-silent-substitution invariant) — and
/// if a *different* kind was delivered under an explicit request this
/// reports the **delivered** kind, never the request, so the cross-channel
/// compare catches the silent substitution. `None` only when the row
/// carried no covariance (`none`).
///
/// `_requested_tag` is the method the row asked for. It is kept in the
/// signature so the call site and the tests pair a request with its
/// delivered kind, but the reported tag is purely a function of what was
/// delivered — the requested method already rides
/// [`ValidationResult::propagation_uncertainty`].
fn resolved_method_for(_requested_tag: &str, delivered: Option<CovarianceKind>) -> Option<String> {
    use empyrean_validation::schema::uncertainty_modes as um;
    let tag = match delivered? {
        CovarianceKind::Linear => um::FIRST_ORDER,
        CovarianceKind::SecondOrder => um::SECOND_ORDER,
        CovarianceKind::Mixture => um::GAUSSIAN_MIXTURE,
        CovarianceKind::MonteCarlo => um::MONTE_CARLO,
        CovarianceKind::SigmaPoint => um::SIGMA_POINT,
    };
    Some(tag.to_string())
}

/// The C-ABI wire discriminant for a delivered covariance kind — the `cov_kind`
/// the schema carries. Matches the `EMPYREAN_COVARIANCE_KIND_*` tags the core
/// channel also emits via `kind.wire_discriminant()` (linear 0, second-order 1,
/// mixture 3, monte-carlo 4, sigma-point 5), so the two channels record the
/// same discriminant for the same kind.
///
/// The 0.11 wrapper keeps its `CovarianceKind` ↔ wire-tag map `pub(crate)`, so
/// the FFI contract is restated here rather than read off the wrapper; it is
/// pinned against the tag constants by the
/// `cov_kind_wire_matches_the_c_abi_tags` test so the restated copy cannot
/// drift silently.
fn cov_kind_wire(kind: CovarianceKind) -> u8 {
    match kind {
        CovarianceKind::Linear => 0,
        CovarianceKind::SecondOrder => 1,
        CovarianceKind::Mixture => 3,
        CovarianceKind::MonteCarlo => 4,
        CovarianceKind::SigmaPoint => 5,
    }
}

/// The per-orbit delivery outcome for a row, read off the wrapper's
/// [`OrbitOutcome`](empyrean::OrbitOutcome) — the sole delivery discriminator,
/// never a row count. Returns `(orbit_delivered, orbit_status)`:
///
/// - `Delivered` with no withheld reason → `(true, "delivered")`.
/// - `Delivered` but a covariance was expected and could not be read back →
///   `(true, "cov_withheld:<reason>")`: the orbit delivered its state but the
///   engine published no covariance for it, carried by name rather than as a
///   blank cell.
/// - `Failed` → `(false, "failed:<variant>")` with the engine's
///   `EMPYREAN_PROPAGATE_FAILURE_*` classification named.
fn orbit_outcome_channel(
    outcome: &empyrean::OrbitOutcome,
    withheld_reason: Option<&str>,
) -> (bool, String) {
    use empyrean::OrbitOutcome;
    match outcome {
        OrbitOutcome::Delivered { .. } => match withheld_reason {
            Some(reason) => (true, format!("cov_withheld:{reason}")),
            None => (true, "delivered".to_string()),
        },
        // An unnamed code carries the engine's message here, so the outcome is never a bare
        // number.
        OrbitOutcome::Failed { code, message } => (
            false,
            match propagate_failure_name(*code) {
                Some(name) => format!("failed:{name}"),
                None => format!("failed:code_{code}({})", message.replace(['\n', '\r'], " ")),
            },
        ),
    }
}

/// Why an ephemeris call delivered no entry: the per-orbit outcome's own
/// `failed:<variant>` and the engine's text when it declined the orbit, else the
/// bare fact.
fn no_entry_reason(outcome: Option<&empyrean::OrbitOutcome>) -> String {
    match outcome {
        Some(empyrean::OrbitOutcome::Failed { code, message }) => format!(
            "the ephemeris returned no entry: failed:{} {}",
            propagate_failure_name(*code)
                .map(str::to_string)
                .unwrap_or_else(|| format!("code_{code}")),
            message.replace(['\n', '\r'], " ")
        ),
        _ => "the ephemeris returned no entry".to_string(),
    }
}

/// Name an `EMPYREAN_PROPAGATE_FAILURE_*` classification code, `None` for a code this runner does
/// not know. The integer codes are the C-ABI contract (the 0.11.0 header
/// `EMPYREAN_PROPAGATE_FAILURE_*`; the 0.11.0 crates do not export the constants). An unnamed code
/// is never reported as a bare number: [`orbit_outcome_channel`] carries the engine's message with
/// it, and [`no_entry_reason`] appends the message once, after `code_<n>`.
fn propagate_failure_name(code: i32) -> Option<&'static str> {
    Some(match code {
        1 => "integration",
        2 => "kepler_dt_backprop",
        3 => "transform",
        4 => "covariance_input",
        5 => "sigma_point",
        6 => "sampled_parameter",
        7 => "ensemble_member",
        8 => "output_assembly",
        9 => "ephemeris_overlap_covariance_untransportable",
        10 => "parameter_axis_without_force_record",
        11 => "ephemeris_overlap_sensitivity_untransportable",
        99 => "other",
        _ => return None,
    })
}

/// Fill a row's six Gaussian-mixture tallies from the wrapper's retained
/// mixture components — the per-component status table that is the 0.11
/// product. The counts are over the components the engine retained (one entry
/// per surviving sub-Gaussian), tallied by `ComponentStatus`: the
/// curvature-refused, unresolved, failed, and sky-linearization-refused
/// (status code 4, the 0.11 addition) counts, plus the retained component
/// count and the delivered mass.
///
/// An empty component set leaves every tally unset — never a fabricated zero —
/// matching the core channel's `populate_mixture_tallies` on an unsplit
/// (SecondOrder-delivered) row.
///
/// Cross-channel note: the core channel reads villeneuve's pre-aggregated
/// `MixtureComponents` tallies, which count sub-Gaussians *before* retention
/// (including those dropped before marshaling). The 0.11 wrapper exposes only
/// the retained-component status table, so these counts are over retained
/// components; a report comparing the two channels attributes any difference
/// to that surface, not to physics. See the module doc.
fn populate_mixture_tallies(
    components: &[empyrean::propagate::MixtureComponent],
    row: &mut ValidationResult,
) {
    use empyrean::propagate::ComponentStatus;
    if components.is_empty() {
        return;
    }
    let (mut n_failed, mut n_unresolved, mut n_curvature, mut n_sky) = (0u32, 0u32, 0u32, 0u32);
    let mut weight_delivered = 0.0;
    for c in components {
        weight_delivered += c.weight;
        match c.status {
            ComponentStatus::Resolved => {}
            ComponentStatus::CurvatureRefused { .. } => n_curvature += 1,
            ComponentStatus::Unresolved => n_unresolved += 1,
            ComponentStatus::Failed => n_failed += 1,
            ComponentStatus::SkyLinearizationRefused { .. } => n_sky += 1,
        }
    }
    row.mix_n_components_total = Some(components.len() as u32);
    row.mix_weight_delivered = Some(weight_delivered);
    row.mix_n_failed = Some(n_failed);
    row.mix_n_unresolved = Some(n_unresolved);
    row.mix_n_curvature_refused = Some(n_curvature);
    row.mix_n_sky_linearization_refused = Some(n_sky);
}

/// The 0.11 per-method propagation products read off a delivered
/// [`PropagationResult`](empyrean::propagate::PropagationResult) for its first
/// orbit — the single readback the propagation sweep and the post-fit OD
/// transport leg both call, so the two sites cannot drift.
///
/// The delivered covariance is the orbit's **per-state packed joint**
/// (`states[0].joint`) — the engine's delivered row, present for every kind:
/// the sensitivity-chain kinds (Linear / SecondOrder) and the SAMPLING kinds
/// (SigmaPoint / MonteCarlo), whose sample covariance lives on the propagated
/// state and is *not* reachable through the sensitivity-chain point accessor
/// [`covariance_at_cartesian`](empyrean::propagate::PropagationResult::covariance_at_cartesian)
/// (which returns a sensitivity-chain error for a sampled kind). The joint's
/// [`state_block`](empyrean::PackedJoint::state_block) is the 6×6 moment view and
/// its `kind` is the delivered kind, so the one joint carries both — reading the
/// chain accessor would add nothing it lacks. A covariance is `withheld` only
/// when the per-state joint is absent though one was expected (`attach_cov`),
/// and then it is carried by name, as the vocabulary's
/// `cov_withheld:covariance_absent`, rather than as a blank cell.
struct PropProducts {
    /// The delivered covariance kind (the joint's `kind`); `None` when no
    /// covariance was delivered.
    resolved_kind: Option<CovarianceKind>,
    /// The position 3×3 moment view (AU²), read off the joint's state block.
    emp_pos_cov: Option<[[f64; 3]; 3]>,
    /// The delivered packed joint.
    cov_joint: Option<empyrean::PackedJoint>,
    /// The per-orbit delivery outcome `(orbit_delivered, orbit_status)` off
    /// `outcomes[0]`.
    outcome_channel: Option<(bool, String)>,
    /// The retained Gaussian-mixture components (empty off a non-mixture row).
    mixture_components: Vec<empyrean::propagate::MixtureComponent>,
}

/// Read the delivered per-method products off `result`'s first orbit — see
/// [`PropProducts`] for which covariance surface this reads and why.
fn read_prop_products(
    result: &empyrean::propagate::PropagationResult,
    attach_cov: bool,
) -> PropProducts {
    let mut resolved_kind: Option<CovarianceKind> = None;
    let mut emp_pos_cov: Option<[[f64; 3]; 3]> = None;
    let mut cov_joint: Option<empyrean::PackedJoint> = None;
    // The delivered covariance IS the per-state packed joint, read for every
    // kind (sampling kinds included). The sensitivity-chain point accessor is
    // consulted only to name the engine's reason when the joint is absent.
    let mut withheld: Option<String> = None;
    match result.states.first().and_then(|s| s.joint.clone()) {
        Some(joint) => {
            resolved_kind = Some(joint.kind);
            let m = joint.state_block();
            emp_pos_cov = Some([
                [m[0][0], m[0][1], m[0][2]],
                [m[1][0], m[1][1], m[1][2]],
                [m[2][0], m[2][1], m[2][2]],
            ]);
            cov_joint = Some(joint);
        }
        None => {
            // The vocabulary's one withheld reason
            // (`empyrean_validation::schema::orbit_status`), so this condition
            // reads the same on every channel; the engine's wording for why
            // stays out of the status.
            if attach_cov {
                withheld =
                    Some(empyrean_validation::schema::orbit_status::COVARIANCE_ABSENT.to_string());
            }
        }
    }
    // Per-orbit delivery outcome — the sole discriminator, read off
    // `outcomes[0]`, never a row count.
    let outcome_channel = result
        .outcomes
        .first()
        .map(|oc| orbit_outcome_channel(oc, withheld.as_deref()));
    // Retained mixture components for this orbit (empty for every non-mixture
    // delivery, so the tally only fills on a row the engine actually split).
    let mixture_components = match result.mixtures.first() {
        Some(chain) => chain.components.iter().flatten().cloned().collect(),
        None => Vec::new(),
    };
    PropProducts {
        resolved_kind,
        emp_pos_cov,
        cov_joint,
        outcome_channel,
        mixture_components,
    }
}

/// Extract the (RA·cosδ, Dec) sky-plane 2×2 covariance in arcsec² from the
/// engine-delivered 6×6 ephemeris covariance.
///
/// The delivered matrix is ordered (rho, RA, Dec, vrho, vRA, vDec) in
/// (AU, deg), so the sky block is rows/columns 1 (RA) and 2 (Dec) read in
/// deg². The RA row and column are scaled by cosδ so the result matches
/// `d_ra_arcsec`, and deg² is converted to arcsec² — the same convention
/// the observation's own `d_ra_arcsec` uses, so the published covariance and
/// the offset it is read against are in the same unit.
fn delivered_sky_covariance(cov6: &[[f64; 6]; 6], dec_rad: f64) -> [[f64; 2]; 2] {
    const RA: usize = 1;
    const DEC: usize = 2;
    let cosd = dec_rad.cos();
    let deg2_to_arcsec2 = 3600.0_f64 * 3600.0;
    let c_ra_ra = cov6[RA][RA] * cosd * cosd * deg2_to_arcsec2;
    let c_ra_dec = cov6[RA][DEC] * cosd * deg2_to_arcsec2;
    let c_dec_dec = cov6[DEC][DEC] * deg2_to_arcsec2;
    [[c_ra_ra, c_ra_dec], [c_ra_dec, c_dec_dec]]
}

/// The ephemeris row's **published** sky covariance: the engine's delivered
/// per-method covariance, `None` on a row that carries none (the `none`
/// method). The harness makes no sky covariance of its own.
fn published_sky_covariance(delivered: Option<[[f64; 2]; 2]>) -> Option<[[f64; 2]; 2]> {
    delivered
}

/// The 0.11 per-method ephemeris products read off a delivered
/// [`EphemerisEntry`] — the single readback the ephemeris record spreads and
/// the mutation test asserts on, so the two cannot drift (the ephemeris twin of
/// [`read_prop_products`]). The row's sky covariance is delivered as one packed
/// joint (the per-row covariance home the engine carries beside the bare 6×6),
/// so every per-method field reads off `entry.joint`, exactly as the
/// propagation sweep reads them off `states[0].joint`.
struct EphProducts {
    /// The delivered kind's tag composed with the row's arm; `None` when no
    /// covariance was delivered.
    resolved_method: Option<String>,
    /// The joint's kind, wire-encoded; `None` when no covariance was delivered.
    cov_kind: Option<u8>,
    /// The joint's width; `None` when no covariance was delivered.
    cov_joint_width: Option<u32>,
    /// The joint's packed lower triangle; `None` when no covariance was delivered.
    cov_tri: Option<Vec<f64>>,
    /// The six pre-retention mixture tallies off `entry.mixture_tally`, each
    /// `None` on a non-mixture row (never a fabricated zero).
    mix_n_components_total: Option<u32>,
    mix_weight_delivered: Option<f64>,
    mix_n_failed: Option<u32>,
    mix_n_unresolved: Option<u32>,
    mix_n_curvature_refused: Option<u32>,
    mix_n_sky_linearization_refused: Option<u32>,
}

/// Read the delivered per-method products off an ephemeris `entry` — see
/// [`EphProducts`].
///
/// `resolved_method` is keyed on the delivered joint, never on `entry.cov_kind`
/// (whose `Linear` default on a covariance-free row names no delivery), and is
/// composed with the arm the row carries (read off `uncertainty_tag` via
/// `arm_of`, like the propagation and OD rows). The pre-retention mixture
/// tallies ride WITH a mixture covariance only; unlike the propagation sweep's
/// retained-component tallies they are pre-retention counts, matching the core
/// channel 1:1.
fn read_eph_products(entry: &EphemerisEntry, uncertainty_tag: &str) -> EphProducts {
    use empyrean_validation::schema::uncertainty_modes as um;
    let joint = entry.joint.as_ref();
    let resolved_method = resolved_method_for(uncertainty_tag, joint.map(|j| j.kind)).map(|m| {
        match um::arm_of(uncertainty_tag) {
            Some(arm) => um::compose(&m, arm),
            None => m,
        }
    });
    let tally = entry.mixture_tally.as_ref();
    EphProducts {
        resolved_method,
        cov_kind: joint.map(|j| cov_kind_wire(j.kind)),
        cov_joint_width: joint.map(|j| j.width as u32),
        cov_tri: joint.map(|j| j.tri.clone()),
        mix_n_components_total: tally.map(|t| t.n_components_total),
        mix_weight_delivered: tally.map(|t| t.weight_delivered),
        mix_n_failed: tally.and_then(|t| t.n_failed),
        mix_n_unresolved: tally.and_then(|t| t.n_unresolved),
        mix_n_curvature_refused: tally.and_then(|t| t.n_curvature_refused),
        mix_n_sky_linearization_refused: tally.and_then(|t| t.n_sky_linearization_refused),
    }
}

/// One requested uncertainty method in the per-row sweep.
struct UncertaintyAxis {
    tag: &'static str,
    attach: bool,
    method: UncertaintyMethod,
}

/// The uncertainty-method axis each (object, tier, dt) propagation and each
/// (object, site, dt) ephemeris row is swept under.
///
/// With the axis on (the production default) every object is swept under the
/// engine's six production uncertainty surfaces, every one but `none` starting
/// from **the object's own JPL SBDB covariance** from the pinned snapshot
/// ([`empyrean_validation::seed`]), with the state of the same solution and
/// epoch; an object whose record publishes none has those rows dropped as "no
/// published covariance", never run with a made-up one. With the axis off only
/// the `none` method runs, which attaches no covariance (benchmark mode for a
/// like-for-like timing against external propagators that carry no
/// uncertainty).
///
/// A close-approach object (`is_close_approach`) additionally carries the
/// `gaussian_mixture` arm: the engine splits the object's own
/// covariance into a mixture and returns the moment-collapsed covariance (the
/// mixture side table — component count, survivors, tallies — is a 0.11
/// product, so those schema fields stay `None` here). Non-close-approach
/// objects get no mixture row, matching the plan.
/// `CLOSE_APPROACH_OBJECTS` in `empyrean_validation::catalog` is the source
/// of truth for which objects those are.
///
/// `monte_carlo` is pinned to the suite-wide sample count and
/// seed (`MONTE_CARLO_SAMPLE_COUNT` / `MONTE_CARLO_SEED` in
/// `empyrean_validation::schema::uncertainty_modes`),
/// **not** [`UncertaintyMethod::monte_carlo`] (whose fixed seed is a
/// per-call convenience, not the validation-of-record seed): one suite-wide
/// seed makes a seeded Monte-Carlo row a cross-channel bit check as well as
/// a moment check.
fn build_uncertainty_axes(uncertainty_axis: bool, is_close_approach: bool) -> Vec<UncertaintyAxis> {
    use empyrean_validation::schema::uncertainty_modes as um;
    if !uncertainty_axis {
        return vec![UncertaintyAxis {
            tag: um::NONE,
            attach: false,
            method: UncertaintyMethod::FirstOrder,
        }];
    }
    let mut axes = vec![
        UncertaintyAxis {
            tag: um::FIRST_ORDER,
            attach: true,
            method: UncertaintyMethod::FirstOrder,
        },
        UncertaintyAxis {
            tag: um::NONE,
            attach: false,
            method: UncertaintyMethod::FirstOrder,
        },
        UncertaintyAxis {
            tag: um::SECOND_ORDER,
            attach: true,
            method: UncertaintyMethod::SecondOrder,
        },
        UncertaintyAxis {
            tag: um::AUTO,
            attach: true,
            method: UncertaintyMethod::auto(),
        },
        // The full uncertainty ladder, for the report's performance strip:
        // sigma-point (120 samples at the wrapper defaults) and seeded
        // Monte Carlo at the suite-wide N and seed. Sampling methods cost
        // ~100-120 propagations per call — timing_runs = 1.
        UncertaintyAxis {
            tag: um::SIGMA_POINT,
            attach: true,
            method: UncertaintyMethod::sigma_point(),
        },
        UncertaintyAxis {
            tag: um::MONTE_CARLO,
            attach: true,
            method: UncertaintyMethod::MonteCarlo {
                n_samples: um::MONTE_CARLO_SAMPLE_COUNT as usize,
                seed: Some(um::MONTE_CARLO_SEED),
            },
        },
    ];
    if is_close_approach {
        // Close-approach objects only: the engine splits the object's own
        // covariance into a Gaussian mixture (no caller input) and returns
        // the moment-collapsed covariance. Component-splitting costs several
        // propagations per call — timing_runs = 1.
        axes.push(UncertaintyAxis {
            tag: um::GAUSSIAN_MIXTURE,
            attach: true,
            method: UncertaintyMethod::gaussian_mixture(),
        });
    }
    axes
}

/// The timing-only arm of the `none` method: the same propagation as its
/// `detection_on` row with per-step close-approach detection off, so the wall
/// clock is the plain flight every other tool times (no other tool detects
/// events). Its propagated state is bit-identical to the `detection_on` row's
/// (`the_detection_off_arm_flies_the_same_state`). It is run by THIS runner, the
/// reference, on the `none` method's propagation rows only, and never reaches
/// the plan: the plan holds the `detection_on` arm (`PLAN_UNCERTAINTY_AXES`), so
/// the strip drops it and no replay channel or external tool sees it.
///
/// The ASSIST-matched arms (`..._assist_default_like`,
/// `..._assist_asteroid_institute_like`) are not run: the public
/// `BuiltSystem` freezes the encounter-floor angle at the default tolerance, so
/// a call at ASSIST's asteroid-institute tolerance is refused ("BuiltSystem key
/// mismatch"), and the default-knob arm is no faster than this one and its
/// state differs from `detection_on` in the last digits (the starting-step knob
/// changes the step sequence).
pub const TIMING_ARM: &str = empyrean_validation::schema::uncertainty_modes::NONE_DETECTION_OFF;

/// `config` with per-step close-approach detection off (the timing-only arm).
fn without_detection(mut config: PropagationConfig) -> PropagationConfig {
    config.events.detection_enabled = false;
    config
}

/// Whether an object's axes carry the timing arm: only the covariance-free
/// `none` method has it, and only on its propagation rows (an ephemeris call
/// never detects events, so it has no arm to compare).
fn carries_timing_arm(axes: &[UncertaintyAxis]) -> bool {
    axes.iter()
        .any(|a| a.tag == empyrean_validation::schema::uncertainty_modes::NONE)
}

/// Every propagation and ephemeris row the sweep can emit for these objects,
/// in the order [`run_propagation_validation`] emits them: per object, each
/// method of [`build_uncertainty_axes`], and under each method the propagation
/// rows (tier, then dt) followed by the ephemeris rows (site, then dt).
///
/// A candidate is a row the sweep REQUESTS. The engine may still refuse it
/// (the run records the refusal in its dropped-row file), so the emitted rows
/// are a subsequence of this list, and the run refuses to write when they are
/// not. It needs no engine call, so CI prep can list the rows and schedule the
/// reference legs before any leg runs.
pub fn candidate_rows(objs: &[&ValidationObject], config: &ValidateConfig) -> Vec<RowId> {
    use empyrean_validation::schema::uncertainty_modes as um;
    let mut out = Vec::new();
    for obj in objs {
        let dt_list = obj.dt_days.unwrap_or(DEFAULT_DT_DAYS);
        let axes = build_uncertainty_axes(config.uncertainty_axis, is_close_approach(obj.name));
        for axis in &axes {
            let tag = um::compose(axis.tag, um::DETECTION_ON).to_string();
            for tier in &config.tiers {
                for &dt in dt_list {
                    out.push(RowId::propagation(obj.name, &tag, tier, dt));
                }
            }
            for &obs in empyrean_validation::catalog::OBSERVER_CODES {
                for &dt in dt_list {
                    out.push(RowId::ephemeris(obj.name, &tag, obs, dt));
                }
            }
        }
        if carries_timing_arm(&axes) {
            for tier in &config.tiers {
                for &dt in dt_list {
                    out.push(RowId::propagation(obj.name, TIMING_ARM, tier, dt));
                }
            }
        }
    }
    out
}

/// What [`run_propagation_validation`] produced: the result rows, and every
/// selected row that produced none, with the engine's reason.
pub struct PropagationRun {
    pub rows: Vec<ValidationResult>,
    pub dropped: Vec<DroppedRow>,
}

/// Build the ephemeris observers for one site at `target`, byte-for-byte as
/// the python and core channels build them.
///
/// [`Context::get_observers`] resolves the observer state, but the
/// [`Observer`](empyrean::Observer) it returns carries the epoch the C ABI
/// echoes back — an MJD TDB value that has round-tripped through the engine's
/// internal time scale \\( (\mathrm{TDB} \to \mathrm{TAI} \to \mathrm{TDB}) \\)
/// and so need not equal the caller's `target` in its last bit. The python
/// channel (`empyrean-py`'s `_generate_ephemeris`) and the core channel both
/// hand [`Context::generate_ephemeris`] the caller's own `target` instead, so
/// the observer epoch driving the light-time geometry is `target` exactly.
/// Carry `target` here too — at every offset, \\( \Delta t = 0 \\) included —
/// so every channel feeds the engine the same observer rather than one that
/// differs by a single ULP wherever that round-trip is not the identity. Only
/// the epoch is replaced; position, velocity, observing night and basis stay
/// exactly as [`Context::get_observers`] computed them.
fn observers_for_ephemeris(
    ctx: &Context,
    obs_code: &str,
    target: Epoch,
) -> empyrean::Result<Vec<empyrean::Observer>> {
    Ok(ctx
        .get_observers(&[obs_code], &[target], Frame::ICRF, Origin::SSB)?
        .into_iter()
        .map(|o| empyrean::Observer { epoch: target, ..o })
        .collect())
}

/// The orbit one axis of an object's sweep propagates, or `None` when the axis
/// needs the object's SBDB covariance and the record publishes none.
///
/// - `attach == false` (the `none` method): the Horizons Cartesian state at the
///   plan epoch with no covariance, the f64-only path.
/// - `attach == true`: the SBDB solution's state at the covariance's own epoch
///   with the covariance's packed joint ([`empyrean_validation::seed`]), plus the
///   solution's non-gravitational model so the joint's axes have their values.
fn axis_orbit(data: &ObjData, attach: bool) -> Option<Orbit> {
    let mut orbit = if attach {
        empyrean_validation::seed::engine_orbit(data.seed.as_ref()?)
    } else {
        Orbit::new(CoordinateState {
            epoch: Epoch::from_mjd_tdb(data.epoch),
            elements: [
                data.ic_pos[0],
                data.ic_pos[1],
                data.ic_pos[2],
                data.ic_vel[0],
                data.ic_vel[1],
                data.ic_vel[2],
            ],
            covariance: None,
            representation: Representation::Cartesian,
            frame: Frame::ICRF,
            origin: Origin::SSB,
        })
    };
    // Exactly what the SBDB record publishes, with no guard: each of A1..A3, the
    // g(r) constants, and DT whenever present (DT only delays the A terms, so it
    // changes nothing with every A at zero; a joint's DT axis with no DT on the
    // orbit is the engine's own named refusal).
    orbit = orbit
        .with_nongrav(data.a1, data.a2, data.a3)
        .with_g_function(data.ng_alpha, data.ng_r0, data.ng_m, data.ng_n, data.ng_k)
        .with_non_grav_dt(data.ng_dt);
    Some(orbit)
}

/// The `input_cov_source` a propagation / ephemeris row of `data` carries under
/// `uncertainty_tag`: `sbdb:<orbit_id>` when the method runs on the object's SBDB
/// covariance, `none` on a `none` row.
fn input_cov_source_of(data: &ObjData, uncertainty_tag: &str) -> String {
    match uncertainty_modes_method(uncertainty_tag) {
        Some(m) if empyrean_validation::seed::method_carries_covariance(m) => {
            empyrean_validation::seed::source_of(data.seed.as_ref())
        }
        _ => empyrean_validation::schema::input_cov_source::NONE.to_string(),
    }
}

/// The seed a row under `uncertainty_tag` starts from (`None` on a `none` row).
fn input_cov_of(
    data: &ObjData,
    uncertainty_tag: &str,
) -> Option<empyrean_validation::schema::InputCovariance> {
    match uncertainty_modes_method(uncertainty_tag) {
        Some(m) if empyrean_validation::seed::method_carries_covariance(m) => data.seed.clone(),
        _ => None,
    }
}

fn uncertainty_modes_method(tag: &str) -> Option<&str> {
    empyrean_validation::schema::uncertainty_modes::method_of(tag)
}

/// Record every selected propagation and ephemeris row of one uncertainty axis
/// as dropped for want of a published covariance.
fn drop_rows_without_covariance(
    data: &ObjData,
    uncertainty_tag: &str,
    tiers: &[String],
    wanted: &dyn Fn(&RowId) -> bool,
    dropped: &mut Vec<DroppedRow>,
) {
    let reason = empyrean_validation::schema::input_cov_source::NOT_RUN_NO_COVARIANCE;
    let mut push = |id: RowId| {
        if wanted(&id) {
            dropped.push(DroppedRow {
                id,
                reason: reason.to_string(),
            });
        }
    };
    for tier_str in tiers {
        for &dt in data.dt_list {
            push(RowId::propagation(
                &data.name,
                uncertainty_tag,
                tier_str,
                dt,
            ));
        }
    }
    for &obs_code in empyrean_validation::catalog::OBSERVER_CODES {
        for &dt in data.dt_list {
            push(RowId::ephemeris(&data.name, uncertainty_tag, obs_code, dt));
        }
    }
}

/// The dropped rows of the objects [`load_available`] left out: every candidate row of each
/// object that the selection wants, with a reason that starts with
/// [`empyrean_validation::schema::SNAPSHOT_GAP_OBJECT_PREFIX`] (so the dropped-row reader files
/// it as a snapshot gap) and names the object and the request keys the loader reported missing.
fn drop_unavailable_objects(
    objs: &[&ValidationObject],
    unavailable: &[(String, String)],
    config: &ValidateConfig,
) -> Vec<DroppedRow> {
    let prefix = empyrean_validation::schema::SNAPSHOT_GAP_OBJECT_PREFIX;
    let left_out: Vec<&ValidationObject> = objs
        .iter()
        .copied()
        .filter(|o| unavailable.iter().any(|(n, _)| n == o.name))
        .collect();
    candidate_rows(&left_out, config)
        .into_iter()
        .filter(|id| config.select.as_ref().is_none_or(|s| s.contains(id)))
        .map(|id| {
            let why = unavailable
                .iter()
                .find(|(n, _)| *n == id.object)
                .map(|(_, e)| e.as_str())
                .unwrap_or_default();
            DroppedRow {
                reason: format!("{prefix}: {} ({why})", id.object),
                id,
            }
        })
        .collect()
}

/// One object's inputs to the propagation / ephemeris sweep, read from the
/// pinned snapshot: everything a row needs but the engine's result.
struct ObjData {
    name: String,
    population: String,
    notes: String,
    /// NAIF ids this object must not be perturbed by — its own, for the
    /// SB441-N16 self-perturbers. Derived from the catalog entry via
    /// `plan::self_perturber_naif_ids` so the prop/eph rows and the plan
    /// cannot disagree about the force model.
    excluded_naif: Vec<i32>,
    epoch: f64,
    ic_pos: [f64; 3],
    ic_vel: [f64; 3],
    a1: f64,
    a2: f64,
    a3: f64,
    ng_alpha: f64,
    ng_r0: f64,
    ng_m: f64,
    ng_n: f64,
    ng_k: f64,
    ng_dt: Option<f64>,
    /// The object's own SBDB covariance and the state it belongs to; `None`
    /// when its record publishes none (its uncertainty rows are not run).
    seed: Option<empyrean_validation::schema::InputCovariance>,
    dt_list: &'static [f64],
    horizons_vectors: HashMap<i64, ([f64; 3], [f64; 3])>,
    horizons_ephemeris: HashMap<(&'static str, i64), ObserverRef>,
    /// Horizons declined the vector at this horizon (a sealed span refusal): the reason, naming
    /// its boundary. Those rows are dropped by name ([`propagation_row_inputs`]), never run.
    no_reference_vectors: HashMap<i64, String>,
    /// The same for an observer table, by (site, horizon).
    no_reference_ephemeris: HashMap<(&'static str, i64), String>,
}

/// Read one object's sweep inputs from the pinned snapshot: its SBDB orbit, the
/// Horizons initial state at the SBDB epoch, the Horizons vectors at every dt
/// and the Horizons ephemeris at every site and dt. A query that misses the
/// snapshot is an [`Err`] naming the object, the product and the lookup key.
/// Shared by the real run and the emit run, so both read the same inputs.
/// Load each object's data in order; an object whose references are not in the pinned snapshot is
/// named (object, why) and left out, one object at a time, never aborting the others.
fn load_available<T>(
    names: Vec<String>,
    mut load: impl FnMut(usize) -> Result<T, String>,
) -> (Vec<T>, Vec<(String, String)>) {
    let mut loaded = Vec::new();
    let mut unavailable = Vec::new();
    for (i, name) in names.into_iter().enumerate() {
        match load(i) {
            Ok(d) => loaded.push(d),
            Err(e) => {
                eprintln!("  {name}: reference not in the pinned snapshot: {e}");
                unavailable.push((name, e));
            }
        }
    }
    (loaded, unavailable)
}

fn load_object_data(
    ctx: &Context,
    obj: &ValidationObject,
    horizons_cache_dir: &std::path::Path,
    sbdb_cache_dir: &std::path::Path,
) -> Result<ObjData, String> {
    use empyrean_validation::horizons_ref::{RefError, read_observer, read_vectors};
    use empyrean_validation::inputs::{InputProduct, missing_input};

    let obs_codes = empyrean_validation::catalog::OBSERVER_CODES;
    // JPL's non-gravitational model, read raw from the pinned SBDB record, never through the
    // engine's SBDB reader (its Marsden alpha is 0.1113, not JPL's 0.1112620426: bead
    // empyrean-xm3k8).
    let jpl_ng =
        empyrean_validation::seed::load_nongrav(obj.sbdb_query, sbdb_cache_dir).map_err(|e| {
            missing_input(
                obj.name,
                InputProduct::Sbdb,
                obj.sbdb_query,
                sbdb_cache_dir,
                &e,
            )
        })?;
    // The catalog epoch is the epoch SBDB publishes its state and covariance together: the
    // covariance block's, never the orbit-element epoch (the two differ for most objects). Every
    // reference below is built at that epoch plus each dt. An object whose record publishes no
    // covariance has no catalog epoch and is refused by name.
    let seed = empyrean_validation::seed::load(obj.sbdb_query, sbdb_cache_dir)
        .map_err(|e| format!("{}: SBDB covariance: {e}", obj.name))?;
    let epoch = match seed.as_ref() {
        Some(sd) => sd.epoch_mjd_tdb,
        None => {
            return Err(format!(
                "{}: the SBDB record publishes no covariance, so the object has no catalog epoch \
                 and starts from no catalog state; refused by name",
                obj.name
            ));
        }
    };

    // The references are read by the suite's own reader from the sealed snapshot, never by the
    // engine's Horizons client (validation contract rule 4).
    let (hor_pos, hor_vel) = match read_vectors(horizons_cache_dir, obj.horizons_command, epoch) {
        Ok(h) => (h.pos_au, h.vel_au_d),
        Err(e) => return Err(e.for_object(obj.name, InputProduct::HorizonsVectors)),
    };

    // JPL's Marsden terms exactly as SBDB lists them (A1..A3, DT, ALN, R0, NM, NN, NK); a g(r)
    // parameter the record omits takes the Marsden water-sublimation constant
    // (`seed::JPL_DEFAULT_*`; JPL documents no default, the choice is measured). The
    // engine takes every one of them (`with_nongrav`, `with_g_function`, `with_non_grav_dt`).
    let (a1, a2, a3, ng_alpha, ng_r0, ng_m, ng_n, ng_k, ng_dt) = (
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
        "  {}: epoch={:.1} MJD TDB (catalog IC, a1={:.2e}, dt={:?})",
        obj.name, epoch, a1, ng_dt
    );

    // Every row starts from the catalog: JPL's SBDB state at the epoch it publishes
    // with its covariance, converted by the engine (one conversion for the plan
    // command and this runner alike). Horizons is the reference at each horizon, not
    // the start. An object whose record publishes no covariance keeps the Horizons
    // state it had, named on stderr.
    let (ic_pos, ic_vel) = match seed.as_ref() {
        Some(sd) => {
            let st = empyrean_validation::jpl_fit::catalog_state(
                ctx,
                sd,
                [a1, a2, a3],
                Some([ng_alpha, ng_r0, ng_m, ng_n, ng_k]),
                ng_dt,
            )
            .map_err(|e| format!("{}: converting the catalog state: {e}", obj.name))?;
            ([st[0], st[1], st[2]], [st[3], st[4], st[5]])
        }
        // Unreachable: an object with no covariance was refused above.
        None => (hor_pos, hor_vel),
    };

    let dt_list = obj.dt_days.unwrap_or(DEFAULT_DT_DAYS);
    let mut horizons_vectors: HashMap<i64, ([f64; 3], [f64; 3])> = HashMap::new();
    let mut no_reference_vectors: HashMap<i64, String> = HashMap::new();
    for &dt in dt_list {
        let target = epoch + dt;
        match read_vectors(horizons_cache_dir, obj.horizons_command, target) {
            Ok(h) => {
                horizons_vectors.insert(dt as i64, (h.pos_au, h.vel_au_d));
            }
            // Horizons declines at this horizon: its rows are dropped by name below.
            Err(e @ RefError::OutsideSpan { .. }) => {
                no_reference_vectors.insert(dt as i64, e.no_reference_reason().unwrap_or_default());
            }
            Err(e) => return Err(e.for_object(obj.name, InputProduct::HorizonsVectors)),
        }
    }

    // Ephemeris (RA/Dec) is observer-dependent — fetch from every site so
    // the report can average the sky-plane separation over the sites.
    let mut horizons_ephemeris: HashMap<(&'static str, i64), ObserverRef> = HashMap::new();
    let mut no_reference_ephemeris: HashMap<(&'static str, i64), String> = HashMap::new();
    let time_engine = empyrean_validation::adapter::ContextEngine(ctx);
    for &obs_code in obs_codes {
        for &dt in dt_list {
            let target = epoch + dt;
            match read_observer(
                &time_engine,
                horizons_cache_dir,
                obj.horizons_command,
                obs_code,
                target,
            ) {
                Ok(r) => {
                    horizons_ephemeris.insert((obs_code, dt as i64), r);
                }
                Err(e @ RefError::OutsideSpan { .. }) => {
                    no_reference_ephemeris.insert(
                        (obs_code, dt as i64),
                        e.no_reference_reason().unwrap_or_default(),
                    );
                }
                Err(e) => return Err(e.for_object(obj.name, InputProduct::HorizonsEphemeris)),
            }
        }
    }

    Ok(ObjData {
        name: obj.name.to_string(),
        population: obj.population.to_string(),
        notes: obj.notes.to_string(),
        excluded_naif: empyrean_validation::plan::self_perturber_naif_ids(obj),
        epoch,
        ic_pos,
        ic_vel,
        a1,
        a2,
        a3,
        ng_alpha,
        ng_r0,
        ng_m,
        ng_n,
        ng_k,
        ng_dt,
        seed,
        dt_list,
        horizons_vectors,
        horizons_ephemeris,
        no_reference_vectors,
        no_reference_ephemeris,
    })
}

/// A propagation row as everything but the engine fills it: identity, the
/// initial conditions, the Horizons reference and the provenance, with every
/// result field `None`. The real run fills the engine's result into it; the
/// emit run (`validate run --emit-plan-rows`) strips it into the plan row of a
/// decoupled heavy row with no engine call. One constructor for both is what
/// makes the published plan row equal the strip of the row the heavy legs
/// compute, which the final assemble asserts.
fn propagation_base_row(
    data: &ObjData,
    tier_str: &str,
    dt: f64,
    hor: ([f64; 3], [f64; 3]),
    uncertainty_tag: &str,
    engine_version: &Option<String>,
    timestamp: &str,
) -> ValidationResult {
    ValidationResult {
        object: data.name.clone(),
        population: data.population.clone(),
        epoch_mjd_tdb: data.epoch,
        dt_days: dt,
        t_mjd_tdb: data.epoch + dt,
        force_model: tier_str.to_string(),
        test_type: "propagation".to_string(),
        channel: "rust".to_string(),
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
        ic_pos_au: Some(data.ic_pos),
        ic_vel_au_d: Some(data.ic_vel),
        ic_a1: Some(data.a1),
        ic_a2: Some(data.a2),
        ic_a3: Some(data.a3),
        ic_g_alpha: Some(data.ng_alpha),
        ic_g_r0: Some(data.ng_r0),
        ic_g_m: Some(data.ng_m),
        ic_g_n: Some(data.ng_n),
        ic_g_k: Some(data.ng_k),
        ic_non_grav_dt: data.ng_dt,
        ref_pos_au: Some(hor.0),
        ref_vel_au_d: Some(hor.1),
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
        excluded_perturbers_naif: data.excluded_naif.clone(),
        // Prop / eph rows run no fit, so there is no
        // disposition to report. `None` reads as "not
        // applicable", never as "fixed".
        od_disposition_marsden: None,
        od_disposition_dt: None,
        od_disposition_amrat: None,
        od_solve_for_used: None,
        od_joint_covariance_width: None,
        od_disposition_thrust: Vec::new(),
        od_warnings: Vec::new(),
        propagation_uncertainty: Some(uncertainty_tag.to_string()),
        input_cov_source: Some(input_cov_source_of(data, uncertainty_tag)),
        input_cov: input_cov_of(data, uncertainty_tag),
        // The engine's result: filled by the real run only.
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
        // External-reference fields populated by merge-external:
        // OpenOrb (prop + ephemeris) and OrbFit (OD).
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
        layup_chi2: None,
        layup_reduced_chi2: None,
        layup_n_obs_used: None,
        layup_converged: None,
        layup_flag: None,
        layup_flag_name: None,
        layup_flag_meaning: None,
        layup_time_ms: None,
        adam_core_vs_horizons_km: None,
        adam_core_separation_arcsec: None,
        adam_core_d_ra_arcsec: None,
        adam_core_d_dec_arcsec: None,
        adam_core_d_rho_km: None,
        adam_core_time_ms: None,
        adam_core_chi2: None,
        adam_core_reduced_chi2: None,
        adam_core_n_obs_used: None,
        adam_core_n_obs_rejected: None,
        adam_core_converged: None,
        adam_core_sigma_source: None,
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
        tool_unsupported: None,
        emp_ra_rad: None,
        emp_dec_rad: None,
        emp_rho_au: None,
        emp_light_time_d: None,
        // GRSS is an external comparator; the reference channel never fills these.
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
        source_version: engine_version.clone(),
        timestamp: timestamp.to_string(),
        notes: data.notes.clone(),
        ..ValidationResult::empty()
    }
}

/// What a propagation row needs before any engine call.
struct RowInputs {
    /// The Horizons reference state (position, velocity) at the target epoch.
    hor: ([f64; 3], [f64; 3]),
    /// The perturbers the row leaves out (the object itself, for an SB441-N16
    /// member).
    excluded: Vec<Origin>,
}

/// Why an ephemeris row has no Horizons reference: Horizons declining it (named with its
/// boundary), or a gap in the pinned snapshot.
fn ephemeris_missing_reason(data: &ObjData, obs_code: &str, dt: f64) -> String {
    match data
        .no_reference_ephemeris
        .iter()
        .find(|((o, d), _)| *o == obs_code && *d == dt as i64)
    {
        Some((_, reason)) => reason.clone(),
        None => empyrean_validation::schema::SNAPSHOT_GAP_EPHEMERIS.to_string(),
    }
}

/// The inputs a propagation row needs before any engine call: its Horizons
/// reference vector and the perturbers it excludes. A row missing either is
/// dropped with this reason, by the real run and the emit run alike.
fn propagation_row_inputs(data: &ObjData, tier_str: &str, dt: f64) -> Result<RowInputs, String> {
    let Some(&hor) = data.horizons_vectors.get(&(dt as i64)) else {
        // Horizons declining here is named with its boundary; any other absence is a gap.
        return Err(match data.no_reference_vectors.get(&(dt as i64)) {
            Some(reason) => reason.clone(),
            None => empyrean_validation::schema::SNAPSHOT_GAP_VECTOR.to_string(),
        });
    };
    // Take the body out of its own perturber set. This also takes the
    // engine's ephemeris-overlap short-circuit out of play, so the row measures
    // a real integration rather than a resample of the body's own SPK — see
    // `naif_to_origins`.
    match naif_to_origins(&data.excluded_naif) {
        Ok(excluded) => Ok(RowInputs { hor, excluded }),
        Err(e) => {
            eprintln!("  {}: {tier_str} SKIP ({e})", data.name);
            Err(format!("SKIP ({e})"))
        }
    }
}

/// Run propagation + ephemeris validation against Horizons reference.
///
/// The IC + reference inputs are read from the pinned snapshot on disk
/// (`sbdb_cache_dir`, `horizons_cache_dir`), with the JPL/MPC hosts sealed in
/// CI. A query that misses the snapshot is a gap in the pinned inputs, not a
/// transient outage: this returns [`Err`] naming the object, the product and
/// the lookup key (see [`empyrean_validation::inputs`]) rather than skipping
/// the object, so a short reference can never look complete.
pub fn run_propagation_validation(
    ctx: &Context,
    objs: &[&ValidationObject],
    config: &ValidateConfig,
    horizons_cache_dir: &std::path::Path,
    sbdb_cache_dir: &std::path::Path,
) -> Result<PropagationRun, String> {
    config.check_protocol()?;
    let timestamp = chrono::Utc::now().to_rfc3339();
    let channel = "rust".to_string();
    // Provenance: the exact empyrean engine (empyrean-core / villeneuve /
    // scott / nolan) this channel exercises. Stamped on every row so the
    // merged report records which code produced the numbers. `None` only if
    // the version FFI fails — same accessor the CapturedOrbit sidecar uses,
    // so a row and its sidecar always agree.
    let engine_version = empyrean::version_string().ok();

    eprintln!("Fetching initial conditions...");

    let obs_codes = empyrean_validation::catalog::OBSERVER_CODES;
    let mut obj_data: Vec<ObjData> = Vec::new();

    // An object whose references are not in the pinned snapshot is named and left out; one object
    // never aborts the run. (The snapshot holds references at some objects' SBDB-orbit epoch, not at
    // their catalog epoch, until the next mint: see `mint-list`.)
    let (loaded, unavailable) =
        load_available(objs.iter().map(|o| o.name.to_string()).collect(), |i| {
            load_object_data(ctx, objs[i], horizons_cache_dir, sbdb_cache_dir)
        });
    obj_data.extend(loaded);
    // Every selected row of an object left out is a named drop in the dropped-row file, never
    // only a line on stderr: the report and ci-check read that file.
    let unloaded_drops = drop_unavailable_objects(objs, &unavailable, config);
    if !unavailable.is_empty() {
        eprintln!(
            "{} of {} objects have no reference in the pinned snapshot (named above): {}",
            unavailable.len(),
            objs.len(),
            unavailable
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    if obj_data.is_empty() {
        return Err(format!(
            "no object has its reference in the pinned snapshot ({} named)",
            unavailable.len()
        ));
    }

    eprintln!();
    eprintln!(
        "Running propagation + ephemeris validation ({} objects, one at a time)...",
        obj_data.len(),
    );

    // Objects run one after another on this thread. A rayon pool of objects would time every row
    // under N-way contention (4.17 ms against 2.53 ms on the sequential python channel, ASSIST's
    // cells), and no other tool is timed that way. The engine's own parallelism inside a call is
    // the global pool's, as on every other channel.

    // Uncertainty-method axis. When config.uncertainty_axis is true (the
    // default) every (object, tier, dt) row is propagated under each of the
    // engine's production uncertainty surfaces so the report can compare
    // timing + accuracy across methods head-to-head; the ephemeris seam
    // sweeps the same axis. When uncertainty_axis is false only the
    // covariance-free f64 row is emitted (benchmark mode for a head-to-head
    // against external propagators that carry no uncertainty). The axis and
    // its cross-channel reproducibility are documented on
    // `build_uncertainty_axes` and in the module doc.
    //
    // Built per object: a close-approach object additionally carries the
    // Gaussian-mixture arm (see `build_uncertainty_axes`).
    // The process's one untimed warm-up per call kind (propagation, ephemeris): the first call of
    // the first object runs once before its timer starts, so no timed call builds a cache and no
    // object reuses a cache another object warmed (the protocol of every tool in the report).
    let mut prop_warmed = false;
    let mut eph_warmed = false;
    let all_results: Vec<(Vec<ValidationResult>, Vec<DroppedRow>)> = {
        obj_data
            .iter()
            .map(|data| {
                use empyrean_validation::schema::uncertainty_modes as um;
                let mut results: Vec<ValidationResult> = Vec::new();
                // Selected rows that produced no result, with the reason.
                let mut dropped: Vec<DroppedRow> = Vec::new();
                let wanted = |id: &RowId| config.select.as_ref().is_none_or(|s| s.contains(id));
                let modes = build_uncertainty_axes(
                    config.uncertainty_axis,
                    is_close_approach(&data.name),
                );

                // Every method under its production `detection_on` arm, then the
                // `none` method's timing-only arm (detection off, see
                // [`TIMING_ARM`]); the order is the candidate order.
                let mut runs: Vec<(&UncertaintyAxis, String, bool)> = modes
                    .iter()
                    .map(|a| (a, um::compose(a.tag, um::DETECTION_ON), false))
                    .collect();
                if carries_timing_arm(&modes)
                    && let Some(none_axis) = modes.iter().find(|a| a.tag == um::NONE)
                {
                    runs.push((none_axis, TIMING_ARM.to_string(), true));
                }
                for (axis, uncertainty_tag, timing_arm) in &runs {
                // The row's composite tag: this axis's method under its arm.
                // The input orbit. A `none` row attaches no covariance (the
                // f64-only path); every other method starts from the object's
                // own SBDB covariance and the state of the same solution. An
                // object whose record publishes none has those rows dropped, by
                // name: no row is ever run with a covariance made up for it.
                let Some(orbit) = axis_orbit(data, axis.attach) else {
                    drop_rows_without_covariance(
                        data,
                        uncertainty_tag,
                        &config.tiers,
                        &wanted,
                        &mut dropped,
                    );
                    continue;
                };

                for tier_str in &config.tiers {
                    let tier = tier_from_str(tier_str);

                    for &dt in data.dt_list {
                        let row_id =
                            RowId::propagation(&data.name, uncertainty_tag, tier_str, dt);
                        if !wanted(&row_id) {
                            continue;
                        }
                        let RowInputs { hor, excluded } =
                            match propagation_row_inputs(data, tier_str, dt) {
                                Ok(v) => v,
                                Err(reason) => {
                                    dropped.push(DroppedRow { id: row_id, reason });
                                    continue;
                                }
                            };
                        let target = Epoch::from_mjd_tdb(data.epoch + dt);
                        let prop_config = PropagationConfig {
                            force_model: tier,
                            excluded_perturbers: excluded,
                            uncertainty_method: axis.method.clone(),
                            frame: Frame::ICRF,
                            ..PropagationConfig::default()
                        };
                        let prop_config = if *timing_arm {
                            without_detection(prop_config)
                        } else {
                            prop_config
                        };

                        let mut emp_times = Vec::new();
                        let mut emp_pos_cov: Option<[[f64; 3]; 3]> = None;
                        // The covariance kind the engine resolved to at the
                        // compared epoch, read off the delivered per-state
                        // joint. Only `auto` turns this into a
                        // `resolved_method`; for an explicit method the
                        // request is the outcome (`resolved_method_for`).
                        let mut resolved_kind: Option<CovarianceKind> = None;
                        // The 0.11 per-method products, read off the wrapper
                        // (never recomputed): the delivered packed joint behind
                        // the collapsed moment views, the per-orbit delivery
                        // outcome, and the retained Gaussian-mixture components.
                        let mut cov_joint: Option<empyrean::PackedJoint> = None;
                        let mut outcome_channel: Option<(bool, String)> = None;
                        let mut mixture_components: Vec<empyrean::propagate::MixtureComponent> =
                            Vec::new();
                        let mut emp_state: Option<[f64; 3]> = None;
                        let mut failed = false;
                        let mut fail_reason: Option<String> = None;

                        if !prop_warmed {
                            prop_warmed = true;
                            let _ = ctx.propagate(std::slice::from_ref(&orbit), &[target], &prop_config);
                        }
                        for _ in 0..TIMED_CALLS {
                            let t0 = Instant::now();
                            match ctx.propagate(std::slice::from_ref(&orbit), &[target], &prop_config) {
                                Ok(result) => {
                                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                    emp_times.push(ms);
                                    if !result.states.is_empty() {
                                        emp_state = Some(result.states[0].position);
                                        // The 0.11 per-method products — the
                                        // delivered per-state packed joint (the
                                        // engine's delivered row, for every kind
                                        // including the sampling kinds), the
                                        // resolved kind, the per-orbit outcome,
                                        // and the retained mixture components —
                                        // read off the result by the shared
                                        // readback the OD transport leg also
                                        // uses. A covariance expected but absent
                                        // from the state is named on the outcome.
                                        let products = read_prop_products(&result, axis.attach);
                                        resolved_kind = products.resolved_kind;
                                        emp_pos_cov = products.emp_pos_cov;
                                        cov_joint = products.cov_joint;
                                        outcome_channel = products.outcome_channel;
                                        mixture_components = products.mixture_components;
                                    } else {
                                        eprintln!(
                                            "  {} {tier_str} dt={dt:+.0}d {} empyrean Ok but states.len()=0 (likely AGM mixture-only return; skipping row)",
                                            data.name, axis.tag,
                                        );
                                    }
                                }
                                Err(e) => {
                                    eprintln!(
                                        "  {} {tier_str} dt={dt:+.0}d {} empyrean FAIL ({e})",
                                        data.name, axis.tag,
                                    );
                                    failed = true;
                                    fail_reason = Some(format!("empyrean FAIL ({e})"));
                                    break;
                                }
                            }
                        }
                        if failed || emp_state.is_none() {
                            dropped.push(DroppedRow {
                                id: row_id,
                                reason: fail_reason.unwrap_or_else(|| {
                                    "empyrean Ok but states.len()=0 (likely AGM mixture-only return)"
                                        .to_string()
                                }),
                            });
                            continue;
                        }
                        let emp_pos = emp_state.unwrap();
                        let emp_ms = emp_times.iter().copied().fold(f64::INFINITY, f64::min);

                        eprintln!(
                            "  {} {:>12} dt={:>+6.0}d  {:.1}ms",
                            data.name, tier_str, dt, emp_ms,
                        );

                        // The row's inputs (identity, initial conditions, the
                        // Horizons reference) come from the constructor the
                        // emit run shares; the engine's result fills the rest.
                        let mut prop_row = propagation_base_row(
                            data,
                            tier_str,
                            dt,
                            hor,
                            uncertainty_tag,
                            &engine_version,
                            &timestamp,
                        );
                        // The position as delivered (ICRF, SSB, au). The harness derives
                        // `emp_vs_horizons_km` from it against the row's `ref_pos_au`.
                        prop_row.emp_pos_au = Some(emp_pos);
                        prop_row.emp_pos_cov_au2 = emp_pos_cov;
                        prop_row.emp_time_ms = Some(emp_ms);
                        // Per-method uncertainty output, read off the 0.11
                        // wrapper. `resolved_method` is the tag of the
                        // covariance kind the engine delivered on every
                        // covariance-bearing row (the rung an `auto` row
                        // chose; the honoured request on an explicit row;
                        // the delivered kind, never the request, on a silent
                        // substitution the compare catches); `None` on an
                        // `none` row. `cov_kind` / `cov_joint_width` /
                        // `cov_tri` are the delivered packed joint; the
                        // outcome channel is `outcomes[0]`. The mixture
                        // side-table tallies are populated below when the
                        // engine delivered a Mixture.
                        prop_row.resolved_method = resolved_method_for(axis.tag, resolved_kind)
                            .map(|m| um::compose(&m, um::DETECTION_ON));
                        prop_row.cov_kind = cov_joint.as_ref().map(|j| cov_kind_wire(j.kind));
                        prop_row.cov_joint_width = cov_joint.as_ref().map(|j| j.width as u32);
                        prop_row.cov_tri = cov_joint.as_ref().map(|j| j.tri.clone());
                        prop_row.orbit_delivered = outcome_channel.as_ref().map(|(d, _)| *d);
                        prop_row.orbit_status = outcome_channel.as_ref().map(|(_, st)| st.clone());
                        // Gaussian-mixture side table: populate the six tallies
                        // only on a row the engine actually split (delivered a
                        // Mixture); an unsplit row (SecondOrder collapse) keeps
                        // every tally `None`, matching the core channel.
                        if resolved_kind == Some(CovarianceKind::Mixture) {
                            populate_mixture_tallies(&mixture_components, &mut prop_row);
                        }
                        results.push(prop_row);
                    }
                }

                // Ephemeris tests (Standard tier) — one row per observing site,
                // swept under the full method axis (ruling 1: every method on
                // every ephemeris row). The requested method is threaded into
                // the ephemeris propagation config below, and the engine's
                // per-method sky covariance is read off the delivered entry.
                // An ephemeris call never detects events, so the timing arm has
                // no ephemeris rows.
                let eph_sites: &[&str] = if *timing_arm { &[] } else { obs_codes };
                for &obs_code in eph_sites {
                for &dt in data.dt_list {
                    let row_id = RowId::ephemeris(&data.name, uncertainty_tag, obs_code, dt);
                    if !wanted(&row_id) {
                        continue;
                    }
                    let Some(hor) = data.horizons_ephemeris.get(&(obs_code, dt as i64)) else {
                        dropped.push(DroppedRow {
                            id: row_id,
                            reason: ephemeris_missing_reason(data, obs_code, dt),
                        });
                        continue;
                    };
                    // Reference entries carry degrees over the wrapper
                    // surface; comparisons below are in radians.
                    let hor_ra_rad = hor.ra_deg.to_radians();
                    let hor_dec_rad = hor.dec_deg.to_radians();
                    let hor_light_time_d =
                        (!hor.light_time_days.is_nan()).then_some(hor.light_time_days);
                    let target = Epoch::from_mjd_tdb(data.epoch + dt);

                    // (ICRF, SSB) is the construction basis — observer states
                    // come back exactly as built, untransformed, which is what
                    // ephemeris generation requires. `observers_for_ephemeris`
                    // then carries the row's own `target` onto each observer so
                    // the epoch handed to `generate_ephemeris` is bit-identical
                    // to the python and core channels (which build the observer
                    // from the raw target, not the C ABI's round-tripped echo).
                    let observers = match observers_for_ephemeris(ctx, obs_code, target) {
                        Ok(o) => o,
                        Err(e) => {
                            eprintln!("  {} dt={dt:+.0}d SKIP (observer: {e})", data.name);
                            dropped.push(DroppedRow {
                                id: row_id,
                                reason: format!("SKIP (observer: {e})"),
                            });
                            continue;
                        }
                    };
                    if observers.is_empty() {
                        dropped.push(DroppedRow {
                            id: row_id,
                            reason: "the observer lookup returned no observer".to_string(),
                        });
                        continue;
                    }

                    let mut eph_config =
                        EphemerisConfig::with_force_model(ForceModelTier::Standard);
                    // Live as of the 0.10 ABI. This was inert through 0.9.x —
                    // `empyrean-c::ephemeris::build_ephemeris_config_from_c`
                    // read only {force_model, frame, uncertainty_method} off
                    // the embedded propagation config and dropped the rest —
                    // and it now carries `excluded_perturbers` through
                    // field-by-field with no `..Default` tail.
                    //
                    // So the ephemeris rows for the Self-Perturber population
                    // move at this release: the exclusion they always recorded
                    // now actually takes effect, and the body stops both
                    // pulling on itself and short-circuiting the integration
                    // into a resample of its own SPK.
                    eph_config.propagation.excluded_perturbers =
                        match naif_to_origins(&data.excluded_naif) {
                            Ok(o) => o,
                            Err(e) => {
                                eprintln!("  {} dt={dt:+.0}d SKIP ({e})", data.name);
                                dropped.push(DroppedRow {
                                    id: row_id,
                                    reason: format!("SKIP ({e})"),
                                });
                                continue;
                            }
                        };
                    // Thread the row's requested method, exactly as the
                    // propagation sweep does — the engine delivers the
                    // ephemeris (and its sky covariance) under this method.
                    eph_config.propagation.uncertainty_method = axis.method.clone();
                    // Time the ephemeris-generation call per row with the same
                    // stopwatch boundary as the core runner's `replay_ephemeris`
                    // (and the CLI channel): the stopwatch wraps exactly the
                    // `generate_ephemeris` call for this one object / observing
                    // site / epoch, with orbit, observer, and config construction
                    // outside the timed region. Best-of the runner's
                    // `n_timing_runs` like the propagation rows above (core times a
                    // single call; the boundary — what the stopwatch wraps — is
                    // identical). `generate_ephemeris` is deterministic run to run,
                    // so the delivered sky position is bit-identical to the
                    // pre-timing single call.
                    if !eph_warmed {
                        eph_warmed = true;
                        let _ = ctx.generate_ephemeris(
                            std::slice::from_ref(&orbit),
                            &observers,
                            &eph_config,
                        );
                    }
                    let mut eph_times = Vec::new();
                    let mut eph_out = None;
                    let mut eph_failed = false;
                    let mut eph_fail_reason: Option<String> = None;
                    for _ in 0..TIMED_CALLS {
                        let t0 = Instant::now();
                        match ctx.generate_ephemeris(
                            std::slice::from_ref(&orbit),
                            &observers,
                            &eph_config,
                        ) {
                            Ok(eph) => {
                                eph_times.push(t0.elapsed().as_secs_f64() * 1000.0);
                                eph_out = Some(eph);
                            }
                            Err(e) => {
                                eprintln!("  {} dt={dt:+.0}d FAIL ({e})", data.name);
                                eph_failed = true;
                                eph_fail_reason = Some(format!("FAIL ({e})"));
                                break;
                            }
                        }
                    }
                    if eph_failed {
                        dropped.push(DroppedRow {
                            id: row_id,
                            reason: eph_fail_reason.unwrap_or_default(),
                        });
                        continue;
                    }
                    let emp_eph_ms = eph_times.iter().copied().fold(f64::INFINITY, f64::min);
                    match eph_out {
                        Some(eph) => {
                            let Some(entry) = eph.entries.first() else {
                                dropped.push(DroppedRow {
                                    id: row_id,
                                    reason: no_entry_reason(eph.outcomes.first()),
                                });
                                continue;
                            };
                            // Per-orbit delivery outcome for the ephemeris row,
                            // read off `outcomes[0]` (never a row count). The
                            // ephemeris seam carries no withheld-covariance
                            // channel, so the delivered row is simply
                            // "delivered" or the engine's failure variant.
                            let eph_outcome =
                                eph.outcomes.first().map(|oc| orbit_outcome_channel(oc, None));
                            // Wrapper returns degrees; compare in radians.
                            let emp_ra_rad = entry.ra_deg.to_radians();
                            let emp_dec_rad = entry.dec_deg.to_radians();

                            // Sky-plane 2×2 covariance (arcsec², RA·cosδ): the
                            // engine's delivered per-method covariance of this
                            // row's request (see `published_sky_covariance`).
                            let delivered: Option<[[f64; 2]; 2]> = entry
                                .covariance
                                .map(|c| delivered_sky_covariance(&c, emp_dec_rad));
                            let emp_radec_cov = published_sky_covariance(delivered);
                            let eph_notes = data.notes.clone();

                            eprintln!("  {} dt={dt:>+6.0}d  ephemeris delivered", data.name);

                            // The 0.11 per-method products off the entry's own
                            // packed joint + pre-retention tally (see
                            // `read_eph_products`), spread into the row fields
                            // below exactly as the propagation sweep spreads
                            // `read_prop_products`.
                            let ep = read_eph_products(entry, uncertainty_tag);
                            results.push(ValidationResult {
                                object: data.name.clone(),
                                population: data.population.clone(),
                                epoch_mjd_tdb: data.epoch,
                                dt_days: dt,
                                t_mjd_tdb: data.epoch + dt,
                                force_model: "standard".to_string(),
                                test_type: "ephemeris".to_string(),
                                channel: channel.clone(),
                                observer: Some(obs_code.to_string()),
                                emp_vs_horizons_km: None,
                                emp_pos_au: None,
                                emp_pos_cov_au2: None,
                                emp_stm: None,
                                emp_time_ms: Some(emp_eph_ms),
                                // The sky position as delivered; the harness derives every
                                // difference with Horizons from these.
                                emp_ra_rad: Some(emp_ra_rad),
                                emp_dec_rad: Some(emp_dec_rad),
                                emp_rho_au: Some(entry.rho_au),
                                emp_light_time_d: entry
                                    .light_time_days
                                    .is_finite()
                                    .then_some(entry.light_time_days),
                                separation_arcsec: None,
                                d_ra_arcsec: None,
                                d_dec_arcsec: None,
                                emp_radec_cov_arcsec2: emp_radec_cov,
                                d_rho_km: None,
                                d_light_time_s: None,
                                ic_pos_au: Some(data.ic_pos),
                                ic_vel_au_d: Some(data.ic_vel),
                                ic_a1: Some(data.a1),
                                ic_a2: Some(data.a2),
                                ic_a3: Some(data.a3),
                                ic_g_alpha: Some(data.ng_alpha),
                                ic_g_r0: Some(data.ng_r0),
                                ic_g_m: Some(data.ng_m),
                                ic_g_n: Some(data.ng_n),
                                ic_g_k: Some(data.ng_k),
                                ic_non_grav_dt: data.ng_dt,
                                ref_pos_au: None,
                                ref_vel_au_d: None,
                                ref_ra_rad: Some(hor_ra_rad),
                                ref_dec_rad: Some(hor_dec_rad),
                                ref_rho_au: Some(hor.rho_au),
                                ref_light_time_d: hor_light_time_d,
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
                                excluded_perturbers_naif: data.excluded_naif.clone(),
                                // Prop / eph rows run no fit, so there is no
                                // disposition to report. `None` reads as "not
                                // applicable", never as "fixed".
                                od_disposition_marsden: None,
                                od_disposition_dt: None,
                                od_disposition_amrat: None,
                                od_solve_for_used: None,
                                od_joint_covariance_width: None,
                                od_disposition_thrust: Vec::new(),
                                od_warnings: Vec::new(),
                                propagation_uncertainty: Some(uncertainty_tag.to_string()),
                                input_cov_source: Some(input_cov_source_of(data, uncertainty_tag)),
                                input_cov: input_cov_of(data, uncertainty_tag),
                                // Per-method output read off the delivered entry
                                // (`read_eph_products`, above): the resolved kind
                                // + packed joint off `entry.joint`, and — on a
                                // row the engine split — the pre-retention
                                // mixture tallies off `entry.mixture_tally`. The
                                // per-orbit outcome channel is `outcomes[0]`; the
                                // published sky 2×2 is the delivered covariance
                                // — see `published_sky_covariance`.
                                resolved_method: ep.resolved_method,
                                cov_kind: ep.cov_kind,
                                cov_joint_width: ep.cov_joint_width,
                                cov_tri: ep.cov_tri,
                                orbit_delivered: eph_outcome.as_ref().map(|(d, _)| *d),
                                orbit_status: eph_outcome.as_ref().map(|(_, s)| s.clone()),
                                mix_n_components_total: ep.mix_n_components_total,
                                mix_weight_delivered: ep.mix_weight_delivered,
                                mix_n_failed: ep.mix_n_failed,
                                mix_n_unresolved: ep.mix_n_unresolved,
                                mix_n_curvature_refused: ep.mix_n_curvature_refused,
                                mix_n_sky_linearization_refused: ep.mix_n_sky_linearization_refused,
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
                                layup_chi2: None,
                                layup_reduced_chi2: None,
                                layup_n_obs_used: None,
                                layup_converged: None,
                                layup_flag: None,
                                layup_flag_name: None,
                                layup_flag_meaning: None,
                                layup_time_ms: None,
                                adam_core_vs_horizons_km: None,
                                adam_core_separation_arcsec: None,
                                adam_core_d_ra_arcsec: None,
                                adam_core_d_dec_arcsec: None,
                                adam_core_d_rho_km: None,
                                adam_core_time_ms: None,
                                adam_core_chi2: None,
                                adam_core_reduced_chi2: None,
                                adam_core_n_obs_used: None,
                                adam_core_n_obs_rejected: None,
                                adam_core_converged: None,
                                adam_core_sigma_source: None,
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
                                tool_unsupported: None,
                                // GRSS is an external comparator; the reference channel never fills these.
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
                                source_version: engine_version.clone(),
                                timestamp: timestamp.clone(),
                                notes: eph_notes,
                                ..ValidationResult::empty()
                            });
                        }
                        None => {
                            dropped.push(DroppedRow {
                                id: row_id,
                                reason: "no ephemeris timing run executed".to_string(),
                            });
                            continue;
                        }
                    }
                }
                } // end for &obs_code (observing sites)
                } // end for &attach

                (results, dropped)
            })
            .collect()
    };

    let mut rows = Vec::new();
    let mut dropped = unloaded_drops;
    for (r, d) in all_results {
        rows.extend(r);
        dropped.extend(d);
    }
    // The candidate list and the run must agree on what a row is and in what
    // order the run emits them, or a leg could lose or invent rows unseen.
    let candidates = candidate_rows(objs, config);
    let emitted: Vec<String> = rows
        .iter()
        .map(|r| {
            RowId {
                object: r.object.clone(),
                test_type: r.test_type.clone(),
                propagation_uncertainty: r.propagation_uncertainty.clone().unwrap_or_default(),
                dt_days: r.dt_days,
                observer: r.observer.clone(),
                force_model: r.force_model.clone(),
            }
            .key()
        })
        .collect();
    crate::rows::check_accounted(&candidates, config.select.as_ref(), &emitted, &dropped)?;
    Ok(PropagationRun { rows, dropped })
}

/// The rows of the selected propagation candidates as [`propagation_base_row`]
/// builds them, with no engine call: what `validate run --emit-plan-rows` strips
/// into the plan rows of the decoupled heavy rows, so the channels and the
/// externals can replay them while the heavy legs still compute them.
///
/// The selection must name propagation rows only (an ephemeris row's note is
/// written from the engine's first-order ephemeris, so it is not
/// input-determined and cannot be emitted). A row whose inputs are missing is
/// dropped with the same reason the real run gives; the engine's own refusals
/// are found only by computing, which the final assemble checks.
pub fn emit_propagation_rows(
    ctx: &Context,
    objs: &[&ValidationObject],
    config: &ValidateConfig,
    horizons_cache_dir: &std::path::Path,
    sbdb_cache_dir: &std::path::Path,
) -> Result<PropagationRun, String> {
    use empyrean_validation::schema::uncertainty_modes as um;
    let Some(select) = config.select.as_ref() else {
        return Err(
            "--emit-plan-rows needs --select: it emits the decoupled rows only".to_string(),
        );
    };
    let candidates = candidate_rows(objs, config);
    if let Some(bad) = candidates
        .iter()
        .find(|c| select.contains(c) && c.test_type != "propagation")
    {
        return Err(format!(
            "--emit-plan-rows takes propagation rows only; {} has test_type {}, whose plan \
             content the engine writes",
            bad.key(),
            bad.test_type
        ));
    }
    let timestamp = chrono::Utc::now().to_rfc3339();
    let engine_version = empyrean::version_string().ok();
    let mut rows = Vec::new();
    let mut dropped = Vec::new();
    for obj in objs {
        let wanted_here = candidates
            .iter()
            .any(|c| c.object == obj.name && select.contains(c));
        if !wanted_here {
            continue;
        }
        let data = load_object_data(ctx, obj, horizons_cache_dir, sbdb_cache_dir)?;
        for axis in build_uncertainty_axes(config.uncertainty_axis, is_close_approach(obj.name)) {
            let uncertainty_tag = um::compose(axis.tag, um::DETECTION_ON);
            for tier_str in &config.tiers {
                for &dt in data.dt_list {
                    let row_id = RowId::propagation(&data.name, &uncertainty_tag, tier_str, dt);
                    if !select.contains(&row_id) {
                        continue;
                    }
                    match propagation_row_inputs(&data, tier_str, dt) {
                        Ok(RowInputs { hor, .. }) => rows.push(propagation_base_row(
                            &data,
                            tier_str,
                            dt,
                            hor,
                            &uncertainty_tag,
                            &engine_version,
                            &timestamp,
                        )),
                        Err(reason) => dropped.push(DroppedRow { id: row_id, reason }),
                    }
                }
            }
        }
    }
    let emitted: Vec<String> = rows
        .iter()
        .map(|r| {
            RowId {
                object: r.object.clone(),
                test_type: r.test_type.clone(),
                propagation_uncertainty: r.propagation_uncertainty.clone().unwrap_or_default(),
                dt_days: r.dt_days,
                observer: r.observer.clone(),
                force_model: r.force_model.clone(),
            }
            .key()
        })
        .collect();
    crate::rows::check_accounted(&candidates, Some(select), &emitted, &dropped)?;
    Ok(PropagationRun { rows, dropped })
}

/// Result of [`run_od_validation`] — the existing per-row metric records
/// plus a per-object orbit + covariance sidecar and the bidirectional
/// orbit comparisons used by the orbit-comparison panel.
pub struct OdValidationOutput {
    /// Per-row metric records (existing `validation_rust_od.json` shape).
    pub results: Vec<ValidationResult>,
    /// Per-object fitted orbit + covariance, in native + ICRF-Cartesian
    /// + ecliptic-Keplerian representations. Includes both the
    ///   at-native-epoch records and any propagated records used as inputs
    ///   to the comparison kernel.
    pub captured_orbits: Vec<CapturedOrbit>,
    /// Bidirectional comparisons: per (empyrean_od, reference) pair, one
    /// comparison at the fit epoch and one at the reference epoch.
    pub orbit_comparisons: Vec<OrbitComparison>,
}

/// The solve-for metadata a fit reports about itself, in the schema's
/// wire shape.
///
/// Read off the *result*, never off the config: under
/// `SolveForParams::Auto` the two differ by design, and the whole point of
/// recording dispositions is to capture the width the fit actually ran at.
struct SolveMetadata {
    marsden: Option<String>,
    dt: Option<String>,
    amrat: Option<String>,
    thrust: Vec<String>,
    solve_for_used: Option<String>,
    warnings: Vec<String>,
    joint_width: Option<u32>,
}

impl SolveMetadata {
    fn from_fit(dr: &empyrean::DetermineResult) -> Self {
        let d = &dr.dispositions;
        // Trailing all-fixed entries carry no information — every orbit
        // declares MAX_THRUST_SEGMENTS slots whether or not it has burns —
        // so trim to the last non-fixed entry. An orbit with no thrust at
        // all reports an empty list rather than a run of "fixed".
        let last_active = d
            .thrust
            .iter()
            .rposition(|p| !matches!(p, empyrean::ParamDisposition::Fixed));
        let thrust = match last_active {
            Some(i) => d.thrust[..=i]
                .iter()
                .map(|p| p.as_tag().to_string())
                .collect(),
            None => Vec::new(),
        };
        let solve_for_used = Some(
            match dr.solve_for_used {
                empyrean::SolveForParams::StateOnly => "state_only",
                empyrean::SolveForParams::StateAndNonGrav => "state_and_nongrav",
                empyrean::SolveForParams::Auto => "auto",
                empyrean::SolveForParams::Explicit(_) => "explicit",
            }
            .to_string(),
        );
        Self {
            marsden: Some(d.marsden.as_tag().to_string()),
            dt: Some(d.dt.as_tag().to_string()),
            amrat: Some(d.amrat.as_tag().to_string()),
            thrust,
            solve_for_used,
            warnings: dr.warnings.clone(),
            // The go-forward joint. A state-only fit carries no
            // `solved_covariance`, and its joint is the 6×6 — reported as
            // width 6 rather than left absent, so "state-only fit" and
            // "channel does not report a width" stay distinguishable.
            joint_width: Some(dr.solved_covariance.as_ref().map_or(6, |c| c.width as u32)),
        }
    }
}

/// Resolve NAIF ids from a plan row's `excluded_perturbers_naif` into the
/// origins the engine takes off the perturber set.
///
/// An id the engine does not recognise is an error, not a body to skip. The
/// old OD path silently mapped an unparseable designation to "exclude
/// nothing", which is the worst of the three outcomes: the object runs *with*
/// the self-perturbation, and the row still reads as a self-perturber row.
pub(crate) fn naif_to_origins(naif: &[i32]) -> Result<Vec<Origin>, String> {
    naif.iter()
        .map(|&id| {
            Origin::from_naif_id(id)
                .ok_or_else(|| format!("unknown NAIF id in excluded_perturbers_naif: {id}"))
        })
        .collect()
}

/// Build an OD **failure row**: a `ValidationResult` that records *why* no fit
/// was produced, in the same row stream a successful fit would have joined.
///
/// The `determine()` error path already emitted one of these (empyrean-8l28);
/// this lifts that pattern out so every way an OD can fail to produce a number
/// goes through it. A fixture that is missing, unreadable, unparseable, or
/// empty is a validation *failure*, not an absence — the project rule is "no
/// hidden fallbacks in scientific code: never silently substitute defaults,
/// drop observations, or degrade quality; every mismatch must surface loudly."
///
/// The distinction is not cosmetic. A row carrying `od_converged: false` and
/// the reason in `notes` reaches the report and the row counts; a row that was
/// never emitted is indistinguishable downstream from "this object was never
/// part of the run". That is precisely how the OD channel stayed dead in CI
/// for the life of this repo: fifty missing fixtures produced fifty `eprintln`
/// lines nobody reads and an empty JSON array that every consumer treated as
/// "nothing to do". Fifty failure rows in the report would have said it out
/// loud on the first run.
///
/// Callers fill in whatever they know (`n_obs_used`, `emp_time_ms`,
/// `od_iterations`); everything else stays `None`, which reads as "not
/// measured" rather than a fabricated zero.
fn od_failure_row(
    obj: &ValidationObject,
    test_type: &str,
    channel: &str,
    tier_str: &str,
    excluded_naif: &[i32],
    engine_version: Option<String>,
    note: String,
) -> ValidationResult {
    let mut row = ValidationResult::empty();
    row.object = obj.name.to_string();
    row.population = obj.population.to_string();
    row.test_type = test_type.to_string();
    row.channel = channel.to_string();
    row.force_model = tier_str.to_string();
    row.od_converged = Some(false);
    row.excluded_perturbers_naif = excluded_naif.to_vec();
    row.source_version = engine_version;
    row.timestamp = chrono::Utc::now().to_rfc3339();
    row.notes = note;
    row
}

/// The radar-augmented fixture of `obj`: a file in `psv-radar`, the sibling of the optical
/// `fixtures_dir`. `None` for an object with no radar astrometry; an error naming the path when the
/// catalog lists the object as having some and no file is there.
fn radar_fixture(
    fixtures_dir: &std::path::Path,
    obj: &ValidationObject,
) -> Result<Option<std::path::PathBuf>, String> {
    let dir = fixtures_dir
        .parent()
        .map(|p| p.join("psv-radar"))
        .ok_or_else(|| format!("{} has no parent directory", fixtures_dir.display()))?;
    let found = [
        obj.name.to_string(),
        obj.name.replace('/', "_"),
        obj.mpc_designation.to_string(),
    ]
    .into_iter()
    .map(|stem| dir.join(format!("{stem}.psv")))
    .find(|p| p.exists());
    if found.is_none() && empyrean_validation::catalog::has_radar_fixture(obj.name) {
        return Err(format!(
            "{}: the catalog lists radar astrometry for this object and there is no file at {}",
            obj.name,
            dir.join(format!("{}.psv", obj.name)).display()
        ));
    }
    Ok(found)
}

/// Second OD pass: **optical + radar**, for the objects that have a
/// radar-augmented fixture in `fixtures/psv-radar/`.
///
/// Reads the same optical arc plus the ADES `<radar>` delay/Doppler table and
/// runs a second `determine` with the same `od_config`, emitting an
/// `orbit_determination_radar` row so the report and the find_orb merge
/// cross-check the radar-tightened orbit exactly as they do the optical-only
/// fit.
///
/// **Independent of the optical fixture by construction.** This used to be
/// nested inside the optical fit's success path, so the five tracked radar
/// fixtures — the only OD fixtures that were ever committed to this repo —
/// could not run at all while `fixtures/psv/` was absent: the optical branch
/// returned first. find_orb still spent CI time on its radar pass, merging
/// onto rows that could not exist. Reachability is the whole point of pulling
/// it out here.
///
/// Objects with no radar astrometry (45 of 50) return no rows. An object on the
/// catalog's radar list whose fixture is absent is an error naming the path: the
/// input is missing, and the run stops. Every other outcome is a row: a fixture
/// present but unreadable, unparseable, carrying no radar records, or failing to
/// converge is a failure with a reason, never a log line.
#[allow(clippy::too_many_arguments)]
fn run_radar_od(
    ctx: &Context,
    obj: &ValidationObject,
    fixtures_dir: &std::path::Path,
    od_config: &ODConfig,
    channel: &str,
    tier_str: &str,
    engine_version: Option<String>,
    timestamp: &str,
) -> Result<Vec<ValidationResult>, String> {
    let mut results: Vec<ValidationResult> = Vec::new();
    let excluded_naif_r: Vec<i32> = od_config
        .excluded_perturbers
        .iter()
        .copied()
        .map(Origin::naif_id)
        .collect();
    let radar_failure = |note: String| -> ValidationResult {
        od_failure_row(
            obj,
            empyrean_validation::schema::test_types::ORBIT_DETERMINATION_RADAR,
            channel,
            tier_str,
            &excluded_naif_r,
            engine_version.clone(),
            note,
        )
    };

    let Some(radar_psv) = radar_fixture(fixtures_dir, obj)? else {
        // No radar astrometry for this object — the normal case for the bulk of
        // the catalog. Nothing to report.
        return Ok(results);
    };

    let psv_r = match std::fs::read_to_string(&radar_psv) {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "  {}: radar FAIL (read PSV: {e}) — emitting failure row",
                obj.name
            );
            results.push(radar_failure(format!(
                "read radar PSV {}: {e}",
                radar_psv.display()
            )));
            return Ok(results);
        }
    };
    let obs_r = match ctx.read_ades(&psv_r) {
        Ok(o) => o,
        Err(e) => {
            eprintln!(
                "  {}: radar FAIL (parse PSV: {e}) — emitting failure row",
                obj.name
            );
            results.push(radar_failure(format!(
                "parse radar PSV {}: {e}",
                radar_psv.display()
            )));
            return Ok(results);
        }
    };
    if obs_r.radar_len() == 0 {
        eprintln!(
            "  {}: radar FAIL (fixture carries zero radar records) — emitting failure row",
            obj.name
        );
        let mut row = radar_failure(format!(
            "radar PSV {} parsed to {} observations but zero <radar> records",
            radar_psv.display(),
            obs_r.len()
        ));
        row.n_obs_used = Some(obs_r.len() as u32);
        results.push(row);
        return Ok(results);
    }

    eprintln!(
        "  {}: + radar OD ({} obs incl {} radar)...",
        obj.name,
        obs_r.len(),
        obs_r.radar_len()
    );
    let t0r = std::time::Instant::now();
    // determine is batch-first: it groups the observations by ADES object
    // identifier and returns one entry per group, so a fit that fails is a
    // failed *entry* inside an `Ok` batch rather than an `Err` from the call.
    // `into_single` collapses both hazards onto this row's existing failure
    // path — it refuses a batch that is not exactly one delivered fit, naming
    // the objects when a fixture grouped into several rather than picking one.
    let dr = match ctx
        .determine(&obs_r, None, od_config)
        .and_then(|batch| batch.into_single())
    {
        Ok(dr) => dr,
        Err(e) => {
            let ms_fail = t0r.elapsed().as_secs_f64() * 1000.0;
            eprintln!("  {}: radar OD FAIL ({e}) — emitting failure row", obj.name);
            let mut row = radar_failure(format!("radar determine FAIL: {e}"));
            // `n_obs_used` and `od_iterations` are left EMPTY, not filled with
            // stand-ins. The fit failed, so it used no observations and ran an
            // unknown number of iterations; the only honest value is "no
            // value".
            //
            // What used to be here: `n_obs_used = obs_r.len()` (the fixture's
            // observation count, never a fitted selection) and
            // `od_iterations = od_config.max_iterations` (the CAP, echoed back
            // as though the solver had reached it). Both read as measurements
            // in the results JSON and in the report, and both are fiction.
            // Measured cost of that: Bennu's radar row reported "100
            // iterations, 603 observations" for a solve that stopped at 27
            // iterations on damping exhaustion having selected nothing — which
            // is a completely different failure, with a completely different
            // fix, from the "hit the iteration cap on a 603-observation arc"
            // the row described. The real cause is in `error`, which carries
            // the solver's own stop reason; nothing needs to be invented
            // alongside it.
            row.emp_time_ms = Some(ms_fail);
            results.push(row);
            return Ok(results);
        }
    };
    let ms_r = t0r.elapsed().as_secs_f64() * 1000.0;
    let orbit_r = dr.state();
    let meta_r = SolveMetadata::from_fit(&dr);
    eprintln!(
        "    radar: converged={} rms_combined={:.4} ({:.0}ms)",
        dr.converged, dr.summary.rms_combined_arcsec, ms_r
    );
    results.push(ValidationResult {
        object: obj.name.to_string(),
        population: obj.population.to_string(),
        epoch_mjd_tdb: orbit_r.epoch.mjd_tdb().unwrap_or(f64::NAN),
        dt_days: 0.0,
        t_mjd_tdb: orbit_r.epoch.mjd_tdb().unwrap_or(f64::NAN),
        force_model: tier_str.to_string(),
        test_type: empyrean_validation::schema::test_types::ORBIT_DETERMINATION_RADAR.to_string(),
        channel: channel.to_string(),
        observer: None,
        emp_vs_horizons_km: None,
        emp_pos_au: Some(orbit_r.position),
        emp_pos_cov_au2: None,
        emp_stm: None,
        emp_time_ms: Some(ms_r),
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
        n_obs_used: Some(dr.summary.num_selected as u32),
        od_iterations: Some(dr.iterations),
        od_converged: Some(dr.converged),
        od_rms_ra_arcsec: Some(dr.summary.rms_ra_arcsec),
        od_rms_dec_arcsec: Some(dr.summary.rms_dec_arcsec),
        od_rms_combined_arcsec: Some(dr.summary.rms_combined_arcsec),
        od_chi2: Some(dr.summary.chi2),
        od_reduced_chi2: Some(dr.summary.reduced_chi2),
        od_a1: recorded_nongrav(
            meta_r.marsden.as_deref(),
            [dr.orbit.a1, dr.orbit.a2, dr.orbit.a3],
        )[0],
        od_a2: recorded_nongrav(
            meta_r.marsden.as_deref(),
            [dr.orbit.a1, dr.orbit.a2, dr.orbit.a3],
        )[1],
        od_a3: recorded_nongrav(
            meta_r.marsden.as_deref(),
            [dr.orbit.a1, dr.orbit.a2, dr.orbit.a3],
        )[2],
        od_g_alpha: recorded_g(meta_r.marsden.as_deref(), &dr.orbit)[0],
        od_g_r0: recorded_g(meta_r.marsden.as_deref(), &dr.orbit)[1],
        od_g_m: recorded_g(meta_r.marsden.as_deref(), &dr.orbit)[2],
        od_g_n: recorded_g(meta_r.marsden.as_deref(), &dr.orbit)[3],
        od_g_k: recorded_g(meta_r.marsden.as_deref(), &dr.orbit)[4],
        od_fit_dt: recorded_fit_dt(meta_r.marsden.as_deref(), &dr.orbit),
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
        excluded_perturbers_naif: excluded_naif_r,
        od_disposition_marsden: meta_r.marsden,
        od_disposition_dt: meta_r.dt,
        od_disposition_amrat: meta_r.amrat,
        od_disposition_thrust: meta_r.thrust,
        od_solve_for_used: meta_r.solve_for_used,
        od_warnings: meta_r.warnings,
        od_joint_covariance_width: meta_r.joint_width,
        propagation_uncertainty: None,
        input_cov_source: None,
        input_cov: None,
        // The optical+radar fit is a single untagged row (the plan emits no
        // per-method axis on the radar seam), so it carries no OD method axis
        // and no per-fit packed joint — the per-method OD fit rows ride the
        // optical `orbit_determination` seam (see `od_fit_method_rows`).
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
        layup_chi2: None,
        layup_reduced_chi2: None,
        layup_n_obs_used: None,
        layup_converged: None,
        layup_flag: None,
        layup_flag_name: None,
        layup_flag_meaning: None,
        layup_time_ms: None,
        adam_core_vs_horizons_km: None,
        adam_core_separation_arcsec: None,
        adam_core_d_ra_arcsec: None,
        adam_core_d_dec_arcsec: None,
        adam_core_d_rho_km: None,
        adam_core_time_ms: None,
        adam_core_chi2: None,
        adam_core_reduced_chi2: None,
        adam_core_n_obs_used: None,
        adam_core_n_obs_rejected: None,
        adam_core_converged: None,
        adam_core_sigma_source: None,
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
        tool_unsupported: None,
        emp_ra_rad: None,
        emp_dec_rad: None,
        emp_rho_au: None,
        emp_light_time_d: None,
        // GRSS is an external comparator; the reference channel never fills these.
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
        source_version: engine_version.clone(),
        timestamp: timestamp.to_string(),
        notes: format!("optical+radar ({} radar obs)", obs_r.radar_len()),
        ..ValidationResult::empty()
    });
    Ok(results)
}

/// The note every `orbit_determination_transport` row carries. The plan row
/// carries no transport target (its `t_mjd_tdb` is a `0.0` placeholder — the
/// far-epoch target is runtime-derived), so the post-fit covariance is
/// transported AT THE FIT EPOCH (dt = 0). Named on the row so a reader never
/// mistakes the degenerate (zero-offset) cross-method diagnostic for a
/// far-epoch transport — design ruling 13 — and matched to the core channel's
/// `replay_od_transport` caveat so rust and core transport rows read alike.
const OD_TRANSPORT_FIT_EPOCH_NOTE: &str = "transport at the fit epoch (plan row carries no target; \
     the far-epoch target is the OD runner's paired-orbit epoch)";

/// The post-fit OD transport leg (design ruling 9): the *transport* of the
/// fitted covariance runs every method, independent of what the fit itself
/// delivers. The wrapper's `ODConfig` refuses a non-first-order *fit* by name
/// (the method-tagged OD fit rows carry that refusal — see
/// [`od_fit_method_rows`]), but a *propagation* of the fitted covariance runs
/// every method, so this is where SecondOrder / SigmaPoint / MonteCarlo /
/// GaussianMixture produce a joint on the OD seam even where the fit refuses
/// them.
///
/// For one fitted orbit it emits one `orbit_determination_transport` row per
/// method the plan carries ([`build_uncertainty_axes`], the same axis the
/// propagation sweep uses — identical method mapping and the suite-wide
/// Monte-Carlo N / seed), propagating the fitted orbit *with its solved
/// covariance* to the FIT EPOCH under each method and reading the propagation
/// products off the delivered result exactly as the propagation sweep does (no
/// recompute): [`resolved_method_for`] the delivered kind, the delivered packed
/// joint ([`cov_kind_wire`] / width / lower triangle), the per-orbit delivery
/// outcome off `outcomes[0]` ([`orbit_outcome_channel`] — never a row count),
/// the position-covariance moment view, and the retained Gaussian-mixture
/// tallies ([`populate_mixture_tallies`]) on a row the engine split.
///
/// The transport target is the fit epoch (dt = 0): the plan row carries no
/// target and a per-fit leg has no paired far-epoch orbit, so the leg matches
/// the core channel at this pin. The dispatch and the delivered kinds are real;
/// the cross-method *numeric* diagnostic is degenerate at a zero offset and is
/// captioned as such in [`OD_TRANSPORT_FIT_EPOCH_NOTE`].
#[allow(clippy::too_many_arguments)]
fn od_transport_rows(
    ctx: &Context,
    fitted: &Orbit,
    channel: &str,
    object: &str,
    population: &str,
    tier: ForceModelTier,
    tier_str: &str,
    excluded: &[Origin],
    is_close_approach: bool,
    base_notes: &str,
    engine_version: Option<String>,
    timestamp: &str,
) -> Vec<ValidationResult> {
    // The transport target: the fit epoch, read off the fitted orbit's state
    // (dt = 0). The plan row's `t_mjd_tdb` is a `0.0` placeholder, so the
    // target is derived here, never read from the row.
    let fit_epoch = fitted.state.epoch;
    let fit_epoch_mjd = fit_epoch.mjd_tdb().unwrap_or(f64::NAN);
    // The requested-perturber NAIF ids for the row, derived from the Origins
    // the fit used (never read off a moved-out catalog field).
    let excluded_naif: Vec<i32> = excluded.iter().copied().map(Origin::naif_id).collect();
    // Same axis as the propagation sweep and the plan's transport rows
    // (`plan_methods_for_object`): a close-approach object adds the mixture arm.
    use empyrean_validation::schema::uncertainty_modes as um;
    let axes = build_uncertainty_axes(true, is_close_approach);
    let mut rows: Vec<ValidationResult> = Vec::with_capacity(axes.len());

    for axis in &axes {
        let prop_config = PropagationConfig {
            force_model: tier,
            excluded_perturbers: excluded.to_vec(),
            uncertainty_method: axis.method.clone(),
            frame: Frame::ICRF,
            ..PropagationConfig::default()
        };

        // The 0.11 per-method products, read off the delivered propagation
        // exactly as the propagation sweep reads them (never recomputed).
        let mut resolved_kind: Option<CovarianceKind> = None;
        let mut emp_pos_cov: Option<[[f64; 3]; 3]> = None;
        let mut cov_joint: Option<empyrean::PackedJoint> = None;
        let mut outcome_channel: Option<(bool, String)> = None;
        let mut mixture_components: Vec<empyrean::propagate::MixtureComponent> = Vec::new();
        let mut emp_pos: Option<[f64; 3]> = None;

        let t0 = Instant::now();
        let emp_ms = match ctx.propagate(std::slice::from_ref(fitted), &[fit_epoch], &prop_config) {
            Ok(result) => {
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                if let Some(st) = result.states.first() {
                    emp_pos = Some(st.position);
                    // The per-method products — the delivered per-state packed
                    // joint (for every kind, sampling kinds included), the
                    // resolved kind, the per-orbit outcome, and the retained
                    // mixture components — read off the result by the same
                    // shared readback the propagation sweep uses (no copy).
                    let products = read_prop_products(&result, axis.attach);
                    resolved_kind = products.resolved_kind;
                    emp_pos_cov = products.emp_pos_cov;
                    cov_joint = products.cov_joint;
                    outcome_channel = products.outcome_channel;
                    mixture_components = products.mixture_components;
                }
                Some(ms)
            }
            Err(e) => {
                // A hard propagation error is still a reported row (with the
                // products unset), never a dropped row.
                eprintln!("  {object} OD transport {} FAIL ({e})", axis.tag);
                None
            }
        };

        // The transport row mirrors the plan's `orbit_determination_transport`
        // row shape (identity + method tag), filled with the fit-epoch target
        // and the delivered products. It is not a propagation/ephemeris row, so
        // it carries no IC / ref values — `empty()` is the plan's own base.
        let mut row = ValidationResult::empty();
        row.object = object.to_string();
        row.population = population.to_string();
        row.epoch_mjd_tdb = fit_epoch_mjd;
        row.dt_days = 0.0;
        row.t_mjd_tdb = fit_epoch_mjd;
        row.force_model = tier_str.to_string();
        row.test_type =
            empyrean_validation::schema::test_types::ORBIT_DETERMINATION_TRANSPORT.to_string();
        row.channel = channel.to_string();
        row.emp_pos_au = emp_pos;
        row.emp_pos_cov_au2 = emp_pos_cov;
        row.emp_time_ms = emp_ms;
        row.excluded_perturbers_naif = excluded_naif.clone();
        row.propagation_uncertainty = Some(um::compose(axis.tag, um::DETECTION_ON));
        // Per-method products, read off the 0.11 wrapper (never recomputed).
        // resolved_method is the delivered kind's method, composed with the
        // arm this row actually carries (read off `propagation_uncertainty`
        // via `arm_of`, like the python and cli channels) rather than a
        // hardcoded `detection_on`; a tag with no arm stays bare.
        row.resolved_method = resolved_method_for(axis.tag, resolved_kind).map(|m| {
            match row.propagation_uncertainty.as_deref().and_then(um::arm_of) {
                Some(arm) => um::compose(&m, arm),
                None => m,
            }
        });
        row.cov_kind = cov_joint.as_ref().map(|j| cov_kind_wire(j.kind));
        row.cov_joint_width = cov_joint.as_ref().map(|j| j.width as u32);
        row.cov_tri = cov_joint.as_ref().map(|j| j.tri.clone());
        row.orbit_delivered = outcome_channel.as_ref().map(|(d, _)| *d);
        row.orbit_status = outcome_channel.as_ref().map(|(_, s)| s.clone());
        row.source_version = engine_version.clone();
        row.timestamp = timestamp.to_string();
        row.notes = if base_notes.is_empty() {
            OD_TRANSPORT_FIT_EPOCH_NOTE.to_string()
        } else {
            format!("{base_notes}; {OD_TRANSPORT_FIT_EPOCH_NOTE}")
        };
        // Gaussian-mixture side table: populate only on a row the engine
        // actually split (delivered a Mixture); an unsplit row keeps every
        // tally `None`, matching the propagation sweep and the core channel.
        if resolved_kind == Some(CovarianceKind::Mixture) {
            populate_mixture_tallies(&mixture_components, &mut row);
        }
        rows.push(row);
    }
    rows
}

/// The per-method OD fit config: the legacy fit's config with ONLY
/// [`ODConfig::uncertainty_method`] swapped to the method a row's tag names.
/// Config parity — every other field inherited unchanged — is the whole point:
/// a per-method fit differs from the legacy fit by the method alone, so a
/// `FirstOrder` request is byte-identical to the legacy (default-method) config
/// and delivers a bit-identical fit.
fn od_fit_config(base: &ODConfig, method: &UncertaintyMethod) -> ODConfig {
    ODConfig {
        uncertainty_method: method.clone(),
        ..base.clone()
    }
}

/// Fill the fit-outcome fields of a method-tagged OD fit row off a delivered
/// [`DetermineResult`](empyrean::DetermineResult) — used for a FRESH fit (e.g.
/// `auto`) whose metrics the cloned legacy row does not already carry. Mirrors
/// the legacy OD fit row's field assignments exactly, so a reused-legacy row
/// and a freshly-filled row of the same method agree field for field.
fn set_od_fit_metrics(row: &mut ValidationResult, dr: &empyrean::DetermineResult, ms: f64) {
    let orbit = dr.state();
    let meta = SolveMetadata::from_fit(dr);
    let epoch = orbit.epoch.mjd_tdb().unwrap_or(f64::NAN);
    row.epoch_mjd_tdb = epoch;
    row.t_mjd_tdb = epoch;
    row.emp_pos_au = Some(orbit.position);
    row.emp_time_ms = Some(ms);
    row.n_obs_used = Some(dr.summary.num_selected as u32);
    row.od_iterations = Some(dr.iterations);
    row.od_converged = Some(dr.converged);
    row.od_rms_ra_arcsec = Some(dr.summary.rms_ra_arcsec);
    row.od_rms_dec_arcsec = Some(dr.summary.rms_dec_arcsec);
    row.od_rms_combined_arcsec = Some(dr.summary.rms_combined_arcsec);
    row.od_chi2 = Some(dr.summary.chi2);
    row.od_reduced_chi2 = Some(dr.summary.reduced_chi2);
    row.od_disposition_marsden = meta.marsden;
    row.od_disposition_dt = meta.dt;
    row.od_disposition_amrat = meta.amrat;
    row.od_disposition_thrust = meta.thrust;
    row.od_solve_for_used = meta.solve_for_used;
    row.od_warnings = meta.warnings;
    row.od_joint_covariance_width = meta.joint_width;
}

/// Reset the fit-outcome fields a *refused* per-method OD fit row must not carry
/// (the engine produced no fit): the fitted state, the residual/convergence
/// metrics, and the solve dispositions all go to their empty forms. The row
/// keeps its identity (object, epoch, force model, method tag). Timing is set by
/// the caller (a refusal still costs a measurable call).
fn clear_od_fit_metrics(row: &mut ValidationResult) {
    row.emp_pos_au = None;
    row.n_obs_used = None;
    row.od_iterations = None;
    row.od_converged = None;
    row.od_rms_ra_arcsec = None;
    row.od_rms_dec_arcsec = None;
    row.od_rms_combined_arcsec = None;
    row.od_chi2 = None;
    row.od_reduced_chi2 = None;
    row.od_disposition_marsden = None;
    row.od_disposition_dt = None;
    row.od_disposition_amrat = None;
    row.od_disposition_thrust = Vec::new();
    row.od_solve_for_used = None;
    row.od_warnings = Vec::new();
    row.od_joint_covariance_width = None;
}

/// Overlay a delivered OD fit's per-method products onto a row: the delivery
/// outcome (`orbit_delivered = true`, `orbit_status = "delivered"`) and, when
/// the method attaches a covariance (every method but `none`), the resolved
/// kind (composed with the row's arm, like the transport rows) and the fitted
/// packed joint (`cov_kind` / `cov_joint_width` / `cov_tri`). The `none` row
/// publishes the first-order fit covariance-free — its joint fields stay `None`
/// (cloned from the legacy row), mirroring a `none` propagation row.
fn fill_delivered_od_products(
    row: &mut ValidationResult,
    dr: &empyrean::DetermineResult,
    attach: bool,
    method_tag: &str,
) {
    use empyrean_validation::schema::uncertainty_modes as um;
    row.orbit_delivered = Some(true);
    row.orbit_status = Some("delivered".to_string());
    if attach {
        let joint = dr.state().joint;
        let arm = row.propagation_uncertainty.as_deref().and_then(um::arm_of);
        row.resolved_method =
            resolved_method_for(method_tag, Some(dr.resolved_method)).map(|m| match arm {
                Some(a) => um::compose(&m, a),
                None => m,
            });
        row.cov_kind = joint.as_ref().map(|j| cov_kind_wire(j.kind));
        row.cov_joint_width = joint.as_ref().map(|j| j.width as u32);
        row.cov_tri = joint.as_ref().map(|j| j.tri.clone());
    }
}

/// The method-tagged OD fit rows (`orbit_determination`): the same fit the
/// legacy untagged row ran, now under each uncertainty method the plan carries
/// ([`build_uncertainty_axes`], crossed with the `detection_on` arm). Each row
/// runs `determine` with the per-method [`od_fit_config`] — the legacy config
/// with `uncertainty_method` swapped, nothing else — and records:
///
/// - `first_order` / `auto` (and `none`, covariance-free) deliver the fit; the
///   `first_order` / `auto` rows carry the resolved kind and the fitted joint,
///   `none` publishes covariance-free. The fit is first-order by construction,
///   so `auto` resolves to first order and its `resolved_method` says so.
/// - `second_order` / `sigma_point` / `monte_carlo` / `gaussian_mixture` are
///   refused by the engine by name: `orbit_delivered = false`, the engine's
///   refusal text in `orbit_status`, and the method named in `notes`.
///
/// The `none` / `first_order` configs are byte-identical to the legacy config,
/// so those rows REUSE the legacy fit (`legacy_fit`) — bit-identical by
/// construction and no redundant solve — while every other method runs a fresh
/// `determine`. The row starts as a clone of the legacy fit row so identity and
/// (for the reused rows) the fit metrics carry over unchanged.
#[allow(clippy::too_many_arguments)]
fn od_fit_method_rows(
    ctx: &Context,
    observations: &empyrean::Observations,
    od_config: &ODConfig,
    legacy_fit: &empyrean::DetermineResult,
    legacy_row: &ValidationResult,
    is_close_approach: bool,
    timestamp: &str,
) -> Vec<ValidationResult> {
    use empyrean_validation::schema::uncertainty_modes as um;
    let axes = build_uncertainty_axes(true, is_close_approach);
    let base_notes = legacy_row.notes.clone();
    let mut rows: Vec<ValidationResult> = Vec::with_capacity(axes.len());
    for axis in &axes {
        let tag = um::compose(axis.tag, um::DETECTION_ON);
        let method_config = od_fit_config(od_config, &axis.method);
        // `none` / `first_order` → byte-identical to the legacy config → reuse
        // the legacy fit (bit-identical, no redundant solve). Everything else
        // runs its own fit.
        let reuse = method_config == *od_config;

        let mut row = legacy_row.clone();
        row.propagation_uncertainty = Some(tag.clone());
        row.timestamp = timestamp.to_string();

        if reuse {
            fill_delivered_od_products(&mut row, legacy_fit, axis.attach, axis.tag);
        } else {
            let t0 = Instant::now();
            let res = ctx
                .determine(observations, None, &method_config)
                .and_then(|batch| batch.into_single());
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            match res {
                Ok(dr) => {
                    set_od_fit_metrics(&mut row, &dr, ms);
                    fill_delivered_od_products(&mut row, &dr, axis.attach, axis.tag);
                }
                Err(e) => {
                    clear_od_fit_metrics(&mut row);
                    row.emp_time_ms = Some(ms);
                    row.orbit_delivered = Some(false);
                    // The engine's refusal text, which names the method — carried
                    // verbatim, never downgraded to a first-order posterior.
                    row.orbit_status = Some(e.to_string());
                    row.notes = if base_notes.is_empty() {
                        format!("uncertainty method {} refused by the engine", axis.tag)
                    } else {
                        format!(
                            "{base_notes}; uncertainty method {} refused by the engine",
                            axis.tag
                        )
                    };
                }
            }
        }
        rows.push(row);
    }
    rows
}

/// Run orbit-determination validation: load PSV from
/// `validation/fixtures/psv/{name}.psv`, run `ctx.determine`, emit one
/// `ValidationResult` row per object with `test_type =
/// "orbit_determination"`. The fitted Cartesian state at the OD epoch
/// is stored in `emp_pos_au` so Section 09 can compute cross-channel
/// fidelity for OD the same way it does for propagation.
///
/// Also emits [`CapturedOrbit`] sidecar records for the
/// orbit-comparison panel:
/// - one per successful OD fit (`source = "empyrean_od"`), and
/// - one per object that has a JPL SBDB entry (`source = "sbdb"`).
///
/// The comparison kernel pairs these by `object` to produce the
/// per-object Δstate + Mahalanobis distances + σ ratios shown in the
/// "Fitted orbit + covariance vs references" report panel.
pub fn run_od_validation(
    ctx: &Context,
    objs: &[&ValidationObject],
    fixtures_dir: &std::path::Path,
    max_iterations: u32,
    tier: ForceModelTier,
    sbdb_cache_dir: Option<&std::path::Path>,
) -> Result<OdValidationOutput, String> {
    use empyrean_validation::inputs::{InputProduct, missing_input};

    let timestamp = chrono::Utc::now().to_rfc3339();
    let channel = "rust".to_string();
    // Provenance: the exact empyrean engine (empyrean-core / villeneuve /
    // scott / nolan) this channel exercises. Stamped on every row (including
    // the OD-failure row) so the merged report records which code produced —
    // or failed to produce — the fit. `None` only if the version FFI fails;
    // same accessor the CapturedOrbit sidecar uses, so a row and its sidecar
    // always agree.
    let engine_version = empyrean::version_string().ok();
    let tier_str = match tier {
        ForceModelTier::Approximate => "approximate",
        ForceModelTier::Basic => "basic",
        ForceModelTier::Standard => "standard",
    }
    .to_string();

    // Parallelize across catalog objects. Each fit is independent (no
    // shared mutable state in the engine's determine pipeline); empyrean::Context
    // is Send + Sync (see empyrean/src/context.rs:22-23 — "concurrent
    // propagation calls are safe") so the same `&ctx` is safely shared
    // across Rayon workers. Per-object output is collected into a Vec of
    // (results, captured_orbits, orbit_comparisons) triples then flattened
    // back into the top-level accumulators after `.collect()`.
    //
    // Objects run one after another (a timed fit is never under contention); every line
    // includes the object name so the log stays readable. Per-call
    // `emp_time_ms` is wall-clock cost of one ctx.determine() call (the
    // fits run one after another, never under contention) — cross-channel comparability
    // is preserved because every channel measures the same per-call shape.
    let od_warmed = std::sync::atomic::AtomicBool::new(false);
    let per_object: Vec<(
        Vec<ValidationResult>,
        Vec<CapturedOrbit>,
        Vec<OrbitComparison>,
    )> = objs
        .iter()
        .map(|obj| {
            let mut results: Vec<ValidationResult> = Vec::new();
            let mut captured_orbits: Vec<CapturedOrbit> = Vec::new();
            let mut orbit_comparisons: Vec<OrbitComparison> = Vec::new();
            // SB441-N16 self-perturbers: exclude the body's own gravity from
            // the perturber set during fitting. Without this the integrator
            // self-pulls and converges to junk fixed points (Pallas RMS 8000″,
            // Iris RMS 149″, etc.). The validation catalog tags these with
            // population = "Self-Perturber"; mpc_designation carries the
            // asteroid number for Origin::Asteroid construction.
            //
            // Derived from the catalog entry alone, so it is hoisted above the
            // fixture load: a failure row for a fixture that never loaded still
            // records which perturber set the fit *would* have used.
            let excluded_naif = empyrean_validation::plan::self_perturber_naif_ids(obj);
            let excluded_origins: Vec<Origin> = match naif_to_origins(&excluded_naif) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("  {}: OD SKIP ({e})", obj.name);
                    return Ok((Vec::new(), Vec::new(), Vec::new()));
                }
            };
            // Fit configuration. Hoisted above both OD passes because it
            // depends only on the catalog entry — the radar pass below must be
            // able to build it without the optical fixture having loaded.
            let od_config = ODConfig {
                force_model: tier,
                max_iterations,
                excluded_perturbers: excluded_origins,
                ..ODConfig::default()
            };

            // ── Radar OD (independent of the optical fixture) ──────────────
            // Runs FIRST and unconditionally. It used to be nested inside the
            // optical fit's success path, which made the five tracked radar
            // fixtures unreachable whenever the (untracked) optical fixtures were
            // absent — i.e. in every CI run this repo has ever done.
            results.extend(run_radar_od(
                ctx,
                obj,
                fixtures_dir,
                &od_config,
                &channel,
                &tier_str,
                engine_version.clone(),
                &timestamp,
            )?);

            // Emit a failure row for any way the optical fixture fails to become
            // observations. See `od_failure_row` for why these are rows and not
            // log lines.
            let fixture_failure = |note: String| -> ValidationResult {
                od_failure_row(
                    obj,
                    empyrean_validation::schema::test_types::ORBIT_DETERMINATION,
                    &channel,
                    &tier_str,
                    &excluded_naif,
                    engine_version.clone(),
                    note,
                )
            };

            // Try common PSV filename variants. Object names with a "/"
            // (the comets — "2P/Encke", "103P/Hartley 2", the interstellars)
            // are stored with the slash rewritten to "_" so the name is not
            // read as a path separator; try that sanitized form too.
            let candidates = [
                fixtures_dir.join(format!("{}.psv", obj.name)),
                fixtures_dir.join(format!("{}.psv", obj.name.replace('/', "_"))),
                fixtures_dir.join(format!("{}.psv", obj.mpc_designation)),
            ];
            let path = candidates.iter().find(|p| p.exists());
            let Some(path) = path else {
                eprintln!(
                    "  {}: FAIL (no PSV at {}) — emitting failure row",
                    obj.name,
                    candidates[0].display()
                );
                results.push(fixture_failure(format!(
                    "no PSV fixture: none of {} exist",
                    candidates
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
                return Ok((results, captured_orbits, orbit_comparisons));
            };

            let psv = match std::fs::read_to_string(path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!(
                        "  {}: FAIL (read PSV: {e}) — emitting failure row",
                        obj.name
                    );
                    results.push(fixture_failure(format!("read PSV {}: {e}", path.display())));
                    return Ok((results, captured_orbits, orbit_comparisons));
                }
            };

            let observations = match ctx.read_ades(&psv) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!(
                        "  {}: FAIL (parse PSV: {e}) — emitting failure row",
                        obj.name
                    );
                    results.push(fixture_failure(format!(
                        "parse PSV {}: {e}",
                        path.display()
                    )));
                    return Ok((results, captured_orbits, orbit_comparisons));
                }
            };

            if observations.is_empty() {
                eprintln!(
                    "  {}: FAIL (zero observations) — emitting failure row",
                    obj.name
                );
                let mut row = fixture_failure(format!(
                    "PSV {} parsed to zero observations",
                    path.display()
                ));
                row.n_obs_used = Some(0);
                results.push(row);
                return Ok((results, captured_orbits, orbit_comparisons));
            }

            let n_obs = observations.len();
            eprintln!(
                "  {}: {} observations, running determine{}...",
                obj.name,
                n_obs,
                if excluded_naif.is_empty() {
                    String::new()
                } else {
                    format!(" (excluded perturbers: {excluded_naif:?})")
                },
            );

            // The process's one untimed warm-up: the first object's fit runs once before any
            // timer starts, so no timed fit builds a cache. Every fit is then timed once.
            if !od_warmed.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let _ = ctx.determine(&observations, None, &od_config);
            }
            let t0 = std::time::Instant::now();
            // Batch-first determine collapsed to this fixture's single object;
            // see the radar pass for why `into_single` and not `iter().next()`.
            let determine_result = match ctx
                .determine(&observations, None, &od_config)
                .and_then(|batch| batch.into_single())
            {
                Ok(r) => r,
                Err(e) => {
                    // empyrean-8l28: emit an explicit failure row so the
                    // downstream report sees the failure rather than the
                    // fixture silently disappearing. Project rule:
                    // "no hidden fallbacks in scientific code — every
                    // mismatch must surface loudly."
                    let ms_fail = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "  {}: determine FAIL ({e}) — emitting failure row",
                        obj.name
                    );
                    let mut row = fixture_failure(format!("determine FAIL: {e}"));
                    row.n_obs_used = Some(n_obs as u32);
                    row.od_iterations = Some(max_iterations);
                    row.emp_time_ms = Some(ms_fail);
                    results.push(row);
                    return Ok((results, captured_orbits, orbit_comparisons));
                }
            };
            let ms = t0.elapsed().as_secs_f64() * 1000.0;

            eprintln!(
                "    converged={} iterations={} rms_ra={:.4} rms_dec={:.4} chi2={:.2} ({:.0}ms)",
                determine_result.converged,
                determine_result.iterations,
                determine_result.summary.rms_ra_arcsec,
                determine_result.summary.rms_dec_arcsec,
                determine_result.summary.chi2,
                ms
            );

            // `DetermineResult.orbit` is now a re-feedable `Orbit`; take the
            // bare state snapshot (epoch/position/velocity/covariance/frame/
            // origin) the validation channel records.
            let orbit = determine_result.state();
            let meta = SolveMetadata::from_fit(&determine_result);

            // Capture the fitted orbit in three coordinate views (native
            // Cartesian, Sun-centered ICRF Cartesian, Sun-centered
            // ecliptic-J2000 Keplerian) for the orbit-comparison panel. The
            // capture transports the fit's whole packed joint through the
            // transform (`capture_orbit`).
            let fit_orbit = &determine_result.orbit;
            let empy_version = engine_version.clone();
            let fit_captured = match capture_orbit(
                ctx,
                obj.name,
                orbit_sources::EMPYREAN_OD,
                empy_version.clone(),
                fit_orbit,
            ) {
                Ok(captured) => Some(captured),
                Err(e) => {
                    eprintln!("  {}: fit orbit-capture transform FAIL ({e})", obj.name);
                    None
                }
            };
            if let Some(c) = &fit_captured {
                captured_orbits.push(c.clone());
            }

            // Capture JPL's published orbit (if any) so the comparison kernel can pair
            // empyrean_od <-> sbdb. The orbit is the pinned record's own covariance pair (the
            // state at the covariance's epoch with its packed joint, `seed::engine_orbit`) and
            // JPL's non-gravitational model read raw (`seed::load_nongrav`): the engine's SBDB
            // reader is never consulted for a reference (bead empyrean-xm3k8). A record that
            // publishes no covariance has no pair, so no comparison (short-arc impactors).
            let sbdb_dir = sbdb_cache_dir.unwrap_or_else(|| std::path::Path::new("<unset>"));
            let (sbdb_native, sbdb_captured) = {
                let ng = empyrean_validation::seed::load_nongrav(obj.sbdb_query, sbdb_dir)
                    .map_err(|e| {
                        missing_input(obj.name, InputProduct::Sbdb, obj.sbdb_query, sbdb_dir, &e)
                    })?;
                let pair = empyrean_validation::seed::load(obj.sbdb_query, sbdb_dir)
                    .map_err(|e| format!("{}: SBDB covariance: {e}", obj.name))?;
                match pair {
                    Some(seed) => {
                        let sbdb_orbit = empyrean_validation::seed::engine_orbit(&seed)
                            .with_nongrav(ng.a1, ng.a2, ng.a3)
                            .with_g_function(ng.g[0], ng.g[1], ng.g[2], ng.g[3], ng.g[4])
                            .with_non_grav_dt(ng.dt);
                        let captured = match capture_orbit(
                            ctx,
                            obj.name,
                            orbit_sources::SBDB,
                            Some(seed.orbit_id.clone()),
                            &sbdb_orbit,
                        ) {
                            Ok(c) => {
                                captured_orbits.push(c.clone());
                                Some(c)
                            }
                            Err(e) => {
                                eprintln!(
                                    "  {}: SBDB orbit-capture transform FAIL ({e})",
                                    obj.name,
                                );
                                None
                            }
                        };
                        (Some(sbdb_orbit), captured)
                    }
                    None => {
                        eprintln!(
                            "  {}: SBDB publishes no covariance: no comparison",
                            obj.name
                        );
                        (None, None)
                    }
                }
            };

            // Bidirectional orbit-vs-orbit comparison. For each (fit,
            // sbdb) pair, propagate one side to the other's epoch and
            // compare in Keplerian space. This produces two rows per pair
            // — one at the fit epoch, one at the sbdb epoch — so the
            // report can show how much each side's uncertainty inflates
            // under propagation.
            if let (Some(fit_c), Some(sbdb_native), Some(sbdb_c)) =
                (&fit_captured, &sbdb_native, &sbdb_captured)
            {
                let prop_cfg = comparison_prop_config(&od_config);

                // Direction A: bring sbdb to fit's epoch; compare at fit's epoch.
                match propagate_and_capture(
                    ctx,
                    obj.name,
                    "sbdb_at_fit_epoch",
                    empy_version.clone(),
                    sbdb_native,
                    fit_c.epoch_mjd_tdb,
                    &prop_cfg,
                ) {
                    Ok(sbdb_at_fit) => {
                        captured_orbits.push(sbdb_at_fit.clone());
                        // Re-tag as canonical SBDB so the kernel pairs it
                        // with empyrean_od (kernel only matches the two
                        // canonical source tags).
                        let mut sbdb_at_fit_as_sbdb = sbdb_at_fit.clone();
                        sbdb_at_fit_as_sbdb.source = orbit_sources::SBDB.to_string();
                        let mut rows = compare_orbits(&[fit_c.clone(), sbdb_at_fit_as_sbdb], 1.0);
                        for r in rows.iter_mut() {
                            r.common_epoch_source = "fit".to_string();
                            r.notes.push(
                                "reference (SBDB) propagated to fit epoch via STM".to_string(),
                            );
                        }
                        orbit_comparisons.extend(rows);
                    }
                    Err(e) => {
                        eprintln!("  {}: propagate SBDB→fit_epoch FAIL ({e})", obj.name,);
                    }
                }

                // Direction B: bring fit to sbdb's epoch; compare at sbdb's epoch.
                match propagate_and_capture(
                    ctx,
                    obj.name,
                    "fit_at_sbdb_epoch",
                    empy_version.clone(),
                    fit_orbit,
                    sbdb_c.epoch_mjd_tdb,
                    &prop_cfg,
                ) {
                    Ok(fit_at_sbdb) => {
                        captured_orbits.push(fit_at_sbdb.clone());
                        // Manually pair: kernel only pairs empyrean_od ↔
                        // sbdb|findorb, so we synthesize a comparison
                        // record by feeding an empyrean_od-tagged copy of the
                        // propagated state.
                        let mut fit_at_sbdb_as_fit = fit_at_sbdb.clone();
                        fit_at_sbdb_as_fit.source = orbit_sources::EMPYREAN_OD.to_string();
                        let mut rows = compare_orbits(&[fit_at_sbdb_as_fit, sbdb_c.clone()], 1.0);
                        for r in rows.iter_mut() {
                            r.common_epoch_source = "sbdb".to_string();
                            r.notes
                                .push("fit propagated to SBDB epoch via STM".to_string());
                        }
                        orbit_comparisons.extend(rows);
                    }
                    Err(e) => {
                        eprintln!("  {}: propagate fit→sbdb_epoch FAIL ({e})", obj.name,);
                    }
                }
            }
            let legacy_fit_row = ValidationResult {
                object: obj.name.to_string(),
                population: obj.population.to_string(),
                epoch_mjd_tdb: orbit.epoch.mjd_tdb().unwrap_or(f64::NAN),
                dt_days: 0.0,
                t_mjd_tdb: orbit.epoch.mjd_tdb().unwrap_or(f64::NAN),
                force_model: tier_str.clone(),
                test_type: "orbit_determination".to_string(),
                channel: channel.clone(),
                observer: None,
                emp_vs_horizons_km: None,
                emp_pos_au: Some(orbit.position),
                emp_pos_cov_au2: None,
                emp_stm: None,
                emp_time_ms: Some(ms),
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
                n_obs_used: Some(determine_result.summary.num_selected as u32),
                od_iterations: Some(determine_result.iterations),
                od_converged: Some(determine_result.converged),
                od_rms_ra_arcsec: Some(determine_result.summary.rms_ra_arcsec),
                od_rms_dec_arcsec: Some(determine_result.summary.rms_dec_arcsec),
                od_rms_combined_arcsec: Some(determine_result.summary.rms_combined_arcsec),
                od_chi2: Some(determine_result.summary.chi2),
                od_reduced_chi2: Some(determine_result.summary.reduced_chi2),
                od_a1: recorded_nongrav(meta.marsden.as_deref(), fitted_a_terms(&determine_result))
                    [0],
                od_a2: recorded_nongrav(meta.marsden.as_deref(), fitted_a_terms(&determine_result))
                    [1],
                od_a3: recorded_nongrav(meta.marsden.as_deref(), fitted_a_terms(&determine_result))
                    [2],
                od_g_alpha: recorded_g(meta.marsden.as_deref(), &determine_result.orbit)[0],
                od_g_r0: recorded_g(meta.marsden.as_deref(), &determine_result.orbit)[1],
                od_g_m: recorded_g(meta.marsden.as_deref(), &determine_result.orbit)[2],
                od_g_n: recorded_g(meta.marsden.as_deref(), &determine_result.orbit)[3],
                od_g_k: recorded_g(meta.marsden.as_deref(), &determine_result.orbit)[4],
                od_fit_dt: recorded_fit_dt(meta.marsden.as_deref(), &determine_result.orbit),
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
                excluded_perturbers_naif: excluded_naif,
                od_disposition_marsden: meta.marsden,
                od_disposition_dt: meta.dt,
                od_disposition_amrat: meta.amrat,
                od_disposition_thrust: meta.thrust,
                od_solve_for_used: meta.solve_for_used,
                od_warnings: meta.warnings,
                od_joint_covariance_width: meta.joint_width,
                propagation_uncertainty: None,
                input_cov_source: None,
                input_cov: None,
                // The legacy UNTAGGED OD fit row (the report labels it legacy):
                // no `propagation_uncertainty` key, so its bytes match the
                // pinned pre-widening consumer. It carries no per-method joint —
                // the OD method axis rides the method-TAGGED fit rows that
                // follow (`od_fit_method_rows`), whose `first_order` row
                // reproduces this one bit-for-bit.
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
                layup_chi2: None,
                layup_reduced_chi2: None,
                layup_n_obs_used: None,
                layup_converged: None,
                layup_flag: None,
                layup_flag_name: None,
                layup_flag_meaning: None,
                layup_time_ms: None,
                adam_core_vs_horizons_km: None,
                adam_core_separation_arcsec: None,
                adam_core_d_ra_arcsec: None,
                adam_core_d_dec_arcsec: None,
                adam_core_d_rho_km: None,
                adam_core_time_ms: None,
                adam_core_chi2: None,
                adam_core_reduced_chi2: None,
                adam_core_n_obs_used: None,
                adam_core_n_obs_rejected: None,
                adam_core_converged: None,
                adam_core_sigma_source: None,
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
                tool_unsupported: None,
                emp_ra_rad: None,
                emp_dec_rad: None,
                emp_rho_au: None,
                emp_light_time_d: None,
                // GRSS is an external comparator; the reference channel never fills these.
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
                source_version: empy_version.clone(),
                timestamp: timestamp.clone(),
                notes: obj.notes.to_string(),
                ..ValidationResult::empty()
            };
            // The method-tagged OD fit rows: the same fit under each method the
            // plan carries, built off the legacy row (identity + fit metrics)
            // with the per-method config and products overlaid. Emitted before
            // the legacy row is pushed so the legacy fit (and its row) are still
            // owned for reuse on the byte-identical FirstOrder-family configs.
            results.extend(od_fit_method_rows(
                ctx,
                &observations,
                &od_config,
                &determine_result,
                &legacy_fit_row,
                is_close_approach(obj.name),
                &timestamp,
            ));
            results.push(legacy_fit_row);

            // ── Post-fit transport under every method (design ruling 9) ──
            // The OD method axis rides the transport of the fitted covariance,
            // not the fit: `ODConfig` refuses a non-first-order fit by name
            // (the fit rows above), but propagating the fitted covariance runs
            // every method. One `orbit_determination_transport` row per method,
            // at the fit epoch (dt = 0) — see `od_transport_rows`.
            results.extend(od_transport_rows(
                ctx,
                &determine_result.orbit,
                &channel,
                obj.name,
                obj.population,
                tier,
                &tier_str,
                &od_config.excluded_perturbers,
                is_close_approach(obj.name),
                obj.notes,
                empy_version.clone(),
                &timestamp,
            ));

            // (No second OD pass: empyrean's fit is Auto and blind everywhere; there is no
            // A2-triggered re-fit and no non-grav recovery axis.)

            Ok((results, captured_orbits, orbit_comparisons))
        })
        .collect::<Result<Vec<_>, String>>()?;

    // Flatten per-object triples back into the function-level accumulators.
    // Input order is preserved by the serial `.iter().map().collect()`.
    let mut results: Vec<ValidationResult> = Vec::new();
    let mut captured_orbits: Vec<CapturedOrbit> = Vec::new();
    let mut orbit_comparisons: Vec<OrbitComparison> = Vec::new();
    for (r, c, p) in per_object {
        results.extend(r);
        captured_orbits.extend(c);
        orbit_comparisons.extend(p);
    }

    Ok(OdValidationOutput {
        results,
        captured_orbits,
        orbit_comparisons,
    })
}

/// Propagate a source orbit (its state and packed joint) to
/// `target_epoch_mjd_tdb` via `ctx.propagate` with the supplied config
/// and capture the result as a [`CapturedOrbit`] tagged with `source`.
/// The joint is propagated through the STM, and the propagated state's
/// joint is what the capture then transports.
fn propagate_and_capture(
    ctx: &Context,
    object: &str,
    source: &str,
    source_version: Option<String>,
    orbit: &empyrean::Orbit,
    target_epoch_mjd_tdb: f64,
    prop_cfg: &empyrean::PropagationConfig,
) -> Result<CapturedOrbit, empyrean::Error> {
    let target = Epoch::from_mjd_tdb(target_epoch_mjd_tdb);
    let result = ctx.propagate(std::slice::from_ref(orbit), &[target], prop_cfg)?;
    let propagated = result.states.first().ok_or_else(|| empyrean::Error {
        code: -4,
        message: "propagation returned no states (AGM mixture-only return or empty result)"
            .to_string(),
        // Only a strict-offline context construction populates this; a
        // propagation that returned no states names no absent files.
        missing_data_files: Vec::new(),
        // Synthetic error raised in the harness, not captured from the
        // engine: it names no single orbit, batch index or epoch.
        orbit_index: None,
        orbit_id: None,
        epoch_mjd_tdb: None,
    })?;
    capture_orbit(
        ctx,
        object,
        source,
        source_version,
        &propagated_orbit(propagated),
    )
}

/// The propagation config of the bidirectional orbit-vs-orbit comparison:
/// first order, ICRF, at the fit's tier and with the fit's own perturber
/// exclusions. On a self-perturber the propagation otherwise serves the body's
/// SPK, which delivers no covariance, and that side of the comparison came out
/// with no σ and no Mahalanobis distance.
fn comparison_prop_config(od_config: &ODConfig) -> empyrean::PropagationConfig {
    empyrean::PropagationConfig {
        force_model: od_config.force_model,
        excluded_perturbers: od_config.excluded_perturbers.clone(),
        uncertainty_method: empyrean::UncertaintyMethod::FirstOrder,
        frame: empyrean::Frame::ICRF,
        ..empyrean::PropagationConfig::default()
    }
}

/// The fitted A1 to A3 of a fit that SOLVED for them (`marsden == "solved"`), as the
/// row records them (`od_a1` to `od_a3`, au/day squared); `None` for a fit that
/// held them or did not solve for non-gravitational terms, and for a non-finite
/// value. A downstream comparison that must carry the fitted orbit forward under
/// its own model reads these; before they were recorded on the plain row it had to
/// refuse such a fit.
pub(crate) fn recorded_nongrav(marsden: Option<&str>, a: [f64; 3]) -> [Option<f64>; 3] {
    if marsden != Some("solved") {
        return [None; 3];
    }
    a.map(|v| v.is_finite().then_some(v))
}

/// The g(r) constants `(alpha, r0, m, n, k)` the fit was made under, for a fit that
/// SOLVED for non-gravitational terms (the A-terms are meaningful only under them);
/// `None` otherwise or when any is non-finite (all or none, never a partial set).
pub(crate) fn recorded_g(marsden: Option<&str>, o: &empyrean::Orbit) -> [Option<f64>; 5] {
    let g = [o.ng_alpha, o.ng_r0, o.ng_m, o.ng_n, o.ng_k];
    if marsden != Some("solved") || !g.iter().all(|v| v.is_finite()) {
        return [None; 5];
    }
    g.map(Some)
}

/// The DT the fit was made under, recorded only beside recorded g(r) constants
/// (absent there means no DT).
pub(crate) fn recorded_fit_dt(marsden: Option<&str>, o: &empyrean::Orbit) -> Option<f64> {
    recorded_g(marsden, o)[0]?;
    o.non_grav_dt.filter(|v| v.is_finite())
}

fn fitted_a_terms(dr: &empyrean::DetermineResult) -> [f64; 3] {
    [dr.orbit.a1, dr.orbit.a2, dr.orbit.a3]
}

/// An invalid-input error the harness raises itself (the wrapper's own
/// constructor is crate-private): code `-1`, naming no orbit, batch index or
/// epoch, like the synthetic-lane error above.
fn harness_input_error(message: impl Into<String>) -> empyrean::Error {
    empyrean::Error {
        code: -1,
        message: message.into(),
        missing_data_files: Vec::new(),
        orbit_index: None,
        orbit_id: None,
        epoch_mjd_tdb: None,
    }
}

/// A propagated or fitted state as the orbit the capture transforms: its
/// state, and its packed joint as the one covariance home (the flat 6×6 is
/// the joint's state block, so it is not carried twice).
pub(crate) fn propagated_orbit(state: &empyrean::PropagatedState) -> empyrean::Orbit {
    let mut coord = propagated_state_to_coord(state);
    coord.covariance = None;
    let mut orbit = empyrean::Orbit::new(coord);
    orbit.covariance = state.joint.clone();
    orbit
}

/// Promote an `empyrean::PropagatedState` (OD output shape) to a full
/// [`CoordinateState`] so it can flow through `ctx.transform`. fit's
/// OD output is always Cartesian.
pub(crate) fn propagated_state_to_coord(orbit: &empyrean::PropagatedState) -> CoordinateState {
    CoordinateState {
        epoch: orbit.epoch,
        elements: [
            orbit.position[0],
            orbit.position[1],
            orbit.position[2],
            orbit.velocity[0],
            orbit.velocity[1],
            orbit.velocity[2],
        ],
        covariance: orbit.covariance,
        // 0.11 `CoordinateState` is state-only (6×6); the state↔parameter
        // border now lives on the engine-side packed joint, not on the input
        // state, so there is no cross block to carry across this round-trip.
        representation: Representation::Cartesian,
        frame: orbit.frame,
        origin: orbit.origin,
    }
}

/// Transform any source's native orbit + covariance into the three
/// canonical views used by the orbit-comparison panel: the native view
/// (as-supplied), Sun-centered ICRF Cartesian, and Sun-centered
/// ecliptic-J2000 Keplerian.
///
/// The transform is `ctx.transform_orbits`, which carries the orbit's whole
/// packed joint through the element Jacobian. The state-only
/// `transform_coordinates_single` refuses a covariance-bearing state by
/// design, which is what left every capture failing ("coordinate transform
/// carries the state only") and the orbit comparison empty; dropping the
/// covariance to get past it would silently narrow a comparison whose kernel
/// compares covariances. A state that carries a covariance without its joint
/// is refused here by name for the same reason.
pub(crate) fn capture_orbit(
    ctx: &Context,
    object: &str,
    source: &str,
    source_version: Option<String>,
    orbit: &empyrean::Orbit,
) -> Result<CapturedOrbit, empyrean::Error> {
    let native = &orbit.state;
    if native.covariance.is_some() && orbit.covariance.is_none() {
        return Err(harness_input_error(format!(
            "{object} ({source}): the state carries a covariance but the orbit has no packed \
             joint; the capture transports the joint, so it refuses rather than drop the \
             covariance"
        )));
    }
    let epoch_mjd_tdb = native.epoch.mjd_tdb().unwrap_or(f64::NAN);
    let native_repr = match native.representation {
        Representation::Cartesian => "cartesian",
        Representation::Keplerian => "keplerian",
        Representation::Cometary => "cometary",
        Representation::Spherical => "spherical",
    }
    .to_string();
    let native_frame = match native.frame {
        Frame::ICRF => "icrf",
        Frame::EclipticJ2000 => "ecliptic_j2000",
        Frame::ITRF93 => "itrf93",
    }
    .to_string();
    let native_origin_naif = native.origin.naif_id();

    // The joint is the covariance home: the transform input carries it
    // alone, and each output's flat 6×6 is the transported joint's state
    // block.
    let mut input = orbit.clone();
    input.state.covariance = None;
    let transport = |rep: Representation,
                     frame: Frame|
     -> Result<CoordinateState, empyrean::Error> {
        let batch = ctx.transform_orbits(std::slice::from_ref(&input), rep, frame, Origin::SUN)?;
        batch
            .orbits
            .into_iter()
            .next()
            .map(|o| o.state)
            .ok_or_else(|| harness_input_error("transform_orbits returned no orbit"))
    };
    // Sun-centered ICRF Cartesian.
    let cart_sun = transport(Representation::Cartesian, Frame::ICRF)?;
    // Sun-centered ecliptic-J2000 Keplerian.
    let kep_sun = transport(Representation::Keplerian, Frame::EclipticJ2000)?;
    // The native 6×6: the state's own when it carries one, else the joint's
    // state block.
    let native_cov_6x6 = native
        .covariance
        .or_else(|| orbit.covariance.as_ref().map(|j| j.state_block()));

    Ok(CapturedOrbit {
        object: object.to_string(),
        source: source.to_string(),
        source_version,
        epoch_mjd_tdb,
        native_repr,
        native_frame,
        native_origin_naif,
        native_state: native.elements,
        native_cov_6x6,
        state_cart_icrf_sun: cart_sun.elements,
        cov_cart_icrf_sun_6x6: cart_sun.covariance,
        state_kep_ecliptic_sun: kep_sun.elements,
        cov_kep_ecliptic_sun_6x6: kep_sun.covariance,
    })
}

#[cfg(test)]
mod tests {
    /// The radar fixture is `psv-radar/<object>.psv` beside the optical folder. A listed radar
    /// object without its file is an error naming the path (hosted run 51205567358 returned no
    /// radar rows and no error); an object with no radar astrometry is `None`. Mutation: return
    /// `Ok(None)` for a listed object and the first assertion fails.
    #[test]
    fn a_listed_radar_object_without_its_fixture_is_an_error_naming_the_path() {
        let objs = empyrean_validation::catalog::filter_by_name(&["Apophis", "2018 LA"]);
        let get = |name: &str| {
            *objs
                .iter()
                .find(|o| o.name == name)
                .expect("in the catalog")
        };
        let tmp = std::env::temp_dir().join(format!("radar-fixture-{}", std::process::id()));
        let optical = tmp.join("psv");
        std::fs::create_dir_all(&optical).unwrap();
        let e = radar_fixture(&optical, get("Apophis")).unwrap_err();
        assert!(e.contains("Apophis") && e.contains("psv-radar"), "{e}");
        assert_eq!(radar_fixture(&optical, get("2018 LA")).unwrap(), None);
        let file = tmp.join("psv-radar/Apophis.psv");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, "x").unwrap();
        assert_eq!(radar_fixture(&optical, get("Apophis")).unwrap(), Some(file));
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    /// An object with no reference in the pinned snapshot is named and the run continues with
    /// the others; two failures are two names. Mutation: return the first error and the second
    /// object is never loaded.
    #[test]
    fn a_reference_not_in_the_pinned_snapshot_names_the_object_and_the_run_continues() {
        let (loaded, unavailable) = load_available(
            vec!["A".into(), "B".into(), "C".into(), "D".into()],
            |i| match i {
                1 | 3 => Err(format!("object {i} has no reference")),
                _ => Ok(i),
            },
        );
        assert_eq!(loaded, vec![0, 2]);
        let names: Vec<&str> = unavailable.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["B", "D"]);
        assert!(unavailable[0].1.contains("no reference"));
    }

    /// An object left out because its inputs are not in the snapshot reaches the dropped-row
    /// file: one entry per selected candidate row, each naming the object and the missing key,
    /// and the reader files each one as a snapshot gap (not an engine refusal). Mutations: return
    /// no drops (the count assertion fails); use another reason (the kind assertion fails); drop
    /// the missing key from the reason (the key assertion fails); ignore the selection (the
    /// count of the selected subset fails).
    #[test]
    fn an_object_left_out_for_a_missing_input_is_a_named_dropped_row() {
        use empyrean_validation::schema::{DroppedKind, dropped_kind};
        let name = "2008 TC3";
        let obj = empyrean_validation::catalog::all_objects()
            .into_iter()
            .find(|o| o.name == name)
            .expect("in the catalog");
        let missing = "2008 TC3: Horizons vectors not in the pinned inputs snapshot (request \
                       `Command=99942;` at 2460000.5)";
        let unavailable = vec![(name.to_string(), missing.to_string())];
        let config = ValidateConfig::default();
        let all = drop_unavailable_objects(&[obj], &unavailable, &config);
        let candidates = candidate_rows(&[obj], &config);
        assert_eq!(all.len(), candidates.len());
        assert!(!all.is_empty());
        for d in &all {
            assert!(d.reason.contains(name), "{}", d.reason);
            assert!(d.reason.contains("Command=99942;"), "{}", d.reason);
            assert_eq!(dropped_kind(&d.reason), DroppedKind::SnapshotGap);
        }
        // An object that did load has no drop; a selection keeps only its rows.
        assert!(drop_unavailable_objects(&[obj], &[], &config).is_empty());
        let pick = vec![candidates[3].clone(), candidates[5].clone()];
        let selected = ValidateConfig {
            select: Some(RowSelection::from_rows(&pick)),
            ..ValidateConfig::default()
        };
        let some = drop_unavailable_objects(&[obj], &unavailable, &selected);
        assert_eq!(
            some.iter().map(|d| d.id.key()).collect::<Vec<_>>(),
            pick.iter().map(RowId::key).collect::<Vec<_>>()
        );
    }

    use super::*;
    #[cfg(feature = "kernel-tests")]
    use empyrean_validation::compare;

    /// The fitted A terms are recorded on the plain OD row only for a fit that solved
    /// for them, and only when finite.
    #[test]
    fn a_solved_fit_records_the_g_of_r_it_was_made_under_and_its_dt() {
        let o = empyrean::Orbit::new(empyrean::CoordinateState::cartesian(
            empyrean::Epoch::from_mjd_tdb(60000.0),
            [1.0, 0.0, 0.0, 0.0, 0.01, 0.0],
            empyrean::Frame::ICRF,
            empyrean::Origin::SSB,
        ))
        .with_g_function(0.1113, 2.808, 2.15, 5.093, 4.6142)
        .with_non_grav_dt(Some(12.0));
        assert_eq!(
            recorded_g(Some("solved"), &o),
            [
                Some(0.1113),
                Some(2.808),
                Some(2.15),
                Some(5.093),
                Some(4.6142)
            ]
        );
        assert_eq!(recorded_fit_dt(Some("solved"), &o), Some(12.0));
        assert_eq!(recorded_g(Some("fixed"), &o), [None; 5]);
        assert_eq!(recorded_fit_dt(Some("fixed"), &o), None);
        let plain = empyrean::Orbit::new(empyrean::CoordinateState::cartesian(
            empyrean::Epoch::from_mjd_tdb(60000.0),
            [1.0, 0.0, 0.0, 0.0, 0.01, 0.0],
            empyrean::Frame::ICRF,
            empyrean::Origin::SSB,
        ));
        assert_eq!(recorded_g(Some("solved"), &plain), [Some(0.0); 5]);
        assert_eq!(recorded_fit_dt(Some("solved"), &plain), None);
    }

    #[test]
    fn fitted_a_terms_are_recorded_only_for_a_fit_that_solved_for_them() {
        let a = [1e-9, -2e-10, 3e-11];
        assert_eq!(
            recorded_nongrav(Some("solved"), a),
            [Some(1e-9), Some(-2e-10), Some(3e-11)]
        );
        assert_eq!(recorded_nongrav(Some("fixed"), a), [None; 3]);
        assert_eq!(recorded_nongrav(None, a), [None; 3]);
        assert_eq!(
            recorded_nongrav(Some("solved"), [f64::NAN, 1.0, f64::INFINITY]),
            [None, Some(1.0), None]
        );
    }
    /// The engine-delivered ephemeris covariance is ordered
    /// (rho, RA, Dec, vrho, vRA, vDec) in (AU, deg): the sky block is rows
    /// and columns 1 (RA) and 2 (Dec), RA scaled by cos²δ, Dec unscaled,
    /// deg² → arcsec². The range diagonal (row 0) must never surface — the
    /// same hazard the projection pin guards, now on the
    /// delivered read.
    #[test]
    fn delivered_sky_covariance_reads_the_ra_dec_block_scaled_by_cosd() {
        let mut c = [[0.0f64; 6]; 6];
        c[0][0] = 7.0; // rho — must be ignored
        c[1][1] = 2.0; // RA, deg²
        c[2][2] = 3.0; // Dec, deg²
        c[1][2] = 0.5; // RA/Dec cross, deg²
        c[2][1] = 0.5;
        let dec_rad = 60.0_f64.to_radians(); // cosδ = 0.5
        let cosd = dec_rad.cos();
        let a2 = 3600.0_f64 * 3600.0;
        let got = delivered_sky_covariance(&c, dec_rad);
        let close = |x: f64, y: f64| (x - y).abs() / y.abs().max(1.0) < 1e-12;
        assert!(close(got[0][0], 2.0 * cosd * cosd * a2), "RA·cosδ variance");
        assert!(close(got[1][1], 3.0 * a2), "Dec variance");
        assert!(close(got[0][1], 0.5 * cosd * a2), "RA/Dec cross");
        assert!(close(got[1][0], got[0][1]), "symmetry");
        // The range diagonal (7.0 deg²·a2) must not land anywhere.
        assert!(got[0][0] < 7.0 * a2, "range row leaked into the sky block");
    }

    /// The published ephemeris sky covariance is the engine's delivered one on
    /// every method, and nothing on a row that delivered none: the harness makes
    /// no sky covariance of its own. Mutation: have `published_sky_covariance`
    /// return `None` for a delivered covariance, or substitute a value → red.
    #[test]
    fn published_sky_covariance_is_the_delivered_one_and_nothing_else() {
        let deliv = [[9.0, 0.0], [0.0, 16.0]];
        assert_eq!(published_sky_covariance(Some(deliv)), Some(deliv));
        assert_eq!(published_sky_covariance(None), None);
    }

    #[cfg(feature = "kernel-tests")]
    /// Generate a single ephemeris entry for the seeded test orbit under the
    /// plan axis `tag`, against the local data tier (geocentric observer).
    /// `None` to skip off a missing data tier, like the propagation helpers, so
    /// the from-engine assertions below are provably exercised when the suite's
    /// offline fixtures are present.
    fn ephemeris_entry_under_axis(tag: &str, target: Epoch) -> Option<EphemerisEntry> {
        let ctx = test_ctx()?;
        let fitted = seeded_test_orbit();
        let axes = build_uncertainty_axes(true, true);
        let axis = axes
            .iter()
            .find(|a| a.tag == tag)
            .unwrap_or_else(|| panic!("no {tag} axis in the plan"));
        let observers = ctx
            .get_observers(&["500"], &[target], Frame::ICRF, Origin::SSB)
            .ok()?;
        if observers.is_empty() {
            return None;
        }
        let mut cfg = EphemerisConfig::with_force_model(ForceModelTier::Standard);
        cfg.propagation.uncertainty_method = axis.method.clone();
        let eph = ctx
            .generate_ephemeris(std::slice::from_ref(&fitted), &observers, &cfg)
            .ok()?;
        eph.entries.into_iter().next()
    }

    /// An ephemeris row under `second_order_detection_on` carries the delivered
    /// sky covariance as the packed joint read off the entry's own `joint`: kind
    /// 1 (SecondOrder), width 6, a 21-cell lower triangle, and
    /// `resolved_method = second_order_detection_on` (the joint's kind composed
    /// with the row's arm). A SecondOrder row is not a mixture, so every `mix_*`
    /// tally is ABSENT (`None`, never 0). This is the re-bind of the ephemeris
    /// method rows to the per-row joint the 0.11 engine delivers. Mutation:
    /// make `read_eph_products` read `entry.covariance` only (leave every field
    /// `None`) → every assertion below goes red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn ephemeris_second_order_row_carries_the_delivered_joint_and_absent_tallies() {
        use empyrean_validation::schema::uncertainty_modes as um;
        let target = Epoch::from_mjd_tdb(59_030.0);
        let Some(entry) = ephemeris_entry_under_axis(um::SECOND_ORDER, target) else {
            return;
        };
        let ep = read_eph_products(&entry, um::SECOND_ORDER_DETECTION_ON);
        assert_eq!(
            ep.cov_kind,
            Some(cov_kind_wire(CovarianceKind::SecondOrder)),
            "the delivered sky joint is tagged SecondOrder (wire 1)"
        );
        assert_eq!(ep.cov_joint_width, Some(6), "state-only sky joint width");
        assert_eq!(
            ep.cov_tri.as_ref().map(|t| t.len()),
            Some(21),
            "6×6 packed lower triangle"
        );
        assert_eq!(
            ep.resolved_method.as_deref(),
            Some(um::SECOND_ORDER_DETECTION_ON),
            "resolved kind composed with the row's arm"
        );
        // A SecondOrder row is not a mixture: every tally ABSENT, never 0.
        assert_eq!(ep.mix_n_components_total, None);
        assert_eq!(ep.mix_weight_delivered, None);
        assert_eq!(ep.mix_n_failed, None);
        assert_eq!(ep.mix_n_unresolved, None);
        assert_eq!(ep.mix_n_curvature_refused, None);
        assert_eq!(ep.mix_n_sky_linearization_refused, None);
    }

    /// A `first_order_detection_on` ephemeris row's delivered joint is tagged
    /// kind 0 (Linear) and its `resolved_method` is `first_order_detection_on`.
    /// Mutation: as above (`read_eph_products` → all `None`) →
    /// the kind / resolved_method assertions go red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn ephemeris_first_order_row_carries_the_delivered_linear_joint() {
        use empyrean_validation::schema::uncertainty_modes as um;
        let target = Epoch::from_mjd_tdb(59_030.0);
        let Some(entry) = ephemeris_entry_under_axis(um::FIRST_ORDER, target) else {
            return;
        };
        let ep = read_eph_products(&entry, um::FIRST_ORDER_DETECTION_ON);
        assert_eq!(
            ep.cov_kind,
            Some(cov_kind_wire(CovarianceKind::Linear)),
            "the first-order sky joint is tagged Linear (wire 0)"
        );
        assert_eq!(ep.cov_joint_width, Some(6));
        assert_eq!(ep.cov_tri.as_ref().map(|t| t.len()), Some(21));
        assert_eq!(
            ep.resolved_method.as_deref(),
            Some(um::FIRST_ORDER_DETECTION_ON)
        );
    }

    /// `resolved_method` is the tag of the covariance KIND the engine
    /// delivered, on every covariance-bearing row. An `auto` row reports the
    /// rung auto chose; an honoured explicit row reports its own tag; a
    /// silent substitution reports the DELIVERED kind, never the request, so
    /// the cross-channel compare catches it; a row with no covariance
    /// resolves to nothing.
    #[test]
    fn resolved_method_reports_the_delivered_kind_on_every_covariance_row() {
        use empyrean_validation::schema::uncertainty_modes as um;
        // Auto resolves to the delivered rung.
        assert_eq!(
            resolved_method_for(um::AUTO, Some(CovarianceKind::SecondOrder)),
            Some(um::SECOND_ORDER.to_string())
        );
        assert_eq!(
            resolved_method_for(um::AUTO, Some(CovarianceKind::Linear)),
            Some(um::FIRST_ORDER.to_string())
        );
        assert_eq!(
            resolved_method_for(um::AUTO, Some(CovarianceKind::Mixture)),
            Some(um::GAUSSIAN_MIXTURE.to_string())
        );
        assert_eq!(resolved_method_for(um::AUTO, None), None);
        // An honoured explicit request reports its own tag (the delivered
        // kind equals the request) — the purity check the compare pairs with
        // `propagation_uncertainty`.
        assert_eq!(
            resolved_method_for(um::FIRST_ORDER, Some(CovarianceKind::Linear)),
            Some(um::FIRST_ORDER.to_string())
        );
        assert_eq!(
            resolved_method_for(um::SECOND_ORDER, Some(CovarianceKind::SecondOrder)),
            Some(um::SECOND_ORDER.to_string())
        );
        // A silent substitution — explicit SecondOrder requested but Linear
        // delivered — reports the Linear tag, never the request, so the
        // cross-channel compare flags the mismatch.
        assert_eq!(
            resolved_method_for(um::SECOND_ORDER, Some(CovarianceKind::Linear)),
            Some(um::FIRST_ORDER.to_string())
        );
        // No covariance delivered → nothing resolved.
        assert_eq!(resolved_method_for(um::FIRST_ORDER, None), None);
    }

    /// With covariance attached a non-close-approach object is swept under
    /// the six production uncertainty methods; a close-approach object adds a
    /// seventh, `gaussian_mixture` (the mixture plan rows the runner
    /// would otherwise never produce). With covariance dropped only the
    /// covariance-free f64 method runs, close-approach or not. The ephemeris
    /// seam iterates the same axis, so a method present here is a method the
    /// ephemeris path now produces a row for (this is what the removed
    /// non-first-order ephemeris skip used to suppress for all but the first
    /// two).
    #[test]
    fn every_method_is_swept_under_covariance_and_only_f64_without() {
        use empyrean_validation::schema::uncertainty_modes as um;
        // Non-close-approach object: the six production surfaces, no mixture.
        let tags: Vec<&str> = build_uncertainty_axes(true, false)
            .iter()
            .map(|a| a.tag)
            .collect();
        assert_eq!(
            tags,
            vec![
                um::FIRST_ORDER,
                um::NONE,
                um::SECOND_ORDER,
                um::AUTO,
                um::SIGMA_POINT,
                um::MONTE_CARLO,
            ]
        );
        // Close-approach object: the same six plus the Gaussian-mixture arm.
        let ca_tags: Vec<&str> = build_uncertainty_axes(true, true)
            .iter()
            .map(|a| a.tag)
            .collect();
        assert_eq!(
            ca_tags,
            vec![
                um::FIRST_ORDER,
                um::NONE,
                um::SECOND_ORDER,
                um::AUTO,
                um::SIGMA_POINT,
                um::MONTE_CARLO,
                um::GAUSSIAN_MIXTURE,
            ]
        );
        assert_eq!(build_uncertainty_axes(true, true).len(), 7);
        assert_eq!(build_uncertainty_axes(true, false).len(), 6);
        // Benchmark mode is the covariance-free f64 row only, close-approach
        // or not (no mixture without covariance).
        for ca in [false, true] {
            let bench: Vec<&str> = build_uncertainty_axes(false, ca)
                .iter()
                .map(|a| a.tag)
                .collect();
            assert_eq!(bench, vec![um::NONE]);
        }
    }

    /// The Monte-Carlo axis carries the one suite-wide seed and sample
    /// count, not `UncertaintyMethod::monte_carlo`'s per-call convenience
    /// seed — the property that makes a seeded Monte-Carlo row a
    /// cross-channel bit check.
    #[test]
    fn monte_carlo_axis_carries_the_suite_seed_and_sample_count() {
        use empyrean_validation::schema::uncertainty_modes as um;
        let axes = build_uncertainty_axes(true, false);
        let mc = axes
            .iter()
            .find(|a| a.tag == um::MONTE_CARLO)
            .expect("monte carlo axis present");
        match mc.method {
            UncertaintyMethod::MonteCarlo { n_samples, seed } => {
                assert_eq!(n_samples, um::MONTE_CARLO_SAMPLE_COUNT as usize);
                assert_eq!(seed, Some(um::MONTE_CARLO_SEED));
            }
            _ => panic!("the monte_carlo axis must carry UncertaintyMethod::MonteCarlo"),
        }
    }

    /// A joint that only names a kind, for the mixture-tally plumbing tests: the
    /// tallies count components and read each one's `kind`; no test reads the
    /// matrix, and none feeds it to the engine as an input covariance.
    fn kind_tag_joint(kind: CovarianceKind) -> empyrean::PackedJoint {
        empyrean::PackedJoint {
            layout: empyrean::AxisLayout {
                present: 0,
                considered: 0,
                marginalized: 0,
            },
            width: 6,
            tri: vec![0.0; 6 * 7 / 2],
            kind,
            quality: empyrean::JointQuality::PositiveDefinite,
            functional: empyrean::JointFunctional::State,
            provenance: empyrean::JointProvenance::Derived,
            asserted_source: None,
        }
    }

    fn mix_component(
        weight: f64,
        status: empyrean::propagate::ComponentStatus,
    ) -> empyrean::propagate::MixtureComponent {
        empyrean::propagate::MixtureComponent {
            weight,
            mean: [0.0; 6],
            joint: kind_tag_joint(CovarianceKind::Mixture),
            status,
            frame: Frame::ICRF,
            origin: Origin::SSB,
        }
    }

    /// The `cov_kind` the schema carries is the C-ABI wire discriminant, and it
    /// must match the `EMPYREAN_COVARIANCE_KIND_*` tags the core channel also
    /// emits (linear 0, second-order 1, mixture 3, monte-carlo 4, sigma-point
    /// 5). This pins the restated map so it cannot drift from the FFI contract.
    #[test]
    fn cov_kind_wire_matches_the_c_abi_tags() {
        assert_eq!(cov_kind_wire(CovarianceKind::Linear), 0);
        assert_eq!(cov_kind_wire(CovarianceKind::SecondOrder), 1);
        assert_eq!(cov_kind_wire(CovarianceKind::Mixture), 3);
        assert_eq!(cov_kind_wire(CovarianceKind::MonteCarlo), 4);
        assert_eq!(cov_kind_wire(CovarianceKind::SigmaPoint), 5);
    }

    /// The per-orbit outcome channel is the sole delivery discriminator: a
    /// delivered orbit is `delivered`, a delivered orbit whose covariance was
    /// withheld carries the reason by name, and a failed orbit names its
    /// classification — never a row count, never a blank cell. (Mutation: a
    /// call site that set `orbit_delivered` from `states.len()` would report a
    /// delivered-but-empty orbit as not delivered — the property this channel
    /// exists to prevent.)
    #[test]
    fn orbit_outcome_channel_names_delivery_withholding_and_failure() {
        use empyrean::OrbitOutcome;
        let delivered = OrbitOutcome::Delivered {
            first_row: 0,
            num_rows: 1,
        };
        assert_eq!(
            orbit_outcome_channel(&delivered, None),
            (true, "delivered".to_string())
        );
        // Delivered but the covariance was expected and unreadable → withheld,
        // still a delivered orbit, with the reason by name.
        assert_eq!(
            orbit_outcome_channel(&delivered, Some("non-PSD")),
            (true, "cov_withheld:non-PSD".to_string())
        );
        // Failed → not delivered, the EMPYREAN_PROPAGATE_FAILURE_* code named.
        assert_eq!(
            orbit_outcome_channel(
                &OrbitOutcome::Failed {
                    code: 1,
                    message: "integrator step failed".to_string(),
                },
                None,
            ),
            (false, "failed:integration".to_string())
        );
        // An unrecognized code carries the engine's message, never a bare number.
        // Mutation: drop the message from the fallback and this reads `failed:code_77`.
        assert_eq!(
            orbit_outcome_channel(
                &OrbitOutcome::Failed {
                    code: 77,
                    message: "unexpected".to_string(),
                },
                None,
            ),
            (false, "failed:code_77(unexpected)".to_string())
        );
        // Every code of the 0.11.0 header is named. Mutation: drop an arm and it reads
        // `code_<n>(...)`.
        for (code, name) in [
            (9, "ephemeris_overlap_covariance_untransportable"),
            (10, "parameter_axis_without_force_record"),
            (11, "ephemeris_overlap_sensitivity_untransportable"),
        ] {
            assert_eq!(
                orbit_outcome_channel(
                    &OrbitOutcome::Failed {
                        code,
                        message: "named".to_string(),
                    },
                    None,
                ),
                (false, format!("failed:{name}"))
            );
        }
        // The ephemeris reason carries the message once, after the name, for a named and an
        // unnamed code alike.
        for (code, name) in [
            (9, "ephemeris_overlap_covariance_untransportable"),
            (77, "code_77"),
        ] {
            let out = OrbitOutcome::Failed {
                code,
                message: "the engine said so".to_string(),
            };
            let reason = no_entry_reason(Some(&out));
            assert_eq!(
                reason,
                format!("the ephemeris returned no entry: failed:{name} the engine said so")
            );
            assert_eq!(reason.matches("the engine said so").count(), 1);
        }
    }

    /// The six Gaussian-mixture tallies are counted off the retained-component
    /// status table — the 0.11 product — including the sky-linearization-
    /// refused count (status code 4). An unsplit row (no components) leaves
    /// every tally unset, never a fabricated zero. (Mutation: blanking the
    /// tallies, or dropping the sky-refusal arm, fails the counts below.)
    #[test]
    fn mixture_tallies_count_the_retained_component_status_table() {
        use empyrean::propagate::ComponentStatus as CS;
        let components = vec![
            mix_component(0.40, CS::Resolved),
            mix_component(0.30, CS::CurvatureRefused { rho: 2.0 }),
            mix_component(0.10, CS::Unresolved),
            mix_component(0.10, CS::Failed),
            mix_component(0.05, CS::SkyLinearizationRefused { extent: 0.01 }),
        ];
        let mut row = ValidationResult::empty();
        populate_mixture_tallies(&components, &mut row);
        assert_eq!(row.mix_n_components_total, Some(5));
        assert_eq!(row.mix_n_curvature_refused, Some(1));
        assert_eq!(row.mix_n_unresolved, Some(1));
        assert_eq!(row.mix_n_failed, Some(1));
        assert_eq!(row.mix_n_sky_linearization_refused, Some(1));
        let w = row.mix_weight_delivered.expect("weight delivered");
        assert!((w - 0.95).abs() < 1e-12, "summed retained weight");

        // Unsplit row: no components → every tally unset, never a zero.
        let mut blank = ValidationResult::empty();
        populate_mixture_tallies(&[], &mut blank);
        assert_eq!(blank.mix_n_components_total, None);
        assert_eq!(blank.mix_weight_delivered, None);
        assert_eq!(blank.mix_n_sky_linearization_refused, None);
    }

    /// Config parity pin: the per-method OD fit config differs from the legacy
    /// fit's config by [`ODConfig::uncertainty_method`] ALONE. The `FirstOrder`
    /// request is byte-identical to the legacy (default-method) config, so its
    /// fit is bit-identical to the legacy untagged fit; a richer method differs
    /// only by that one field. (Mutation: perturbing [`od_fit_config`] to touch
    /// any other field makes `first_order != legacy` → red.)
    #[test]
    fn od_fit_under_first_order_is_bit_identical_to_the_legacy_fit() {
        let legacy = ODConfig {
            force_model: ForceModelTier::Standard,
            max_iterations: 100,
            ..ODConfig::default()
        };
        // The legacy config's method is the default FirstOrder, so the
        // FirstOrder (and `none`, which maps to FirstOrder) per-method config is
        // byte-identical → the fit is bit-identical by construction.
        let first_order = od_fit_config(&legacy, &UncertaintyMethod::FirstOrder);
        assert_eq!(
            first_order, legacy,
            "the FirstOrder per-method config must equal the legacy config byte for byte"
        );
        // A richer method differs ONLY by uncertainty_method — swap it back and
        // the two configs are equal again, proving config parity.
        let second = od_fit_config(&legacy, &UncertaintyMethod::SecondOrder);
        assert_ne!(second, legacy, "SecondOrder must change the config");
        let reverted = ODConfig {
            uncertainty_method: legacy.uncertainty_method.clone(),
            ..second
        };
        assert_eq!(
            reverted, legacy,
            "uncertainty_method is the only field a per-method config changes"
        );
    }

    /// From-engine: an OD fit requested under `second_order` is refused by the
    /// engine BY NAME — `orbit_delivered = false`, the engine's refusal text
    /// (which names `SecondOrder`) in `orbit_status`, no joint, and the method
    /// in `notes` — rather than silently composing a first-order posterior under
    /// the method's name. The `first_order` row in the same sweep delivers.
    /// (Mutation: swallowing the refusal into a delivered row — `orbit_delivered
    /// = Some(true)` in the refusal arm — fails the `Some(false)` assert below.)
    /// Fails by name when the offline data tier or the fixture is unavailable.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn od_fit_under_second_order_carries_the_engine_refusal_by_name() {
        let Some(ctx) = test_ctx() else {
            return;
        };
        let psv_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/psv/2018 LA.psv"
        );
        let psv = std::fs::read_to_string(psv_path).unwrap_or_else(|e| {
            panic!("the 2018 LA fixture is not fetched (`make fixtures`): {e}")
        });
        let observations = ctx.read_ades(&psv).expect("read the 2018 LA PSV fixture");
        let od_config = ODConfig {
            max_iterations: 100,
            ..ODConfig::default()
        };

        // Direct from-engine refusal, independent of any fit: the SecondOrder
        // config is refused and the message names the method.
        let refused = ctx
            .determine(
                &observations,
                None,
                &od_fit_config(&od_config, &UncertaintyMethod::SecondOrder),
            )
            .and_then(|batch| batch.into_single());
        let err = refused.expect_err("the engine must refuse a SecondOrder OD fit");
        assert!(
            err.to_string().contains("SecondOrder"),
            "the engine refusal must name the method: {err}"
        );

        // End to end through od_fit_method_rows: the refusal lands on the
        // second_order row, and the first_order row still delivers.
        let legacy = ctx
            .determine(&observations, None, &od_config)
            .and_then(|batch| batch.into_single())
            .expect("the first-order fit must deliver");
        let mut legacy_row = ValidationResult::empty();
        legacy_row.object = "2018 LA".to_string();
        legacy_row.notes = "catalog note".to_string();
        let rows = od_fit_method_rows(
            &ctx,
            &observations,
            &od_config,
            &legacy,
            &legacy_row,
            false,
            "ts",
        );

        let so = rows
            .iter()
            .find(|r| r.propagation_uncertainty.as_deref() == Some("second_order_detection_on"))
            .expect("the second_order_detection_on fit row must be present");
        assert_eq!(
            so.orbit_delivered,
            Some(false),
            "a refused method must not deliver a fit row"
        );
        assert!(
            so.orbit_status
                .as_deref()
                .unwrap_or("")
                .contains("SecondOrder"),
            "orbit_status must carry the engine refusal by name: {:?}",
            so.orbit_status
        );
        assert!(so.cov_kind.is_none(), "a refused fit publishes no joint");
        assert!(
            so.resolved_method.is_none(),
            "a refused fit resolves no method"
        );
        assert!(
            so.notes.contains("second_order"),
            "notes must name the refused method: {}",
            so.notes
        );

        let fo = rows
            .iter()
            .find(|r| r.propagation_uncertainty.as_deref() == Some("first_order_detection_on"))
            .expect("the first_order_detection_on fit row must be present");
        assert_eq!(fo.orbit_delivered, Some(true), "first_order must deliver");
        assert_eq!(
            fo.resolved_method.as_deref(),
            Some("first_order_detection_on"),
            "first_order resolves to the linear kind, composed with the arm"
        );
    }

    #[cfg(feature = "kernel-tests")]
    /// The `Context` of the registered kernel set; a missing set fails the test by name (the
    /// `Option` is the callers' old shape, always `Some`).
    fn test_ctx() -> Option<Context> {
        // A test that needs an engine context never skips: the context is built strictly offline
        // from the registered kernel set and refuses to build without the flag.
        assert_eq!(
            std::env::var("EMPYREAN_OFFLINE").as_deref(),
            Ok("1"),
            "EMPYREAN_OFFLINE=1 is required: this test builds an engine context"
        );
        Some(
            Context::from_data_dir_with(
                None,
                empyrean::DataDirOptions {
                    refresh: false,
                    ..empyrean::DataDirOptions::default()
                },
            )
            .expect("the registered kernel set (EMPYREAN_DATA_DIR), strict offline"),
        )
    }

    #[cfg(feature = "kernel-tests")]
    /// One catalog object's sweep inputs from the pinned snapshot. Always `Some`: a snapshot
    /// that is not fetched (`make fixtures`) fails the test by name.
    fn snapshot_data(name: &str) -> Option<ObjData> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        assert!(
            root.join("sbdb").is_dir(),
            "the inputs snapshot is not fetched: run `make fixtures`"
        );
        let ctx = test_ctx()?;
        let obj = empyrean_validation::catalog::all_objects()
            .into_iter()
            .find(|o| o.name == name)
            .unwrap_or_else(|| panic!("no catalog object {name}"));
        Some(
            load_object_data(&ctx, obj, &root.join("horizons"), &root.join("sbdb"))
                .unwrap_or_else(|e| panic!("{e}")),
        )
    }

    /// Every row the runner builds starts from the catalog state: JPL's SBDB state at
    /// the covariance epoch, converted by the engine, not the Horizons vector at that
    /// epoch (the two differ by ~1e-12 au on Bennu). Mutation: seed `ic_pos` from the
    /// Horizons vector again and the first assertion goes red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn the_runner_starts_every_row_from_the_catalog_state() {
        let Some(ctx) = test_ctx() else { return };
        let Some(data) = snapshot_data("Bennu") else {
            return;
        };
        let seed = data.seed.as_ref().expect("Bennu publishes a covariance");
        let want = empyrean_validation::jpl_fit::catalog_state(
            &ctx,
            seed,
            [data.a1, data.a2, data.a3],
            Some([data.ng_alpha, data.ng_r0, data.ng_m, data.ng_n, data.ng_k]),
            data.ng_dt,
        )
        .unwrap();
        assert_eq!(
            data.ic_pos,
            [want[0], want[1], want[2]],
            "position is the catalog state"
        );
        assert_eq!(
            data.ic_vel,
            [want[3], want[4], want[5]],
            "velocity is the catalog state"
        );
        let hor = data.horizons_vectors.get(&0).expect("Horizons at dt 0");
        assert_ne!(data.ic_pos, hor.0, "the start is not the Horizons vector");
        // And it is the Horizons state at that epoch to the agreement of the two solutions: the
        // report's own dt = 0 cell for Bennu is 0.7 m, so 10 m is a stated, generous tolerance.
        let km = compare::position_error_km(&data.ic_pos, &hor.0);
        assert!(
            km < 0.01,
            "the catalog state is {km} km from Horizons at the catalog epoch"
        );
    }

    /// A self-perturber (Pallas) keeps its own NAIF id out of the force model and the plan
    /// row says so. Pallas's SBDB epoch is not the sealed snapshot's, so it cannot be loaded
    /// offline; the object's identity is swapped onto Bennu's loaded data (the exclusion is
    /// derived from the catalog entry, not from the SBDB record) and the base row built.
    /// Mutation: leave `excluded_naif` empty in `load_object_data`'s derivation and this goes red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn a_self_perturber_row_carries_its_own_naif_id_in_the_exclusion() {
        let Some(mut data) = snapshot_data("Bennu") else {
            return;
        };
        let pallas = empyrean_validation::catalog::all_objects()
            .into_iter()
            .find(|o| o.name == "Pallas")
            .expect("Pallas is in the catalog");
        data.name = "Pallas".to_string();
        data.excluded_naif = empyrean_validation::plan::self_perturber_naif_ids(pallas);
        assert_eq!(data.excluded_naif, vec![2000002], "Pallas is 2000002");
        let row = propagation_base_row(
            &data,
            "standard",
            0.0,
            (data.ic_pos, data.ic_vel),
            "none_detection_on",
            &None,
            "t",
        );
        assert_eq!(row.excluded_perturbers_naif, vec![2000002]);
        let bennu = snapshot_data("Bennu").unwrap();
        assert!(
            bennu.excluded_naif.is_empty(),
            "a non-member excludes nothing"
        );
    }

    /// An uncertainty axis starts from the object's own SBDB covariance, at the
    /// covariance's own epoch: the orbit's state is the seed's cometary state
    /// (not the Horizons Cartesian IC at the plan epoch) and its joint is the
    /// seed's matrix. Mutation: build the attached orbit from the Horizons IC
    /// (`Orbit::new` of `ic_pos` / `ic_vel`) → the epoch and representation
    /// assertions go red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn an_uncertainty_axis_starts_from_the_objects_own_sbdb_covariance() {
        let Some(data) = snapshot_data("Bennu") else {
            return;
        };
        let orbit = axis_orbit(&data, true).expect("Bennu publishes a covariance");
        let seed = data.seed.as_ref().expect("a seed");
        assert_eq!(orbit.state.epoch.mjd_tdb().unwrap(), seed.epoch_mjd_tdb);
        // Every row starts from the catalog: the plan epoch IS the covariance epoch.
        assert_eq!(
            seed.epoch_mjd_tdb, data.epoch,
            "the catalog epoch is the plan epoch"
        );
        assert_eq!(orbit.state.representation, Representation::Cometary);
        assert_eq!(orbit.state.elements, seed.elements);
        let joint = orbit.covariance.as_ref().expect("the SBDB joint");
        assert_eq!(joint.tri, seed.tri);
        assert_eq!(joint.layout.present, seed.layout_present);
        assert!(!seed.orbit_id.is_empty());
    }

    /// The uncertainty-free axis attaches nothing: the Horizons Cartesian state
    /// at the plan epoch, no covariance anywhere. Mutation: attach the seed on
    /// the `none` axis → the covariance assertions go red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn the_none_axis_runs_with_no_covariance() {
        let Some(data) = snapshot_data("Bennu") else {
            return;
        };
        let orbit = axis_orbit(&data, false).expect("a none orbit");
        assert!(orbit.covariance.is_none());
        assert!(orbit.state.covariance.is_none());
        assert_eq!(orbit.state.representation, Representation::Cartesian);
        assert_eq!(orbit.state.epoch.mjd_tdb().unwrap(), data.epoch);
        // Every swept `none` row (and only it) is stamped source `none` with no seed.
        use empyrean_validation::schema::uncertainty_modes as um;
        assert_eq!(input_cov_source_of(&data, um::NONE_DETECTION_ON), "none");
        assert!(input_cov_of(&data, um::NONE_DETECTION_ON).is_none());
        assert_eq!(
            input_cov_source_of(&data, um::FIRST_ORDER_DETECTION_ON),
            format!("sbdb:{}", data.seed.as_ref().unwrap().orbit_id)
        );
        assert_eq!(
            input_cov_of(&data, um::SECOND_ORDER_DETECTION_ON).as_ref(),
            data.seed.as_ref()
        );
    }

    /// An `ObjData` with no references at all, to say which rows a horizon with no JPL reference
    /// drops.
    fn bare_data(dt_list: &'static [f64]) -> ObjData {
        ObjData {
            name: "2020 CD3".to_string(),
            population: "TCO".to_string(),
            notes: String::new(),
            excluded_naif: Vec::new(),
            epoch: 58914.0,
            ic_pos: [1.0, 0.0, 0.0],
            ic_vel: [0.0, 0.017, 0.0],
            a1: 0.0,
            a2: 0.0,
            a3: 0.0,
            ng_alpha: 1.0,
            ng_r0: 1.0,
            ng_m: 2.0,
            ng_n: 0.0,
            ng_k: 0.0,
            ng_dt: None,
            seed: None,
            dt_list,
            horizons_vectors: HashMap::new(),
            horizons_ephemeris: HashMap::new(),
            no_reference_vectors: HashMap::new(),
            no_reference_ephemeris: HashMap::new(),
        }
    }

    /// A horizon Horizons declined is dropped by name with its boundary, for the vector and for
    /// every site's observer table, while a horizon that merely lacks its file keeps the
    /// "pinned snapshot" gap reason; a horizon with a reference is not dropped.
    /// Mutation: ignore `no_reference_*` in the reasons → the first assertion goes red.
    #[test]
    fn a_horizon_horizons_declined_is_dropped_by_name_with_its_boundary() {
        static DTS: [f64; 3] = [-5475.0, -30.0, 0.0];
        let mut data = bare_data(&DTS);
        let reason = "no JPL reference: Horizons has no ephemeris for 2020 CD3 before 2014-12-31 23:59:07 TDB";
        data.no_reference_vectors.insert(-5475, reason.to_string());
        data.no_reference_ephemeris
            .insert(("500", -5475), reason.replace("TDB", "TT"));
        data.horizons_vectors.insert(0, ([1.0; 3], [0.0; 3]));
        let e = propagation_row_inputs(&data, "standard", -5475.0)
            .err()
            .unwrap();
        assert_eq!(e, reason);
        assert!(
            propagation_row_inputs(&data, "standard", -30.0)
                .err()
                .unwrap()
                .contains("pinned snapshot"),
            "a missing file stays a gap, not a no-reference row"
        );
        assert!(propagation_row_inputs(&data, "standard", 0.0).is_ok());
        assert!(ephemeris_missing_reason(&data, "500", -5475.0).ends_with("23:59:07 TT"));
        assert!(ephemeris_missing_reason(&data, "W84", -5475.0).contains("pinned snapshot"));
        assert!(ephemeris_missing_reason(&data, "500", -30.0).contains("pinned snapshot"));
    }

    /// An object whose SBDB record publishes no covariance has its uncertainty
    /// rows recorded as not run, "no published covariance", every one of them
    /// (propagation and ephemeris), and never run with anything else; its `none`
    /// rows still run. Mutation: let `axis_orbit` fall back to any covariance
    /// when the seed is absent → the first assertion goes red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn an_object_without_a_covariance_has_its_uncertainty_rows_dropped_by_name() {
        let Some(mut data) = snapshot_data("Bennu") else {
            return;
        };
        data.seed = None;
        assert!(axis_orbit(&data, true).is_none(), "no covariance, no row");
        assert!(
            axis_orbit(&data, false).is_some(),
            "the none rows still run"
        );
        let tiers = vec!["standard".to_string()];
        let mut dropped = Vec::new();
        drop_rows_without_covariance(
            &data,
            "first_order_detection_on",
            &tiers,
            &|_id: &RowId| true,
            &mut dropped,
        );
        let n_obs = empyrean_validation::catalog::OBSERVER_CODES.len();
        assert_eq!(dropped.len(), data.dt_list.len() * (1 + n_obs));
        assert!(
            dropped
                .iter()
                .all(|d| d.reason == "no published covariance")
        );
        assert!(
            dropped
                .iter()
                .all(|d| d.id.propagation_uncertainty == "first_order_detection_on")
        );
        // Only the selected rows are named.
        let mut some = Vec::new();
        drop_rows_without_covariance(
            &data,
            "first_order_detection_on",
            &tiers,
            &|id: &RowId| id.test_type == "propagation",
            &mut some,
        );
        assert_eq!(some.len(), data.dt_list.len());
    }

    /// The non-gravitational model attaches exactly what the record publishes,
    /// with no guard: a DT-only record (every A zero, DT non-zero) still attaches
    /// its DT and the g(r) constants. Mutation: reintroduce
    /// `if data.a1 != 0.0 || data.a2 != 0.0 || data.a3 != 0.0 { ... }` around the
    /// non-grav block in `axis_orbit` → DT is dropped and this goes red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn a_dt_only_record_attaches_its_dt() {
        let Some(mut data) = snapshot_data("67P") else {
            return;
        };
        (data.a1, data.a2, data.a3) = (0.0, 0.0, 0.0);
        data.ng_dt = Some(45.5);
        for attach in [true, false] {
            let o = axis_orbit(&data, attach).unwrap();
            assert_eq!(o.non_grav_dt, Some(45.5), "attach={attach}");
            assert_eq!((o.a1, o.a2, o.a3), (0.0, 0.0, 0.0));
            assert_eq!(o.ng_alpha, data.ng_alpha);
        }
    }

    /// A seed whose joint has a DT axis while the orbit carries no DT is refused
    /// by the engine, by name, at construction (the orphan-DT refusal), never run.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn an_orphan_dt_axis_is_refused_by_name() {
        let Some(ctx) = test_ctx() else {
            return;
        };
        let Some(mut data) = snapshot_data("67P") else {
            return;
        };
        data.ng_dt = None;
        let orbit = axis_orbit(&data, true).unwrap();
        let cfg = PropagationConfig::default();
        let target = Epoch::from_mjd_tdb(data.epoch + 30.0);
        let msg = match ctx.propagate(&[orbit], &[target], &cfg) {
            Err(e) => e.to_string(),
            Ok(r) => match r.outcomes.first() {
                Some(empyrean::OrbitOutcome::Failed { message, .. }) => message.clone(),
                _ => panic!("an orphan DT axis must be refused"),
            },
        };
        assert!(msg.contains("DT"), "the refusal names DT: {msg}");
    }

    /// The seed carries the non-gravitational columns SBDB fits: Bennu's AMRAT
    /// rides the joint and the solution's area-to-mass ratio rides the orbit, and
    /// a comet's A1..A3 and DT axes ride the joint with their values.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn the_seed_carries_the_non_gravitational_columns() {
        let Some(bennu) = snapshot_data("Bennu") else {
            return;
        };
        let o = axis_orbit(&bennu, true).unwrap();
        assert_eq!(
            o.covariance.as_ref().unwrap().layout.present,
            1 << 4,
            "AMRAT axis"
        );
        assert!(o.srp.is_some(), "the AMRAT value rides the orbit");
        let Some(comet) = snapshot_data("67P") else {
            return;
        };
        let o = axis_orbit(&comet, true).unwrap();
        assert_eq!(
            o.covariance.as_ref().unwrap().layout.present,
            0b1111,
            "A1..A3 and DT"
        );
        assert!(o.a1 != 0.0 || o.a2 != 0.0 || o.a3 != 0.0);
        assert!(o.non_grav_dt.is_some());
    }

    #[cfg(feature = "kernel-tests")]
    /// A fitted-orbit stand-in carrying a real covariance: Apophis's own SBDB
    /// solution from the pinned snapshot (its state at the covariance's epoch,
    /// its published joint), the covariance a fit leaves on its orbit, which the
    /// transport then carries. Nothing here is made up.
    fn seeded_test_orbit() -> Orbit {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/sbdb");
        let seed = empyrean_validation::seed::load("Apophis", &dir)
            .unwrap_or_else(|e| panic!("{e} (run `make fixtures`)"))
            .expect("Bennu publishes a covariance");
        let mut orbit = empyrean_validation::seed::engine_orbit(&seed);
        // The state's own 6x6 beside the joint (the joint's state block, real
        // numbers in the cometary units of the seed), the two channels a fitted
        // orbit carries.
        let block = orbit.covariance.as_ref().expect("the joint").state_block();
        orbit.state.covariance = Some(block);
        orbit
    }

    #[cfg(feature = "kernel-tests")]
    /// Run the post-fit transport leg against the local data tier for the
    /// fitted-orbit stand-in. Returns `None` when the data tier is
    /// unavailable, so the test skips. With the data dir present (the suite's
    /// offline fixtures) the propagation runs for real, so the mutations below
    /// are provably caught.
    fn run_transport_leg_for_test() -> Option<Vec<ValidationResult>> {
        let ctx = test_ctx()?;
        let fitted = seeded_test_orbit();
        Some(od_transport_rows(
            &ctx,
            &fitted,
            "rust",
            "SyntheticFit",
            "test",
            ForceModelTier::Standard,
            "standard",
            &[],
            // Close-approach: exercise the full axis including the mixture arm,
            // so the row count equals the widest plan axis.
            true,
            "base note",
            Some("test-engine".to_string()),
            "ts",
        ))
    }

    #[cfg(feature = "kernel-tests")]
    /// Propagate the seeded test orbit to `target` under the plan axis
    /// whose tag is `tag`, returning the delivered result together with the
    /// axis (so a caller can read `attach`). `None` to skip off a missing data
    /// tier. The config mirrors the propagation sweep (method, frame, tier).
    fn propagate_under_axis(
        tag: &str,
        target: Epoch,
    ) -> Option<(empyrean::propagate::PropagationResult, bool)> {
        let ctx = test_ctx()?;
        let fitted = seeded_test_orbit();
        let axes = build_uncertainty_axes(true, true);
        let axis = axes
            .iter()
            .find(|a| a.tag == tag)
            .unwrap_or_else(|| panic!("no {tag} axis in the plan"));
        let config = PropagationConfig {
            force_model: ForceModelTier::Standard,
            uncertainty_method: axis.method.clone(),
            frame: Frame::ICRF,
            ..PropagationConfig::default()
        };
        let result = ctx
            .propagate(std::slice::from_ref(&fitted), &[target], &config)
            .expect("propagation under the requested method");
        Some((result, axis.attach))
    }

    /// walk.rs builds each Monte-Carlo variant as a state-only orbit: the
    /// engine-delivered packed joint and the state 6×6 are both dropped and the
    /// sampled offset is baked into the elements, so a variant is identical in
    /// its covariance channels to the engine's own `Orbit::new`. Guards the
    /// 0.11.0 cross-term → packed-joint re-bind (`synth.rs` / `walk.rs`, where
    /// the removed `non_grav_cross` / `ng_covariance` / `wide_cross` became the
    /// single `Orbit::covariance` joint). Mutations (each → red): drop
    /// `v.covariance = None` in `state_only_variant` and the variant keeps the
    /// parent's joint; drop `v.state.covariance = None` and it keeps the 6×6;
    /// drop the offset loop and the element is unchanged.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn walk_mc_variant_is_a_state_only_orbit_like_the_engine() {
        use empyrean_validation::schema::uncertainty_modes as um;
        let target = Epoch::from_mjd_tdb(59_030.0);
        let Some((result, _attach)) = propagate_under_axis(um::FIRST_ORDER, target) else {
            return;
        };
        // A real engine-delivered packed joint, attached to the parent orbit.
        let joint = result
            .states
            .first()
            .and_then(|s| s.joint.clone())
            .expect("first-order propagation delivers a per-state joint");
        let parent = seeded_test_orbit().with_covariance(joint);
        assert!(
            parent.covariance.is_some() && parent.state.covariance.is_some(),
            "the parent carries both covariance channels before the variant drops them"
        );
        let offset = [1e-7, 0.0, 0.0, 0.0, 0.0, 0.0];
        let v = crate::walk::state_only_variant(&parent, &offset);
        assert_eq!(
            v.state.elements[0],
            parent.state.elements[0] + 1e-7,
            "the sampled offset is baked into the elements"
        );
        assert!(v.covariance.is_none(), "the packed joint is dropped");
        assert!(v.state.covariance.is_none(), "the state 6×6 is dropped");
        assert!(
            empyrean::Orbit::new(v.state).covariance.is_none(),
            "the engine's own state-only orbit also carries no joint"
        );
    }

    /// The post-fit transport leg emits one `orbit_determination_transport` row
    /// per plan method, each carrying its method tag, and the SecondOrder row
    /// resolves to the SecondOrder kind — the engine ran the requested rung on
    /// the transport (ruling 9), not a silent first-order substitution.
    /// Mutation: drop the method threading (hardcode `FirstOrder` in the leg's
    /// `PropagationConfig`) and the SecondOrder row delivers Linear → resolves
    /// `first_order` → red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn od_transport_emits_one_row_per_method_resolved_to_the_delivered_kind() {
        use empyrean_validation::schema::test_types as tt;
        use empyrean_validation::schema::uncertainty_modes as um;
        let Some(rows) = run_transport_leg_for_test() else {
            return;
        };
        // One row per plan method (close-approach object → the widest axis).
        assert_eq!(rows.len(), build_uncertainty_axes(true, true).len());
        for r in &rows {
            assert_eq!(r.test_type, tt::ORBIT_DETERMINATION_TRANSPORT);
            assert_eq!(r.channel, "rust");
            assert_eq!(r.dt_days, 0.0);
            assert_eq!(
                r.epoch_mjd_tdb, r.t_mjd_tdb,
                "dt = 0: target is the fit epoch"
            );
            assert!(
                r.propagation_uncertainty.is_some(),
                "every row carries its requested method tag"
            );
        }
        let second = rows
            .iter()
            .find(|r| r.propagation_uncertainty.as_deref() == Some(um::SECOND_ORDER_DETECTION_ON))
            .expect("a second_order transport row");
        assert_eq!(
            second.resolved_method.as_deref(),
            Some(um::SECOND_ORDER_DETECTION_ON),
            "SecondOrder transport must deliver the SecondOrder kind, not Linear"
        );
        assert_eq!(
            second.cov_kind,
            Some(cov_kind_wire(CovarianceKind::SecondOrder))
        );
        assert!(second.cov_joint_width.is_some() && second.cov_tri.is_some());
        assert_eq!(second.orbit_delivered, Some(true));
    }

    /// Every transport row names the fit-epoch (dt = 0) target in `notes`, so a
    /// reader never mistakes the degenerate cross-method diagnostic for a
    /// far-epoch transport, and keeps the object's base note. Mutation: blank
    /// `OD_TRANSPORT_FIT_EPOCH_NOTE` (or drop the append) → red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn od_transport_rows_note_the_fit_epoch_transport() {
        let Some(rows) = run_transport_leg_for_test() else {
            return;
        };
        assert!(!rows.is_empty());
        for r in &rows {
            assert!(
                r.notes.contains("transport at the fit epoch"),
                "row notes must name the fit-epoch transport, got {:?}",
                r.notes
            );
            assert!(r.notes.starts_with("base note; "), "the base note is kept");
        }
    }

    /// The per-orbit outcome is read off `outcomes[0]`, never fabricated from
    /// the presence of a row: every transport orbit delivers its state at the
    /// fit epoch (`orbit_delivered = true`), with the status named — a clean
    /// "delivered" on every row, sampling kinds included, because the delivered
    /// covariance is the per-state joint the wrapper carries for every kind
    /// (not the sensitivity-chain accessor that withholds the sampled rows).
    /// The leg emits one row per plan method. Mutation: drop the
    /// `result.outcomes.first()` read (so the outcome channel stays unset) →
    /// `orbit_delivered` / `orbit_status` both `None` → red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn od_transport_outcome_comes_from_outcomes_zero_not_a_row_count() {
        use empyrean_validation::schema::uncertainty_modes as um;
        let Some(rows) = run_transport_leg_for_test() else {
            return;
        };
        assert_eq!(rows.len(), build_uncertainty_axes(true, true).len());
        for r in &rows {
            assert_eq!(
                r.orbit_delivered,
                Some(true),
                "{:?} must deliver its state",
                r.propagation_uncertainty
            );
            assert!(
                r.orbit_status.is_some(),
                "status is named off outcomes[0], never blank"
            );
        }
        // A deterministic (sensitivity-chain) row reads a clean "delivered".
        let first = rows
            .iter()
            .find(|r| r.propagation_uncertainty.as_deref() == Some(um::FIRST_ORDER_DETECTION_ON))
            .expect("a first_order transport row");
        assert_eq!(first.orbit_status.as_deref(), Some("delivered"));
    }

    /// The first-order transport row carries the delivered packed joint read
    /// off the wrapper: a width-`w` joint has exactly `w(w+1)/2` lower-triangle
    /// cells, `cov_kind` is the wire tag, and the position moment view is
    /// populated. Mutation: drop the width / tri reads (leave them `None`) → red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn od_transport_first_order_carries_the_delivered_packed_joint() {
        use empyrean_validation::schema::uncertainty_modes as um;
        let Some(rows) = run_transport_leg_for_test() else {
            return;
        };
        let first = rows
            .iter()
            .find(|r| r.propagation_uncertainty.as_deref() == Some(um::FIRST_ORDER_DETECTION_ON))
            .expect("a first_order transport row");
        assert_eq!(
            first.resolved_method.as_deref(),
            Some(um::FIRST_ORDER_DETECTION_ON)
        );
        assert_eq!(first.cov_kind, Some(cov_kind_wire(CovarianceKind::Linear)));
        let w = first.cov_joint_width.expect("a delivered joint width") as usize;
        assert!(w >= 6, "the state block is present at minimum");
        let tri = first.cov_tri.as_ref().expect("the packed lower triangle");
        assert_eq!(
            tri.len(),
            w * (w + 1) / 2,
            "lower triangle is w(w+1)/2 cells"
        );
        assert!(
            first.emp_pos_cov_au2.is_some(),
            "position moment view populated"
        );
    }

    /// The shared propagation readback ([`read_prop_products`]) — the covariance
    /// surface of both the propagation sweep and the OD transport leg — delivers
    /// the SAMPLING kinds off the per-state packed joint, not `cov_withheld`. A
    /// SigmaPoint propagation delivers a width-6 joint (21-cell lower triangle)
    /// tagged kind 5; a MonteCarlo one tagged kind 4; both read
    /// `orbit_status == "delivered"`. The sensitivity-chain
    /// `covariance_at_cartesian` accessor returns an error for these kinds, so
    /// the pre-fix readback marked them `cov_withheld` — this is the defect that
    /// silently downgraded two methods against the core and python channels.
    /// Mutation: read the chain accessor only in `read_prop_products` (drop the
    /// per-state-joint read) → `cov_joint` `None`, status `cov_withheld:…` → red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn sampled_rows_deliver_the_per_state_joint_not_cov_withheld() {
        use empyrean_validation::schema::uncertainty_modes as um;
        // A non-zero offset — the sweep propagates to real epochs; the sampled
        // covariance is delivered off the state regardless of the offset.
        let target = Epoch::from_mjd_tdb(59_030.0);
        // The sigma-point joint keeps the seed's solved axes (Apophis: A1..A3,
        // width 9); the Monte-Carlo sample covariance is the state block (6).
        for (tag, want_wire, want_width) in [
            (
                um::SIGMA_POINT,
                cov_kind_wire(CovarianceKind::SigmaPoint),
                9,
            ),
            (
                um::MONTE_CARLO,
                cov_kind_wire(CovarianceKind::MonteCarlo),
                6,
            ),
        ] {
            let Some((result, attach)) = propagate_under_axis(tag, target) else {
                return;
            };
            let products = read_prop_products(&result, attach);
            let joint = products.cov_joint.as_ref().unwrap_or_else(|| {
                panic!("{tag}: the sampled covariance is delivered off the per-state joint")
            });
            assert_eq!(
                cov_kind_wire(joint.kind),
                want_wire,
                "{tag}: delivered kind"
            );
            assert_eq!(joint.width, want_width, "{tag}: delivered joint width");
            assert_eq!(
                joint.tri.len(),
                (want_width as usize) * (want_width as usize + 1) / 2,
                "{tag}: packed lower triangle"
            );
            assert_eq!(
                products.resolved_kind.map(cov_kind_wire),
                Some(want_wire),
                "{tag}: resolved kind reads off the delivered joint"
            );
            let (delivered, status) = products
                .outcome_channel
                .unwrap_or_else(|| panic!("{tag}: an outcome off outcomes[0]"));
            assert!(delivered, "{tag}: the orbit delivered its state");
            assert_eq!(status, "delivered", "{tag}: delivered, never cov_withheld");
        }
    }

    /// The orbit capture transports the orbit's packed joint into both
    /// Sun-centered views (`transform_orbits`), so every captured view
    /// carries its 6×6. The old capture called the state-only
    /// `transform_coordinates_single` on the covariance-bearing state, which
    /// the 0.11 engine refuses ("coordinate transform carries the state
    /// only"), so every fit and SBDB capture failed and the orbit comparison
    /// came out empty. Mutation: put the state-only transform back in
    /// `capture_orbit` → the capture errors → red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn capture_transports_the_joint_into_every_view() {
        let Some(ctx) = test_ctx() else {
            return;
        };
        // A delivered state with its joint: the seeded test orbit's real
        // covariance propagated under first order.
        let config = PropagationConfig {
            force_model: ForceModelTier::Standard,
            uncertainty_method: empyrean::UncertaintyMethod::FirstOrder,
            frame: Frame::ICRF,
            ..PropagationConfig::default()
        };
        let result = ctx
            .propagate(
                std::slice::from_ref(&seeded_test_orbit()),
                &[Epoch::from_mjd_tdb(59_030.0)],
                &config,
            )
            .expect("first-order propagation");
        let orbit = propagated_orbit(&result.states[0]);
        assert!(
            orbit.covariance.is_some(),
            "the propagated state carries a joint"
        );
        // The engine's own contract, which is why the capture cannot use the
        // state-only transform on this state.
        let mut with_cov = orbit.state;
        with_cov.covariance = orbit.covariance.as_ref().map(|j| j.state_block());
        assert!(
            ctx.transform_coordinates_single(
                &with_cov,
                Representation::Cartesian,
                Frame::ICRF,
                Origin::SUN
            )
            .is_err(),
            "the state-only transform refuses a covariance-bearing state"
        );
        let captured = capture_orbit(&ctx, "TestNEO", orbit_sources::EMPYREAN_OD, None, &orbit)
            .expect("the capture transports the joint");
        let cart = captured
            .cov_cart_icrf_sun_6x6
            .expect("Sun ICRF Cartesian covariance");
        let kep = captured
            .cov_kep_ecliptic_sun_6x6
            .expect("Sun ecliptic Keplerian covariance");
        assert!(captured.native_cov_6x6.is_some(), "native covariance");
        for i in 0..6 {
            assert!(cart[i][i] > 0.0 && cart[i][i].is_finite(), "cart σ²[{i}]");
            assert!(kep[i][i] >= 0.0 && kep[i][i].is_finite(), "kep σ²[{i}]");
        }
        // A pure origin shift leaves the Cartesian position block's trace
        // unchanged to rounding: the joint was transported, not rebuilt.
        let native = captured.native_cov_6x6.unwrap();
        let tr = |m: &[[f64; 6]; 6]| m[0][0] + m[1][1] + m[2][2];
        assert!(
            (tr(&cart) - tr(&native)).abs() <= 1e-9 * tr(&native),
            "position-block trace survives the SSB→Sun shift"
        );
    }

    /// The comparison propagation carries the fit's tier and perturber
    /// exclusions. Mutation: drop `excluded_perturbers` from
    /// `comparison_prop_config` → red (and, end to end, the Vesta comparison
    /// loses one side's σ).
    #[test]
    fn comparison_propagation_carries_the_fits_exclusions() {
        let excluded = naif_to_origins(&[2000004]).expect("Vesta");
        let od_config = ODConfig {
            force_model: ForceModelTier::Standard,
            excluded_perturbers: excluded.clone(),
            ..ODConfig::default()
        };
        let cfg = comparison_prop_config(&od_config);
        assert_eq!(cfg.excluded_perturbers, excluded);
        assert_eq!(cfg.force_model, ForceModelTier::Standard);
    }

    /// A state that carries a covariance without its packed joint is refused
    /// by name: the capture transports the joint, so transporting the state
    /// alone would silently narrow the comparison.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn capture_refuses_a_covariance_without_its_joint() {
        let Some(ctx) = test_ctx() else {
            return;
        };
        let mut bare = seeded_test_orbit();
        bare.covariance = None;
        assert!(bare.state.covariance.is_some() && bare.covariance.is_none());
        let err = capture_orbit(&ctx, "TestNEO", orbit_sources::EMPYREAN_OD, None, &bare)
            .expect_err("a covariance without its joint is refused");
        assert!(err.message.contains("no packed joint"), "{}", err.message);
    }

    /// The post-fit OD transport leg delivers the SAMPLING kinds too: the
    /// SigmaPoint transport row carries its per-state joint (kind 5, width 6, a
    /// 21-cell triangle) with `orbit_status == "delivered"`, not `cov_withheld`
    /// — the leg and the sweep share the readback, so this is the leg-side proof
    /// of the same fix. Mutation: chain-accessor-only in `read_prop_products` →
    /// the SigmaPoint row withholds its covariance → red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn od_transport_sampled_row_delivers_the_per_state_joint() {
        use empyrean_validation::schema::uncertainty_modes as um;
        let Some(rows) = run_transport_leg_for_test() else {
            return;
        };
        let sp = rows
            .iter()
            .find(|r| r.propagation_uncertainty.as_deref() == Some(um::SIGMA_POINT_DETECTION_ON))
            .expect("a sigma_point transport row");
        assert_eq!(
            sp.resolved_method.as_deref(),
            Some(um::SIGMA_POINT_DETECTION_ON),
            "the SigmaPoint transport delivers the SigmaPoint kind"
        );
        assert_eq!(sp.cov_kind, Some(cov_kind_wire(CovarianceKind::SigmaPoint)));
        // The sigma-point joint keeps the seed's solved axes (Apophis, width 9).
        assert_eq!(sp.cov_joint_width, Some(9));
        assert_eq!(sp.cov_tri.as_ref().map(|t| t.len()), Some(45));
        assert_eq!(sp.orbit_delivered, Some(true));
        assert_eq!(
            sp.orbit_status.as_deref(),
            Some("delivered"),
            "the sampled row delivers, never cov_withheld"
        );
        assert!(
            sp.emp_pos_cov_au2.is_some(),
            "position moment view populated"
        );
    }

    /// Switching the covariance readback from the sensitivity-chain point
    /// accessor (`covariance_at_cartesian`) to the per-state packed joint
    /// (`states[0].joint`) is byte-neutral on a deterministic row: the two are
    /// the SAME delivered covariance read two ways, so their 6×6 state blocks
    /// are bit-identical. This is a within-run cross-accessor identity, not a
    /// value pin — it asserts no SPICE-backed magnitude, only that the two
    /// accessors agree bit-for-bit on whatever the propagation computed. If this
    /// ever diverged, the accessor switch would not be byte-neutral and the
    /// readback change would have to stop; `read_prop_products` reads the joint.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn first_order_joint_matches_the_chain_accessor_to_the_bit() {
        use empyrean_validation::schema::uncertainty_modes as um;
        let target = Epoch::from_mjd_tdb(59_030.0);
        let Some((result, attach)) = propagate_under_axis(um::FIRST_ORDER, target) else {
            return;
        };
        let chain = result
            .covariance_at_cartesian(0, 0)
            .expect("the chain accessor delivers on a first-order row");
        let chain_block = chain.matrix();
        let state_joint = result
            .states
            .first()
            .and_then(|s| s.joint.clone())
            .expect("the per-state joint is delivered on a first-order row");
        let state_block = state_joint.state_block();
        for i in 0..6 {
            for j in 0..6 {
                assert_eq!(
                    chain_block[i][j].to_bits(),
                    state_block[i][j].to_bits(),
                    "[{i}][{j}]: chain accessor and per-state joint differ — the readback \
                     switch is not byte-neutral"
                );
            }
        }
        // The shared readback both sites use reads that same delivered joint.
        let read = read_prop_products(&result, attach)
            .cov_joint
            .expect("read_prop_products delivers the joint");
        assert_eq!(
            read.tri, state_joint.tri,
            "read_prop_products reads the per-state joint's triangle"
        );
        assert_eq!(read.width, state_joint.width);
        assert_eq!(
            read.kind,
            chain.kind(),
            "the delivered kind matches the chain accessor's"
        );
    }

    /// The ephemeris observer carries the row's own target epoch, bit for bit —
    /// never the epoch [`Context::get_observers`] echoes back through the C
    /// ABI, which round-trips MJD TDB through the engine's internal scale and
    /// need not be the identity. This is the seam that made the W84 / Apophis
    /// ephemeris row at `dt = 0` (SBDB epoch MJD TDB 61200.0) disagree with the
    /// python and core channels by 1.7e-10 arcsec in RA: the observer was
    /// computed at a 1-ULP-shifted epoch. Skips when the offline data tier is
    /// absent, so the from-engine assertions are exercised whenever the suite's
    /// fixtures are present. Mutation: have `observers_for_ephemeris` return
    /// `get_observers`' observer unchanged → `obs.epoch` becomes the echoed
    /// epoch and the equality against the freshly built `target` /
    /// python-style observer goes red wherever the round-trip moves the last
    /// bit (the W84 / 61200.0 regime on the reference platform).
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn ephemeris_observer_carries_the_target_epoch_like_python_and_core() {
        let Some(ctx) = test_ctx() else {
            return;
        };
        // The exact defect coordinates: observer W84 at the Apophis SBDB epoch.
        let target = Epoch::from_mjd_tdb(61_200.0);
        let built = match observers_for_ephemeris(&ctx, "W84", target) {
            Ok(o) if !o.is_empty() => o,
            _ => return,
        };
        let obs = &built[0];

        // The epoch handed to `generate_ephemeris` is the caller's own target,
        // identical to `Epoch::from_mjd_tdb(61200.0)` to the bit.
        assert_eq!(
            obs.epoch, target,
            "observer carries the row's target epoch, not the round-tripped echo"
        );

        // Position / velocity / night / basis are the engine's, untouched.
        let raw = ctx
            .get_observers(&["W84"], &[target], Frame::ICRF, Origin::SSB)
            .expect("W84 resolves at the Apophis epoch");
        assert_eq!(obs.position, raw[0].position);
        assert_eq!(obs.velocity, raw[0].velocity);
        assert_eq!(obs.observing_night, raw[0].observing_night);
        assert_eq!(obs.frame, Frame::ICRF);
        assert_eq!(obs.origin, Origin::SSB);

        // Byte-for-byte the observer the python channel hands the engine:
        // `get_observers` for the state, `Epoch::from_mjd_tdb(target)` for the
        // epoch (empyrean-py `_generate_ephemeris`).
        let python_style = empyrean::Observer {
            obs_code: raw[0].obs_code.clone(),
            epoch: Epoch::from_mjd_tdb(61_200.0),
            position: raw[0].position,
            velocity: raw[0].velocity,
            observing_night: raw[0].observing_night,
            frame: Frame::ICRF,
            origin: Origin::SSB,
        };
        assert_eq!(*obs, python_style);
    }

    // ── Row selection (reference legs) ──────────────────────────────────────

    #[cfg(feature = "kernel-tests")]
    /// The pinned inputs snapshot the integration tests read, or `None` to
    /// skip (the same gate as the data tier).
    fn snapshot_dirs() -> Option<(std::path::PathBuf, std::path::PathBuf)> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let (h, s) = (root.join("horizons"), root.join("sbdb"));
        (h.is_dir() && s.is_dir()).then_some((h, s))
    }

    fn object(name: &str) -> &'static empyrean_validation::catalog::ValidationObject {
        empyrean_validation::catalog::all_objects()
            .into_iter()
            .find(|o| o.name == name)
            .unwrap_or_else(|| panic!("{name} is not in the catalog"))
    }

    #[cfg(feature = "kernel-tests")]
    fn run_rows(ctx: &Context, name: &str, select: Option<Vec<RowId>>) -> PropagationRun {
        let (h, s) = snapshot_dirs().expect("snapshot");
        let config = ValidateConfig {
            n_timing_runs: 1,
            select: select.as_deref().map(RowSelection::from_rows),
            ..ValidateConfig::default()
        };
        run_propagation_validation(ctx, &[object(name)], &config, &h, &s)
            .unwrap_or_else(|e| panic!("run failed: {e}"))
    }

    #[cfg(feature = "kernel-tests")]
    fn key_of(r: &ValidationResult) -> String {
        RowId {
            object: r.object.clone(),
            test_type: r.test_type.clone(),
            propagation_uncertainty: r.propagation_uncertainty.clone().unwrap_or_default(),
            dt_days: r.dt_days,
            observer: r.observer.clone(),
            force_model: r.force_model.clone(),
        }
        .key()
    }

    #[cfg(feature = "kernel-tests")]
    /// A row with the wall-clock fields blanked, as JSON, for bit comparison.
    fn without_volatile(r: &ValidationResult) -> serde_json::Value {
        let mut v = serde_json::to_value(r).unwrap();
        for k in ["timestamp", "emp_time_ms"] {
            v[k] = serde_json::Value::Null;
        }
        v
    }

    /// The run, not only the helper: an object whose SBDB record is not in the snapshot is left
    /// out, the other object still runs, and every selected row of the left-out object is in the
    /// run's dropped rows, named, as a snapshot gap (so the report and ci-check name it).
    /// Mutation: drop the helper's rows from the run (the run fails its accounting, or the
    /// dropped list lacks the object).
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn a_run_names_the_object_it_left_out_in_its_dropped_rows() {
        use empyrean_validation::schema::{DroppedKind, dropped_kind};
        let Some(ctx) = test_ctx() else { return };
        let (h, s) = snapshot_dirs().expect("the pinned snapshot is not fetched: `make fixtures`");
        // A snapshot whose SBDB directory holds the record of one object only.
        let (present, absent) = (object("2008 TC3"), object("Bennu"));
        let dir = std::env::temp_dir().join(format!("od-drop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = empyrean_validation::inputs::cache_file_name(present.sbdb_query);
        std::fs::copy(s.join(&file), dir.join(&file)).unwrap();
        let all = candidate_rows(&[present, absent], &ValidateConfig::default());
        let one_present: Vec<RowId> = all
            .iter()
            .filter(|c| c.object == present.name)
            .take(1)
            .cloned()
            .collect();
        let two_absent: Vec<RowId> = all
            .iter()
            .filter(|c| c.object == absent.name)
            .take(2)
            .cloned()
            .collect();
        let pick: Vec<RowId> = one_present
            .iter()
            .chain(two_absent.iter())
            .cloned()
            .collect();
        let config = ValidateConfig {
            n_timing_runs: 1,
            select: Some(RowSelection::from_rows(&pick)),
            ..ValidateConfig::default()
        };
        let run = run_propagation_validation(&ctx, &[present, absent], &config, &h, &dir);
        std::fs::remove_dir_all(&dir).ok();
        let run =
            run.unwrap_or_else(|e| panic!("the run failed instead of naming the object: {e}"));
        let named: Vec<&DroppedRow> = run
            .dropped
            .iter()
            .filter(|d| d.id.object == absent.name)
            .collect();
        assert_eq!(named.len(), 2, "{:?}", run.dropped);
        for d in named {
            assert!(d.reason.contains(absent.name), "{}", d.reason);
            assert!(
                d.reason.contains(&file) || d.reason.contains(absent.sbdb_query),
                "{}",
                d.reason
            );
            assert_eq!(dropped_kind(&d.reason), DroppedKind::SnapshotGap);
        }
        assert_eq!(run.rows.len() + run.dropped.len(), pick.len());
    }

    /// The timing arm is a candidate of the `none` method's propagation rows only: every tier and
    /// horizon, after the production arms of the object, with no ephemeris row (an ephemeris call
    /// never detects events) and none on another method. Mutation: drop the arm's block from
    /// `candidate_rows` and the count is 0.
    #[test]
    fn the_timing_arm_is_a_candidate_of_the_none_propagation_rows_only() {
        let obj = object("2008 TC3");
        let dts = obj
            .dt_days
            .unwrap_or(empyrean_validation::catalog::DEFAULT_DT_DAYS);
        for uncertainty_axis in [true, false] {
            let config = ValidateConfig {
                uncertainty_axis,
                ..ValidateConfig::default()
            };
            let rows = candidate_rows(&[obj], &config);
            let arm: Vec<(usize, &RowId)> = rows
                .iter()
                .enumerate()
                .filter(|(_, r)| r.propagation_uncertainty.contains("detection_off"))
                .collect();
            assert_eq!(
                arm.len(),
                config.tiers.len() * dts.len(),
                "axis={uncertainty_axis}"
            );
            for (_, r) in &arm {
                assert_eq!(r.propagation_uncertainty, TIMING_ARM);
                assert_eq!(r.test_type, "propagation", "no ephemeris row on the arm");
            }
            // After every production row of the object: the arm is the last thing the object emits.
            let first_arm = arm[0].0;
            assert!(
                rows[..first_arm]
                    .iter()
                    .all(|r| !r.propagation_uncertainty.contains("detection_off")),
            );
            assert_eq!(first_arm + arm.len(), rows.len());
        }
    }

    /// The arm turns the detection switch off and nothing else. Mutation: leave detection on and
    /// the arm times the production flight.
    #[test]
    fn the_timing_arm_config_turns_only_detection_off() {
        let base = PropagationConfig::default();
        assert!(base.events.detection_enabled);
        let off = without_detection(base.clone());
        assert!(!off.events.detection_enabled);
        let mut restored = off.clone();
        restored.events.detection_enabled = true;
        assert_eq!(restored, base);
    }

    /// The accuracy-side rule of the arm, on a real object: its propagated state is bit-identical
    /// to the `detection_on` row's, row for row, so the rows carry no accuracy signal of their
    /// own. The two rows differ in their tag (and wall time) only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn the_detection_off_arm_flies_the_same_state() {
        use empyrean_validation::schema::uncertainty_modes as um;
        let Some(ctx) = test_ctx() else { return };
        assert!(snapshot_dirs().is_some(), "run `make fixtures`");
        let name = "2008 TC3";
        let pick: Vec<RowId> = candidate_rows(&[object(name)], &ValidateConfig::default())
            .into_iter()
            .filter(|r| {
                r.test_type == "propagation"
                    && [um::NONE_DETECTION_ON, TIMING_ARM]
                        .contains(&r.propagation_uncertainty.as_str())
                    && r.dt_days.abs() <= 365.0
            })
            .collect();
        let run = run_rows(&ctx, name, Some(pick.clone()));
        assert!(run.dropped.is_empty(), "{:?}", run.dropped);
        assert_eq!(run.rows.len(), pick.len());
        let of = |tag: &str| -> Vec<&ValidationResult> {
            run.rows
                .iter()
                .filter(|r| r.propagation_uncertainty.as_deref() == Some(tag))
                .collect()
        };
        let (on, off) = (of(um::NONE_DETECTION_ON), of(TIMING_ARM));
        assert!(on.len() >= 5 && on.len() == off.len());
        for (a, b) in on.iter().zip(&off) {
            assert_eq!(a.dt_days, b.dt_days);
            assert_eq!(a.emp_pos_au, b.emp_pos_au, "dt={}", a.dt_days);
            assert!(a.emp_pos_au.is_some() && b.emp_time_ms.is_some());
            // The accuracy inputs are the row's own and unchanged.
            assert_eq!(a.ic_pos_au, b.ic_pos_au);
            assert_eq!(a.ref_pos_au, b.ref_pos_au);
        }
    }

    #[cfg(feature = "kernel-tests")]
    #[test]
    fn candidate_rows_list_what_the_run_emits_in_the_order_it_emits_it() {
        let Some(ctx) = test_ctx() else { return };
        assert!(
            snapshot_dirs().is_some(),
            "the pinned inputs snapshot is not fetched: run `make fixtures`"
        );
        let name = "2008 TC3";
        let candidates = candidate_rows(&[object(name)], &ValidateConfig::default());
        let run = run_rows(&ctx, name, None);
        let emitted: Vec<String> = run.rows.iter().map(key_of).collect();
        // Every candidate is a result or a named drop, and the results keep the
        // candidate order: the candidate list IS the emission order.
        let dropped: std::collections::HashSet<String> =
            run.dropped.iter().map(|d| d.id.key()).collect();
        let expected: Vec<String> = candidates
            .iter()
            .map(RowId::key)
            .filter(|k| !dropped.contains(k))
            .collect();
        assert_eq!(emitted, expected);
        assert!(emitted.len() > 100, "a real object emits rows");
    }

    #[cfg(feature = "kernel-tests")]
    #[test]
    fn a_selected_subset_is_bit_identical_to_the_same_rows_of_a_full_run() {
        let Some(ctx) = test_ctx() else { return };
        assert!(
            snapshot_dirs().is_some(),
            "the pinned inputs snapshot is not fetched: run `make fixtures`"
        );
        let name = "2008 TC3";
        let candidates = candidate_rows(&[object(name)], &ValidateConfig::default());
        let full = run_rows(&ctx, name, None);
        // Every seventh candidate: cuts every method and both row types.
        let pick: Vec<RowId> = candidates.iter().cloned().step_by(7).collect();
        let sub = run_rows(&ctx, name, Some(pick.clone()));
        let want: std::collections::HashSet<String> = pick.iter().map(RowId::key).collect();
        let from_full: Vec<_> = full
            .rows
            .iter()
            .filter(|r| want.contains(&key_of(r)))
            .map(without_volatile)
            .collect();
        let from_sub: Vec<_> = sub.rows.iter().map(without_volatile).collect();
        assert!(from_sub.len() > 20);
        assert_eq!(
            from_sub, from_full,
            "a subset computes the rows a full run does, bit for bit"
        );
        assert!(sub.dropped.is_empty());
    }

    /// The plan row of a decoupled heavy row is built in prep with no engine call;
    /// the heavy legs compute the real row later, and the final assemble asserts
    /// the published plan equals the strip of the reference. This is that
    /// equality at the source: the emitted rows strip to exactly what the real
    /// rows strip to (all but the timestamp), for a self-perturber (non-empty
    /// excluded_perturbers_naif) and a comet with non-gravitational parameters.
    /// Mutation: clear `excluded_perturbers_naif` on the emitted rows only (in
    /// `emit_propagation_rows`) and the Pallas comparison goes red.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn emitted_plan_rows_equal_the_strip_of_the_real_rows() {
        let Some(ctx) = test_ctx() else { return };
        let Some((h, s)) = snapshot_dirs() else {
            eprintln!("SKIP: pinned inputs snapshot unavailable");
            return;
        };
        let strip = |rows: &[ValidationResult]| -> Vec<serde_json::Value> {
            let v: Vec<serde_json::Value> = rows
                .iter()
                .map(|r| serde_json::to_value(r).unwrap())
                .collect();
            let (plan, drops) = empyrean_validation::plan::strip_to_plan(&v).unwrap();
            assert_eq!(drops.total(), 0);
            plan.into_iter()
                .map(|mut r| {
                    r["timestamp"] = serde_json::Value::Null;
                    r
                })
                .collect()
        };
        {
            let name = "2P/Encke";
            let pick: Vec<RowId> = candidate_rows(&[object(name)], &ValidateConfig::default())
                .into_iter()
                .filter(|c| c.test_type == "propagation" && c.dt_days.abs() <= 30.0)
                .filter(|c| {
                    c.propagation_uncertainty == "none_detection_on"
                        || c.propagation_uncertainty == "first_order_detection_on"
                })
                .collect();
            assert!(pick.len() >= 4, "{name}: cheap propagation rows to compare");
            let config = ValidateConfig {
                n_timing_runs: 1,
                select: Some(RowSelection::from_rows(&pick)),
                ..ValidateConfig::default()
            };
            let real = run_propagation_validation(&ctx, &[object(name)], &config, &h, &s)
                .unwrap_or_else(|e| panic!("{name}: real run failed: {e}"));
            let emitted = emit_propagation_rows(&ctx, &[object(name)], &config, &h, &s)
                .unwrap_or_else(|e| panic!("{name}: emit failed: {e}"));
            assert_eq!(real.rows.len(), pick.len(), "{name}: every row computed");
            assert!(emitted.dropped.is_empty());
            assert!(
                emitted
                    .rows
                    .iter()
                    .all(|r| r.emp_pos_au.is_none() && r.emp_time_ms.is_none()),
                "the emit run fills no engine result"
            );
            assert_eq!(
                strip(&emitted.rows),
                strip(&real.rows),
                "{name}: the emitted plan rows are the strip of the real rows"
            );
            assert!(
                emitted.rows[0].ic_a1.is_some_and(|a| a != 0.0)
                    || emitted.rows[0].ic_a2.is_some_and(|a| a != 0.0)
            );
        }
    }

    /// The emit run builds propagation rows only, and only a selection.
    /// Mutation: drop the test_type check in `emit_propagation_rows`.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn the_emit_run_refuses_an_ephemeris_row_and_an_empty_selection() {
        let dir = std::path::Path::new("/nonexistent");
        let eph = RowId::ephemeris("2008 TC3", "first_order_detection_on", "500", 0.0);
        assert!(
            candidate_rows(&[object("2008 TC3")], &ValidateConfig::default()).contains(&eph),
            "the test row is a candidate"
        );
        let config = ValidateConfig {
            select: Some(RowSelection::from_rows(std::slice::from_ref(&eph))),
            ..ValidateConfig::default()
        };
        let Some(ctx) = test_ctx() else { return };
        let err = emit_propagation_rows(&ctx, &[object("2008 TC3")], &config, dir, dir)
            .err()
            .expect("an ephemeris row is refused");
        assert!(err.contains("propagation rows only"), "{err}");
        let err = emit_propagation_rows(
            &ctx,
            &[object("2008 TC3")],
            &ValidateConfig::default(),
            dir,
            dir,
        )
        .err()
        .expect("no selection is refused");
        assert!(err.contains("needs --select"), "{err}");
    }

    #[cfg(feature = "kernel-tests")]
    #[test]
    fn a_refused_row_lands_in_the_dropped_file_with_the_engines_reason() {
        let Some(ctx) = test_ctx() else { return };
        assert!(
            snapshot_dirs().is_some(),
            "the pinned inputs snapshot is not fetched: run `make fixtures`"
        );
        // Bennu's SBDB solution fits an area-to-mass ratio, so its covariance
        // declares a solved AMRAT variance, and the engine refuses a sampled
        // (sigma-point) sky ensemble for such an orbit by name. (The refusal this
        // test used to pin, 2020 CD3's dispersed ensemble, belonged to the made-up
        // covariance; under CD3's own SBDB covariance the row delivers.)
        let row = RowId::ephemeris("Bennu", "sigma_point_detection_on", "W84", -365.0);
        let run = run_rows(&ctx, "Bennu", Some(vec![row.clone()]));
        assert!(run.rows.is_empty());
        assert_eq!(run.dropped.len(), 1);
        assert_eq!(run.dropped[0].id, row);
        assert!(
            run.dropped[0].reason.contains("solved AMRAT variance"),
            "{}",
            run.dropped[0].reason
        );
    }

    /// The production half of this file (everything before the test module), for the structural
    /// protocol tests below.
    fn production_source() -> &'static str {
        let src = include_str!("runner.rs");
        let cut = src
            .find("#[cfg(test)]\nmod tests")
            .expect("the test module marker");
        &src[..cut]
    }

    /// The timing protocol: every call timed once, no override. Mutation: let `check_protocol`
    /// pass any count and the second assertion fails.
    #[test]
    fn the_timing_protocol_times_every_call_once() {
        let ok = ValidateConfig::default();
        assert_eq!(ok.n_timing_runs, 1);
        assert!(ok.check_protocol().is_ok());
        let best_of_three = ValidateConfig {
            n_timing_runs: 3,
            ..ValidateConfig::default()
        };
        let err = best_of_three.check_protocol().unwrap_err();
        assert!(err.contains("once"), "{err}");
        let dir = std::env::temp_dir().join(format!("reps-unit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("reps.json");
        let id = RowId::propagation("2020 CD3", "auto_detection_on", "standard", -5475.0);
        let mut e = serde_json::to_value(&id).unwrap();
        e["reps"] = serde_json::json!(3);
        std::fs::write(&f, serde_json::to_string(&vec![e]).unwrap()).unwrap();
        let overridden = ValidateConfig {
            reps_override: crate::rows::load_reps_override(&f).unwrap(),
            ..ValidateConfig::default()
        };
        assert!(overridden.check_protocol().is_err());
    }

    /// No timed empyrean row is under contention: the production code never builds a thread pool
    /// of objects nor runs objects in parallel. Mutation: put `par_iter` back on the objects and
    /// this fails.
    #[test]
    fn no_timed_row_is_measured_under_contention() {
        let src = production_source();
        for banned in [
            ".par_iter()",
            ".into_par_iter()",
            "ThreadPoolBuilder",
            "pool.install",
        ] {
            assert!(
                !src.contains(banned),
                "`{banned}` in the runner would time rows under contention"
            );
        }
    }

    /// Warm-up then a single timed call, per timed call site: two timed loops (propagation and
    /// ephemeris), each of `TIMED_CALLS`, each preceded by its once-per-process warm-up, declared
    /// outside the per-object loop; the OD fit is warmed once per process. Mutation: delete a
    /// warm-up guard or a loop, or move a guard's declaration into the object loop, and a check fails.
    #[test]
    fn a_warm_up_precedes_the_single_timed_call() {
        let src = production_source();
        assert_eq!(src.matches("for _ in 0..TIMED_CALLS").count(), 2);
        assert_eq!(src.matches("prop_warmed = true").count(), 1);
        assert_eq!(src.matches("eph_warmed = true").count(), 1);
        assert_eq!(src.matches("od_warmed.swap(true").count(), 1);
        // Once per process: both flags are declared before the per-object loop starts, never in it.
        let decl_prop = src
            .find("let mut prop_warmed = false;")
            .expect("prop_warmed declared");
        let decl_eph = src
            .find("let mut eph_warmed = false;")
            .expect("eph_warmed declared");
        let per_object = src
            .find("obj_data\n            .iter()\n            .map(|data|")
            .expect("the per-object loop");
        assert!(
            decl_prop < per_object && decl_eph < per_object,
            "a warm-up flag is declared inside the object loop"
        );
        assert_eq!(src.matches("let mut prop_warmed").count(), 1);
        assert_eq!(src.matches("let mut eph_warmed").count(), 1);
        assert!(src.contains("config.check_protocol()?"));
        assert_eq!(TIMED_CALLS, 1);
    }

    /// A failed attempt is timed as well: the OD failure row carries its elapsed time.
    /// Mutation: drop `row.emp_time_ms = Some(ms_fail)` and the count is 0.
    #[test]
    fn a_failed_fit_is_timed() {
        let src = production_source();
        // Both failure paths (a refused fit and an errored one) record the time they cost.
        assert_eq!(src.matches("row.emp_time_ms = Some(ms_fail)").count(), 2);
    }

    #[test]
    fn candidate_rows_cover_every_method_tier_site_and_epoch_of_an_object() {
        // A close-approach object carries the mixture arm; the others do not.
        let cfg = ValidateConfig::default();
        let plain = candidate_rows(&[object("Eros")], &cfg);
        let ca = candidate_rows(&[object("Bennu")], &cfg);
        let tags = |rows: &[RowId]| {
            rows.iter()
                .map(|r| r.propagation_uncertainty.clone())
                .collect::<std::collections::BTreeSet<_>>()
        };
        assert!(!tags(&plain).contains("gaussian_mixture_detection_on"));
        assert!(tags(&ca).contains("gaussian_mixture_detection_on"));
        // Keys are unique, and propagation rows precede ephemeris rows within a method.
        let keys: std::collections::HashSet<String> = ca.iter().map(RowId::key).collect();
        assert_eq!(keys.len(), ca.len());
        let first_method = &ca[0].propagation_uncertainty;
        let block: Vec<&RowId> = ca
            .iter()
            .take_while(|r| &r.propagation_uncertainty == first_method)
            .collect();
        let first_eph = block
            .iter()
            .position(|r| r.test_type == "ephemeris")
            .unwrap();
        assert!(
            block[..first_eph]
                .iter()
                .all(|r| r.test_type == "propagation")
        );
        assert!(
            block[first_eph..]
                .iter()
                .all(|r| r.test_type == "ephemeris")
        );
    }
}
