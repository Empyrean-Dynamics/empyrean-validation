//! empyrean validation runner — CLI channel.
//!
//! A standalone CLI binary that exercises the empyrean public API exactly
//! how a user would invoke it from a shell script: take orbit + target
//! as args, propagate / generate ephemeris / determine an orbit, print
//! the result to stdout, exit.
//!
//! Three modes (selected via `--mode`):
//! - `prop`: Cartesian state propagation. Output: `x y z vx vy vz time_ms`.
//! - `eph`: topocentric ephemeris. Output: `ra_deg dec_deg rho_au lt_d time_ms`.
//! - `od` : orbit determination from an ADES file. Output:
//!   `x y z vx vy vz iterations time_ms`.
//!
//! Unlike the rust / python / c channels (which all run inside a long-
//! lived process with warm caches), this binary is fork-exec'd once
//! per row by drive.py. The reported `time_ms` includes only the
//! relevant API call — not process startup.
//!
//! # Per-method uncertainty axis (prop mode)
//!
//! The plan row's `propagation_uncertainty` method is threaded into the
//! propagation config exactly as the rust channel's `build_uncertainty_axes`
//! does: `--uncertainty-method <tag>` in one-shot mode, or an **optional**
//! 19th token after the 18 `prop` fields in daemon mode. The tag is one of the
//! schema's `uncertainty_modes` spellings (`none`,
//! `first_order`, `second_order`, `auto`,
//! `sigma_point`, `monte_carlo`,
//! `gaussian_mixture`); Monte Carlo carries the suite-wide
//! `MONTE_CARLO_SAMPLE_COUNT` / `MONTE_CARLO_SEED`, and an unrecognized tag is
//! refused by name (`fail unknown_uncertainty_method:<tag>`), never
//! substituted. Every tag but `none` is followed by its seed tokens (the object's
//! own SBDB covariance and the state of the same solution, the row's
//! `input_cov`, in the wire of `empyrean_validation::seed::to_wire`) and attaches
//! that covariance, which is what makes the propagator dispatch to Jet1 / STM
//! integration; a covariance-bearing tag without its seed is refused by name,
//! never run with a made-up covariance. The line ends with an
//! `input_cov_source=` echo of what it ran from (`sbdb:<orbit_id>`, or `none`).
//!
//! When a method is requested the prop output line carries the delivered 0.11
//! products after `time_ms`, as whitespace-free `key=value` tokens:
//! `resolved_method` (the delivered covariance kind's tag, never the request),
//! `cov_kind` (the wire discriminant), `cov_joint_width`, `cov_tri` (the packed
//! lower triangle, comma-separated), `orbit_delivered` / `orbit_status` (off
//! `outcomes[0]`), and the six `mix_*` tallies over the retained mixture
//! components. Absent scalars render `na`. **Without** a method the line stays
//! byte-identical to before (`x y z vx vy vz time_ms`, or `ok …` in daemon
//! mode), so the existing driver and the first-order goldens are unchanged.
//!
//! # Per-method OD fit (od mode)
//!
//! The `od` daemon command takes a method token (`od FORCE EXCLUDE METHOD
//! PATH`): `-` for the legacy untagged fit (first-order + non-grav recovery,
//! the 20-field line, byte-identical to before) or a composite uncertainty tag
//! for a per-method fit, which binds `ODConfig.uncertainty_method` exactly as
//! the distribution CLI's `determine --uncertainty-method` does (commit
//! `9e1b38b` carried the field across every layer). The fit is first-order by
//! construction, so `first_order` / `auto` deliver the fit with its products,
//! `none` delivers covariance-free, and every richer method is refused BY NAME
//! — emitted as a `refused <engine text>` line the driver maps to
//! `orbit_delivered = false`. The one-shot `--mode od --uncertainty-method`
//! path mirrors it.
//!
//! # Per-method ephemeris line (eph mode)
//!
//! The ephemeris LINE carries the same per-method products as the prop line:
//! an **optional** method token after the observer in daemon mode (`eph … OBS
//! METHOD [SEED…]`), or `--uncertainty-method <tag> --input-cov <seed>` in
//! one-shot mode, attaches the SBDB covariance and requests that rung, so the delivered
//! `EphemerisEntry` carries a packed joint. When a method is requested the line
//! appends the 12 product tokens after `… time_ms` — `resolved_method`,
//! `cov_kind`, `cov_joint_width`, `cov_tri`, `orbit_delivered` / `orbit_status`
//! (off `outcomes[0]`), and the six `mix_*` tallies off the entry's
//! PRE-RETENTION `mixture_tally` (absent → `na`, never a fabricated zero), all
//! read off the entry's own `joint` exactly as the prop line reads them off the
//! propagated state. **Without** a method the line stays byte-identical to
//! before (`ra_deg dec_deg rho_au lt_d time_ms`), so the first-order goldens are
//! unchanged.
//!
//! # Perturber exclusions and declined orbits (daemon prop / eph)
//!
//! Every daemon `prop` / `eph` line carries the row's `excluded_perturbers_naif`
//! as an EXCL token (`-` for none, else comma-separated NAIF ids) after the 18
//! fields (`prop`) or the observer (`eph`), ahead of the optional method token,
//! and the binary binds it to the propagation config exactly as the core
//! channel does. A call that returns no state / entry is the engine declining
//! the orbit: the line is `refused failed:<variant> <engine text>`, read off the
//! per-orbit outcome, never an `ok` line built from unfilled values.
//!
//! # Ephemeris file (eph mode, `--out`)
//!
//! `--mode eph --out <path>` writes the generated ephemeris as a 28-column CSV
//! through the engine's own `write_ephemeris_csv`, carrying each row's
//! `cov_kind` and the six `mix_*` tallies (the 0.11 ephemeris-file columns).
//! The covariance is attached and the `--uncertainty-method` rung requested so
//! each row carries a real delivered kind; the cli driver's file reader
//! (`drive._read_ephemeris_csv`) round-trips those columns.

use clap::{Parser, ValueEnum};
use std::time::Instant;

use empyrean::propagate::{ComponentStatus, MixtureComponent};
use empyrean::{
    Context, CoordinateState, CovarianceKind, EphemerisConfig, EphemerisEntry, Epoch,
    ForceModelTier, Frame, ODConfig, Orbit, OrbitOutcome, Origin, PropagationConfig,
    Representation, SolveForParams, UncertaintyMethod,
};
use empyrean_validation::schema::orbit_status;
use empyrean_validation::schema::uncertainty_modes as um;

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum Mode {
    /// Cartesian propagation.
    Prop,
    /// Topocentric ephemeris.
    Eph,
    /// Orbit determination from an ADES file.
    Od,
}

#[derive(Parser, Debug)]
#[command(
    name = "empyrean-cli-runner",
    about = "Single-row prop / ephemeris / OD via the empyrean CLI distribution channel."
)]
struct Cli {
    /// Daemon mode: load context once, then read one row per stdin line
    /// (mirrors the C runner's protocol). Prints `ready` on stderr after
    /// context init; for each input line writes `ok ...` or `fail ...`
    /// to stdout. Use this from the validation driver to amortize
    /// `Context::from_data_dir` across thousands of rows.
    #[arg(long, default_value_t = false)]
    daemon: bool,

    /// Operation. Determines which other args are required.
    #[arg(long, value_enum, default_value_t = Mode::Prop)]
    mode: Mode,

    // ── prop / eph: IC ────────────────────────────────────────
    /// Initial-condition epoch (MJD TDB). prop / eph.
    #[arg(long, required_if_eq_any([("mode", "prop"), ("mode", "eph")]))]
    epoch: Option<f64>,
    /// IC Cartesian position (AU, ICRF, SSB-centered): "x,y,z". prop / eph.
    #[arg(long, value_parser = parse_triple)]
    pos: Option<[f64; 3]>,
    /// IC Cartesian velocity (AU/day, ICRF, SSB-centered): "vx,vy,vz". prop / eph.
    #[arg(long, value_parser = parse_triple)]
    vel: Option<[f64; 3]>,
    /// Marsden A1 (radial), AU/day². Default 0.
    #[arg(long, default_value_t = 0.0)]
    a1: f64,
    /// Marsden A2 (transverse).
    #[arg(long, default_value_t = 0.0)]
    a2: f64,
    /// Marsden A3 (normal).
    #[arg(long, default_value_t = 0.0)]
    a3: f64,
    /// g(r) parameters: "alpha,r0,m,n,k". All-zeros → inverse_square.
    #[arg(long, value_parser = parse_quintuple, default_value = "0,0,0,0,0")]
    g: [f64; 5],
    /// Per-method uncertainty axis (prop mode): a `propagation_uncertainty`
    /// plan tag — `none`, `first_order`,
    /// `second_order`, `auto`, `sigma_point`,
    /// `monte_carlo`, or `gaussian_mixture`. When set,
    /// the named rung is requested (every tag but `none` also needs `--input-cov`) (MonteCarlo at the suite-wide N and seed),
    /// and the delivered 0.11 per-method products are appended to the prop
    /// output line. An unrecognized tag is refused by name — never silently
    /// substituted. Omitted → the covariance-free first-order path, with the
    /// output byte-identical to before.
    #[arg(long)]
    uncertainty_method: Option<String>,
    /// The seed a covariance-bearing `--uncertainty-method` starts from: the
    /// object's own SBDB covariance and the state of the same solution, as one
    /// quoted string in the daemon wire (`ORBIT_ID EPOCH Q E I NODE PERI TP
    /// PRESENT WIDTH SRP TRI`, `empyrean_validation::seed::to_wire`). Required
    /// for every method but `none`; there is no default and no fallback.
    #[arg(long)]
    input_cov: Option<String>,
    /// The plan row's `excluded_perturbers_naif` (prop / eph): NAIF ids,
    /// comma-separated, removed from the force model exactly as the core
    /// channel removes them (the daemon lines' EXCL token). Omitted → none.
    #[arg(long, value_delimiter = ',')]
    excluded_perturbers: Vec<i32>,

    // ── shared ────────────────────────────────────────────────
    /// Force-model tier: 0=Approximate, 1=Basic, 2=Standard.
    #[arg(long, default_value_t = 2)]
    force_model: i32,
    /// Target epoch (MJD TDB). prop / eph (output epoch for OD via output_epoch=Epoch).
    #[arg(long)]
    target: Option<f64>,
    /// Empyrean data directory. Default: ~/.empyrean/data/.
    #[arg(long)]
    data_dir: Option<std::path::PathBuf>,

    // ── eph only ──────────────────────────────────────────────
    /// MPC observer code (eph mode only).
    #[arg(long, required_if_eq("mode", "eph"))]
    observer: Option<String>,
    /// When set (eph mode), write the generated ephemeris to this path as a
    /// 28-column CSV (the engine's own `write_ephemeris_csv`, carrying
    /// `cov_kind` and the six `mix_*` tallies) instead of printing the one-line
    /// summary. The covariance is attached and the `--uncertainty-method` rung
    /// requested so the file carries a real per-row kind for the driver's file
    /// reader to round-trip.
    #[arg(long)]
    out: Option<std::path::PathBuf>,

    // ── od only ───────────────────────────────────────────────
    /// ADES PSV file (od mode only).
    #[arg(long, required_if_eq("mode", "od"))]
    ades: Option<std::path::PathBuf>,
    /// Maximum DC iterations (od mode).
    #[arg(long, default_value_t = 20)]
    max_iterations: u32,
}

fn parse_triple(s: &str) -> Result<[f64; 3], String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 3 {
        return Err(format!(
            "expected 3 comma-separated floats, got {}",
            parts.len()
        ));
    }
    let v: Result<Vec<f64>, _> = parts.iter().map(|p| p.parse::<f64>()).collect();
    let v = v.map_err(|e| e.to_string())?;
    Ok([v[0], v[1], v[2]])
}

fn parse_quintuple(s: &str) -> Result<[f64; 5], String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 5 {
        return Err(format!(
            "expected 5 comma-separated floats, got {}",
            parts.len()
        ));
    }
    let v: Result<Vec<f64>, _> = parts.iter().map(|p| p.parse::<f64>()).collect();
    let v = v.map_err(|e| e.to_string())?;
    Ok([v[0], v[1], v[2], v[3], v[4]])
}

// ── Per-method uncertainty axis ─────────────────────────────────────
//
// The cli channel threads the plan row's `propagation_uncertainty` method
// into the propagation config exactly as the rust channel's
// `build_uncertainty_axes` does, reads the delivered 0.11 products off the
// wrapper (never recomputed), and emits them beside the state so the driver
// can carry them into the schema's per-method fields. The method tags, the
// Monte-Carlo sample count and seed, and the wire covariance-kind values all
// come from `empyrean_validation::schema` so this channel requests the same
// surfaces and records the same strings the rust and core channels do.

/// Map a plan `propagation_uncertainty` composite tag to
/// `(attach, method)`.
///
/// The engine method is the tag's method **prefix** ([`um::method_of`]) — the
/// detection/timing arm is irrelevant to which rung the engine runs, so the
/// cli channel keys the rung on the prefix alone. `none` is the covariance-free
/// path — first order, no covariance attached. Every other method attaches the
/// object's own SBDB covariance (the row's seed) and runs its named rung. `monte_carlo` carries the
/// suite-wide sample count and seed from the schema — never the engine's
/// per-call convenience seed — so a seeded Monte-Carlo row is a cross-channel
/// bit check. A tag outside the vocabulary yields `None` so the caller refuses
/// it by name rather than silently substituting a method (the
/// no-silent-substitution invariant).
fn method_for_tag(tag: &str) -> Option<(bool, UncertaintyMethod)> {
    let m = match um::method_of(tag)? {
        um::NONE => (false, UncertaintyMethod::FirstOrder),
        um::FIRST_ORDER => (true, UncertaintyMethod::FirstOrder),
        um::SECOND_ORDER => (true, UncertaintyMethod::SecondOrder),
        um::AUTO => (true, UncertaintyMethod::auto()),
        um::SIGMA_POINT => (true, UncertaintyMethod::sigma_point()),
        um::MONTE_CARLO => (
            true,
            UncertaintyMethod::MonteCarlo {
                n_samples: um::MONTE_CARLO_SAMPLE_COUNT as usize,
                seed: Some(um::MONTE_CARLO_SEED),
            },
        ),
        um::GAUSSIAN_MIXTURE => (true, UncertaintyMethod::gaussian_mixture()),
        _ => return None,
    };
    Some(m)
}

/// The C-ABI wire discriminant for a delivered covariance kind — the `cov_kind`
/// the schema carries (linear 0, second-order 1, mixture 3, monte-carlo 4,
/// sigma-point 5). Mirrors the rust channel's `cov_kind_wire` and the core
/// channel's `kind.wire_discriminant()`; pinned by the unit test so the
/// restated map cannot drift from the `EMPYREAN_COVARIANCE_KIND_*` tags.
fn cov_kind_wire(kind: CovarianceKind) -> u8 {
    match kind {
        CovarianceKind::Linear => 0,
        CovarianceKind::SecondOrder => 1,
        CovarianceKind::Mixture => 3,
        CovarianceKind::MonteCarlo => 4,
        CovarianceKind::SigmaPoint => 5,
    }
}

/// The `resolved_method` tag a propagation row reports: the tag of the
/// covariance **kind the engine delivered**, never the request — so a silent
/// substitution under an explicit method is caught by the cross-channel
/// compare. Mirrors the rust channel's `resolved_method_for`.
fn resolved_method_tag(kind: CovarianceKind) -> &'static str {
    match kind {
        CovarianceKind::Linear => um::FIRST_ORDER,
        CovarianceKind::SecondOrder => um::SECOND_ORDER,
        CovarianceKind::Mixture => um::GAUSSIAN_MIXTURE,
        CovarianceKind::MonteCarlo => um::MONTE_CARLO,
        CovarianceKind::SigmaPoint => um::SIGMA_POINT,
    }
}

/// Name an `EMPYREAN_PROPAGATE_FAILURE_*` classification code. Mirrors the rust
/// channel's `propagate_failure_variant`; an unrecognized code falls back to
/// the engine's own message so no failure is ever a bare number.
fn propagate_failure_variant(code: i32, message: &str) -> String {
    match code {
        1 => "integration".to_string(),
        2 => "kepler_dt_backprop".to_string(),
        3 => "transform".to_string(),
        4 => "covariance_input".to_string(),
        5 => "sigma_point".to_string(),
        6 => "sampled_parameter".to_string(),
        7 => "ensemble_member".to_string(),
        8 => "output_assembly".to_string(),
        99 => "other".to_string(),
        other => format!("code_{other}({message})"),
    }
}

/// Per-orbit delivery outcome read off `outcomes[0]` — the sole delivery
/// discriminator, never a row count. Mirrors the rust channel's
/// `orbit_outcome_channel`. Returns `(orbit_delivered, orbit_status)`.
fn outcome_channel(outcome: &OrbitOutcome, withheld: Option<&str>) -> (bool, String) {
    match outcome {
        OrbitOutcome::Delivered { .. } => match withheld {
            Some(reason) => (true, format!("cov_withheld:{reason}")),
            None => (true, orbit_status::DELIVERED.to_string()),
        },
        OrbitOutcome::Failed { code, message } => (
            false,
            format!("failed:{}", propagate_failure_variant(*code, message)),
        ),
    }
}

/// The six Gaussian-mixture tallies over the engine's RETAINED mixture
/// components (one entry per surviving sub-Gaussian), tallied by
/// `ComponentStatus`. Mirrors the rust channel's `populate_mixture_tallies`;
/// an empty component set yields `None` — never a fabricated zero — so an
/// unsplit (second-order-delivered) row carries no mixture tally. The counts
/// are over retained components (the wrapper surface), matching the rust
/// channel; the core channel reads villeneuve's pre-retention tallies, so a
/// cross-channel difference is a surface difference, not physics.
struct MixTallies {
    total: u32,
    weight: f64,
    // Per-field optional: the retained-component tally (prop) always fills them
    // (a count is 0 or more), but the ephemeris entry's pre-retention
    // `mixture_tally` carries each count as absent-or-present, so an absent
    // count surfaces as `na` rather than a fabricated zero.
    failed: Option<u32>,
    unresolved: Option<u32>,
    curvature: Option<u32>,
    sky: Option<u32>,
}

fn mixture_tallies(components: &[MixtureComponent]) -> Option<MixTallies> {
    if components.is_empty() {
        return None;
    }
    let (mut failed, mut unresolved, mut curvature, mut sky) = (0u32, 0u32, 0u32, 0u32);
    let mut weight = 0.0;
    for c in components {
        weight += c.weight;
        match c.status {
            ComponentStatus::Resolved => {}
            ComponentStatus::CurvatureRefused { .. } => curvature += 1,
            ComponentStatus::Unresolved => unresolved += 1,
            ComponentStatus::Failed => failed += 1,
            ComponentStatus::SkyLinearizationRefused { .. } => sky += 1,
        }
    }
    Some(MixTallies {
        total: components.len() as u32,
        weight,
        failed: Some(failed),
        unresolved: Some(unresolved),
        curvature: Some(curvature),
        sky: Some(sky),
    })
}

/// The 0.11 per-method products carried on a propagation row, extracted from
/// the wrapper's delivered result (never recomputed). All fields are `None`
/// when the engine delivered no covariance (`none`), except the outcome
/// channel which is always read off `outcomes[0]`.
struct Products {
    resolved_method: Option<&'static str>,
    cov_kind: Option<u8>,
    cov_joint_width: Option<u32>,
    cov_tri: Option<Vec<f64>>,
    orbit_delivered: bool,
    orbit_status: String,
    mix: Option<MixTallies>,
}

impl Products {
    /// Read the per-method products off a delivered propagation result.
    ///
    /// The delivered covariance IS the per-state packed joint, read for every
    /// kind, the SAMPLING kinds (SigmaPoint / MonteCarlo) included: their
    /// sample covariance lives on the propagated state and is not reachable
    /// through the sensitivity-chain point accessor (`covariance_at_cartesian`
    /// errors for a sampled kind), which is what marked those rows
    /// `cov_withheld` before. Mirrors the rust channel's `read_prop_products`.
    /// `expected_cov` is true when the method attached a covariance, so a
    /// delivered state with no joint reads the vocabulary's
    /// `cov_withheld:covariance_absent` rather than silently dropping it.
    fn from_result(result: &empyrean::PropagationResult, expected_cov: bool) -> Self {
        let mut resolved_method = None;
        let mut cov_kind = None;
        let mut cov_joint_width = None;
        let mut cov_tri = None;
        let mut withheld: Option<String> = None;
        match result.states.first().and_then(|s| s.joint.as_ref()) {
            Some(joint) => {
                resolved_method = Some(resolved_method_tag(joint.kind));
                cov_kind = Some(cov_kind_wire(joint.kind));
                cov_joint_width = Some(joint.width as u32);
                cov_tri = Some(joint.tri.clone());
            }
            None => {
                if expected_cov {
                    withheld = Some(orbit_status::COVARIANCE_ABSENT.to_string());
                }
            }
        }
        let (orbit_delivered, orbit_status) = match result.outcomes.first() {
            Some(oc) => outcome_channel(oc, withheld.as_deref()),
            None => (false, "no_outcome".to_string()),
        };
        let mix = result.mixtures.first().and_then(|chain| {
            let comps: Vec<MixtureComponent> = chain.components.iter().flatten().cloned().collect();
            mixture_tallies(&comps)
        });
        Products {
            resolved_method,
            cov_kind,
            cov_joint_width,
            cov_tri,
            orbit_delivered,
            orbit_status,
            mix,
        }
    }

    /// Render the products as whitespace-free `key=value` tokens appended to a
    /// prop output line. Absent scalars render as `na`; the packed triangle is
    /// a comma-separated list of `{:.18e}` doubles (empty list when absent).
    /// Every value is a single token so the whole line stays positionally
    /// splittable by the driver. The schema fields each token feeds:
    /// `resolved_method`, `cov_kind`, `cov_joint_width`, `cov_tri`,
    /// `orbit_delivered`, `orbit_status`, and the six `mix_*`.
    fn render(&self) -> String {
        let na = || "na".to_string();
        let tri = match &self.cov_tri {
            Some(v) => v
                .iter()
                .map(|x| format!("{x:.18e}"))
                .collect::<Vec<_>>()
                .join(","),
            None => na(),
        };
        // The status can carry the engine's free-form withheld/failure text,
        // which may contain spaces; collapse any whitespace to `_` so the
        // token stays single.
        let status: String = self
            .orbit_status
            .split_whitespace()
            .collect::<Vec<_>>()
            .join("_");
        let count = |v: Option<u32>| v.map(|x| x.to_string()).unwrap_or_else(na);
        let (mt, mw, mf, mu, mc, ms) = match &self.mix {
            Some(m) => (
                m.total.to_string(),
                format!("{:.18e}", m.weight),
                count(m.failed),
                count(m.unresolved),
                count(m.curvature),
                count(m.sky),
            ),
            None => (na(), na(), na(), na(), na(), na()),
        };
        format!(
            "resolved_method={} cov_kind={} cov_joint_width={} orbit_delivered={} \
             orbit_status={} mix_n_components_total={} mix_weight_delivered={} \
             mix_n_failed={} mix_n_unresolved={} mix_n_curvature_refused={} \
             mix_n_sky_linearization_refused={} cov_tri={}",
            self.resolved_method.unwrap_or("na"),
            self.cov_kind.map(|k| k.to_string()).unwrap_or_else(na),
            self.cov_joint_width
                .map(|w| w.to_string())
                .unwrap_or_else(na),
            if self.orbit_delivered { 1 } else { 0 },
            status,
            mt,
            mw,
            mf,
            mu,
            mc,
            ms,
            tri,
        )
    }

    /// Read the per-method products off a delivered OD fit. The fit is
    /// first-order by construction, so `resolved_method` is the delivered kind
    /// (the linear kind) and the joint is the fitted packed joint. `attach` is
    /// false only for the covariance-free `none` view, which publishes the fit
    /// without its joint (mirroring a `none` propagation row). An OD fit is
    /// never a mixture, so the `mix_*` tallies are always absent.
    fn from_od(dr: &empyrean::DetermineResult, attach: bool) -> Self {
        let mut resolved_method = None;
        let mut cov_kind = None;
        let mut cov_joint_width = None;
        let mut cov_tri = None;
        if attach {
            resolved_method = Some(resolved_method_tag(dr.resolved_method));
            if let Some(joint) = dr.state().joint {
                cov_kind = Some(cov_kind_wire(joint.kind));
                cov_joint_width = Some(joint.width as u32);
                cov_tri = Some(joint.tri.clone());
            }
        }
        Products {
            resolved_method,
            cov_kind,
            cov_joint_width,
            cov_tri,
            orbit_delivered: true,
            orbit_status: orbit_status::DELIVERED.to_string(),
            mix: None,
        }
    }

    /// Read the per-method products off a delivered ephemeris ENTRY — the twin
    /// of [`Products::from_result`] for the ephemeris seam. The row's sky
    /// covariance is delivered as one packed joint (`entry.joint`, the per-row
    /// covariance home beside the bare 6×6), so `resolved_method` / `cov_kind` /
    /// `cov_joint_width` / `cov_tri` read off it — keyed on the joint, never on
    /// `entry.cov_kind` (whose `Linear` default on a covariance-free row names no
    /// delivery). The six mix tallies are the engine's PRE-RETENTION
    /// `entry.mixture_tally`, present only on a row it derived as a mixture;
    /// absent → `na`, never a fabricated zero. A delivered entry reads
    /// `delivered` whether or not it carries a joint: the ephemeris seam has no
    /// withheld-covariance channel (the rust reference's rule, and the python
    /// channel's), so a covariance-free delivered row is told apart by its
    /// absent kind / joint, not by a status spelling.
    fn from_ephemeris(entry: &EphemerisEntry, outcome: Option<&OrbitOutcome>) -> Self {
        let mut resolved_method = None;
        let mut cov_kind = None;
        let mut cov_joint_width = None;
        let mut cov_tri = None;
        if let Some(j) = entry.joint.as_ref() {
            resolved_method = Some(resolved_method_tag(j.kind));
            cov_kind = Some(cov_kind_wire(j.kind));
            cov_joint_width = Some(j.width as u32);
            cov_tri = Some(j.tri.clone());
        }
        let (orbit_delivered, orbit_status) = match outcome {
            Some(oc) => outcome_channel(oc, None),
            None => (false, "no_outcome".to_string()),
        };
        let mix = entry.mixture_tally.as_ref().map(|t| MixTallies {
            total: t.n_components_total,
            weight: t.weight_delivered,
            failed: t.n_failed,
            unresolved: t.n_unresolved,
            curvature: t.n_curvature_refused,
            sky: t.n_sky_linearization_refused,
        });
        Products {
            resolved_method,
            cov_kind,
            cov_joint_width,
            cov_tri,
            orbit_delivered,
            orbit_status,
            mix,
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    let ctx = Context::from_data_dir(cli.data_dir.as_deref())?;

    if cli.daemon {
        return run_daemon(&ctx);
    }

    let force = match cli.force_model {
        0 => ForceModelTier::Approximate,
        1 => ForceModelTier::Basic,
        _ => ForceModelTier::Standard,
    };

    match cli.mode {
        Mode::Prop => run_prop(&ctx, &cli, force),
        Mode::Eph => run_eph(&ctx, &cli, force),
        Mode::Od => run_od(&ctx, &cli, force),
    }
}

/// Tier int → enum used by the stdin protocol.
fn tier_from_int(force_model: i32) -> ForceModelTier {
    match force_model {
        0 => ForceModelTier::Approximate,
        1 => ForceModelTier::Basic,
        _ => ForceModelTier::Standard,
    }
}

/// Daemon mode: read one row per stdin line, dispatch by leading mode
/// keyword (`prop` / `eph` / `od`), write a single `ok …` or `fail …`
/// line per row. Mirrors the C runner's protocol exactly so the
/// validation driver can swap binaries without touching its row
/// handling. Context is loaded once and reused; warmup happens on the
/// first prop row.
fn run_daemon(ctx: &Context) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::{BufRead, Write};

    eprintln!("ready");
    let mut warmed_up = false;
    let mut eph_warmed_up = false;
    // Timing repetitions for the NEXT prop / eph line only, set by a `reps N`
    // line (no reply): the heavy row's three timing repetitions run on three
    // legs, one each. None = the default, one timed call.
    let mut pending_reps: Option<usize> = None;
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (mode_word, rest) = match trimmed.split_once(char::is_whitespace) {
            Some((m, r)) => (m, r.trim_start()),
            None => (trimmed, ""),
        };
        match mode_word {
            "reps" => match rest.parse::<usize>() {
                Ok(n) if n >= 1 => pending_reps = Some(n),
                _ => writeln!(stdout, "fail reps_invalid_{rest}")?,
            },
            "prop" => match daemon_prop(
                ctx,
                rest,
                &mut warmed_up,
                take_reps(&mut pending_reps, "prop"),
            ) {
                Ok(out) => writeln!(stdout, "{out}")?,
                Err(e) => writeln!(stdout, "fail {e}")?,
            },
            "eph" => match daemon_eph(
                ctx,
                rest,
                &mut eph_warmed_up,
                take_reps(&mut pending_reps, "eph"),
            ) {
                Ok(out) => writeln!(stdout, "{out}")?,
                Err(e) => writeln!(stdout, "fail {e}")?,
            },
            "od" => match daemon_od(ctx, rest) {
                Ok(out) => writeln!(stdout, "{out}")?,
                Err(e) => writeln!(stdout, "fail {e}")?,
            },
            other => writeln!(stdout, "fail unknown_mode_{other}")?,
        }
        stdout.flush()?;
    }
    Ok(())
}

/// The timing repetitions the next prop / eph line runs: the pending `reps N`
/// count (consumed), else the default, one timed call. With
/// `EMPYREAN_RUNNER_ECHO_REPS` set in the environment the applied count is
/// reported on stderr, which is how the tests see it.
fn take_reps(pending: &mut Option<usize>, what: &str) -> usize {
    let n = pending.take().unwrap_or(DEFAULT_TIMING_RUNS);
    if std::env::var_os("EMPYREAN_RUNNER_ECHO_REPS").is_some() {
        eprintln!("reps applied: {what} {n}");
    }
    n
}

/// Timed calls per row: one, the suite's timing protocol (a warm-up, then every
/// call timed once).
const DEFAULT_TIMING_RUNS: usize = 1;

/// Parse the EXCL token of a prop / eph daemon line: `-` (no exclusion) or the
/// plan row's `excluded_perturbers_naif` as comma-separated NAIF ids, mapped to
/// the origins the propagation config excludes, exactly as the core channel
/// applies the row's exclusions. On a self-perturber row this keeps the body
/// out of its own force model; without it the engine serves the body's SPK
/// instead of integrating, a different request than the reference's.
fn parse_excluded(tok: &str) -> Result<Vec<Origin>, String> {
    if tok == "-" {
        return Ok(Vec::new());
    }
    let ids = tok
        .split(',')
        .map(|s| {
            s.parse::<i32>()
                .map_err(|_| format!("bad_excluded_perturbers:{tok}"))
        })
        .collect::<Result<Vec<i32>, String>>()?;
    naif_origins(&ids)
}

/// The origins NAIF ids name, for a propagation config's
/// `excluded_perturbers`; an id with no origin is refused by name.
fn naif_origins(ids: &[i32]) -> Result<Vec<Origin>, String> {
    ids.iter()
        .map(|&naif| Origin::from_naif_id(naif).ok_or_else(|| format!("unknown_naif_{naif}")))
        .collect()
}

/// The one-shot `--mode prop` propagation config: the same fields the daemon
/// line binds, the row's exclusions included, so this path cannot drop a
/// config field the daemon carries.
fn one_shot_prop_config(
    cli: &Cli,
    force: ForceModelTier,
    method: UncertaintyMethod,
) -> Result<PropagationConfig, String> {
    Ok(PropagationConfig {
        force_model: force,
        excluded_perturbers: naif_origins(&cli.excluded_perturbers)?,
        uncertainty_method: method,
        frame: Frame::ICRF,
        // Per-row fork-exec runner: only one orbit per invocation, so
        // a Rayon pool buys nothing and burns thread budget when the
        // driver runs many of these in parallel (the default
        // `num_threads: None` would request all cores per process and
        // hit ulimit -u very quickly).
        num_threads: std::num::NonZeroUsize::new(1),
        ..PropagationConfig::default()
    })
}

/// The one-shot `--mode eph` ephemeris config (line and `--out` file), with
/// the row's exclusions on the embedded propagation config.
fn one_shot_eph_config(
    cli: &Cli,
    force: ForceModelTier,
    method: UncertaintyMethod,
) -> Result<EphemerisConfig, String> {
    let mut cfg = EphemerisConfig::with_force_model(force);
    // Per-row fork-exec runner — pin to 1 thread (see one_shot_prop_config).
    cfg.propagation.num_threads = std::num::NonZeroUsize::new(1);
    cfg.propagation.uncertainty_method = method;
    cfg.propagation.excluded_perturbers = naif_origins(&cli.excluded_perturbers)?;
    Ok(cfg)
}

/// The line for an orbit the engine declined: a call that returned no state /
/// entry carries a FAILED per-orbit outcome, written as `refused
/// failed:<variant> <engine text>` (the status token is the schema's
/// `failed:<variant>`; the engine's text is the rest of the line). `None` when
/// the outcome is not a failure, which the caller reports as a failure of its
/// own: never an `ok` line built from unfilled values.
fn refusal_line(outcome: Option<&OrbitOutcome>) -> Option<String> {
    match outcome {
        Some(OrbitOutcome::Failed { code, message }) => Some(format!(
            "refused failed:{} {}",
            propagate_failure_variant(*code, message)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join("_"),
            message.replace(['\n', '\r'], " "),
        )),
        _ => None,
    }
}

/// The orbit of a daemon line, from the line's Cartesian IC when no covariance
/// is attached, or from the object's SBDB covariance seed (state at the
/// covariance's epoch, cometary, with its packed joint) when a covariance-bearing
/// method was requested. The line's non-gravitational model rides either way.
/// Returns the orbit and the `input_cov_source` it actually runs from.
#[allow(clippy::too_many_arguments)]
fn line_orbit(
    epoch_mjd: f64,
    pos: [f64; 3],
    vel: [f64; 3],
    ng: [f64; 3],
    g: [f64; 5],
    non_grav_dt: f64,
    seed: Option<&empyrean_validation::schema::InputCovariance>,
) -> (Orbit, String) {
    let (orbit, source) = match seed {
        Some(seed) => (
            empyrean_validation::seed::engine_orbit(seed),
            empyrean_validation::schema::input_cov_source::sbdb(&seed.orbit_id),
        ),
        None => (
            Orbit::new(CoordinateState {
                epoch: Epoch::from_mjd_tdb(epoch_mjd),
                elements: [pos[0], pos[1], pos[2], vel[0], vel[1], vel[2]],
                covariance: None,
                representation: Representation::Cartesian,
                frame: Frame::ICRF,
                origin: Origin::SSB,
            }),
            empyrean_validation::schema::input_cov_source::NONE.to_string(),
        ),
    };
    let mut orbit = orbit.with_nongrav(ng[0], ng[1], ng[2]);
    // Exactly the line's values, no guard: the g(r) constants always, and DT
    // whenever the line carries one (NaN is the wire's "absent").
    orbit = orbit.with_g_function(g[0], g[1], g[2], g[3], g[4]);
    if non_grav_dt.is_finite() {
        orbit = orbit.with_non_grav_dt(Some(non_grav_dt));
    }
    (orbit, source)
}

/// What a daemon `prop` line parses to.
struct PropLine {
    orbit: Orbit,
    force: ForceModelTier,
    target: Epoch,
    method: Option<(bool, UncertaintyMethod)>,
    excluded: Vec<Origin>,
    /// The `input_cov_source` the line runs from.
    source: String,
}

fn parse_prop_args(rest: &str) -> Result<PropLine, String> {
    // Layout (matches runner.c handle_prop): epoch x y z vx vy vz
    // a1 a2 a3 g0 g1 g2 g3 g4 force_model target non_grav_dt  (18 fields),
    // then the EXCL token (always sent; `-` for none), then an OPTIONAL
    // `propagation_uncertainty` method tag. Without a tag the run is
    // covariance-free first order; a tag requests that method, and every tag but
    // `none` is followed by the seed tokens (the object's own SBDB covariance and
    // the state of the same solution, `empyrean_validation::seed::to_wire`); an
    // unrecognized tag, or a covariance-bearing tag without its seed, is refused
    // by name.
    let mut tokens = rest.split_whitespace();
    let mut f: Vec<f64> = Vec::with_capacity(18);
    for _ in 0..18 {
        match tokens.next() {
            Some(t) => f.push(t.parse::<f64>().map_err(|e| e.to_string())?),
            None => return Err(format!("prop_parse_{}_fields", f.len())),
        }
    }
    let excluded = parse_excluded(
        tokens
            .next()
            .ok_or_else(|| "prop_parse_missing_excluded".to_string())?,
    )?;
    let method = match tokens.next() {
        Some(tag) => {
            Some(method_for_tag(tag).ok_or_else(|| format!("unknown_uncertainty_method:{tag}"))?)
        }
        None => None,
    };
    let attach_cov = method.as_ref().map(|(a, _)| *a).unwrap_or(false);
    let seed = if attach_cov {
        Some(empyrean_validation::seed::from_wire(&mut tokens)?)
    } else {
        None
    };
    // Any further token is a malformed line — fail loudly, never ignore.
    if tokens.next().is_some() {
        return Err("prop_parse_extra_fields".to_string());
    }

    let (orbit, source) = line_orbit(
        f[0],
        [f[1], f[2], f[3]],
        [f[4], f[5], f[6]],
        [f[7], f[8], f[9]],
        [f[10], f[11], f[12], f[13], f[14]],
        f[17],
        seed.as_ref(),
    );
    Ok(PropLine {
        orbit,
        force: tier_from_int(f[15] as i32),
        target: Epoch::from_mjd_tdb(f[16]),
        method,
        excluded,
        source,
    })
}

fn daemon_prop(
    ctx: &Context,
    rest: &str,
    warmed_up: &mut bool,
    n_reps: usize,
) -> Result<String, String> {
    let PropLine {
        orbit,
        force,
        target,
        method,
        excluded,
        source,
    } = parse_prop_args(rest)?;
    let (attach_cov, umethod) = match &method {
        Some((a, m)) => (*a, m.clone()),
        None => (false, UncertaintyMethod::FirstOrder),
    };
    let cfg = PropagationConfig {
        force_model: force,
        // The row's perturber exclusions, exactly as the core channel
        // applies them.
        excluded_perturbers: excluded,
        uncertainty_method: umethod,
        frame: Frame::ICRF,
        // Daemon mode also single-threaded: each call is one orbit, so
        // a Rayon pool buys nothing and avoids contention if multiple
        // daemons are run side-by-side.
        num_threads: std::num::NonZeroUsize::new(1),
        ..PropagationConfig::default()
    };

    if !*warmed_up {
        for _ in 0..5 {
            let _ = ctx.propagate(std::slice::from_ref(&orbit), &[target], &cfg);
        }
        *warmed_up = true;
        eprintln!("warmup done");
    }

    let mut best_ms = f64::INFINITY;
    let mut last_pos = [0.0f64; 3];
    let mut last_vel = [0.0f64; 3];
    let mut last_result: Option<empyrean::PropagationResult> = None;
    for _ in 0..n_reps {
        let t0 = Instant::now();
        let result = ctx
            .propagate(std::slice::from_ref(&orbit), &[target], &cfg)
            .map_err(|e| e.to_string())?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(s) = result.states.first() {
            last_pos = s.position;
            last_vel = s.velocity;
        }
        if ms < best_ms {
            best_ms = ms;
        }
        last_result = Some(result);
    }
    // A propagate that returned no state declined the orbit; its per-orbit
    // outcome carries why. Never an `ok` line built from the zero initialisers.
    if let Some(r) = last_result.as_ref()
        && r.states.is_empty()
    {
        return refusal_line(r.outcomes.first()).ok_or_else(|| {
            "propagate returned no state and no failed per-orbit outcome".to_string()
        });
    }
    // No method → byte-identical to before. A method → append the delivered
    // per-method products so the driver can carry them into the schema's
    // per-method fields.
    match method {
        None => Ok(format!(
            "ok {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.6}",
            last_pos[0], last_pos[1], last_pos[2], last_vel[0], last_vel[1], last_vel[2], best_ms,
        )),
        Some(_) => {
            let products = last_result
                .as_ref()
                .map(|r| Products::from_result(r, attach_cov).render())
                .unwrap_or_default();
            Ok(format!(
                "ok {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.6} {} input_cov_source={}",
                last_pos[0],
                last_pos[1],
                last_pos[2],
                last_vel[0],
                last_vel[1],
                last_vel[2],
                best_ms,
                products,
                source,
            ))
        }
    }
}

fn daemon_eph(
    ctx: &Context,
    rest: &str,
    warmed_up: &mut bool,
    n_reps: usize,
) -> Result<String, String> {
    // Same as prop (18 fields) plus a trailing observer code.
    let mut tokens = rest.split_whitespace();
    let mut floats = Vec::with_capacity(18);
    for _ in 0..18 {
        let t = tokens
            .next()
            .ok_or_else(|| format!("eph_parse_{}_fields", floats.len()))?;
        floats.push(t.parse::<f64>().map_err(|e| e.to_string())?);
    }
    let obs_code = tokens
        .next()
        .ok_or_else(|| "eph_parse_missing_observer".to_string())?;
    // The EXCL token after the observer (always sent; `-` for none), bound to
    // the embedded propagation config like the prop line's.
    let excluded = parse_excluded(
        tokens
            .next()
            .ok_or_else(|| "eph_parse_missing_excluded".to_string())?,
    )?;
    // Optional method token after EXCL (exactly like `parse_prop_args`):
    // a composite uncertainty tag → request that rung; every tag but `none` is
    // followed by the seed tokens (the object's own SBDB covariance), which
    // attach so the entry carries a delivered joint; absent → the
    // covariance-free line, byte-identical to before.
    let method = match tokens.next() {
        Some(tag) => {
            Some(method_for_tag(tag).ok_or_else(|| format!("unknown_uncertainty_method:{tag}"))?)
        }
        None => None,
    };
    let attach_cov = method.as_ref().map(|(a, _)| *a).unwrap_or(false);
    let seed = if attach_cov {
        Some(empyrean_validation::seed::from_wire(&mut tokens)?)
    } else {
        None
    };
    if tokens.next().is_some() {
        return Err("eph_parse_extra_fields".to_string());
    }
    let (_, umethod) = match &method {
        Some((a, m)) => (*a, m.clone()),
        None => (false, UncertaintyMethod::FirstOrder),
    };
    let target = Epoch::from_mjd_tdb(floats[16]);
    let force = tier_from_int(floats[15] as i32);
    let (orbit, source) = line_orbit(
        floats[0],
        [floats[1], floats[2], floats[3]],
        [floats[4], floats[5], floats[6]],
        [floats[7], floats[8], floats[9]],
        [floats[10], floats[11], floats[12], floats[13], floats[14]],
        floats[17],
        seed.as_ref(),
    );
    let observers = ctx
        // (ICRF, SSB) is the construction basis: observers come back
        // exactly as built, which is what ephemeris generation requires.
        .get_observers(&[obs_code], &[target], Frame::ICRF, Origin::SSB)
        .map_err(|e| e.to_string())?;
    let mut cfg = EphemerisConfig::with_force_model(force);
    cfg.propagation.num_threads = std::num::NonZeroUsize::new(1);
    cfg.propagation.uncertainty_method = umethod;
    // The row's perturber exclusions, exactly as the core channel applies them
    // to its ephemeris config.
    cfg.propagation.excluded_perturbers = excluded;
    // One untimed warm-up per process, as every tool gets.
    if !*warmed_up {
        let _ = ctx.generate_ephemeris(std::slice::from_ref(&orbit), &observers, &cfg);
        *warmed_up = true;
        eprintln!("eph warmup done");
    }
    let mut best_ms = f64::INFINITY;
    let mut last_ra = f64::NAN;
    let mut last_dec = f64::NAN;
    let mut last_rho = f64::NAN;
    let mut last_lt = f64::NAN;
    let mut last_eph: Option<empyrean::EphemerisResult> = None;
    for _ in 0..n_reps {
        let t0 = Instant::now();
        let entries = ctx
            .generate_ephemeris(std::slice::from_ref(&orbit), &observers, &cfg)
            .map_err(|e| e.to_string())?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(e) = entries.entries.first() {
            last_ra = e.ra_deg;
            last_dec = e.dec_deg;
            last_rho = e.rho_au;
            last_lt = e.light_time_days;
        }
        if ms < best_ms {
            best_ms = ms;
        }
        last_eph = Some(entries);
    }
    // An ephemeris that returned no entry declined the orbit; its per-orbit
    // outcome carries why. Without this the line printed the NaN initialisers
    // above as an `ok` row the driver could not parse.
    if let Some(eph) = last_eph.as_ref()
        && eph.entries.is_empty()
    {
        return refusal_line(eph.outcomes.first()).ok_or_else(|| {
            "generate_ephemeris returned no entry and no failed per-orbit outcome".to_string()
        });
    }
    // No method → byte-identical to before. A method → append the delivered
    // per-method products read off the entry's own packed joint + pre-retention
    // tally, exactly as the prop line does off the propagated state.
    match method {
        None => Ok(format!(
            "ok {:.18e} {:.18e} {:.18e} {:.18e} {:.6}",
            last_ra, last_dec, last_rho, last_lt, best_ms,
        )),
        Some(_) => {
            let products = last_eph
                .as_ref()
                .and_then(|eph| {
                    eph.entries
                        .first()
                        .map(|e| Products::from_ephemeris(e, eph.outcomes.first()).render())
                })
                .unwrap_or_default();
            Ok(format!(
                "ok {:.18e} {:.18e} {:.18e} {:.18e} {:.6} {} input_cov_source={}",
                last_ra, last_dec, last_rho, last_lt, best_ms, products, source,
            ))
        }
    }
}

fn daemon_od(ctx: &Context, rest: &str) -> Result<String, String> {
    // Protocol: `od FORCE EXCLUDE_NAIF METHOD PATH` where:
    //   - FORCE: integer tier (0/1/2)
    //   - EXCLUDE_NAIF: integer NAIF id of perturber to exclude (0 = none).
    //     Used by SB441-N16 self-perturbers so the body's own gravity does
    //     not act on itself during integration.
    //   - METHOD: `-` for the legacy untagged fit (first-order + non-grav
    //     recovery, the 20-field line) or a composite uncertainty tag for a
    //     per-method fit (the fit under `ODConfig.uncertainty_method`).
    //   - PATH: ADES PSV filename (may contain spaces; trailing field).
    let (force_str, after_force) = rest
        .split_once(char::is_whitespace)
        .ok_or_else(|| "od_parse_force".to_string())?;
    let force_model: i32 = force_str
        .parse()
        .map_err(|_| "od_parse_force".to_string())?;
    let force = tier_from_int(force_model);
    let (exclude_str, after_exclude) = after_force
        .trim_start()
        .split_once(char::is_whitespace)
        .ok_or_else(|| "od_parse_exclude".to_string())?;
    let exclude_naif: i32 = exclude_str
        .parse()
        .map_err(|_| "od_parse_exclude".to_string())?;
    let (method_str, path) = after_exclude
        .trim_start()
        .split_once(char::is_whitespace)
        .ok_or_else(|| "od_parse_method".to_string())?;
    let path = path.trim();
    let content = std::fs::read_to_string(path).map_err(|e| format!("od_open_{path}: {e}"))?;
    let observations = ctx.read_ades(&content).map_err(|e| e.to_string())?;
    let excluded_perturbers = if exclude_naif == 0 {
        Vec::new()
    } else {
        match Origin::from_naif_id(exclude_naif) {
            Some(o) => vec![o],
            None => return Err(format!("od_unknown_naif_{exclude_naif}")),
        }
    };

    // ── Per-method fit (a composite tag, not `-`) ──────────────────────────
    // Run the fit under the tag's `uncertainty_method`; the config differs from
    // the legacy fit by that field alone (config parity). The fit is
    // first-order by construction, so `first_order` / `auto` deliver, `none`
    // delivers covariance-free, and every richer method is refused BY NAME —
    // emitted as a `refused <text>` line (trailing, so the refusal keeps its
    // spaces), which the driver maps to `orbit_delivered = false`. No non-grav
    // second pass (that rides the legacy untagged fit, once per object).
    if method_str != "-" {
        let (attach, method) = method_for_tag(method_str)
            .ok_or_else(|| format!("unknown_uncertainty_method:{method_str}"))?;
        let cfg = ODConfig {
            force_model: force,
            num_threads: 1,
            excluded_perturbers,
            uncertainty_method: method,
            ..ODConfig::default()
        };
        let t0 = Instant::now();
        let res = ctx
            .determine(&observations, None, &cfg)
            .and_then(|batch| batch.into_single());
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        return match res {
            Ok(result) => {
                let s = result.state();
                let products = Products::from_od(&result, attach);
                Ok(format!(
                    "ok {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {} {:.6} {}",
                    s.position[0],
                    s.position[1],
                    s.position[2],
                    s.velocity[0],
                    s.velocity[1],
                    s.velocity[2],
                    result.iterations,
                    ms,
                    products.render(),
                ))
            }
            // The engine's refusal text names the method — carried verbatim as
            // the trailing field (spaces preserved), never a silent downgrade.
            Err(e) => Ok(format!("refused {e}")),
        };
    }

    // ── Legacy untagged fit: first-order + non-grav recovery ───────────────
    let cfg = ODConfig {
        force_model: force,
        num_threads: 1,
        excluded_perturbers: excluded_perturbers.clone(),
        ..ODConfig::default()
    };
    let t0 = Instant::now();
    // determine is batch-first at 0.10: observations group by ADES object
    // identifier and each group gets its own entry, so a failed fit rides
    // inside an `Ok` batch. `into_single` refuses anything but exactly one
    // delivered fit, which keeps this per-fixture runner's error string
    // pointing at the real cause instead of at an empty batch.
    let result = ctx
        .determine(&observations, None, &cfg)
        .and_then(|batch| batch.into_single())
        .map_err(|e| e.to_string())?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    // `DetermineResult.orbit` is now a re-feedable `Orbit`; take the flat
    // state snapshot for the position/velocity output.
    let s = result.state();

    // Second OD: state + non-grav (9-param) fit on the SAME optical arc.
    // Mirrors the rust channel's non_grav_recovery second pass. The driver
    // pairs this with the per-object SBDB reference (ic_a1/ic_a2/ic_a3) and
    // emits a `non_grav_recovery` row that compares fitted-vs-JPL in σ.
    //
    // σ_a1 = sqrt(C9x9[6][6]), σ_a2 = sqrt(C9x9[7][7]), σ_a3 = sqrt(C9x9[8][8]).
    // The 9×9 covariance is populated ONLY when non-grav was actually solved
    // (`covariance_9x9 == Some`). "Loud failure" rule: if the fit did NOT
    // recover non-grav — 9×9 absent, OR a fitted a-value non-finite — emit
    // the wire sentinel `nan` for that field so the row reads as
    // "non-grav not recovered" (the driver maps `nan` → JSON `null`, never 0).
    let ng_cfg = ODConfig {
        force_model: force,
        num_threads: 1,
        excluded_perturbers,
        solve_for: SolveForParams::StateAndNonGrav,
        ..ODConfig::default()
    };
    // Optical-only fit's combined RMS — the driver writes it to the
    // orbit_determination row so that column is the cli channel's own fit,
    // not the (now-stripped) plan value.
    let od_rms = result.summary.rms_combined_arcsec;

    let (ng_a1, ng_a2, ng_a3, ng_s1, ng_s2, ng_s3, ng_rms, ng_px, ng_py, ng_pz) = match ctx
        .determine(&observations, None, &ng_cfg)
        .and_then(|batch| batch.into_single())
    {
        Ok(ng) => {
            let cov = ng.covariance_9x9;
            // rms + fitted position come from the 9-param fit and are
            // valid even when it fell back to state-only (only the
            // coefficients are then "not recovered"). Capture before the
            // closures borrow `cov`.
            let ng_rms = ng.summary.rms_combined_arcsec;
            let p = ng.state().position;
            let (a1, a2, a3) = (ng.orbit.a1, ng.orbit.a2, ng.orbit.a3);
            // Fitted Marsden coefficients live on the re-feedable orbit.
            let guard_a = |a: f64| if a.is_finite() { a } else { f64::NAN };
            // σ only exists when the 9×9 is present (non-grav solved).
            let sigma = |i: usize| {
                cov.map(|c| c[i][i].sqrt())
                    .filter(|s| s.is_finite())
                    .unwrap_or(f64::NAN)
            };
            if cov.is_some() {
                (
                    guard_a(a1),
                    guard_a(a2),
                    guard_a(a3),
                    sigma(6),
                    sigma(7),
                    sigma(8),
                    ng_rms,
                    p[0],
                    p[1],
                    p[2],
                )
            } else {
                // Non-grav not recovered (engine fell back to 6-param
                // state-only fit): coefficients are "not recovered", but
                // the fit's rms / position are still real.
                (
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    ng_rms,
                    p[0],
                    p[1],
                    p[2],
                )
            }
        }
        // A failed non-grav fit is not fatal to the row — the state-only
        // OD already succeeded; report the non-grav as not recovered.
        Err(_) => (
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ),
    };

    Ok(format!(
        "ok {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {} {:.6} \
         {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} \
         {:.18e} {:.18e} {:.18e} {:.18e} {:.18e}",
        s.position[0],
        s.position[1],
        s.position[2],
        s.velocity[0],
        s.velocity[1],
        s.velocity[2],
        result.iterations,
        ms,
        ng_a1,
        ng_a2,
        ng_a3,
        ng_s1,
        ng_s2,
        ng_s3,
        od_rms,
        ng_rms,
        ng_px,
        ng_py,
        ng_pz,
    ))
}

fn build_orbit(cli: &Cli, attach_cov: bool) -> Result<Orbit, String> {
    let pos = cli.pos.expect("--pos required for prop/eph");
    let vel = cli.vel.expect("--vel required for prop/eph");
    // A covariance-bearing method starts from the object's own SBDB covariance
    // (`--input-cov`); without one there is nothing to attach and the run is
    // refused by name. `None` leaves the covariance-free f64 path.
    let seed = if attach_cov {
        let wire = cli
            .input_cov
            .as_deref()
            .ok_or("input_cov_required: a covariance-bearing method needs --input-cov")?;
        Some(empyrean_validation::seed::from_wire(
            &mut wire.split_whitespace(),
        )?)
    } else {
        None
    };
    let (orbit, _source) = line_orbit(
        cli.epoch.expect("--epoch required for prop/eph"),
        pos,
        vel,
        [cli.a1, cli.a2, cli.a3],
        cli.g,
        f64::NAN,
        seed.as_ref(),
    );
    Ok(orbit)
}

fn run_prop(
    ctx: &Context,
    cli: &Cli,
    force: ForceModelTier,
) -> Result<(), Box<dyn std::error::Error>> {
    let target = Epoch::from_mjd_tdb(cli.target.expect("--target required for prop"));
    // Resolve the per-method uncertainty axis. Omitted → covariance-free
    // first order (output byte-identical to before); an unrecognized tag is
    // refused by name rather than silently substituted.
    let requested = cli.uncertainty_method.is_some();
    let (attach_cov, method) = match cli.uncertainty_method.as_deref() {
        None => (false, UncertaintyMethod::FirstOrder),
        Some(tag) => {
            method_for_tag(tag).ok_or_else(|| format!("unknown_uncertainty_method:{tag}"))?
        }
    };
    let orbit = build_orbit(cli, attach_cov)?;
    let cfg = one_shot_prop_config(cli, force, method)?;

    // Warm-up: first propagation pays one-time costs (lazy SPK segment
    // loads, gravity-field table allocations, jet-buffer allocator
    // pools). The rust + python channels amortize these across many
    // calls in their long-lived processes; for the CLI's per-invocation
    // model we burn 5 untimed runs so the timing reflects steady-state.
    for _ in 0..5 {
        let _ = ctx.propagate(std::slice::from_ref(&orbit), &[target], &cfg);
    }

    // Timed once, as every channel times a row. The last
    // result is kept so the delivered per-method products can be read off it.
    let mut best_ms = f64::INFINITY;
    let mut last_pos = [0.0f64; 3];
    let mut last_vel = [0.0f64; 3];
    let mut last_result: Option<empyrean::PropagationResult> = None;
    for _ in 0..DEFAULT_TIMING_RUNS {
        let t0 = Instant::now();
        let result = ctx.propagate(std::slice::from_ref(&orbit), &[target], &cfg)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(s) = result.states.first() {
            last_pos = s.position;
            last_vel = s.velocity;
        }
        if ms < best_ms {
            best_ms = ms;
        }
        last_result = Some(result);
    }

    // No state: the engine declined the orbit, said as the daemon line says
    // it, never a line of the zero initialisers above.
    if let Some(r) = last_result.as_ref()
        && r.states.is_empty()
    {
        let line = refusal_line(r.outcomes.first())
            .ok_or("propagate returned no state and no failed per-orbit outcome")?;
        println!("{line}");
        return Ok(());
    }
    // Output: x y z vx vy vz time_ms. When a method was requested, the
    // delivered per-method products (resolved_method, packed joint, outcome,
    // mixture tallies) are appended as key=value tokens; without a method the
    // line stays byte-identical to before.
    if requested {
        let products = last_result
            .as_ref()
            .map(|r| Products::from_result(r, attach_cov).render())
            .unwrap_or_default();
        println!(
            "{:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.6} {}",
            last_pos[0],
            last_pos[1],
            last_pos[2],
            last_vel[0],
            last_vel[1],
            last_vel[2],
            best_ms,
            products,
        );
    } else {
        println!(
            "{:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.6}",
            last_pos[0], last_pos[1], last_pos[2], last_vel[0], last_vel[1], last_vel[2], best_ms,
        );
    }
    Ok(())
}

fn run_eph(
    ctx: &Context,
    cli: &Cli,
    force: ForceModelTier,
) -> Result<(), Box<dyn std::error::Error>> {
    // ── Ephemeris FILE: write a 28-column CSV via the engine's own writer ──
    // The covariance is attached and the requested rung set so each row carries
    // a real `cov_kind` (+ the six mixture tallies, present as the absent
    // sentinel off a non-mixture row). This is the write side the cli driver's
    // file reader round-trips (`drive._read_ephemeris_csv`).
    if let Some(out) = cli.out.as_deref() {
        let method = match cli.uncertainty_method.as_deref() {
            None => UncertaintyMethod::FirstOrder,
            Some(tag) => {
                method_for_tag(tag)
                    .ok_or_else(|| format!("unknown_uncertainty_method:{tag}"))?
                    .1
            }
        };
        let orbit = build_orbit(cli, true)?;
        let target = Epoch::from_mjd_tdb(cli.target.expect("--target required for eph"));
        let obs_code = cli
            .observer
            .as_deref()
            .expect("--observer required for eph");
        let observers = ctx.get_observers(&[obs_code], &[target], Frame::ICRF, Origin::SSB)?;
        let cfg = one_shot_eph_config(cli, force, method)?;
        let result = ctx.generate_ephemeris(std::slice::from_ref(&orbit), &observers, &cfg)?;
        empyrean::write_ephemeris_csv(out, &result.entries)?;
        println!(
            "wrote {} entries to {}",
            result.entries.len(),
            out.display()
        );
        return Ok(());
    }

    // The one-shot ephemeris LINE carries the delivered per-method products too
    // (the same `EphemerisEntry` the daemon line reads): `--uncertainty-method`
    // attaches the SBDB covariance (`--input-cov`) and requests that rung, so the entry
    // delivers a joint; absent (or `none`) → covariance-free, output unchanged.
    let method = match cli.uncertainty_method.as_deref() {
        None => None,
        Some(tag) => {
            Some(method_for_tag(tag).ok_or_else(|| format!("unknown_uncertainty_method:{tag}"))?)
        }
    };
    let attach_cov = method.as_ref().map(|(a, _)| *a).unwrap_or(false);
    let orbit = build_orbit(cli, attach_cov)?;
    let target = Epoch::from_mjd_tdb(cli.target.expect("--target required for eph"));
    let obs_code = cli
        .observer
        .as_deref()
        .expect("--observer required for eph");

    // Resolve observer at the target epoch.
    // (ICRF, SSB) is the construction basis; see run_eph_line.
    let observers = ctx.get_observers(&[obs_code], &[target], Frame::ICRF, Origin::SSB)?;

    let cfg = one_shot_eph_config(
        cli,
        force,
        method
            .as_ref()
            .map(|(_, m)| m.clone())
            .unwrap_or(UncertaintyMethod::FirstOrder),
    )?;

    // One warm-up, then timed once.
    let _ = ctx.generate_ephemeris(std::slice::from_ref(&orbit), &observers, &cfg);
    let mut best_ms = f64::INFINITY;
    let mut last_ra = f64::NAN;
    let mut last_dec = f64::NAN;
    let mut last_rho = f64::NAN;
    let mut last_lt = f64::NAN;
    let mut last_eph: Option<empyrean::EphemerisResult> = None;
    for _ in 0..DEFAULT_TIMING_RUNS {
        let t0 = Instant::now();
        let entries = ctx.generate_ephemeris(std::slice::from_ref(&orbit), &observers, &cfg)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(e) = entries.entries.first() {
            last_ra = e.ra_deg;
            last_dec = e.dec_deg;
            last_rho = e.rho_au;
            last_lt = e.light_time_days;
        }
        if ms < best_ms {
            best_ms = ms;
        }
        last_eph = Some(entries);
    }

    // No entry: the engine declined the orbit, said as the daemon line says it,
    // never a line of the NaN initialisers above.
    if let Some(eph) = last_eph.as_ref()
        && eph.entries.is_empty()
    {
        let line = refusal_line(eph.outcomes.first())
            .ok_or("generate_ephemeris returned no entry and no failed per-orbit outcome")?;
        println!("{line}");
        return Ok(());
    }
    // Output: ra_deg dec_deg rho_au lt_d time_ms, plus the delivered product
    // tokens when a method was requested (byte-identical without one).
    match method {
        None => println!(
            "{:.18e} {:.18e} {:.18e} {:.18e} {:.6}",
            last_ra, last_dec, last_rho, last_lt, best_ms,
        ),
        Some(_) => {
            let products = last_eph
                .as_ref()
                .and_then(|eph| {
                    eph.entries
                        .first()
                        .map(|e| Products::from_ephemeris(e, eph.outcomes.first()).render())
                })
                .unwrap_or_default();
            println!(
                "{:.18e} {:.18e} {:.18e} {:.18e} {:.6} {}",
                last_ra, last_dec, last_rho, last_lt, best_ms, products,
            );
        }
    }
    Ok(())
}

fn run_od(
    ctx: &Context,
    cli: &Cli,
    force: ForceModelTier,
) -> Result<(), Box<dyn std::error::Error>> {
    let ades_path = cli.ades.as_deref().expect("--ades required for od");
    // Read PSV content. Wrapper's read_ades passes through to the C ABI
    // which always parses input as content (no path detection at the
    // FFI layer), so we slurp the file here.
    let content = std::fs::read_to_string(ades_path)?;
    let observations = ctx.read_ades(&content)?;
    // The per-method uncertainty axis, mirroring `run_prop`: omitted → the
    // covariance-free first-order fit (output byte-identical to before); a tag
    // selects `ODConfig.uncertainty_method`; an unrecognized tag is refused by
    // name. The fit is first-order by construction, so a richer method is
    // refused by the engine.
    let (attach, method) = match cli.uncertainty_method.as_deref() {
        None => (false, UncertaintyMethod::FirstOrder),
        Some(tag) => {
            method_for_tag(tag).ok_or_else(|| format!("unknown_uncertainty_method:{tag}"))?
        }
    };
    let cfg = ODConfig {
        force_model: force,
        max_iterations: cli.max_iterations,
        // Per-row fork-exec runner — pin to 1 thread (see run_prop comment).
        num_threads: 1,
        uncertainty_method: method,
        ..ODConfig::default()
    };
    let t0 = Instant::now();
    let fit = ctx
        .determine(&observations, None, &cfg)
        .and_then(|batch| batch.into_single());
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let result = match fit {
        Ok(r) => r,
        // A richer method the engine refuses prints the refusal by name rather
        // than a bare state line — never a silent downgrade.
        Err(e) if cli.uncertainty_method.is_some() => {
            println!("refused {e}");
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };

    // `DetermineResult.orbit` is now a re-feedable `Orbit`; take the flat
    // state snapshot for the position/velocity output.
    let s = result.state();
    // Output: x y z vx vy vz iterations time_ms, plus the per-method products
    // when a method was requested (byte-identical to before when it was not).
    if cli.uncertainty_method.is_some() {
        println!(
            "{:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {} {:.6} {}",
            s.position[0],
            s.position[1],
            s.position[2],
            s.velocity[0],
            s.velocity[1],
            s.velocity[2],
            result.iterations,
            ms,
            Products::from_od(&result, attach).render(),
        );
    } else {
        println!(
            "{:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {} {:.6}",
            s.position[0],
            s.position[1],
            s.position[2],
            s.velocity[0],
            s.velocity[1],
            s.velocity[2],
            result.iterations,
            ms,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Method threading (brief item 1) ──────────────────────────────
    // The plan row's `propagation_uncertainty` tag must select the engine's
    // matching rung. Mutation: a `method_for_tag` that ignored the tag and
    // always returned FirstOrder turns the SecondOrder assertion red.
    #[test]
    fn method_for_tag_selects_the_requested_rung() {
        // The composite tag's method prefix selects the rung; the detection
        // arm is irrelevant to which rung runs.
        assert!(matches!(
            method_for_tag(um::SECOND_ORDER_DETECTION_ON),
            Some((true, UncertaintyMethod::SecondOrder))
        ));
        assert!(matches!(
            method_for_tag(um::FIRST_ORDER_DETECTION_ON),
            Some((true, UncertaintyMethod::FirstOrder))
        ));
        // none is the covariance-free path: first order, no covariance.
        assert!(matches!(
            method_for_tag(um::NONE_DETECTION_ON),
            Some((false, UncertaintyMethod::FirstOrder))
        ));
        // auto / sigma-point / gaussian-mixture attach a covariance and are
        // requestable; their inner shape is the engine's own concern.
        for tag in [
            um::AUTO_DETECTION_ON,
            um::SIGMA_POINT_DETECTION_ON,
            um::GAUSSIAN_MIXTURE_DETECTION_ON,
        ] {
            let (attach, _) = method_for_tag(tag).expect("tag must be requestable");
            assert!(attach, "{tag} must attach a covariance");
        }
        // A bare method (no arm) is NOT a plan tag and is refused — the rung is
        // keyed on a full composite tag, never a lone prefix.
        assert!(method_for_tag(um::SECOND_ORDER).is_none());
    }

    // MonteCarlo must carry the suite-wide sample count and seed from the
    // harness schema — never the engine's per-call convenience seed — so a
    // seeded MC row is a cross-channel bit check. Mutation: dropping the seed
    // (seed: None) turns this red.
    #[test]
    fn monte_carlo_carries_the_suite_sample_count_and_seed() {
        assert!(matches!(
            method_for_tag(um::MONTE_CARLO_DETECTION_ON),
            Some((true, UncertaintyMethod::MonteCarlo { n_samples: 100, seed: Some(s) }))
                if s == um::MONTE_CARLO_SEED
        ));
        assert_eq!(um::MONTE_CARLO_SAMPLE_COUNT, 100);
    }

    // An unrecognized tag is refused by name (None) rather than silently
    // substituted — the no-silent-substitution invariant (brief item 5).
    #[test]
    fn unknown_method_tag_is_refused_by_name() {
        assert!(method_for_tag("not_a_method").is_none());
    }

    // A covariance-bearing line carries the object's own SBDB covariance: the
    // orbit it builds starts at the seed's epoch, in its cometary state, with its
    // joint, and reports `input_cov_source=sbdb:<orbit_id>`. Mutation: build the
    // orbit from the line's Cartesian IC instead → the epoch / representation /
    // joint assertions go red.
    #[test]
    fn a_covariance_bearing_line_runs_from_the_sbdb_seed() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/sbdb");
        let seed = empyrean_validation::seed::load("Apophis", &dir)
            .expect("snapshot record")
            .expect("Apophis publishes a covariance");
        let line = format!(
            "59000.0 1 2 3 0.1 0.2 0.3 0 0 0 0 0 0 0 0 2 59100.0 nan - first_order_detection_on {}",
            empyrean_validation::seed::to_wire(&seed)
        );
        let p = parse_prop_args(&line).expect("a well-formed line");
        assert_eq!(p.source, "sbdb:220");
        assert_eq!(p.orbit.state.epoch.mjd_tdb().unwrap(), seed.epoch_mjd_tdb);
        assert_eq!(p.orbit.state.representation, Representation::Cometary);
        assert_eq!(p.orbit.state.elements, seed.elements);
        let joint = p.orbit.covariance.expect("the seed's joint is attached");
        assert_eq!(joint.tri, seed.tri);
        assert_eq!(joint.layout.present, seed.layout_present);
    }

    // A DT-only line (every A zero, DT finite) attaches its DT and its g(r)
    // constants: no guard on the A terms. Mutation: guard the non-grav block on
    // `ng.iter().any(|a| *a != 0.0)` → DT dropped → red.
    #[test]
    fn a_dt_only_line_attaches_its_dt() {
        let line = "59000.0 1 2 3 0.1 0.2 0.3 0 0 0 1 1 2 0 0 2 59100.0 45.5 - none_detection_on";
        let p = parse_prop_args(line).expect("a well-formed line");
        assert_eq!(p.orbit.non_grav_dt, Some(45.5));
        assert_eq!(
            (p.orbit.ng_alpha, p.orbit.ng_r0, p.orbit.ng_m),
            (1.0, 1.0, 2.0)
        );
    }

    // The covariance-free `none` line attaches nothing and says so.
    #[test]
    fn a_none_line_attaches_no_covariance() {
        let line = "59000.0 1 2 3 0.1 0.2 0.3 0 0 0 0 0 0 0 0 2 59100.0 nan - none_detection_on";
        let p = parse_prop_args(line).expect("a well-formed line");
        assert_eq!(p.source, "none");
        assert!(p.orbit.covariance.is_none());
        assert!(p.orbit.state.covariance.is_none());
        assert_eq!(p.orbit.state.representation, Representation::Cartesian);
    }

    // A covariance-bearing tag with no seed is refused by name, never run with
    // anything else. Mutation: default the missing seed → the error goes away.
    #[test]
    fn a_covariance_bearing_line_without_a_seed_is_refused() {
        let line =
            "59000.0 1 2 3 0.1 0.2 0.3 0 0 0 0 0 0 0 0 2 59100.0 nan - first_order_detection_on";
        let e = parse_prop_args(line).err().expect("must be refused");
        assert!(e.contains("input_cov_seed_incomplete"), "{e}");
    }

    // The restated wire covariance-kind map must match the
    // EMPYREAN_COVARIANCE_KIND_* tags (and the rust / core channels):
    // linear 0, second-order 1, mixture 3, monte-carlo 4, sigma-point 5.
    // Mutation: any swapped value turns this red.
    #[test]
    fn cov_kind_wire_matches_the_c_abi_tags() {
        assert_eq!(cov_kind_wire(CovarianceKind::Linear), 0);
        assert_eq!(cov_kind_wire(CovarianceKind::SecondOrder), 1);
        assert_eq!(cov_kind_wire(CovarianceKind::Mixture), 3);
        assert_eq!(cov_kind_wire(CovarianceKind::MonteCarlo), 4);
        assert_eq!(cov_kind_wire(CovarianceKind::SigmaPoint), 5);
    }

    // The reported `resolved_method` is the DELIVERED kind's tag — so a silent
    // substitution under an explicit request is caught by the compare.
    #[test]
    fn resolved_method_tag_names_the_delivered_kind() {
        assert_eq!(
            resolved_method_tag(CovarianceKind::SecondOrder),
            um::SECOND_ORDER
        );
        assert_eq!(resolved_method_tag(CovarianceKind::Linear), um::FIRST_ORDER);
        assert_eq!(
            resolved_method_tag(CovarianceKind::Mixture),
            um::GAUSSIAN_MIXTURE
        );
    }

    // The outcome channel is read off the per-orbit outcome, never a row
    // count: a delivered orbit whose covariance was withheld reads
    // `cov_withheld:<reason>`, and a failed orbit names its failure variant.
    #[test]
    fn outcome_channel_reports_withheld_and_failure_by_name() {
        let delivered = OrbitOutcome::Delivered {
            first_row: 0,
            num_rows: 1,
        };
        assert_eq!(
            outcome_channel(&delivered, None),
            (true, "delivered".to_string())
        );
        assert_eq!(
            outcome_channel(&delivered, Some("no cov")),
            (true, "cov_withheld:no cov".to_string())
        );
        let failed = OrbitOutcome::Failed {
            code: 1,
            message: "boom".to_string(),
        };
        assert_eq!(
            outcome_channel(&failed, None),
            (false, "failed:integration".to_string())
        );
    }

    // The rendered products line carries the method tag and the per-method
    // fields as single tokens; absent scalars render `na`. Mutation: a render
    // that dropped `resolved_method` (or emitted first_order for a second-order
    // row) turns the token assertion red.
    #[test]
    fn products_render_carries_the_method_and_fields() {
        let p = Products {
            resolved_method: Some(um::SECOND_ORDER),
            cov_kind: Some(1),
            cov_joint_width: Some(6),
            cov_tri: Some(vec![1.0, 0.0, 1.0]),
            orbit_delivered: true,
            orbit_status: "delivered".to_string(),
            mix: None,
        };
        let s = p.render();
        assert!(s.contains("resolved_method=second_order"), "{s}");
        assert!(s.contains("cov_kind=1"), "{s}");
        assert!(s.contains("cov_joint_width=6"), "{s}");
        assert!(s.contains("orbit_delivered=1"), "{s}");
        assert!(s.contains("orbit_status=delivered"), "{s}");
        // An unsplit row carries no mixture tally: the six mix_* read `na`.
        assert!(s.contains("mix_n_components_total=na"), "{s}");
        assert!(s.contains("mix_n_sky_linearization_refused=na"), "{s}");
        // Every value is a single whitespace-free token.
        assert!(!s.contains("resolved_method= "), "{s}");
    }

    /// The shared propagation readback ([`Products::from_result`]) delivers
    /// the SAMPLING kinds off the per-state packed joint, not `cov_withheld`
    /// — the cli twin of the rust channel's test of the same name. A
    /// SigmaPoint propagation delivers a width-6 joint (21-cell lower
    /// triangle) tagged kind 5; a MonteCarlo one tagged kind 4; both read
    /// `orbit_status == "delivered"`. The sensitivity-chain
    /// `covariance_at_cartesian` accessor returns an error for these kinds,
    /// so the pre-fix readback marked them `cov_withheld`. Mutation: read the
    /// chain accessor only in `from_result` → `cov_kind` `None`, status
    /// `cov_withheld:…` → red.
    #[test]
    fn sampled_rows_deliver_the_per_state_joint_not_cov_withheld() {
        let ctx = match Context::from_data_dir(None) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("SKIP: ephemeris data tier unavailable ({e})");
                return;
            }
        };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/sbdb");
        let seed = empyrean_validation::seed::load("Apophis", &dir)
            .expect("snapshot record")
            .expect("Apophis publishes a covariance");
        let orbit = empyrean_validation::seed::engine_orbit(&seed);
        let target = Epoch::from_mjd_tdb(59_030.0);
        for (tag, want_wire) in [
            (
                um::SIGMA_POINT_DETECTION_ON,
                cov_kind_wire(CovarianceKind::SigmaPoint),
            ),
            (
                um::MONTE_CARLO_DETECTION_ON,
                cov_kind_wire(CovarianceKind::MonteCarlo),
            ),
        ] {
            let (attach, method) = method_for_tag(tag).expect("a vocabulary tag");
            let cfg = PropagationConfig {
                force_model: ForceModelTier::Standard,
                uncertainty_method: method,
                frame: Frame::ICRF,
                ..PropagationConfig::default()
            };
            let result = ctx
                .propagate(std::slice::from_ref(&orbit), &[target], &cfg)
                .expect("propagation under the requested method");
            let p = Products::from_result(&result, attach);
            assert_eq!(p.cov_kind, Some(want_wire), "{tag}: delivered kind");
            // Sigma-point keeps the seed's solved axes (Apophis, width 9); the
            // Monte-Carlo sample covariance is the state block (6).
            let w = if tag == um::SIGMA_POINT_DETECTION_ON {
                9
            } else {
                6
            };
            assert_eq!(p.cov_joint_width, Some(w), "{tag}: delivered joint width");
            assert_eq!(
                p.cov_tri.as_ref().map(Vec::len),
                Some((w * (w + 1) / 2) as usize),
                "{tag}: the packed lower triangle of the joint"
            );
            assert!(p.orbit_delivered, "{tag}: the orbit delivered its state");
            assert_eq!(
                p.orbit_status,
                orbit_status::DELIVERED,
                "{tag}: delivered, never cov_withheld"
            );
        }
    }

    /// The one-shot `--mode prop` / `--mode eph` configs carry the row's
    /// exclusions exactly as the daemon lines do, so the one-shot path cannot
    /// drop the config field whose absence sent the self-perturber rows a
    /// different request than the reference's. Mutation: drop the
    /// `excluded_perturbers` line from either config builder → red.
    #[test]
    fn one_shot_configs_carry_the_rows_exclusions() {
        let cli = Cli::try_parse_from([
            "empyrean-cli-runner",
            "--mode",
            "prop",
            "--epoch",
            "61200",
            "--target",
            "61565",
            "--excluded-perturbers",
            "2000004,2000002",
        ])
        .expect("parse");
        let want = naif_origins(&[2000004, 2000002]).expect("two SB441 bodies");
        assert_eq!(want.len(), 2);
        let prop = one_shot_prop_config(
            &cli,
            ForceModelTier::Standard,
            UncertaintyMethod::FirstOrder,
        )
        .expect("prop config");
        assert_eq!(prop.excluded_perturbers, want);
        let eph = one_shot_eph_config(
            &cli,
            ForceModelTier::Standard,
            UncertaintyMethod::FirstOrder,
        )
        .expect("eph config");
        assert_eq!(eph.propagation.excluded_perturbers, want);
        // Omitted → no exclusion; an id with no origin is refused by name.
        let none = Cli::try_parse_from([
            "empyrean-cli-runner",
            "--mode",
            "prop",
            "--epoch",
            "61200",
            "--target",
            "61565",
        ])
        .expect("parse");
        assert!(
            one_shot_prop_config(
                &none,
                ForceModelTier::Standard,
                UncertaintyMethod::FirstOrder
            )
            .expect("prop config")
            .excluded_perturbers
            .is_empty()
        );
        assert!(naif_origins(&[123_456_789]).is_err());
    }

    // An f64 (covariance-free) row renders every covariance field `na` and the
    // orbit_delivered flag from the outcome — never a fabricated covariance.
    #[test]
    fn products_render_f64_row_is_all_na() {
        let p = Products {
            resolved_method: None,
            cov_kind: None,
            cov_joint_width: None,
            cov_tri: None,
            orbit_delivered: true,
            orbit_status: "delivered".to_string(),
            mix: None,
        };
        let s = p.render();
        assert!(s.contains("resolved_method=na"), "{s}");
        assert!(s.contains("cov_kind=na"), "{s}");
        assert!(s.contains("cov_tri=na"), "{s}");
    }
}
