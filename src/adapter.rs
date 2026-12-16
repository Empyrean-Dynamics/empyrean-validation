//! One adapter per tool: the validation contract, in code.
//!
//! The pipeline is CATALOG -> CONVERSION [empyrean] -> EXTERNAL TOOL -> RESULT -> CONVERSION
//! [empyrean] -> COMPARISON (`lang/design/validation-contract.md`). This module is the whole of
//! the two conversion boxes. Every registered tool, every external tool and every empyrean
//! channel, has exactly one [`ToolAdapter`]:
//!
//! - [`ToolAdapter::CONTRACT`]: what the tool natively takes and gives, declared once;
//! - [`ToolAdapter::convert_inputs`]: the catalog state made the tool's native input (frame,
//!   origin, time scale, units), by the engine, or an explicit identity;
//! - [`ToolAdapter::convert_outputs`]: the tool's labelled native result made the harness's
//!   comparable one (ICRF about the SSB, au, TDB; RA/Dec in radians; range in au), by the
//!   engine, or an explicit identity.
//!
//! An identity conversion is a claim: [`identity_inputs`] and [`identity_outputs`] refuse, by
//! tool name, a contract whose basis is not the catalog's, and the known-answer tests of this
//! module cover every adapter, identity or not. A runner converts nothing: it passes the
//! prepared input through and writes what the tool returned with labels; the harness refuses,
//! by name, a result whose labels are missing or differ from [`ToolContract`].

use crate::convert::{Angle, Dist, NativeSky, NativeState, Scale, ToolInput};
use crate::jpl_fit::{FitFrame, FitOrigin};

/// The least epoch tolerance, microseconds: the contract's 50 us.
pub const EPOCH_TOLERANCE_FLOOR_US: f64 = 50.0;

/// A convention for a Cartesian state: frame, origin, time scale and distance unit
/// (velocity is that unit per day).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Basis {
    pub frame: FitFrame,
    pub origin: FitOrigin,
    pub scale: Scale,
    pub dist: Dist,
}

impl Basis {
    /// The harness's comparable basis: ICRF about the SSB, TDB, au.
    pub const CATALOG: Basis = Basis {
        frame: FitFrame::Icrf,
        origin: FitOrigin::Ssb,
        scale: Scale::Tdb,
        dist: Dist::Au,
    };
    const fn new(frame: FitFrame, origin: FitOrigin, scale: Scale) -> Self {
        Self {
            frame,
            origin,
            scale,
            dist: Dist::Au,
        }
    }
}

/// What a tool's light time is, where it reports one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightTime {
    /// The tool reports none.
    NotReported,
    /// One-way, Newtonian (what Horizons reports): compared.
    Newtonian,
    /// Includes a relativistic delay Horizons does not carry: never compared.
    Relativistic,
}

/// How a tool reports a sky position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkyConvention {
    pub angle: Angle,
    /// The unit of the range the tool reports, `None` when it reports none.
    pub range: Option<Dist>,
    pub light_time: LightTime,
}

/// How a tool reports an orbit-determination fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitConvention {
    pub frame: FitFrame,
    pub origin: FitOrigin,
    /// The frame its covariance is written in.
    pub cov_frame: FitFrame,
    /// The scale of the fit epoch the tool writes.
    pub epoch_scale: Scale,
}

/// How a tool reports epochs: whether it reports one at all, in which scale, and to what
/// resolution. The harness compares a reported epoch with the reference instant to the larger
/// of [`EPOCH_TOLERANCE_FLOOR_US`] and `resolution_us` (see [`epoch_tolerance_us`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpochReporting {
    /// The tool states the epoch of its result (a result that does not would be compared at
    /// the requested epoch, an unchecked claim).
    pub reports: bool,
    /// The coarsest step of the epoch the tool writes, in microseconds (0: full precision).
    pub resolution_us: f64,
    /// The same for a sky position's epoch, and whether the tool reports one at all.
    pub sky_resolution_us: f64,
    pub sky_independent: bool,
    /// The epoch comes from the tool's own output object. False: the tool evaluates at the
    /// instant it is asked and reports none of its own, so the native-epoch gate cannot check it
    /// and says so (it never passes it).
    pub independent: bool,
    /// What the tool does about epochs, in words.
    pub note: &'static str,
}

/// The non-gravitational model a tool applies in orbit determination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonGravModel {
    /// The tool takes none.
    None,
    /// JPL's A1, A2, A3, g(r) and DT, held at the catalog values (the tool does not fit them).
    JplHeld,
    /// JPL's A1, A2, A3 held, without the delay DT (the tool has no such term).
    JplHeldNoDt,
    /// The tool's own ladder: it adopts and fits terms from the data.
    OwnLadder,
    /// A2 fitted, as OrbFit does.
    FittedA2,
}

/// The declared native conventions of one tool.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToolContract {
    /// The tool id: a `runners/` directory name, or the empyrean channel name.
    pub id: &'static str,
    /// An external tool, or an empyrean channel.
    pub external: bool,
    /// The convention of the state the tool takes (frame, origin, time scale, units).
    pub input: Basis,
    /// The convention of the input of an ephemeris, when the tool takes a different one.
    pub sky_input: Option<Basis>,
    /// The convention of its propagated state; `None` when it reports none.
    pub state_out: Option<Basis>,
    /// How it reports a sky position; `None` when it reports none.
    pub sky_out: Option<SkyConvention>,
    /// Its fitted orbit and covariance; `None` when it fits none.
    pub fit_out: Option<FitConvention>,
    pub epoch: EpochReporting,
    pub nongrav: NonGravModel,
    /// The light-time model of its sky positions, in words (declared, not computed).
    pub light_time_model: &'static str,
    /// Whether the tool's fitted orbit carries a covariance the harness reads.
    pub fit_covariance: bool,
    /// Whether it can start from a given state. A tool that cannot (find_orb propagates the
    /// orbit it fits) is not compared on propagation, and the report says why.
    pub starts_from_state: bool,
}

/// The epoch tolerance for a tool's propagated state, microseconds: the larger of the contract's
/// 50 us and half the tool's printed step. A printed epoch rounds to within half its step of the
/// instant it holds, so half the step is the most the print can be off.
pub fn epoch_tolerance_us(c: &ToolContract) -> f64 {
    (c.epoch.resolution_us / 2.0).max(EPOCH_TOLERANCE_FLOOR_US)
}

/// The same for a sky position's epoch.
pub fn sky_epoch_tolerance_us(c: &ToolContract) -> f64 {
    (c.epoch.sky_resolution_us / 2.0).max(EPOCH_TOLERANCE_FLOOR_US)
}

/// The catalog state a row starts from: ICRF about the SSB, au, au/day, TDB.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CatalogState {
    /// The catalog epoch, MJD TDB.
    pub epoch_mjd_tdb: f64,
    /// The target epoch, MJD TDB.
    pub target_mjd_tdb: f64,
    pub pos: [f64; 3],
    pub vel: [f64; 3],
}

/// A tool's native result, as the runner wrote it.
#[derive(Debug, Clone, PartialEq)]
pub enum NativeResult {
    State(NativeState),
    Sky(NativeSky),
}

/// A result in the one convention the comparison reads.
#[derive(Debug, Clone, PartialEq)]
pub enum ComparableResult {
    /// ICRF about the SSB, au, at `epoch_mjd_tdb`.
    State {
        pos_au: [f64; 3],
        epoch_mjd_tdb: f64,
    },
    /// Equatorial (ICRF) RA and Dec in radians; range in au and the Newtonian light time in days
    /// where the tool reports them as such.
    Sky {
        ra_rad: f64,
        dec_rad: f64,
        range_au: Option<f64>,
        light_time_d: Option<f64>,
    },
}

/// The engine the conversions go through. The harness implements it with the empyrean
/// `Context`; [`NoEngine`] serves only identity conversions.
pub trait Engine {
    /// A Cartesian state (au, au/day) at an epoch carried between bases.
    fn move_state(
        &self,
        epoch_mjd_tdb: f64,
        state: [f64; 6],
        from: (FitFrame, FitOrigin),
        to: (FitFrame, FitOrigin),
    ) -> Result<[f64; 6], String>;
    /// A UTC MJD for a TDB MJD.
    fn mjd_utc_of_tdb(&self, mjd_tdb: f64) -> Result<f64, String>;
    /// A TDB MJD for a UTC MJD.
    fn mjd_tdb_of_utc(&self, mjd_utc: f64) -> Result<f64, String>;

    /// TDB - TT in seconds at a TDB epoch, from the engine's own UTC-TDB conversion and the exact
    /// TAI offsets: the engine's TDB - UTC is `N + 32.184 + (TDB - TT)` with `N` the integer
    /// TAI - UTC, so `N` is the integer nearest `(TDB - UTC) - 32.184` (the periodic term is under
    /// 2 ms) and the term is what is left. A residual that is not under 2 ms (a UTC that is not on
    /// the integer-leap-second scale) is an error by name, not a guess. No series lives here.
    fn tdb_minus_tt_seconds(&self, mjd_tdb: f64) -> Result<f64, String> {
        let utc = self.mjd_utc_of_tdb(mjd_tdb)?;
        let x = (mjd_tdb - utc) * 86_400.0;
        let n = (x - TT_MINUS_TAI_S).round();
        let term = x - n - TT_MINUS_TAI_S;
        if !term.is_finite() || term.abs() > 2.0e-3 {
            return Err(format!(
                "the engine's TDB - UTC at MJD {mjd_tdb} is {x} s: not an integer TAI offset plus \
                 32.184 s plus a term under 2 ms (residual {term} s)"
            ));
        }
        Ok(term)
    }

    /// A TT MJD as a TDB MJD (fixed point of `TDB = TT + (TDB - TT)`).
    fn mjd_tdb_of_tt(&self, mjd_tt: f64) -> Result<f64, String> {
        let mut tdb = mjd_tt;
        for _ in 0..3 {
            tdb = mjd_tt + self.tdb_minus_tt_seconds(tdb)? / 86_400.0;
        }
        Ok(tdb)
    }

    /// A TDB MJD as a TT MJD.
    fn mjd_tt_of_tdb(&self, mjd_tdb: f64) -> Result<f64, String> {
        Ok(mjd_tdb - self.tdb_minus_tt_seconds(mjd_tdb)? / 86_400.0)
    }
}

/// TT - TAI in seconds (the IAU definition).
const TT_MINUS_TAI_S: f64 = 32.184;

/// An engine that moves nothing: a conversion that needs one is an error naming it.
pub struct NoEngine;

impl Engine for NoEngine {
    fn move_state(
        &self,
        _: f64,
        state: [f64; 6],
        from: (FitFrame, FitOrigin),
        to: (FitFrame, FitOrigin),
    ) -> Result<[f64; 6], String> {
        if from == to {
            Ok(state)
        } else {
            Err("this conversion moves a state between bases and needs the engine".into())
        }
    }
    fn mjd_utc_of_tdb(&self, _: f64) -> Result<f64, String> {
        Err("a UTC epoch needs the engine".into())
    }
    fn mjd_tdb_of_utc(&self, _: f64) -> Result<f64, String> {
        Err("a UTC epoch needs the engine".into())
    }
}

/// The tool's input made in a basis: the state moved by the engine, the epochs in the
/// basis's time scale, the UTC target for tools whose ephemeris task takes UTC.
pub fn prepare_input(
    c: &CatalogState,
    basis: Basis,
    engine: &dyn Engine,
) -> Result<ToolInput, String> {
    let state = [c.pos[0], c.pos[1], c.pos[2], c.vel[0], c.vel[1], c.vel[2]];
    let s = engine.move_state(
        c.epoch_mjd_tdb,
        state,
        (Basis::CATALOG.frame, Basis::CATALOG.origin),
        (basis.frame, basis.origin),
    )?;
    let in_scale = |tdb: f64| basis.scale.from_tdb(tdb, engine);
    // The UTC target is the engine's, for tools whose ephemeris task takes one; with no
    // engine (an identity conversion) the target in UTC is simply not provided.
    let utc = engine.mjd_utc_of_tdb(c.target_mjd_tdb).ok();
    let k = 1.0 / basis.dist.to_au();
    Ok(ToolInput {
        frame: crate::convert::frame_label(basis.frame).to_string(),
        origin: crate::convert::origin_label(basis.origin).to_string(),
        time_scale: basis.scale,
        distance_unit: basis.dist,
        epoch_mjd: in_scale(c.epoch_mjd_tdb)?,
        target_mjd: in_scale(c.target_mjd_tdb)?,
        target_mjd_utc: utc,
        pos: [s[0] * k, s[1] * k, s[2] * k],
        vel: [s[3] * k, s[4] * k, s[5] * k],
    })
}

/// The identity input: the catalog state as it is. A claim, checked here against the contract.
pub fn identity_inputs(c: &CatalogState, contract: &ToolContract) -> Result<ToolInput, String> {
    let basis = contract.sky_input.unwrap_or(contract.input);
    if basis != Basis::CATALOG {
        return Err(format!(
            "{}: an identity input is declared but the contract's input basis is {basis:?}, not the catalog's",
            contract.id
        ));
    }
    prepare_input(c, Basis::CATALOG, &NoEngine)
}

/// Refuse, by name, a native state whose labels differ from the contract's.
pub fn check_state_labels(contract: &ToolContract, s: &NativeState) -> Result<(), String> {
    let want = contract.state_out.ok_or_else(|| {
        format!(
            "{}: the tool declares no propagated state, but a result carries one",
            contract.id
        )
    })?;
    let got = Basis {
        frame: s.frame,
        origin: s.origin,
        scale: s.scale,
        dist: s.dist,
    };
    if got != want {
        return Err(format!(
            "{}: the native state is labelled {got:?} but the tool's contract declares {want:?}",
            contract.id
        ));
    }
    Ok(())
}

/// Refuse, by name, a native sky position whose labels differ from the contract's.
pub fn check_sky_labels(contract: &ToolContract, s: &NativeSky) -> Result<(), String> {
    let want = contract.sky_out.ok_or_else(|| {
        format!(
            "{}: the tool declares no sky position, but a result carries one",
            contract.id
        )
    })?;
    if s.angle != want.angle {
        return Err(format!(
            "{}: the native sky angle unit is {:?} but the contract declares {:?}",
            contract.id, s.angle, want.angle
        ));
    }
    if s.range.map(|(_, u)| u) != want.range && s.range.is_some() {
        return Err(format!(
            "{}: the native range unit is {:?} but the contract declares {:?}",
            contract.id,
            s.range.map(|(_, u)| u),
            want.range
        ));
    }
    let has_lt = s.light_time_d.is_some();
    if has_lt && want.light_time == LightTime::NotReported {
        return Err(format!(
            "{}: the result carries a light time but the contract declares none",
            contract.id
        ));
    }
    let relativistic = s.light_time_includes.is_some();
    if has_lt && relativistic != (want.light_time == LightTime::Relativistic) {
        return Err(format!(
            "{}: the light-time model label ({}) differs from the contract's ({:?})",
            contract.id,
            if relativistic {
                "relativistic"
            } else {
                "Newtonian"
            },
            want.light_time
        ));
    }
    Ok(())
}

/// The identity output of a state: labels checked, the position as labelled, which must be the
/// comparable basis.
pub fn identity_outputs(
    contract: &ToolContract,
    n: &NativeResult,
) -> Result<ComparableResult, String> {
    match n {
        NativeResult::State(s) => {
            check_state_labels(contract, s)?;
            if contract.state_out != Some(Basis::CATALOG) {
                return Err(format!(
                    "{}: an identity output is declared but the contract's state basis is {:?}",
                    contract.id, contract.state_out
                ));
            }
            Ok(ComparableResult::State {
                pos_au: s.pos_au(),
                epoch_mjd_tdb: s.epoch_mjd_tdb(&NoEngine)?,
            })
        }
        NativeResult::Sky(s) => sky_outputs(contract, s),
    }
}

/// A sky result in radians and au (the unit conversions of a sky position are
/// the contract's declared units, applied once).
pub fn sky_outputs(contract: &ToolContract, s: &NativeSky) -> Result<ComparableResult, String> {
    check_sky_labels(contract, s)?;
    // A geometric range and a relativistic light time describe one distance: they agree to
    // the Shapiro delay (1e-4 of the range here). If they do not, the state the tool's fields
    // were read from is not what the runner took it for, and the row is refused by name.
    if let (Some(range), Some(lt)) = (s.range_au(), s.light_time_d)
        && s.light_time_includes.is_some()
        && !(range > 0.0 && (range - lt * crate::convert::C_AU_PER_DAY).abs() <= 1e-4 * range)
    {
        return Err(format!(
            "{}: the geometric range {range} au disagrees with the light time {lt} d beyond the \
             relativistic delay: the tool's state fields are not what the runner read",
            contract.id
        ));
    }
    Ok(ComparableResult::Sky {
        ra_rad: s.ra_rad(),
        dec_rad: s.dec_rad(),
        range_au: s.range_au(),
        light_time_d: s.comparable_light_time_d(),
    })
}

/// The label a runner writes for the frame and origin of a fitted state, as the contract spells
/// it: `<frame>/<origin>` (for example `ecliptic_j2000/sun`).
pub fn fit_state_label(contract: &ToolContract) -> Result<String, String> {
    let f = contract
        .fit_out
        .ok_or_else(|| format!("{}: the tool declares no fitted orbit", contract.id))?;
    Ok(format!(
        "{}/{}",
        crate::convert::frame_label(f.frame),
        crate::convert::origin_label(f.origin)
    ))
}

/// Refuse, by name, a fitted-state label that differs from the contract's.
pub fn check_fit_state_label(contract: &ToolContract, label: &str) -> Result<(), String> {
    let want = fit_state_label(contract)?;
    if label != want {
        return Err(format!(
            "{}: the fitted state is labelled `{label}` but the tool's contract declares `{want}`",
            contract.id
        ));
    }
    Ok(())
}

/// A state result moved to the comparable basis by the engine.
pub fn engine_outputs(
    contract: &ToolContract,
    n: &NativeResult,
    engine: &dyn Engine,
) -> Result<ComparableResult, String> {
    match n {
        NativeResult::State(s) => {
            check_state_labels(contract, s)?;
            let p = s.pos_au();
            let epoch = s.epoch_mjd_tdb(engine)?;
            let moved = engine.move_state(
                epoch,
                [p[0], p[1], p[2], 0.0, 0.0, 0.0],
                (s.frame, s.origin),
                (Basis::CATALOG.frame, Basis::CATALOG.origin),
            )?;
            Ok(ComparableResult::State {
                pos_au: [moved[0], moved[1], moved[2]],
                epoch_mjd_tdb: epoch,
            })
        }
        NativeResult::Sky(s) => sky_outputs(contract, s),
    }
}

/// One adapter per tool.
pub trait ToolAdapter {
    /// The tool's declared native conventions.
    const CONTRACT: ToolContract;
    /// The catalog state as the tool's native input; an explicit identity where it needs none.
    fn convert_inputs(c: &CatalogState, engine: &dyn Engine) -> Result<ToolInput, String>;
    /// The tool's labelled native result as the comparable one; an explicit identity where it
    /// needs none. Refuses, by name, labels that differ from [`Self::CONTRACT`].
    fn convert_outputs(n: &NativeResult, engine: &dyn Engine) -> Result<ComparableResult, String>;
}

/// A registered adapter, object-safe.
pub struct Registered {
    pub contract: &'static ToolContract,
    pub convert_inputs: fn(&CatalogState, &dyn Engine) -> Result<ToolInput, String>,
    pub convert_outputs: fn(&NativeResult, &dyn Engine) -> Result<ComparableResult, String>,
    /// The input conversion is the explicit identity.
    pub identity_inputs: bool,
    /// The output conversion is the explicit identity.
    pub identity_outputs: bool,
}

const SSB: FitOrigin = FitOrigin::Ssb;
const SUN: FitOrigin = FitOrigin::Sun;
const ICRF: FitFrame = FitFrame::Icrf;
const ECL: FitFrame = FitFrame::Ecliptic;

/// OpenOrb prints its output epoch (an MJD in TT) with 8 decimals: measured on a fresh call and
/// the run5 inputs (`fixtures/known-answers/oorb_printed_output.txt`), 1e-8 d = 864 us.
pub const OORB_EPOCH_DECIMALS: i32 = 8;
const OORB_EPOCH_RESOLUTION_US: f64 = 864.0;
/// Its ephemeris epoch (MJD UTC) is printed with 10 decimals: 1e-10 d = 8.64 us.
pub const OORB_SKY_EPOCH_DECIMALS: i32 = 10;
const OORB_SKY_EPOCH_RESOLUTION_US: f64 = 8.64;

const EXACT: EpochReporting = EpochReporting {
    reports: true,
    resolution_us: 0.0,
    sky_resolution_us: 0.0,
    sky_independent: true,
    independent: true,
    note: "reports the epoch of its own output object",
};

/// The state's epoch is the tool's own, its sky evaluation is at the instant it is asked and reports
/// none (GRSS evaluates at `tEval`, an input).
const STATE_ONLY: EpochReporting = EpochReporting {
    reports: true,
    resolution_us: 0.0,
    sky_resolution_us: 0.0,
    sky_independent: false,
    independent: true,
    note: "reports the epoch of its propagated state; its sky evaluation reports none of its own",
};

/// jorbit integrates to the Julian dates it is handed and returns positions: it carries no epoch
/// of its own for the harness to check.
const REQUESTED_ONLY: EpochReporting = EpochReporting {
    reports: false,
    resolution_us: 0.0,
    sky_resolution_us: 0.0,
    sky_independent: false,
    independent: false,
    note: "evaluates at the requested instant; reports no independent epoch",
};

/// An identity-in, identity-out adapter whose contract is the catalog basis.
macro_rules! identity_adapter {
    ($name:ident, $contract:expr) => {
        pub struct $name;
        impl ToolAdapter for $name {
            const CONTRACT: ToolContract = $contract;
            fn convert_inputs(c: &CatalogState, _: &dyn Engine) -> Result<ToolInput, String> {
                identity_inputs(c, &Self::CONTRACT)
            }
            fn convert_outputs(
                n: &NativeResult,
                _: &dyn Engine,
            ) -> Result<ComparableResult, String> {
                identity_outputs(&Self::CONTRACT, n)
            }
        }
    };
}

/// An engine-in, engine-out adapter: the input is prepared in the contract's basis and the
/// output moved to the comparable one.
macro_rules! engine_adapter {
    ($name:ident, $contract:expr) => {
        pub struct $name;
        impl ToolAdapter for $name {
            const CONTRACT: ToolContract = $contract;
            fn convert_inputs(c: &CatalogState, e: &dyn Engine) -> Result<ToolInput, String> {
                let k = &Self::CONTRACT;
                prepare_input(c, k.sky_input.unwrap_or(k.input), e)
            }
            fn convert_outputs(
                n: &NativeResult,
                e: &dyn Engine,
            ) -> Result<ComparableResult, String> {
                engine_outputs(&Self::CONTRACT, n, e)
            }
        }
    };
}

const CATALOG_STATE_OUT: Option<Basis> = Some(Basis::CATALOG);
const fn sky(angle: Angle, range: Option<Dist>, light_time: LightTime) -> Option<SkyConvention> {
    Some(SkyConvention {
        angle,
        range,
        light_time,
    })
}
const fn fit(
    frame: FitFrame,
    origin: FitOrigin,
    cov_frame: FitFrame,
    s: Scale,
) -> Option<FitConvention> {
    Some(FitConvention {
        frame,
        origin,
        cov_frame,
        epoch_scale: s,
    })
}

// ASSIST: the catalog state in, ICRF about the SSB out (rebound's frame), propagation only.
// It reports the integration time of its simulation (the rebound clock, a day count from JD
// 2451545 TDB-ish offset it is given): the epoch it reports is the one the harness checks.
identity_adapter!(
    Assist,
    ToolContract {
        id: "assist",
        external: true,
        input: Basis::CATALOG,
        sky_input: None,
        state_out: CATALOG_STATE_OUT,
        sky_out: None,
        fit_out: None,
        epoch: EXACT,
        nongrav: NonGravModel::JplHeld,
        light_time_model: "not applicable: state propagation only",
        fit_covariance: false,
        starts_from_state: true,
    }
);

// find_orb propagates the orbit it fits itself: it cannot start from a given state, so it takes
// the observations and is not compared on propagation. Its fit is ecliptic about the Sun, TT.
identity_adapter!(
    FindOrb,
    ToolContract {
        id: "findorb",
        external: true,
        input: Basis::CATALOG,
        sky_input: None,
        state_out: None,
        sky_out: sky(Angle::Deg, Some(Dist::Au), LightTime::NotReported),
        fit_out: fit(ECL, SUN, ECL, Scale::Tt),
        epoch: EXACT,
        nongrav: NonGravModel::None,
        light_time_model: "find_orb own; not reported in the result",
        fit_covariance: true,
        starts_from_state: false,
    }
);

// OpenOrb reads a heliocentric equatorial orbit with epochs in TT and writes a heliocentric
// ecliptic state in TT. Its epoch is printed to a fixed number of digits.
engine_adapter!(
    OpenOrb,
    ToolContract {
        id: "oorb",
        external: true,
        input: Basis::new(ICRF, SUN, Scale::Tt),
        sky_input: None,
        state_out: Some(Basis::new(ECL, SUN, Scale::Tt)),
        sky_out: sky(Angle::Deg, Some(Dist::Au), LightTime::NotReported),
        fit_out: None,
        epoch: EpochReporting {
            reports: true,
            resolution_us: OORB_EPOCH_RESOLUTION_US,
            sky_resolution_us: OORB_SKY_EPOCH_RESOLUTION_US,
            sky_independent: true,
            independent: true,
            note: "prints its propagated epoch (MJD TT) to 8 decimals and its ephemeris epoch (MJD UTC) to 10",
        },
        nongrav: NonGravModel::None,
        light_time_model: "iterative Newtonian solution (default from commit 2334c5c; at most 3 mas from the single-step commit, measured)",
        fit_covariance: false,
        starts_from_state: true,
    }
);

// OrbFit's differential correction is seeded with a heliocentric ecliptic J2000 orbit (its own
// ECLM J2000), epoch in TT; it writes its fit in the same frame and scale, with its own
// non-gravitational A2.
engine_adapter!(
    OrbFit,
    ToolContract {
        id: "orbfit",
        external: true,
        input: Basis::new(ECL, SUN, Scale::Tt),
        sky_input: None,
        state_out: None,
        sky_out: None,
        fit_out: fit(ECL, SUN, ECL, Scale::Tt),
        epoch: EXACT,
        nongrav: NonGravModel::FittedA2,
        light_time_model: "not applicable: orbit fit only",
        fit_covariance: true,
        starts_from_state: true,
    }
);

// layup fits from observations; its fit is equatorial about the barycentre, with its own
// non-gravitational ladder.
identity_adapter!(
    Layup,
    ToolContract {
        id: "layup",
        external: true,
        input: Basis::CATALOG,
        sky_input: None,
        state_out: None,
        sky_out: None,
        fit_out: fit(ICRF, SSB, ICRF, Scale::Tdb),
        epoch: EXACT,
        nongrav: NonGravModel::OwnLadder,
        light_time_model: "not applicable: orbit fit only",
        fit_covariance: true,
        starts_from_state: true,
    }
);

// GRSS: equatorial barycentric TDB au in and out, sky in arcseconds with a relativistic light
// time, JPL's terms held (it has no delay term).
identity_adapter!(
    Grss,
    ToolContract {
        id: "grss",
        external: true,
        input: Basis::CATALOG,
        sky_input: None,
        state_out: CATALOG_STATE_OUT,
        sky_out: sky(Angle::Arcsec, Some(Dist::Au), LightTime::Relativistic),
        fit_out: fit(ICRF, SSB, ICRF, Scale::Tdb),
        epoch: STATE_ONLY,
        nongrav: NonGravModel::JplHeldNoDt,
        light_time_model: "relativistic (Shapiro) light time, solved by GRSS",
        fit_covariance: true,
        starts_from_state: true,
    }
);

// adam-core (Python): its ephemeris takes an ecliptic barycentric orbit; it writes the frame it
// was given back (the harness reads the label).
engine_adapter!(
    AdamCore,
    ToolContract {
        id: "adam-core",
        external: true,
        input: Basis::CATALOG,
        sky_input: Some(Basis::new(ECL, SSB, Scale::Tdb)),
        state_out: CATALOG_STATE_OUT,
        sky_out: sky(Angle::Deg, Some(Dist::Au), LightTime::NotReported),
        fit_out: fit(ICRF, SSB, ICRF, Scale::Tdb),
        epoch: EXACT,
        nongrav: NonGravModel::None,
        light_time_model: "adam-core own (aberration and light time as the tool computes them)",
        fit_covariance: true,
        starts_from_state: true,
    }
);

// adam-core (Rust): the same engine conventions as the Python one.
engine_adapter!(
    AdamCoreRust,
    ToolContract {
        id: "adam-core-rust",
        external: true,
        input: Basis::CATALOG,
        sky_input: Some(Basis::new(ECL, SSB, Scale::Tdb)),
        state_out: CATALOG_STATE_OUT,
        sky_out: sky(Angle::Deg, Some(Dist::Au), LightTime::NotReported),
        fit_out: fit(ICRF, SSB, ICRF, Scale::Tdb),
        epoch: EXACT,
        nongrav: NonGravModel::None,
        light_time_model: "adam-core own (aberration and light time as the tool computes them)",
        fit_covariance: true,
        starts_from_state: true,
    }
);

// kete takes an equatorial barycentric state (identity in) and returns its propagated state in
// the ecliptic about the barycentre (its fit about the Sun, labelled per state): the output is
// moved by the engine.
pub struct Kete;
impl ToolAdapter for Kete {
    const CONTRACT: ToolContract = ToolContract {
        id: "kete",
        external: true,
        input: Basis::CATALOG,
        sky_input: None,
        state_out: Some(Basis::new(ECL, SSB, Scale::Tdb)),
        sky_out: sky(Angle::Deg, Some(Dist::Au), LightTime::NotReported),
        fit_out: fit(ECL, SUN, ECL, Scale::Tdb),
        epoch: EpochReporting {
            reports: true,
            // kete's state epoch is an f64 Julian date: 2.46e6 days has a spacing of 4.66e-10 d.
            resolution_us: 40.3,
            sky_resolution_us: 0.0,
            sky_independent: false,
            independent: true,
            note: "reports the epoch of its State (an f64 JD, 40 us step); its sky evaluation reports none",
        },
        nongrav: NonGravModel::JplHeld,
        light_time_model: "runner-composed from kete calls: three two-body step-backs with kete's own c, Newtonian",
        fit_covariance: false,
        starts_from_state: true,
    };
    fn convert_inputs(c: &CatalogState, _: &dyn Engine) -> Result<ToolInput, String> {
        identity_inputs(c, &Self::CONTRACT)
    }
    fn convert_outputs(n: &NativeResult, e: &dyn Engine) -> Result<ComparableResult, String> {
        engine_outputs(&Self::CONTRACT, n, e)
    }
}

// jorbit: equatorial barycentric TDB au, sky in radians.
identity_adapter!(
    Jorbit,
    ToolContract {
        id: "jorbit",
        external: true,
        input: Basis::CATALOG,
        sky_input: None,
        state_out: CATALOG_STATE_OUT,
        sky_out: sky(Angle::Rad, None, LightTime::NotReported),
        fit_out: None,
        epoch: REQUESTED_ONLY,
        nongrav: NonGravModel::None,
        light_time_model: "jorbit own (light travel time from dense output)",
        fit_covariance: false,
        starts_from_state: true,
    }
);

// empyrean's channels: the engine's own convention is the catalog's.
macro_rules! channel {
    ($name:ident, $id:literal) => {
        identity_adapter!(
            $name,
            ToolContract {
                id: $id,
                external: false,
                input: Basis::CATALOG,
                sky_input: None,
                state_out: CATALOG_STATE_OUT,
                sky_out: sky(Angle::Rad, Some(Dist::Au), LightTime::Newtonian),
                fit_out: fit(ICRF, SSB, ICRF, Scale::Tdb),
                epoch: EXACT,
                nongrav: NonGravModel::JplHeld,
                light_time_model: "engine own, Newtonian",
                fit_covariance: true,
                starts_from_state: true,
            }
        );
    };
}
channel!(EmpyreanRust, "rust");
channel!(EmpyreanPython, "python");
channel!(EmpyreanC, "c");
channel!(EmpyreanCli, "cli");
channel!(EmpyreanCore, "core");

macro_rules! register {
    ($($t:ty),* $(,)?) => {
        /// Every registered adapter.
        pub const ADAPTERS: &[Registered] = &[$(Registered {
            contract: &<$t as ToolAdapter>::CONTRACT,
            convert_inputs: <$t as ToolAdapter>::convert_inputs,
            convert_outputs: <$t as ToolAdapter>::convert_outputs,
            identity_inputs: identity_flag::<$t>(true),
            identity_outputs: identity_flag::<$t>(false),
        }),*];
    };
}

/// Whether an adapter's contract needs no conversion in (`inputs`) or out: its basis is the
/// catalog's. The known-answer tests hold identity adapters to this.
const fn identity_flag<T: ToolAdapter>(inputs: bool) -> bool {
    let c = &T::CONTRACT;
    if inputs {
        let b = match c.sky_input {
            Some(b) => b,
            None => c.input,
        };
        basis_is_catalog(&b)
    } else {
        match c.state_out {
            Some(b) => basis_is_catalog(&b),
            None => true,
        }
    }
}

const fn basis_is_catalog(b: &Basis) -> bool {
    matches!(b.frame, FitFrame::Icrf)
        && matches!(b.origin, FitOrigin::Ssb)
        && matches!(b.scale, Scale::Tdb)
        && matches!(b.dist, Dist::Au)
}

register!(
    Assist,
    FindOrb,
    OpenOrb,
    OrbFit,
    Layup,
    Grss,
    AdamCore,
    AdamCoreRust,
    Kete,
    Jorbit,
    EmpyreanRust,
    EmpyreanPython,
    EmpyreanC,
    EmpyreanCli,
    EmpyreanCore,
);

/// The adapter registered for a tool id (`adam_core_rust` and `adam-core-rust` are one id).
pub fn adapter(id: &str) -> Option<&'static Registered> {
    let id = id.replace('_', "-");
    ADAPTERS.iter().find(|a| a.contract.id == id)
}

/// The adapter for a tool id, or an error naming the tool that has none.
pub fn adapter_for(id: &str) -> Result<&'static Registered, String> {
    adapter(id).ok_or_else(|| format!("{id}: no adapter is registered for this tool"))
}

/// A fit epoch as a TDB MJD: the tool's own MJD in the scale it labels it with (`tdb`, `tt` or
/// `utc`), moved by the engine. Any other label is refused by name.
pub fn epoch_to_mjd_tdb(mjd: f64, scale: &str, engine: &dyn Engine) -> Result<f64, String> {
    match scale.to_ascii_lowercase().as_str() {
        "tdb" => Ok(mjd),
        "tt" => engine.mjd_tdb_of_tt(mjd),
        "utc" => engine.mjd_tdb_of_utc(mjd),
        other => Err(format!("unknown epoch time scale `{other}` (tdb, tt, utc)")),
    }
}

/// The tools whose input the harness prepares in a convention other than the catalog's.
pub fn prepared_tools() -> impl Iterator<Item = &'static Registered> {
    ADAPTERS
        .iter()
        .filter(|a| a.contract.starts_from_state && !a.identity_inputs)
}

#[cfg(feature = "distribution")]
mod with_engine {
    use super::*;

    /// The engine context as the conversion engine.
    pub struct ContextEngine<'c>(pub &'c empyrean::Context);

    impl Engine for ContextEngine<'_> {
        fn move_state(
            &self,
            epoch_mjd_tdb: f64,
            state: [f64; 6],
            from: (FitFrame, FitOrigin),
            to: (FitFrame, FitOrigin),
        ) -> Result<[f64; 6], String> {
            crate::convert::move_state(self.0, epoch_mjd_tdb, state, from, to)
        }
        fn mjd_utc_of_tdb(&self, mjd_tdb: f64) -> Result<f64, String> {
            empyrean::Epoch::new(mjd_tdb, empyrean::TimeScale::TDB)
                .mjd_utc()
                .map_err(|e| format!("engine time conversion: {e}"))
        }
        fn mjd_tdb_of_utc(&self, mjd_utc: f64) -> Result<f64, String> {
            empyrean::Epoch::new(mjd_utc, empyrean::TimeScale::UTC)
                .mjd_tdb()
                .map_err(|e| format!("engine time conversion: {e}"))
        }
    }
}

#[cfg(feature = "distribution")]
pub use with_engine::ContextEngine;

#[cfg(test)]
mod tests {
    use super::*;

    fn catalog() -> CatalogState {
        CatalogState {
            epoch_mjd_tdb: 61200.25,
            target_mjd_tdb: 61230.25,
            pos: [-0.9, 0.5, 0.18],
            vel: [-0.008, -0.011, -0.004],
        }
    }

    fn native_state(b: Basis, pos: [f64; 3]) -> NativeState {
        NativeState {
            frame: b.frame,
            origin: b.origin,
            scale: b.scale,
            dist: b.dist,
            epoch_mjd: 61230.25,
            pos,
        }
    }

    #[test]
    fn every_registered_tool_and_channel_has_an_adapter() {
        // The report's registry (every non-reference tool) and the runner directories are the
        // two lists a tool can be registered in; each id on either must have an adapter.
        for t in crate::tool_registry::externals() {
            assert!(
                adapter(t.slug).is_some(),
                "tool `{}` is in the registry and has no adapter",
                t.slug
            );
        }
        let runners = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("runners");
        // Directories under runners/ that are helpers, not tools.
        const HELPERS: &[&str] = &["seed_golden", "sigmafill", "sunstate", "toolinputs"];
        let mut n = 0;
        for e in std::fs::read_dir(&runners).unwrap() {
            let e = e.unwrap();
            if !e.file_type().unwrap().is_dir() {
                continue;
            }
            let name = e.file_name().into_string().unwrap();
            if HELPERS.contains(&name.as_str()) || name.starts_with('.') {
                continue;
            }
            n += 1;
            assert!(
                adapter(&name).is_some(),
                "the runner directory `runners/{name}` has no adapter"
            );
        }
        assert!(n >= 14, "the runner directories were read: {n}");
        for c in ["rust", "python", "c", "cli", "core"] {
            assert!(adapter(c).is_some(), "channel `{c}` has no adapter");
        }
    }

    #[test]
    fn adapter_ids_are_unique_and_match_their_contract() {
        let mut seen = std::collections::HashSet::new();
        for a in ADAPTERS {
            assert!(
                seen.insert(a.contract.id),
                "duplicate adapter {}",
                a.contract.id
            );
        }
        assert_eq!(ADAPTERS.len(), 15);
    }

    #[test]
    fn the_unregistered_tool_is_refused_by_name() {
        let e = adapter_for("nonesuch").err().unwrap();
        assert!(e.contains("nonesuch"), "{e}");
    }

    #[test]
    fn identity_inputs_return_the_catalog_state_exactly() {
        let c = catalog();
        for a in ADAPTERS.iter().filter(|a| a.identity_inputs) {
            let i = (a.convert_inputs)(&c, &NoEngine).unwrap();
            assert_eq!(i.pos, c.pos, "{}", a.contract.id);
            assert_eq!(i.vel, c.vel, "{}", a.contract.id);
            assert_eq!(i.epoch_mjd, c.epoch_mjd_tdb, "{}", a.contract.id);
            assert_eq!(i.target_mjd, c.target_mjd_tdb, "{}", a.contract.id);
            assert_eq!((i.frame.as_str(), i.origin.as_str()), ("icrf", "ssb"));
        }
    }

    #[test]
    fn identity_outputs_return_the_labelled_position_exactly() {
        for a in ADAPTERS.iter().filter(|a| a.identity_outputs) {
            let Some(b) = a.contract.state_out else {
                continue;
            };
            let n = NativeResult::State(native_state(b, [0.3, -0.4, 0.5]));
            match (a.convert_outputs)(&n, &NoEngine).unwrap() {
                ComparableResult::State { pos_au, .. } => {
                    assert_eq!(pos_au, [0.3, -0.4, 0.5], "{}", a.contract.id)
                }
                other => panic!("{}: {other:?}", a.contract.id),
            }
        }
    }

    #[test]
    fn an_identity_claim_on_a_non_catalog_basis_is_refused() {
        // Planted violation: a contract that declares an ecliptic input but is served by the
        // identity conversion.
        let mut k = EmpyreanRust::CONTRACT;
        k.input = Basis::new(ECL, SSB, Scale::Tdb);
        let e = identity_inputs(&catalog(), &k).unwrap_err();
        assert!(e.contains("rust") && e.contains("identity"), "{e}");
        let mut k = EmpyreanRust::CONTRACT;
        k.state_out = Some(Basis::new(ICRF, SUN, Scale::Tdb));
        let n = NativeResult::State(native_state(Basis::new(ICRF, SUN, Scale::Tdb), [1.0; 3]));
        let e = identity_outputs(&k, &n).unwrap_err();
        assert!(e.contains("rust") && e.contains("identity"), "{e}");
    }

    #[test]
    fn a_label_that_differs_from_the_contract_is_refused_by_name() {
        // GRSS is declared ICRF about the SSB; a result labelled ecliptic is refused.
        let n = NativeResult::State(native_state(Basis::new(ECL, SSB, Scale::Tdb), [1.0; 3]));
        let e = (adapter("grss").unwrap().convert_outputs)(&n, &NoEngine).unwrap_err();
        assert!(e.contains("grss") && e.contains("contract"), "{e}");
        // Each label is checked: origin, scale, unit.
        for b in [
            Basis::new(ICRF, SUN, Scale::Tdb),
            Basis::new(ICRF, SSB, Scale::Tt),
            Basis {
                dist: Dist::Km,
                ..Basis::CATALOG
            },
        ] {
            let n = NativeResult::State(native_state(b, [1.0; 3]));
            assert!((adapter("grss").unwrap().convert_outputs)(&n, &NoEngine).is_err());
        }
        // A sky in the wrong angle unit, and a light-time model that differs.
        let sky = NativeSky {
            epoch: None,
            angle: Angle::Deg,
            ra: 1.0,
            dec: 1.0,
            range: None,
            light_time_d: None,
            light_time_includes: None,
        };
        let e =
            (adapter("grss").unwrap().convert_outputs)(&NativeResult::Sky(sky.clone()), &NoEngine)
                .unwrap_err();
        assert!(e.contains("angle unit"), "{e}");
        let newtonian_lt = NativeSky {
            angle: Angle::Arcsec,
            light_time_d: Some(0.01),
            ..sky.clone()
        };
        let e =
            (adapter("grss").unwrap().convert_outputs)(&NativeResult::Sky(newtonian_lt), &NoEngine)
                .unwrap_err();
        assert!(e.contains("light-time model"), "{e}");
        let ok = NativeSky {
            angle: Angle::Arcsec,
            light_time_d: Some(0.01),
            light_time_includes: Some("relativistic_delay".into()),
            ..sky
        };
        assert!(
            (adapter("grss").unwrap().convert_outputs)(&NativeResult::Sky(ok), &NoEngine).is_ok()
        );
    }

    #[test]
    fn epoch_tolerance_is_the_larger_of_50_us_and_the_declared_resolution() {
        assert_eq!(epoch_tolerance_us(&Grss::CONTRACT), 50.0);
        let oorb = epoch_tolerance_us(&OpenOrb::CONTRACT);
        assert!(oorb > 50.0, "{oorb}");
        assert!(
            ADAPTERS
                .iter()
                .all(|a| epoch_tolerance_us(a.contract) >= EPOCH_TOLERANCE_FLOOR_US)
        );
    }

    #[test]
    fn a_fit_epoch_is_moved_to_tdb_by_its_label_and_an_unknown_label_is_refused() {
        assert_eq!(epoch_to_mjd_tdb(60000.0, "tdb", &NoEngine), Ok(60000.0));
        // TT and UTC need the engine: without one it is an error, never a series or a guess.
        assert!(epoch_to_mjd_tdb(60000.0, "TT", &NoEngine).is_err());
        assert!(epoch_to_mjd_tdb(60000.0, "utc", &NoEngine).is_err());
        let e = epoch_to_mjd_tdb(60000.0, "ut1", &NoEngine).unwrap_err();
        assert!(e.contains("ut1"), "{e}");
    }

    #[test]
    fn a_fitted_state_label_must_be_the_contracts() {
        let k = &FindOrb::CONTRACT;
        assert_eq!(fit_state_label(k).unwrap(), "ecliptic_j2000/sun");
        assert!(check_fit_state_label(k, "ecliptic_j2000/sun").is_ok());
        let e = check_fit_state_label(k, "icrf/ssb").unwrap_err();
        assert!(e.contains("findorb") && e.contains("icrf/ssb"), "{e}");
        let e = check_fit_state_label(k, "heliocentric ecliptic J2000, au and au/day").unwrap_err();
        assert!(e.contains("findorb"), "{e}");
        // A tool with no fit declares no label.
        assert!(fit_state_label(&Assist::CONTRACT).is_err());
    }

    /// The declared OpenOrb epoch resolution is the printed digits, measured: every epoch in the
    /// captured output has exactly `OORB_EPOCH_DECIMALS` decimals and the declared resolution is
    /// one unit of the last.
    #[test]
    fn openorbs_declared_epoch_resolution_matches_the_digits_it_prints() {
        let text = include_str!("../fixtures/known-answers/oorb_printed_output.txt");
        let mut n = 0;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let epoch = line.split_whitespace().nth(7).expect("the epoch column");
            let decimals = epoch.split('.').nth(1).expect("a decimal point").len() as i32;
            assert_eq!(decimals, OORB_EPOCH_DECIMALS, "{line}");
            n += 1;
        }
        assert!(n >= 6, "{n}");
        let step_us = 10f64.powi(-OORB_EPOCH_DECIMALS) * 86_400.0e6;
        assert!(
            (OpenOrb::CONTRACT.epoch.resolution_us - step_us).abs() < 1.0,
            "{step_us}"
        );
    }

    #[test]
    fn every_tool_tolerance_is_max_50_us_and_half_the_printed_step() {
        // OpenOrb prints its propagated epoch to 1e-8 d (864 us): half a step is 432 us; its sky
        // epoch to 1e-10 d (8.64 us): half is 4.3 us, under the 50 us floor.
        assert_eq!(epoch_tolerance_us(&OpenOrb::CONTRACT), 432.0);
        assert_eq!(sky_epoch_tolerance_us(&OpenOrb::CONTRACT), 50.0);
        for a in ADAPTERS {
            let c = a.contract;
            assert_eq!(
                epoch_tolerance_us(c),
                (c.epoch.resolution_us / 2.0).max(50.0),
                "{}",
                c.id
            );
            assert!(epoch_tolerance_us(c) >= 50.0 && sky_epoch_tolerance_us(c) >= 50.0);
        }
        // kete's state epoch is an f64 JD with a 40 us step: half is under the floor.
        assert!((Kete::CONTRACT.epoch.resolution_us - 40.3).abs() < 0.5);
    }

    #[test]
    fn every_contract_declares_its_light_time_model() {
        for a in ADAPTERS {
            assert!(
                !a.contract.light_time_model.trim().is_empty(),
                "{}",
                a.contract.id
            );
        }
        assert!(OpenOrb::CONTRACT.light_time_model.contains("iterative"));
    }

    #[test]
    fn jorbit_declares_it_reports_no_independent_epoch_and_every_other_fitting_or_propagating_tool_does()
     {
        let j = &Jorbit::CONTRACT.epoch;
        assert!(
            !j.independent
                && j.note == "evaluates at the requested instant; reports no independent epoch"
        );
        for a in ADAPTERS.iter().filter(|a| a.contract.id != "jorbit") {
            assert!(a.contract.epoch.independent, "{}", a.contract.id);
        }
    }

    #[test]
    fn kete_declares_it_writes_no_covariance() {
        let by_id = |id: &str| adapter(id).unwrap().contract.fit_covariance;
        assert!(!by_id("kete"));
        assert!(by_id("grss"));
    }

    /// OpenOrb's printed ephemeris epoch (MJD UTC, column 3) has the 10 decimals the contract
    /// declares; captured from fresh calls on the run7 inputs.
    #[test]
    fn openorbs_declared_sky_epoch_resolution_matches_the_digits_it_prints() {
        let text = include_str!("../fixtures/known-answers/oorb_printed_ephemeris.txt");
        let mut n = 0;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let epoch = line.split_whitespace().nth(2).expect("the epoch column");
            let decimals = epoch.split('.').nth(1).expect("a decimal point").len() as i32;
            assert_eq!(decimals, OORB_SKY_EPOCH_DECIMALS, "{line}");
            n += 1;
        }
        assert!(n >= 5, "{n}");
        let step_us = 10f64.powi(-OORB_SKY_EPOCH_DECIMALS) * 86_400.0e6;
        assert!((OpenOrb::CONTRACT.epoch.sky_resolution_us - step_us).abs() < 0.01);
    }

    /// Contract rule 2: the harness holds no TT-TDB series of its own. The terms of the old
    /// two-term series (357.53 deg, 0.98560028 deg/day, 0.001657 s) appear nowhere in `src/`.
    #[test]
    fn the_harness_holds_no_tt_tdb_series() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut stack = vec![src];
        let mut files = 0;
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().and_then(|x| x.to_str()) == Some("rs")
                    && p.file_name().and_then(|x| x.to_str()) != Some("adapter.rs")
                {
                    let t = std::fs::read_to_string(&p).unwrap();
                    for needle in ["357.53", "0.985_600_28", "0.001_657", "0.001657"] {
                        assert!(!t.contains(needle), "{} holds {needle}", p.display());
                    }
                    // Nor a leap-second table: the first entries of the IERS list (1972-01-01 and
                    // 1972-07-01, MJD 41317 and 41499) and the "LEAP" tables by name.
                    let is_this_test = p.file_name().and_then(|x| x.to_str()) == Some("adapter.rs");
                    if !is_this_test {
                        assert!(
                            !(t.contains("41317") && t.contains("41499")),
                            "{} holds a leap-second table",
                            p.display()
                        );
                        assert!(
                            !t.contains("LEAP_SECONDS"),
                            "{} holds LEAP_SECONDS",
                            p.display()
                        );
                    }
                    files += 1;
                }
            }
        }
        assert!(files > 10, "{files}");
    }

    #[test]
    fn find_orb_cannot_start_from_a_state_and_every_other_tool_can() {
        for a in ADAPTERS {
            assert_eq!(
                a.contract.starts_from_state,
                a.contract.id != "findorb",
                "{}",
                a.contract.id
            );
        }
    }

    #[test]
    fn the_converting_adapters_are_the_ones_whose_runners_used_to_convert() {
        let mut ids: Vec<&str> = prepared_tools().map(|a| a.contract.id).collect();
        ids.sort_unstable();
        assert_eq!(ids, ["adam-core", "adam-core-rust", "oorb", "orbfit"]);
    }

    #[cfg(feature = "kernel-tests")]
    mod with_engine {
        use super::*;

        fn ctx() -> empyrean::Context {
            assert_eq!(
                std::env::var("EMPYREAN_OFFLINE").as_deref(),
                Ok("1"),
                "EMPYREAN_OFFLINE=1 is required: this test builds an engine context"
            );
            empyrean::Context::from_data_dir_with(
                None,
                empyrean::DataDirOptions {
                    refresh: false,
                    ..empyrean::DataDirOptions::default()
                },
            )
            .expect("the registered kernel set")
        }

        /// Every adapter's input, carried through its own output conversion in the same
        /// basis, is the catalog state again (1.5 cm, the rounding of two transforms of a 1 au
        /// vector): the conversions in and out are inverses, identity or not.
        #[test]
        fn every_adapters_input_basis_round_trips_to_the_catalog_state() {
            let ctx = ctx();
            let engine = ContextEngine(&ctx);
            let c = catalog();
            for a in ADAPTERS.iter().filter(|a| a.contract.starts_from_state) {
                let i = (a.convert_inputs)(&c, &engine).unwrap();
                let b = a.contract.sky_input.unwrap_or(a.contract.input);
                assert_eq!(i.time_scale, b.scale, "{}", a.contract.id);
                let back = engine
                    .move_state(
                        c.epoch_mjd_tdb,
                        [i.pos[0], i.pos[1], i.pos[2], 0.0, 0.0, 0.0],
                        (b.frame, b.origin),
                        (ICRF, SSB),
                    )
                    .unwrap();
                for k in 0..3 {
                    assert!(
                        (back[k] - c.pos[k]).abs() < 1e-13,
                        "{} axis {k}: {back:?}",
                        a.contract.id
                    );
                }
            }
        }

        #[test]
        fn a_converting_output_moves_the_state_to_icrf_about_the_ssb() {
            let ctx = ctx();
            let engine = ContextEngine(&ctx);
            // kete labels its propagated state ecliptic about the SSB: ICRF (0, 0, 1) is
            // ecliptic (0, sin e, cos e) (e the obliquity of 84381.448 arcsec, written out).
            let (sin_e, cos_e) = (0.397_777_155_931_913_7_f64, 0.917_482_062_069_181_8_f64);
            let n = NativeResult::State(native_state(
                Basis::new(ECL, SSB, Scale::Tdb),
                [0.0, sin_e, cos_e],
            ));
            match (adapter("kete").unwrap().convert_outputs)(&n, &engine).unwrap() {
                ComparableResult::State { pos_au, .. } => {
                    assert!(
                        pos_au[0].abs() < 1e-6 && pos_au[1].abs() < 1e-6,
                        "{pos_au:?}"
                    );
                    assert!((pos_au[2] - 1.0).abs() < 1e-6, "{pos_au:?}");
                }
                other => panic!("{other:?}"),
            }
        }
    }
}
