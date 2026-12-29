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

/// The non-gravitational model a tool applies: for a propagation or an ephemeris (`JplHeld`,
/// `JplHeldNoDt`) or in orbit determination (the others). See [`ToolContract::nongrav`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonGravModel {
    /// The tool takes none.
    None,
    /// In a propagation or an ephemeris: JPL's A1, A2, A3, g(r) and DT, handed to the tool as
    /// the catalog holds them. (Not an orbit-determination model: kete's and GRSS's fits are
    /// not handed JPL's terms.)
    JplHeld,
    /// In a propagation or an ephemeris: JPL's A1, A2, A3 handed to the tool, without the delay
    /// DT (the tool has no such term).
    JplHeldNoDt,
    /// JPL's A1, A2 and A3 under the inverse-square law alone (find_orb's `-v` state).
    JplHeldInverseSquare,
    /// The tool's own ladder: it adopts and fits terms from the data.
    OwnLadder,
}

/// One JPL non-gravitational term of an object's SBDB solution, as a tool can hold it.
///
/// `A1`, `A2` and `A3` are the Marsden radial, transverse and normal accelerations, `Dt` the
/// time delay applied to them (SBDB `DT`), and `Gr` the g(r) law's parameters (SBDB `ALN`, `R0`,
/// `NM`, `NN`, `NK`) where they differ from the inverse-square law.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NgTerm {
    A1,
    A2,
    A3,
    Dt,
    Gr,
    /// SBDB `AMRAT`: the solar-radiation-pressure area-to-mass ratio, m^2/kg.
    Amrat,
    /// SBDB `RHO`: the bulk density a thermophysical Yarkovsky model is parameterised by,
    /// kg/m^3 (JPL's Yarkovsky for Bennu, Farnocchia et al. 2021).
    Rho,
}

impl NgTerm {
    /// The term as the report words it.
    pub fn label(self) -> &'static str {
        match self {
            NgTerm::A1 => "A1",
            NgTerm::A2 => "A2",
            NgTerm::A3 => "A3",
            NgTerm::Dt => "DT",
            NgTerm::Gr => "g(r)",
            NgTerm::Amrat => "AMRAT",
            NgTerm::Rho => "RHO",
        }
    }
}

/// Every term a tool that takes JPL's whole model holds.
pub const ALL_NG_TERMS: &[NgTerm] = &[
    NgTerm::A1,
    NgTerm::A2,
    NgTerm::A3,
    NgTerm::Dt,
    NgTerm::Gr,
    NgTerm::Amrat,
    NgTerm::Rho,
];
/// The Marsden terms with the delay: A1, A2, A3, DT and the g(r) parameters. No tool in the suite
/// holds `AMRAT` or `RHO` in a propagation or an ephemeris row (the engine takes an AMRAT through
/// `with_srp`, which the runners pass only on the uncertainty axes, from the covariance seed).
pub const NG_TERMS_MARSDEN: &[NgTerm] =
    &[NgTerm::A1, NgTerm::A2, NgTerm::A3, NgTerm::Dt, NgTerm::Gr];
/// A1, A2, A3 and the g(r) parameters, with no delay term.
pub const NG_TERMS_NO_DT: &[NgTerm] = &[NgTerm::A1, NgTerm::A2, NgTerm::A3, NgTerm::Gr];
/// A1, A2 and A3 under the inverse-square law only: no other g(r) and no delay (find_orb's `-v`).
pub const NG_TERMS_INVERSE_SQUARE: &[NgTerm] = &[NgTerm::A1, NgTerm::A2, NgTerm::A3];
/// A gravity-only tool.
pub const NG_TERMS_NONE: &[NgTerm] = &[];

/// The reason a tool's rows of an object are excluded when the tool cannot hold the object's
/// JPL force model: the terms the object needs and the tool lacks, named. `None` when the tool
/// holds every required term, or when it does not start from a state and so is not asked.
pub fn force_model_exclusion(contract: &ToolContract, required: &[NgTerm]) -> Option<String> {
    if !contract.starts_from_state {
        return None;
    }
    exclusion_for(contract.holds, required)
}

fn exclusion_for(holds: &[NgTerm], required: &[NgTerm]) -> Option<String> {
    let missing: Vec<NgTerm> = required
        .iter()
        .filter(|t| !holds.contains(t))
        .copied()
        .collect();
    if missing.is_empty() {
        return None;
    }
    let labels: Vec<&str> = missing.iter().map(|t| t.label()).collect();
    let mut why = format!("{FORCE_MODEL_NOT_SUPPORTED}: {}", labels.join(", "));
    let mut says: Vec<&str> = Vec::new();
    if missing.contains(&NgTerm::Amrat) {
        says.push("solar radiation pressure (AMRAT)");
    }
    if missing.contains(&NgTerm::Rho) {
        says.push("a thermophysical Yarkovsky model (RHO)");
    }
    if !says.is_empty() {
        why.push_str(&format!(" (JPL's model includes {})", says.join(" and ")));
    }
    Some(why)
}

/// The leading words of every force-model exclusion reason, the one string the harness, the
/// runners and the report agree on.
pub const FORCE_MODEL_NOT_SUPPORTED: &str = "force model not supported";

/// How a sky position's light time is modelled. Horizons' astrometric quantity 1 is
/// [`SkyLightTime::Newtonian`]: the distance divided by c, iterated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkyLightTime {
    /// Distance over c, iterated.
    Newtonian,
    /// Newtonian plus the Sun's Shapiro delay, which Horizons' astrometric quantity does not carry.
    ShapiroDelay,
    /// The tool's source does not say; never compared.
    Undeclared,
}

/// Solar light deflection in a tool's sky position. Horizons' astrometric quantity has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolarDeflection {
    None,
    /// The Sun's deflection of the target's light minus that of the background stars.
    Differential,
    /// The Sun's deflection of the target's light alone.
    Absolute,
    Undeclared,
}

/// Stellar aberration in a tool's sky position. Horizons' astrometric quantity has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkyAberration {
    None,
    Stellar,
    Undeclared,
}

/// The sky convention of a tool's RA/Dec: what it applies beyond the geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkyModel {
    pub light_time: SkyLightTime,
    pub deflection: SolarDeflection,
    pub aberration: SkyAberration,
}

impl SkyModel {
    /// JPL Horizons' astrometric RA/Dec (quantity 1): light time only, Newtonian, no solar
    /// deflection, no aberration. The reference every tool's sky cell is compared with.
    pub const HORIZONS_ASTROMETRIC: SkyModel = SkyModel {
        light_time: SkyLightTime::Newtonian,
        deflection: SolarDeflection::None,
        aberration: SkyAberration::None,
    };

    /// What this convention applies that Horizons' astrometric does not, or does not declare,
    /// in words. Empty when it equals the reference.
    pub fn differences_from_reference(&self) -> Vec<&'static str> {
        let mut d = Vec::new();
        match self.deflection {
            SolarDeflection::None => {}
            SolarDeflection::Differential | SolarDeflection::Absolute => {
                d.push("includes solar light deflection")
            }
            SolarDeflection::Undeclared => d.push("declares no solar light deflection model"),
        }
        match self.light_time {
            SkyLightTime::Newtonian => {}
            SkyLightTime::ShapiroDelay => d.push("includes the Shapiro light-time delay"),
            SkyLightTime::Undeclared => d.push("declares no light-time model"),
        }
        match self.aberration {
            SkyAberration::None => {}
            SkyAberration::Stellar => d.push("includes stellar aberration"),
            SkyAberration::Undeclared => d.push("declares no aberration model"),
        }
        d
    }
}

/// The reason a tool's sky cells are not compared with Horizons' astrometric ones: its declared
/// convention differs from the reference's, named. `None` when the tool reports no sky position,
/// or its convention equals the reference's. A tool that reports a sky position and declares no
/// convention is excluded by name.
pub fn sky_exclusion(contract: &ToolContract) -> Option<String> {
    contract.sky_out?;
    let Some(model) = contract.sky_model else {
        return Some(format!(
            "sky convention undeclared: {} reports a sky position and declares neither light              time, deflection nor aberration; Horizons astrometric is light time only",
            contract.id
        ));
    };
    let d = model.differences_from_reference();
    if d.is_empty() {
        None
    } else {
        Some(format!(
            "sky convention differs from Horizons astrometric: {}; Horizons astrometric does not",
            d.join(" and ")
        ))
    }
}

/// Where an orbit-determination fit starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OdStart {
    /// The tool's own initial orbit determination from the observations.
    OwnIod,
    /// The initial orbit empyrean's own fit started from, made by the harness through the
    /// engine. The 0.11.0 wrapper exposes no way to get it (`Context::determine` runs the IOD
    /// and the differential correction in one call; `initial_orbits: None` is the only way to
    /// run its IOD, and nothing returns the IOD state), so no tool is set up this way yet.
    EmpyreanIod,
    /// JPL's orbit (the plan row's catalog state): an answer the setup rules out. No tool may
    /// declare it (a test pins that none does); it exists so that a setup that hands JPL's orbit
    /// is a named, refused value, not an unrepresentable one.
    JplState,
    /// A tool with no initial orbit determination (GRSS), or whose own starting program reaches far
    /// fewer objects than a given orbit does (OrbFit), started from a random offset of
    /// JPL's orbit sized like a real initial orbit determination (kete's measured IOD distance
    /// from JPL's orbit, `fixtures/od-start-scale.json`), in a direction drawn from JPL's
    /// covariance in its own element space ([`crate::od_start`]). The engine returns no IOD state
    /// to start them from (`determine` with `max_iterations: 0` was tried: it returns a converged
    /// fit, not the IOD state; `tests/od_iod_route.rs`), so they need this help to start.
    IodSizedOffset,
}

/// How an orbit-determination fit models non-gravitational forces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OdModel {
    /// The tool chooses the model itself from the data.
    Automatic,
    /// The tool could estimate A terms, but its own default fit (the one run here, with no term
    /// named to it) estimates none. No tool is told which terms JPL estimated for the object.
    GravityOnlyByDefault,
    /// The tool cannot estimate a non-gravitational term here: the fit is gravity-only.
    GravityOnly,
}

/// How a tool's orbit-determination fit is set up, with the evidence from its source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OdSetup {
    pub start: OdStart,
    pub model: OdModel,
    pub evidence: &'static str,
}

impl OdSetup {
    /// The start as the card words it.
    pub fn start_label(&self) -> &'static str {
        match self.start {
            OdStart::OwnIod => "own IOD",
            OdStart::EmpyreanIod => "started from empyrean's IOD",
            OdStart::JplState => "started from JPL's orbit",
            OdStart::IodSizedOffset => crate::od_start::START_LABEL,
        }
    }

    /// The model as the card words it.
    pub fn model_label(&self) -> String {
        match self.model {
            OdModel::Automatic => "automatic".to_string(),
            OdModel::GravityOnlyByDefault => {
                "gravity-only (its default fit; told no non-grav term)".to_string()
            }
            OdModel::GravityOnly => "gravity-only (cannot estimate non-grav)".to_string(),
        }
    }

    /// Whether the setup hands the tool an answer (JPL's orbit).
    pub fn gives_jpl_answer(&self) -> bool {
        self.start == OdStart::JplState
    }

    /// Whether the tool needed help to start: it was given an orbit to start from, so its fit
    /// is drawn apart from the tools that can (a different tone and hatching on the cards).
    pub fn needed_help_to_start(&self) -> bool {
        self.start == OdStart::IodSizedOffset
    }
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
    /// How it treats JPL's non-gravitational terms: [`NonGravModel::JplHeld`] and
    /// [`NonGravModel::JplHeldNoDt`] describe a propagation or an ephemeris, where the tool is
    /// handed JPL's terms; the others describe an orbit-determination fit. A tool's
    /// orbit-determination model is always [`OdSetup::model`] (for kete and GRSS, the A terms JPL
    /// estimated are estimated by the tool, and the model each fit ended with is in its row).
    pub nongrav: NonGravModel,
    /// The JPL non-gravitational terms it can hold in a propagation or an ephemeris, from its
    /// source. An object whose SBDB solution needs a term outside this list is excluded from the
    /// tool's propagation and ephemeris cells by name ([`force_model_exclusion`]).
    pub holds: &'static [NgTerm],
    /// Where the tool's source shows what it holds (file and line in its pinned source).
    pub holds_evidence: &'static str,
    /// How its orbit-determination fit starts and models non-grav, with the evidence; `None` for
    /// a tool that fits nothing.
    pub od_setup: Option<OdSetup>,
    /// The light-time model of its sky positions, in words (declared, not computed).
    pub light_time_model: &'static str,
    /// What its sky position applies beyond light time; `None` when it reports no sky position.
    /// Compared with Horizons' astrometric only when equal to it ([`sky_exclusion`]).
    pub sky_model: Option<SkyModel>,
    /// Where the tool's source shows the light-time, deflection and aberration it applies.
    pub sky_evidence: &'static str,
    /// Whether the tool's fitted orbit carries a covariance the harness reads.
    pub fit_covariance: bool,
    /// Whether it can start from a given state. A tool that cannot (find_orb propagates the
    /// orbit it fits) is not compared on propagation, and the report says why.
    pub starts_from_state: bool,
    /// Whether an ephemeris row hands the tool the observer's position (ICRF about the SSB, au)
    /// from the engine, in [`crate::convert::ToolInput::observer_ssb_au`], because the tool takes
    /// an observer position and computes none itself.
    pub takes_observer_position: bool,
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
    /// An observer's position at a TDB MJD, ICRF about the SSB, au: an MPC site by its code
    /// (`500` the geocentre). An engine that cannot say refuses by name.
    fn observer_ssb_au(&self, code: &str, mjd_tdb: f64) -> Result<[f64; 3], String> {
        let _ = (code, mjd_tdb);
        Err("an observer position needs the engine".into())
    }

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
    prepare_input_with(c, basis, engine, true)
}

/// [`prepare_input`], with the UTC target either required (the engine's conversion must succeed,
/// else the error names the epoch) or not formed at all (an identity conversion has no engine and
/// provides none). A UTC conversion that fails is never read as "no UTC target".
fn prepare_input_with(
    c: &CatalogState,
    basis: Basis,
    engine: &dyn Engine,
    want_utc: bool,
) -> Result<ToolInput, String> {
    let state = [c.pos[0], c.pos[1], c.pos[2], c.vel[0], c.vel[1], c.vel[2]];
    let s = engine.move_state(
        c.epoch_mjd_tdb,
        state,
        (Basis::CATALOG.frame, Basis::CATALOG.origin),
        (basis.frame, basis.origin),
    )?;
    let in_scale = |tdb: f64| basis.scale.from_tdb(tdb, engine);
    // The UTC target is the engine's, for tools whose ephemeris task takes one. A conversion
    // that fails is an error naming the epoch; only an identity conversion, which has no engine,
    // provides none.
    let utc = if want_utc {
        Some(engine.mjd_utc_of_tdb(c.target_mjd_tdb).map_err(|e| {
            format!(
                "the UTC target epoch of MJD {} TDB could not be formed by the engine: {e}",
                c.target_mjd_tdb
            )
        })?)
    } else {
        None
    };
    let k = 1.0 / basis.dist.to_au();
    Ok(ToolInput {
        frame: crate::convert::frame_label(basis.frame).to_string(),
        origin: crate::convert::origin_label(basis.origin).to_string(),
        time_scale: basis.scale,
        distance_unit: basis.dist,
        epoch_mjd: in_scale(c.epoch_mjd_tdb)?,
        target_mjd: in_scale(c.target_mjd_tdb)?,
        target_mjd_utc: utc,
        observer_ssb_au: None,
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
    prepare_input_with(c, Basis::CATALOG, &NoEngine, false)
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

/// The Sun's Shapiro delay as a length, the largest a sky row can carry, km. A delay of
/// \\( (1+\\gamma)\\,GM_\\odot/c^3\\,\\ln\\frac{r_o+r_t+\\rho}{r_o+r_t-\\rho} \\) is, as a length,
/// \\( 2GM_\\odot/c^2 = 2.953 \\) km times the logarithm, which is 2 to 5 for rays that miss the Sun
/// by more than a few degrees and stays below 14 for a ray within 0.3 degrees of it (the
/// logarithm is \\( \\ln(4 r_o r_t / b^2) \\) for impact parameter \\( b \\)): 41 km.
const SHAPIRO_DELAY_MAX_KM: f64 = 41.0;

/// How far a range may be from c times the light time of the same ray: the largest of the Shapiro
/// delay and one part in 1e5 of the range.
///
/// What the guard exists to tell apart is the range at the emission instant (light-time
/// corrected, what the light time measures) from the range at the observation instant: they
/// differ by \\( \\dot\\rho\\,\\tau \\), a fraction \\( \\dot\\rho/c \\) of the range, which is
/// \\( 3\\times10^{-5} \\) at a closing speed of 9 km/s (the typical relative speed of a near-Earth
/// object is 5 to 30 km/s). A tolerance of 1e-5 sits below that, and the Shapiro allowance sits
/// well below it for every range over 0.01 au (41 km is 2.7e-7 of 1 au). A wrong origin (the
/// range against twice the observer) is off by order one and is refused at any tolerance.
pub fn range_vs_light_time_tolerance_au(range_au: f64) -> f64 {
    (SHAPIRO_DELAY_MAX_KM / crate::compare::AU_KM).max(1.0e-5 * range_au)
}

/// A sky result in radians and au (the unit conversions of a sky position are
/// the contract's declared units, applied once).
pub fn sky_outputs(contract: &ToolContract, s: &NativeSky) -> Result<ComparableResult, String> {
    check_sky_labels(contract, s)?;
    // A geometric range and a relativistic light time describe one distance: the range at the
    // emission instant, \\( \\rho \\), and \\( c\\,\\tau \\) with \\( \\tau \\) the light time, which
    // differ only by the Sun's Shapiro delay. If they differ by more, the tool's state fields
    // are not what the runner took them for, and the row is refused by name.
    if let (Some(range), Some(lt)) = (s.range_au(), s.light_time_d)
        && s.light_time_includes.is_some()
    {
        let c_tau = lt * crate::convert::C_AU_PER_DAY;
        let tol = range_vs_light_time_tolerance_au(range);
        if !(range > 0.0 && (range - c_tau).abs() <= tol) {
            return Err(format!(
                "{}: the range {range} au disagrees with c times the light time ({c_tau} au) by \
                 {:.3e} au, beyond the {tol:.3e} au the relativistic delay allows: the tool's \
                 state fields are not what the runner read (a range at the observation instant, \
                 or one taken against the wrong origin, is not the light-time-corrected range)",
                contract.id,
                (range - c_tau).abs()
            ));
        }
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
/// The CLI was handed the epochs it asks for (MJD TT: the IC in the orbit file, the target
/// on the command line) with 10 decimals, 1e-10 d = 8.64 us (the in-process runner hands full
/// doubles, inside this step: see the test below), so the
/// epoch OpenOrb propagates to is already up to half of that from the plan's before its print
/// rounds it. Hosted run 4 (2026-12-18): Achilles at 434.39 us, over the print's half step alone.
pub const OORB_INPUT_EPOCH_DECIMALS: i32 = 10;
/// The spacing of an f64 MJD at and above 65536 (2^16), in microseconds: the mantissa's 52 bits
/// give 2^-36 d = 1.2573 us there (2^-37 d below it, where the run 5 epochs sit, so this is the
/// coarser of the two, for epochs past 2^16 d, about the year 2038).
const MJD_F64_STEP_ABOVE_2_16_US: f64 = 86_400.0e6 / (1u64 << 36) as f64;
/// The number of f64 half-step roundings an epoch passes through between the plan and the gate
/// (owner's ruling, 2026-12-20), each a half step of [`MJD_F64_STEP_ABOVE_2_16_US`].
const OORB_F64_HALF_STEP_ROUNDINGS: f64 = 3.0;
/// The propagated epoch's resolution as the gate reads it: the print's step and the input's
/// together (1e-8 d + 1e-10 d), and three f64 half-step roundings at the coarser step above MJD
/// 65536 (so 3 steps of the resolution, which the tolerance halves), so the tolerance, half of
/// it, is 432 + 4.32 + 1.5 x 1.2573 = 438.21 us.
const OORB_EPOCH_RESOLUTION_US: f64 =
    864.0 + 8.64 + OORB_F64_HALF_STEP_ROUNDINGS * MJD_F64_STEP_ABOVE_2_16_US;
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
        holds: NG_TERMS_NO_DT,
        holds_evidence: "runners/assist/run_assist.py (`propagate_assist`) sets particle_params (A1, A2, A3) and extras.alpha, nk, nm, nn, r0 (ASSIST src/forces.c reads those and no delay); the runner has no DT argument",
        od_setup: None,
        light_time_model: "not applicable: state propagation only",
        sky_model: None,
        sky_evidence: "not applicable: ASSIST integrates a state and reports no sky position",
        fit_covariance: false,
        starts_from_state: true,
        takes_observer_position: false,
    }
);

// find_orb takes a state on its command line (`fo -v`) and propagates it with no fit: heliocentric,
// equatorial J2000 (`eq`). It labels its time TT and looks DE440 up with that number unconverted, so
// its clock is TDB and it is handed TDB. Its fit is ecliptic about the Sun, TT.
engine_adapter!(
    FindOrb,
    ToolContract {
        id: "findorb",
        external: true,
        input: Basis::new(ICRF, SUN, Scale::Tdb),
        sky_input: None,
        state_out: Some(Basis::new(ICRF, SUN, Scale::Tdb)),
        sky_out: sky(Angle::Deg, Some(Dist::Au), LightTime::NotReported),
        fit_out: fit(ECL, SUN, ECL, Scale::Tt),
        epoch: EpochReporting {
            note: "evaluates at the instant it is handed; prints a vector's date to 0.9 s and a sky row's in UTC of its own clock, both checked by the runner, never an independent epoch",
            ..REQUESTED_ONLY
        },
        nongrav: NonGravModel::JplHeldInverseSquare,
        holds: NG_TERMS_INVERSE_SQUARE,
        holds_evidence: "find_orb/elem_out.cpp:3024 extract_state_vect_from_text reads `A1=`, `A2=`, `A3=` on the `-v` state and sets the inverse-square law for them (force_model | 0x10); the option sets no other g(r) and no delay. Measured on Apophis after a year: 22 m from Horizons with the terms, 1258 m without",
        od_setup: Some(OdSetup {
            start: OdStart::OwnIod,
            model: OdModel::GravityOnly,
            evidence: "`fo` runs on the observation file alone (run_findorb.py:308): its own IOD; no environ.dat key and no fo.cpp option (fo.cpp:625-680) selects a non-gravitational model (it is chosen from a prior-orbit file or the interactive menu, findorb.cpp:3670), so it cannot be told which terms to estimate non-interactively: gravity-only"
        }),
        light_time_model: "distance over c, iterated four times (orb_func.cpp light_time_lag); not reported in the result",
        sky_model: Some(SkyModel {
            light_time: SkyLightTime::Newtonian,
            deflection: SolarDeflection::None,
            aberration: SkyAberration::None
        }),
        sky_evidence: "find_orb/ephem0.cpp:2639 turns light bending off (use_light_bending = 0) when the environment sets DISABLE_LIGHT_BENDING, which runners/findorb/findorb_state.py does; light time iterated in light_time_lag (orb_func.cpp); no stellar aberration. Measured on Eros: 0.008 mas from Horizons with it off, 2.8 mas with it on",
        fit_covariance: true,
        starts_from_state: true,
        takes_observer_position: false,
    }
);

// OpenOrb's Python module (pyoorb, patched at build time, run in process) takes a heliocentric
// ECLIPTIC orbit and returns a heliocentric ecliptic state. Its clock is TDB: it labels TT and TDB
// with one and the same number (Time_class.f90:494-499) and reads DE440 with it unconverted
// (planetary_data.f90:572-613, integrators.f90:2185), so the epochs it is handed and the epochs it
// returns are TDB numbers whatever code the runner passes for the scale. The epoch declared below is the one the CLI measured
// (printed to a fixed number of digits); the module hands back a double, so the declared
// resolution is a conservative upper bound until the owner re-rules the epoch tolerance.
engine_adapter!(
    OpenOrb,
    ToolContract {
        id: "oorb",
        external: true,
        input: Basis::new(ECL, SUN, Scale::Tdb),
        sky_input: None,
        state_out: Some(Basis::new(ECL, SUN, Scale::Tdb)),
        sky_out: sky(Angle::Deg, Some(Dist::Au), LightTime::NotReported),
        fit_out: None,
        epoch: EpochReporting {
            reports: true,
            resolution_us: OORB_EPOCH_RESOLUTION_US,
            sky_resolution_us: OORB_SKY_EPOCH_RESOLUTION_US,
            // The ephemeris task prints the UTC instant it built from the `--start-mjd-utc` it was
            // given (oorb.f90:7111-7113, printed at 7191-7195): a round trip, not an independent
            // epoch (CONTRACT.md row 4 says what it does check).
            sky_independent: false,
            independent: true,
            note: "prints its propagated epoch (MJD, a TDB number) to 8 decimals; its ephemeris epoch (MJD UTC, 10 decimals) is the --start-mjd-utc it was given, built into a time and printed back: a round trip, not an independent epoch. The planets it reads for an ephemeris sit at the UTC epoch converted to TT and used as a TDB number: true UTC puts them up to 1.657 ms early, at most about 50 m, 0.07 mas at 1 au (computed from the source, not measured)",
        },
        nongrav: NonGravModel::None,
        holds: NG_TERMS_NONE,
        holds_evidence: "classes/Orbit_class.f90 has no non-gravitational term (grep yarkovsky|nongrav|marsden: 0 matches); runners/oorb/run_oorb.py NONGRAV_UNSUPPORTED. The runner integrates the sixteen SB441-N16 bodies through a private asteroid_indices.txt",
        od_setup: None,
        light_time_model: "iterative solution of distance over c plus the Sun's Shapiro delay (Orbit_class.f90:5431-5441; default from commit 2334c5c, at most 3 mas from the single-step commit, measured)",
        sky_model: Some(SkyModel {
            light_time: SkyLightTime::ShapiroDelay,
            deflection: SolarDeflection::Absolute,
            aberration: SkyAberration::None
        }),
        sky_evidence: "classes/Orbit_class.f90:4788-4812 applies the Sun's relativistic light deflection to the unit vector (Mignard, Karttunen p146); :5431-5441 adds the Shapiro log term 2 mu/c^3 ln(...) to the light time; no stellar aberration in getEphemeris (:4735-4815)",
        fit_covariance: false,
        starts_from_state: true,
        takes_observer_position: false,
    }
);

// OrbFit's differential correction is seeded with a heliocentric ecliptic J2000 orbit (its own
// ECLM J2000), epoch in TT; it writes its fit in the same frame and scale, under its own
// force model that is gravity only on every row.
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
        nongrav: NonGravModel::None,
        holds: NG_TERMS_NONE,
        holds_evidence: "the suite runs its orbit fit only, whose default estimates no non-grav term; the image can propagate and predict (propagate_orbits.x, fitobs.x, ephem.x), which the suite does not run",
        od_setup: Some(OdSetup {
            start: OdStart::IodSizedOffset,
            model: OdModel::GravityOnlyByDefault,
            evidence: "`neofit2.x` refits a prior orbit, as the MPC runs it (src/neodys/neofit2.f90:16-17): the seed is the IOD-sized random offset of JPL's orbit the harness prepared (`od_start` in the tool-inputs sidecar, the same start as GRSS, `src/od_start.rs`), never JPL's orbit. The image's own starting program, `neocp_prelim.x`, is made for newly found objects: capped at 600 s an object it led to a fit for 20 of 46 objects, 21 with `comets_od.x` behind it, against 36 from the offset (measured 2026-12-25). No `.ngr` option file is given, so the fit is its default gravity-only one: it is told nothing of JPL's non-gravitational terms"
        }),
        light_time_model: "not run: the suite runs its orbit fit only",
        sky_model: None,
        sky_evidence: "not run: the suite runs its orbit fit only",
        fit_covariance: true,
        starts_from_state: true,
        takes_observer_position: false,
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
        holds: NG_TERMS_NONE,
        holds_evidence: "the suite runs its orbit fit only, which adopts its own terms; layup can propagate (`propagate_row`) and predict (`predict`), which the suite does not run",
        od_setup: Some(OdSetup {
            start: OdStart::OwnIod,
            model: OdModel::Automatic,
            evidence: "layup.orbitfit runs its own IOD and `fit_nongrav=auto` (fit_one.py:89); no `initial_guess` is passed (`--guess` is optional in fit_one.py:42, and run_layup.py never sets it)"
        }),
        light_time_model: "not run: the suite runs its orbit fit only",
        sky_model: None,
        sky_evidence: "not run: the suite runs its orbit fit only",
        fit_covariance: true,
        starts_from_state: true,
        takes_observer_position: false,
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
        holds: NG_TERMS_NO_DT,
        holds_evidence: "grss 4.5.7 src/force.cpp:701-717 reads a1, a2, a3, alpha, r0_au, m, n, k and no delay",
        od_setup: Some(OdSetup {
            start: OdStart::IodSizedOffset,
            model: OdModel::GravityOnlyByDefault,
            evidence: "GRSS has no IOD (`FitSimulation(x_init, ...)` requires a start, fit_simulation.py:491) and the engine returns no IOD state (`determine` with max_iterations 0 returns a converged fit), so it cannot start from observations alone: the start is the IOD-sized random offset of JPL's orbit the harness prepared (`od_start` in the tool-inputs sidecar, the same start as OrbFit, `src/od_start.rs`; `run_grss.py` _seed_state, carried gravity-only), never JPL's orbit; the model is its default: no a1/a2/a3 free parameter is added to x_init, so the fit is gravity-only and told nothing of JPL's non-gravitational terms"
        }),
        light_time_model: "relativistic (Shapiro) light time, solved by GRSS",
        sky_model: Some(SkyModel {
            light_time: SkyLightTime::ShapiroDelay,
            deflection: SolarDeflection::Differential,
            aberration: SkyAberration::None
        }),
        sky_evidence: "grss 4.5.7 src/interpolate.cpp:307 get_glb_correction (src/observe.cpp:31-136, differential solar deflection, absolute on target and relative to stars); interpolate.cpp:377-381 adds get_delta_delay_relativistic (observe.cpp:516-557, Shapiro) to the light time; stellar aberration is commented out (interpolate.cpp:197-201)",
        fit_covariance: true,
        starts_from_state: true,
        takes_observer_position: false,
    }
);

// adam-core (Rust API): its ephemeris takes an ecliptic barycentric orbit; it writes the frame it
// was given back (the harness reads the label).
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
        holds: NG_TERMS_NO_DT,
        holds_evidence: "runners/adam-core-rust/src/plan.rs:57-99 maps A1/A2/A3 and ALN/R0/NM/NN/NK; a non-zero DT is named unsupported (`nongrav dt`)",
        od_setup: Some(OdSetup {
            start: OdStart::OwnIod,
            model: OdModel::GravityOnly,
            evidence: "the same `CORE_OD_V1` through adam_core::run_od (runners/adam-core-rust/src/od.rs)"
        }),
        light_time_model: "adam-core own: iterated distance over c, no stellar aberration (the option defaults to off)",
        sky_model: Some(SkyModel::HORIZONS_ASTROMETRIC),
        sky_evidence: "adam_core_rs_coords 0.8.0 src/ephemeris.rs:511 light time rho / c (iterated); EphemerisOptions::default() src/propagation/ephemeris.rs:34-50 stellar_aberration false, used by runners/adam-core-rust/src/main.rs:367-372; no deflection or Shapiro term (grep: none)",
        fit_covariance: true,
        starts_from_state: true,
        takes_observer_position: false,
    }
);

// kete takes an equatorial barycentric state (identity in) and returns its propagated state in
// the ecliptic about the barycentre (its fit about the Sun, labelled per state): the output is
// moved by the engine. Measured on kete 3.3.0 (one offline propagation per input frame, in
// `runners/kete/tests/test_run_kete.py`): `propagate_n_body`, which the runner calls, returns the
// ecliptic frame whatever frame the state went in (equatorial or ecliptic), about the centre it
// was given; `propagate_two_body` returns the input frame, which the runner uses only for its
// light-time step-backs and converts to equatorial itself. The runner labels the frame it reads
// off the returned State, so the label, this contract and the harness agree on one frame.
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
        holds: NG_TERMS_MARSDEN,
        holds_evidence: "runners/kete/run_kete.py `_kete_prop_opts` passes A1, A2, A3, alpha, r_0, m, n, k and dt to NonGravModel.new_comet",
        od_setup: Some(OdSetup {
            start: OdStart::OwnIod,
            model: OdModel::GravityOnlyByDefault,
            evidence: "`initial_orbit_determination` seeds `fit_orbit` (run_kete.py); `fit_orbit` is called with no `non_grav` model, so the fit is its default gravity-only one and is told nothing of JPL's non-gravitational terms",
        }),
        light_time_model: "runner-composed from kete calls: three two-body step-backs with kete's own c, Newtonian",
        sky_model: Some(SkyModel::HORIZONS_ASTROMETRIC),
        sky_evidence: "runners/kete/run_kete.py `_ephemeris_with_kete` composes the light time by three two-body step-backs with kete's own c and subtracts positions; no deflection or aberration call",
        fit_covariance: true,
        starts_from_state: true,
        takes_observer_position: false,
    };
    fn convert_inputs(c: &CatalogState, _: &dyn Engine) -> Result<ToolInput, String> {
        identity_inputs(c, &Self::CONTRACT)
    }
    fn convert_outputs(n: &NativeResult, e: &dyn Engine) -> Result<ComparableResult, String> {
        engine_outputs(&Self::CONTRACT, n, e)
    }
}

// jorbit: equatorial barycentric TDB au, sky in radians. It holds A1, A2 and A3 through its own
// `nongrav_acceleration` (inverse-square, measured from the barycentre, not the Sun) and nothing
// else: an object whose solution needs another g(r) or a delay is excluded by name. Its observer
// is a barycentric position the harness hands over, for every site, the geocentre included.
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
        nongrav: NonGravModel::JplHeldInverseSquare,
        holds: NG_TERMS_INVERSE_SQUARE,
        holds_evidence: "jorbit 1.7.3 accelerations/nongrav.py `nongrav_acceleration`: A1 radial, A2 transverse, A3 normal from the state's acceleration_func_kwargs, with g = 1/r^2 where r and the radial direction are taken from the barycentre (jorbit positions are barycentric), not the Sun; no other g(r), no delay. The runner (run_jorbit.py `_acc_with_nongrav`) adds it to jorbit's default ephemeris acceleration through Particle(gravity=<Partial>). Measured against Horizons: Phaethon at +10 y 70.8 km gravity only, 2.0 km with it; Apophis at -10 y 158.6 km, 0.13 km",
        od_setup: None,
        light_time_model: "jorbit own (light travel time from dense output)",
        sky_model: Some(SkyModel::HORIZONS_ASTROMETRIC),
        sky_evidence: "jorbit 1.7.3 astrometry/sky_projection.py:96-165 on_sky: backward Taylor step by the light travel time, no deflection or aberration (grep of jorbit/astrometry: none)",
        fit_covariance: false,
        starts_from_state: true,
        takes_observer_position: true,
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
                holds: NG_TERMS_MARSDEN,
                holds_evidence: "runners/rust/src/runner.rs:721-723 with_nongrav, with_g_function and with_non_grav_dt: the engine takes A1, A2, A3, g(r) and DT",
                od_setup: Some(OdSetup { start: OdStart::OwnIod, model: OdModel::Automatic, evidence: "`determine(&obs, None, &ODConfig)` with solve_for Auto and no seed (runners/rust/src/runner.rs, od_config)" }),
                light_time_model: "engine own, Newtonian",
                sky_model: Some(SkyModel::HORIZONS_ASTROMETRIC),
                sky_evidence: "the engine's ephemeris is light time only: no deflection, no aberration (owner's list, validation contract rule 4)",
                fit_covariance: true,
                starts_from_state: true,
                takes_observer_position: false,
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
    AdamCoreRust,
    Kete,
    Jorbit,
    EmpyreanRust,
    EmpyreanPython,
    EmpyreanC,
    EmpyreanCli,
    EmpyreanCore,
);

/// The adapter registered for a tool id, or for the prefix its runner names its fields with
/// (`adam_core_rust` is `adam-core-rust`; find_orb's fields start with `fo`).
pub fn adapter(id: &str) -> Option<&'static Registered> {
    let id = match id {
        "fo" => "findorb".to_string(),
        _ => id.replace('_', "-"),
    };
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
        fn observer_ssb_au(&self, code: &str, mjd_tdb: f64) -> Result<[f64; 3], String> {
            let got = self
                .0
                .get_observers(
                    &[code],
                    &[empyrean::Epoch::from_mjd_tdb(mjd_tdb)],
                    empyrean::Frame::ICRF,
                    empyrean::Origin::SSB,
                )
                .map_err(|e| format!("engine observer {code} at MJD {mjd_tdb} TDB: {e}"))?;
            match got.as_slice() {
                [o] => Ok(o.position),
                other => Err(format!(
                    "engine observer {code} at MJD {mjd_tdb} TDB: expected one state, got {}",
                    other.len()
                )),
            }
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
        assert!(n >= 13, "the runner directories were read: {n}");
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
        assert_eq!(ADAPTERS.len(), 14);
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

    /// Only jorbit is handed an observer position, and an engine that cannot give one refuses by
    /// name. Mutation: set the flag on another tool, or return a guessed position, and this fails.
    #[test]
    fn only_jorbit_takes_an_observer_position_and_no_engine_refuses_it() {
        let takers: Vec<&str> = ADAPTERS
            .iter()
            .filter(|a| a.contract.takes_observer_position)
            .map(|a| a.contract.id)
            .collect();
        assert_eq!(takers, ["jorbit"]);
        let err = NoEngine.observer_ssb_au("500", 60000.0).unwrap_err();
        assert!(err.contains("needs the engine"), "{err}");
    }

    /// The declared OpenOrb epoch resolution is the printed digits, measured, plus the digits the
    /// runner hands it: every epoch in the captured output has exactly `OORB_EPOCH_DECIMALS`
    /// decimals, and the declared resolution is one unit of the last of each, plus the three f64
    /// half-step roundings (owner's ruling, 2026-12-20) at the coarser step above MJD 65536.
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
        let step_us = |decimals: i32| 10f64.powi(-decimals) * 86_400.0e6;
        let both = step_us(OORB_EPOCH_DECIMALS)
            + step_us(OORB_INPUT_EPOCH_DECIMALS)
            + OORB_F64_HALF_STEP_ROUNDINGS * MJD_F64_STEP_ABOVE_2_16_US;
        assert!(
            (OpenOrb::CONTRACT.epoch.resolution_us - both).abs() < 1e-9,
            "{both}"
        );
    }

    /// The runner runs OpenOrb in process and hands it its epochs as full doubles (the plan's own
    /// numbers, no text between), so the input step the declared resolution counts
    /// (`OORB_INPUT_EPOCH_DECIMALS`, the CLI's command line) is an upper bound the runner stays
    /// inside: it formats no epoch and rounds none. Mutation: format an epoch to fewer decimals
    /// than the declared step in the runner and this fails.
    #[test]
    fn the_openorb_runner_hands_its_epochs_as_doubles_inside_the_declared_input_step() {
        let src = include_str!("../runners/oorb/run_oorb.py");
        for epoch in [
            "inp[\"epoch_mjd\"]",
            "inp[\"target_mjd\"]",
            "inp[\"target_mjd_utc\"]",
        ] {
            assert!(src.contains(epoch), "run_oorb.py no longer reads {epoch}");
        }
        for rounding in [":.10f", ":.8f", ":.6f", "round(", "f\"{inp"] {
            assert!(
                !src.contains(rounding),
                "run_oorb.py rounds or formats an epoch ({rounding})"
            );
        }
    }

    /// The bound is derived, never typed: the print's half step (432 us), half the input's step
    /// (4.32 us) and three half-step f64 roundings at the coarser step above MJD 65536
    /// (2^-36 d = 1.2573 us each side, 1.5 steps), 438.21 us. Hosted run 4's Achilles epoch
    /// (434.392 us, both horizons) is inside it; a step past it is not.
    #[test]
    fn openorbs_epoch_tolerance_is_both_roundings() {
        let t = epoch_tolerance_us(&OpenOrb::CONTRACT);
        let step = 86_400.0e6 * 2f64.powi(-36);
        assert!((step - 1.2573).abs() < 1e-4, "{step}");
        let want = 432.0 + 4.32 + 1.5 * step;
        assert!((t - want).abs() < 1e-9, "{t} vs {want}");
        assert!((t - 438.21).abs() < 5e-3, "{t}");
        assert!(434.392 <= t, "Achilles, hosted run 4, is inside: {t}");
        assert!(t < 438.22, "a step past the roundings is outside: {t}");
        // The three roundings are the whole difference from the earlier 436.32 us bound.
        assert!((t - 436.32 - 1.5 * step).abs() < 1e-9);
    }

    #[test]
    fn every_tool_tolerance_is_max_50_us_and_half_the_printed_step() {
        // OpenOrb prints its propagated epoch to 1e-8 d (864 us) of an epoch it was handed to
        // 1e-10 d (8.64 us): half of both is 436.32 us, and the three f64 half-step roundings add
        // 1.5 x 1.2573 us (438.21 us in all); its sky epoch to 1e-10 d (8.64 us): half is 4.3 us,
        // under the 50 us floor.
        assert!((epoch_tolerance_us(&OpenOrb::CONTRACT) - 438.21).abs() < 5e-3);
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
    fn jorbit_and_find_orb_report_no_independent_epoch_and_every_other_tool_does() {
        let j = &Jorbit::CONTRACT.epoch;
        assert!(
            !j.independent
                && j.note == "evaluates at the requested instant; reports no independent epoch"
        );
        for a in ADAPTERS {
            let none = ["jorbit", "findorb"].contains(&a.contract.id);
            assert_eq!(a.contract.epoch.independent, !none, "{}", a.contract.id);
        }
    }

    #[test]
    fn kete_declares_it_writes_its_own_fit_covariance() {
        let by_id = |id: &str| adapter(id).unwrap().contract.fit_covariance;
        assert!(by_id("kete"));
        assert!(!by_id("jorbit"));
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
    fn every_tool_starts_from_a_state() {
        // find_orb was declared unable to until 2026-12-25; `fo -v` does it.
        for a in ADAPTERS {
            assert!(a.contract.starts_from_state, "{}", a.contract.id);
        }
    }

    #[test]
    fn the_converting_adapters_are_the_ones_whose_runners_used_to_convert() {
        let mut ids: Vec<&str> = prepared_tools().map(|a| a.contract.id).collect();
        ids.sort_unstable();
        // find_orb's runner never converted: it takes the heliocentric state from the harness.
        assert_eq!(ids, ["adam-core-rust", "findorb", "oorb", "orbfit"]);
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
    /// Every tool declares, from its source, the JPL non-gravitational terms it can hold and the
    /// sky convention of its RA/Dec, each with the evidence; a tool that reports a sky position
    /// declares a convention and one that reports none declares none.
    #[test]
    fn every_tool_declares_its_force_terms_and_sky_convention_with_evidence() {
        for a in ADAPTERS {
            let c = a.contract;
            assert!(
                c.holds_evidence.len() > 20,
                "{}: no force-model evidence",
                c.id
            );
            assert!(c.sky_evidence.len() > 20, "{}: no sky evidence", c.id);
            assert_eq!(
                c.sky_out.is_some(),
                c.sky_model.is_some(),
                "{}: a sky position and its convention are declared together",
                c.id
            );
        }
    }

    /// Which tools' sky cells are compared with Horizons' astrometric position, and why the
    /// others are not: from each tool's declared convention, not hand-listed in the report.
    #[test]
    fn only_a_tool_whose_sky_convention_equals_horizons_is_compared() {
        let compared = [
            "rust",
            "python",
            "c",
            "cli",
            "core",
            "adam-core-rust",
            "kete",
            "jorbit",
            "findorb",
        ];
        for id in compared {
            let c = adapter(id).unwrap().contract;
            assert_eq!(
                sky_exclusion(c),
                None,
                "{id} is light time only and is compared"
            );
        }
        for (id, words) in [
            ("grss", vec!["includes solar light deflection", "Shapiro"]),
            ("oorb", vec!["includes solar light deflection", "Shapiro"]),
        ] {
            let why = sky_exclusion(adapter(id).unwrap().contract)
                .unwrap_or_else(|| panic!("{id} is compared"));
            for w in words {
                assert!(why.contains(w), "{id}: {why}");
            }
            assert!(
                why.ends_with("Horizons astrometric does not"),
                "{id}: {why}"
            );
        }
        // A tool that reports no sky position has no sky cell to leave out.
        for id in ["assist", "orbfit", "layup"] {
            assert_eq!(sky_exclusion(adapter(id).unwrap().contract), None, "{id}");
        }
        // OpenOrb's light time is not "Newtonian": it carries the Shapiro term.
        assert!(OpenOrb::CONTRACT.light_time_model.contains("Shapiro"));
        assert!(!OpenOrb::CONTRACT.light_time_model.contains("Newtonian"));
    }

    /// An undeclared convention is excluded by name, a mismatched one is excluded and says what
    /// differs, and a matching one is compared. Each is a planted change of one contract.
    #[test]
    fn an_undeclared_or_mismatched_sky_convention_is_excluded_by_name_and_a_matching_one_compared()
    {
        let mut k = AdamCoreRust::CONTRACT;
        assert_eq!(sky_exclusion(&k), None, "matching: compared");
        k.sky_model = None;
        let why = sky_exclusion(&k).expect("undeclared is excluded");
        assert!(
            why.contains("adam-core-rust") && why.contains("undeclared"),
            "{why}"
        );
        let mut k = AdamCoreRust::CONTRACT;
        k.sky_model = Some(SkyModel {
            aberration: SkyAberration::Stellar,
            ..SkyModel::HORIZONS_ASTROMETRIC
        });
        let why = sky_exclusion(&k).expect("a mismatch is excluded");
        assert!(why.contains("stellar aberration"), "{why}");
        let mut k = AdamCoreRust::CONTRACT;
        k.sky_model = Some(SkyModel {
            deflection: SolarDeflection::Undeclared,
            ..SkyModel::HORIZONS_ASTROMETRIC
        });
        assert!(
            sky_exclusion(&k)
                .unwrap()
                .contains("declares no solar light deflection")
        );
    }

    /// A tool is scored only on objects whose JPL force model it can hold: the terms missing are
    /// named, and a tool that holds every term, or that is asked for none, is not excluded.
    #[test]
    fn a_tool_that_cannot_hold_a_required_term_is_excluded_naming_the_term() {
        use NgTerm::*;
        let reason =
            |id: &str, req: &[NgTerm]| force_model_exclusion(adapter(id).unwrap().contract, req);
        assert_eq!(
            reason("assist", &[A1, A2, A3, Dt, Gr]).as_deref(),
            Some("force model not supported: DT")
        );
        assert_eq!(reason("assist", &[A1, A2, Gr]), None);
        assert_eq!(
            reason("grss", &[A1, Dt]).as_deref(),
            Some("force model not supported: DT")
        );
        assert_eq!(
            reason("adam-core-rust", &[A3, Dt]).as_deref(),
            Some("force model not supported: DT")
        );
        assert_eq!(
            reason("oorb", &[A2, Gr]).as_deref(),
            Some("force model not supported: A2, g(r)")
        );
        // jorbit holds A1 to A3 under the inverse-square law, like find_orb, and nothing more.
        assert_eq!(reason("jorbit", &[A1, A2, A3]), None);
        assert_eq!(
            reason("jorbit", &[A1, Dt, Gr]).as_deref(),
            Some("force model not supported: DT, g(r)")
        );
        assert_eq!(reason("oorb", &[]), None);
        for id in ["kete", "rust", "python", "c", "cli", "core"] {
            assert_eq!(
                reason(id, &[A1, A2, A3, Dt, Gr]),
                None,
                "{id} holds every term"
            );
        }
        // find_orb's `-v` state takes A1 to A3 under the inverse-square law and nothing else.
        assert_eq!(reason("findorb", &[A1, A2, A3]), None);
        assert_eq!(
            reason("findorb", &[A1, A2, Dt, Gr]).as_deref(),
            Some("force model not supported: DT, g(r)")
        );
        // The leading words are the one string the harness, the runners and the report share.
        assert!(FORCE_MODEL_NOT_SUPPORTED.starts_with("force model"));
    }
    /// The range-versus-light-time guard tells the range at the emission instant (the one c times
    /// the light time measures) from the instantaneous one: the two differ by a fraction
    /// rho_dot / c of the range, 3e-5 at 9 km/s, and the tolerance is below it; the Sun's
    /// Shapiro delay (tens of km) stays inside it; a range against the wrong origin is refused.
    #[test]
    fn the_range_guard_separates_the_instantaneous_range_from_the_light_time_corrected_one() {
        let c = crate::convert::C_AU_PER_DAY;
        let sky = |range: f64, lt_range: f64| NativeSky {
            angle: Angle::Arcsec,
            ra: 1.0,
            dec: 1.0,
            range: Some((range, Dist::Au)),
            light_time_d: Some(lt_range / c),
            light_time_includes: Some("relativistic_delay".into()),
            epoch: None,
        };
        let grss = Grss::CONTRACT;
        let r = 1.2_f64;
        // The same ray: the light time is the range over c plus the Shapiro delay (30 km).
        let shapiro = 30.0 / crate::compare::AU_KM;
        assert!(sky_outputs(&grss, &sky(r, r + shapiro)).is_ok());
        // The instantaneous range at a closing speed of 9 km/s: 3e-5 of the range, refused.
        let inst = r * (1.0 + 3.0e-5);
        let e = sky_outputs(&grss, &sky(inst, r)).unwrap_err();
        assert!(
            e.contains("grss") && e.contains("light-time-corrected"),
            "{e}"
        );
        // The old GRSS value: the observer-relative state minus the barycentric observer, which
        // is |r_t - 2 r_o|, nowhere near the light-time range.
        let rel = [0.5_f64, 0.0, 0.0];
        let obs = [0.2_f64, 0.9, 0.1];
        let old =
            ((rel[0] - obs[0]).powi(2) + (rel[1] - obs[1]).powi(2) + (rel[2] - obs[2]).powi(2))
                .sqrt();
        assert!(
            sky_outputs(&grss, &sky(old, 0.5)).is_err(),
            "old value {old}"
        );
        // A tool that labels no relativistic delay is not asked (the engine's Newtonian light
        // time and range come from one iteration).
        let mut s = sky(old, 0.5);
        s.light_time_includes = None;
        s.angle = Angle::Rad;
        assert!(sky_outputs(&EmpyreanRust::CONTRACT, &s).is_ok());
        // The tolerance's two parts, derived in its comment: 41 km for the Shapiro delay, 1e-5 of
        // the range, both under rho_dot / c (3e-5) beyond 0.03 au.
        assert!(range_vs_light_time_tolerance_au(1.0) < 3.0e-5);
        assert!(range_vs_light_time_tolerance_au(0.001) >= 41.0 / crate::compare::AU_KM);
    }
    /// A UTC conversion that fails is an error naming the epoch, never "no UTC target": the
    /// engine path refuses, the identity path (no engine, no UTC) provides none.
    #[test]
    fn a_failed_utc_conversion_is_an_error_by_name_not_a_missing_target() {
        let e = prepare_input(&catalog(), Basis::CATALOG, &NoEngine).unwrap_err();
        assert!(
            e.contains("UTC target epoch of MJD 61230.25 TDB") && e.contains("needs the engine"),
            "{e}"
        );
        let ok = identity_inputs(&catalog(), &EmpyreanRust::CONTRACT).unwrap();
        assert_eq!(ok.target_mjd_utc, None);
        // The engine-prepared inputs of a tool that takes a UTC target carry it.
        struct Utc;
        impl Engine for Utc {
            fn move_state(
                &self,
                _: f64,
                s: [f64; 6],
                _: (FitFrame, FitOrigin),
                _: (FitFrame, FitOrigin),
            ) -> Result<[f64; 6], String> {
                Ok(s)
            }
            fn mjd_utc_of_tdb(&self, t: f64) -> Result<f64, String> {
                Ok(t - 69.184 / 86_400.0)
            }
            fn mjd_tdb_of_utc(&self, t: f64) -> Result<f64, String> {
                Ok(t + 69.184 / 86_400.0)
            }
        }
        let ok = prepare_input(&catalog(), Basis::CATALOG, &Utc).unwrap();
        assert_eq!(ok.target_mjd_utc, Some(61230.25 - 69.184 / 86_400.0));
    }

    /// Bennu's model (AMRAT and RHO) has terms no tool holds: every tool is excluded, with the
    /// words the owner asked for.
    #[test]
    fn terms_no_tool_holds_exclude_every_tool() {
        use NgTerm::*;
        for a in ADAPTERS.iter().filter(|a| a.contract.starts_from_state) {
            let why = force_model_exclusion(a.contract, &[Amrat, Rho]).unwrap();
            assert!(
                why.starts_with("force model not supported: AMRAT, RHO")
                    && why.contains("solar radiation pressure (AMRAT)")
                    && why.contains("a thermophysical Yarkovsky model (RHO)"),
                "{}: {why}",
                a.contract.id
            );
        }
    }
    /// The per-fit labels the card shows, from each tool's declared setup. The two tools with no
    /// IOD of their own are started from an IOD-sized offset of JPL's orbit and say they needed
    /// help (the engine returns no IOD state, `tests/od_iod_route.rs`); NO tool is started from
    /// JPL's orbit itself; no tool holds a JPL non-grav value; every tool that fits declares how
    /// it models non-grav. Mutations: give kete `IodSizedOffset` (the needed-help list fails), give
    /// grss `JplState` (the label and the JPL-answer list fail).
    #[test]
    fn every_fit_has_a_start_and_model_label_and_only_two_needed_help_and_none_start_from_jpl() {
        let label = |id: &str| {
            let s = adapter(id)
                .unwrap()
                .contract
                .od_setup
                .unwrap_or_else(|| panic!("{id}"));
            (s.start_label().to_string(), s.model_label())
        };
        assert_eq!(label("rust"), ("own IOD".into(), "automatic".into()));
        assert_eq!(label("layup"), ("own IOD".into(), "automatic".into()));
        assert_eq!(
            label("findorb"),
            (
                "own IOD".into(),
                "gravity-only (cannot estimate non-grav)".into()
            )
        );
        assert_eq!(
            label("adam-core-rust").1,
            "gravity-only (cannot estimate non-grav)"
        );
        assert_eq!(
            label("kete").1,
            "gravity-only (its default fit; told no non-grav term)"
        );
        for id in ["grss", "orbfit"] {
            assert_eq!(
                label(id).0,
                "started from an IOD-sized offset of JPL's orbit",
                "{id}"
            );
            assert_eq!(
                label(id).1,
                "gravity-only (its default fit; told no non-grav term)",
                "{id}"
            );
        }
        let needed_help: Vec<&str> = ADAPTERS
            .iter()
            .filter(|a| {
                a.contract
                    .od_setup
                    .is_some_and(|s| s.needed_help_to_start())
            })
            .map(|a| a.contract.id)
            .collect();
        assert_eq!(needed_help, vec!["orbfit", "grss"]);
        let from_jpl: Vec<&str> = ADAPTERS
            .iter()
            .filter(|a| a.contract.od_setup.is_some_and(|s| s.gives_jpl_answer()))
            .map(|a| a.contract.id)
            .collect();
        assert!(
            from_jpl.is_empty(),
            "a tool is started from JPL's orbit: {from_jpl:?}"
        );
        // A tool that reports a fit declares a setup, and one that fits nothing declares none.
        for a in ADAPTERS {
            assert_eq!(
                a.contract.fit_out.is_some(),
                a.contract.od_setup.is_some(),
                "{}",
                a.contract.id
            );
        }
    }
}
