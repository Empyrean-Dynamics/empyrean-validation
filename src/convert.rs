//! Conversion and comparison, done once, by the harness.
//!
//! The model: CATALOG -> CONVERSION [empyrean, if necessary] -> EXTERNAL TOOL ->
//! RESULT -> CONVERSION [empyrean, if necessary]. A runner converts nothing and
//! compares nothing. It hands its tool the input the plan row prepared for it
//! ([`ToolInput`], built by [`prepare_inputs`] with the engine), runs the tool and
//! writes the tool's *native* result with every label spelled out:
//!
//! - a position ([`NativeState`]): frame, origin, time scale, distance unit, epoch;
//! - a sky position ([`NativeSky`]): frame, angle unit, optional range and unit.
//!
//! Here the harness converts a native result to one convention, ICRF about the
//! Solar System barycentre, au, TDB ([`NativeState::to_icrf_ssb_au`]), and computes
//! every comparison with Horizons ([`position_offset_km`], [`sky_offsets`]). A label
//! the harness does not know is refused by name; a missing label is never a default.
//!
//! The pure parts (labels, units, time scales, the offsets) need no engine. The
//! frame and origin changes use the engine's `transform_orbits` and need the
//! `distribution` feature.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::adapter::Engine;
use crate::compare::{AU_KM, angular_separation_arcsec};
use crate::jpl_fit::{FitFrame, FitOrigin};

/// Seconds per day.
const DAY_S: f64 = 86_400.0;
/// The speed of light in au per day (299 792 458 m/s, the IAU au).
pub const C_AU_PER_DAY: f64 = 173.144_632_674_240;

/// The time scale an epoch is labelled in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scale {
    Tdb,
    Tt,
    Utc,
}

impl Scale {
    /// The epoch as an MJD in TDB. A TT epoch is moved by the engine; with none it is an error.
    pub fn to_tdb(self, mjd: f64, engine: &dyn Engine) -> Result<f64, String> {
        match self {
            Scale::Tdb => Ok(mjd),
            Scale::Tt => engine.mjd_tdb_of_tt(mjd),
            Scale::Utc => engine.mjd_tdb_of_utc(mjd),
        }
    }

    /// A TDB epoch as an MJD in this scale, by the engine for TT.
    pub fn from_tdb(self, mjd_tdb: f64, engine: &dyn Engine) -> Result<f64, String> {
        match self {
            Scale::Tdb => Ok(mjd_tdb),
            Scale::Tt => engine.mjd_tt_of_tdb(mjd_tdb),
            Scale::Utc => engine.mjd_utc_of_tdb(mjd_tdb),
        }
    }
}

/// A distance unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dist {
    Au,
    Km,
}

impl Dist {
    /// Factor to au.
    pub fn to_au(self) -> f64 {
        match self {
            Dist::Au => 1.0,
            Dist::Km => 1.0 / AU_KM,
        }
    }
}

/// An angle unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Angle {
    Deg,
    Rad,
    Arcsec,
}

impl Angle {
    /// Factor to radians.
    pub fn to_rad(self) -> f64 {
        match self {
            Angle::Rad => 1.0,
            Angle::Deg => std::f64::consts::PI / 180.0,
            Angle::Arcsec => std::f64::consts::PI / 180.0 / 3600.0,
        }
    }
}

fn frame_from(s: &str) -> Result<FitFrame, String> {
    match s {
        "icrf" => Ok(FitFrame::Icrf),
        "ecliptic_j2000" => Ok(FitFrame::Ecliptic),
        other => Err(format!(
            "unknown frame label `{other}` (icrf, ecliptic_j2000)"
        )),
    }
}

fn origin_from(s: &str) -> Result<FitOrigin, String> {
    match s {
        "ssb" => Ok(FitOrigin::Ssb),
        "sun" => Ok(FitOrigin::Sun),
        other => Err(format!("unknown origin label `{other}` (ssb, sun)")),
    }
}

pub fn frame_label(f: FitFrame) -> &'static str {
    match f {
        FitFrame::Icrf => "icrf",
        FitFrame::Ecliptic => "ecliptic_j2000",
    }
}

pub fn origin_label(o: FitOrigin) -> &'static str {
    match o {
        FitOrigin::Ssb => "ssb",
        FitOrigin::Sun => "sun",
    }
}

fn label<T: for<'de> Deserialize<'de>>(v: &Value, key: &str) -> Result<T, String> {
    let raw = v
        .get(key)
        .ok_or_else(|| format!("native record has no `{key}` label"))?;
    serde_json::from_value(raw.clone()).map_err(|e| format!("native label `{key}`: {e}"))
}

fn text<'a>(v: &'a Value, key: &str) -> Result<&'a str, String> {
    v.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("native record has no `{key}` label"))
}

fn num(v: &Value, key: &str) -> Result<f64, String> {
    v.get(key)
        .and_then(Value::as_f64)
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("native record has no finite `{key}`"))
}

fn vec3(v: &Value, key: &str) -> Result<[f64; 3], String> {
    let a = v
        .get(key)
        .and_then(Value::as_array)
        .filter(|a| a.len() == 3)
        .ok_or_else(|| format!("native record has no 3-vector `{key}`"))?;
    let mut out = [0.0; 3];
    for (o, x) in out.iter_mut().zip(a) {
        *o = x
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("native `{key}` is not finite"))?;
    }
    Ok(out)
}

/// A tool's native position result, with its labels.
#[derive(Debug, Clone, PartialEq)]
pub struct NativeState {
    pub frame: FitFrame,
    pub origin: FitOrigin,
    pub scale: Scale,
    pub dist: Dist,
    /// The epoch the position is at, in `scale`.
    pub epoch_mjd: f64,
    pub pos: [f64; 3],
}

impl NativeState {
    /// Read the runner's `{frame, origin, time_scale, distance_unit, epoch_mjd, pos}`.
    pub fn from_json(v: &Value) -> Result<Self, String> {
        Ok(Self {
            frame: frame_from(text(v, "frame")?)?,
            origin: origin_from(text(v, "origin")?)?,
            scale: label(v, "time_scale")?,
            dist: label(v, "distance_unit")?,
            epoch_mjd: num(v, "epoch_mjd")?,
            pos: vec3(v, "pos")?,
        })
    }

    /// The record a runner writes.
    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "frame": frame_label(self.frame),
            "origin": origin_label(self.origin),
            "time_scale": self.scale,
            "distance_unit": self.dist,
            "epoch_mjd": self.epoch_mjd,
            "pos": self.pos,
        })
    }

    /// The epoch as an MJD in TDB.
    pub fn epoch_mjd_tdb(&self, engine: &dyn Engine) -> Result<f64, String> {
        self.scale.to_tdb(self.epoch_mjd, engine)
    }

    /// The position in au, the labelled frame and origin unchanged.
    pub fn pos_au(&self) -> [f64; 3] {
        let k = self.dist.to_au();
        [self.pos[0] * k, self.pos[1] * k, self.pos[2] * k]
    }
}

/// A tool's native sky result, with its labels. The frame is the equatorial frame
/// the angles are in; every tool here reports ICRF/J2000 equatorial.
#[derive(Debug, Clone, PartialEq)]
pub struct NativeSky {
    pub angle: Angle,
    pub ra: f64,
    pub dec: f64,
    pub range: Option<(f64, Dist)>,
    /// One-way light time in days, where the tool reports it.
    pub light_time_d: Option<f64>,
    /// What the tool's light time includes beyond the Newtonian geometry (`relativistic_delay`),
    /// when it says so; such a light time is not compared with a Newtonian reference.
    pub light_time_includes: Option<String>,
    /// The epoch the tool reports for this position, with the scale it is in, when it reports one
    /// (`epoch_mjd` and `time_scale`, both or neither).
    pub epoch: Option<(f64, Scale)>,
}

impl NativeSky {
    /// Read `{frame: "icrf", angle_unit, ra, dec, range?, range_unit?, light_time_d?}`.
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let f = frame_from(text(v, "frame")?)?;
        if f != FitFrame::Icrf {
            return Err("a sky position must be labelled icrf (equatorial J2000)".into());
        }
        // The range is either the scalar the tool reports (`range`), or the apparent target
        // position the tool evaluated (`range_vector`) with the origin it is relative to
        // (`range_origin`, which must be `observer`): the harness takes its length. A runner
        // that writes the vector converts nothing; one that subtracted an observer position
        // from an already observer-relative vector (GRSS once did) is refused here, because
        // only the `observer` label is accepted.
        let range = match (
            v.get("range").filter(|r| !r.is_null()),
            v.get("range_vector").filter(|r| !r.is_null()),
        ) {
            (None, None) => None,
            (Some(_), Some(_)) => {
                return Err("a native sky carries both `range` and `range_vector`".into());
            }
            (Some(r), None) => Some((
                r.as_f64()
                    .filter(|x| x.is_finite())
                    .ok_or("native `range` is not finite")?,
                label(v, "range_unit")?,
            )),
            (None, Some(vec)) => {
                let origin = text(v, "range_origin")?;
                if origin != "observer" {
                    return Err(format!(
                        "the native range vector is labelled relative to `{origin}`; only a vector \
                         relative to the `observer` is a range"
                    ));
                }
                let c = vec
                    .as_array()
                    .filter(|a| a.len() == 3)
                    .ok_or("native `range_vector` is not three numbers")?;
                let mut n2 = 0.0;
                for x in c {
                    let x = x
                        .as_f64()
                        .filter(|x| x.is_finite())
                        .ok_or("native `range_vector` has a non-finite component")?;
                    n2 += x * x;
                }
                Some((n2.sqrt(), label(v, "range_unit")?))
            }
        };
        let epoch = match (
            v.get("epoch_mjd").filter(|x| !x.is_null()),
            v.get("time_scale").filter(|x| !x.is_null()),
        ) {
            (None, None) => None,
            (Some(_), Some(_)) => Some((num(v, "epoch_mjd")?, label(v, "time_scale")?)),
            _ => {
                return Err(
                    "a native sky epoch needs both `epoch_mjd` and `time_scale` labels".into(),
                );
            }
        };
        Ok(Self {
            epoch,
            angle: label(v, "angle_unit")?,
            ra: num(v, "ra")?,
            dec: num(v, "dec")?,
            range,
            light_time_d: match v.get("light_time_d").filter(|x| !x.is_null()) {
                None => None,
                Some(t) => Some(
                    t.as_f64()
                        .filter(|x| x.is_finite())
                        .ok_or("native `light_time_d` is not finite")?,
                ),
            },
            light_time_includes: v
                .get("light_time_includes")
                .and_then(Value::as_str)
                .map(str::to_string),
        })
    }

    /// RA in radians.
    pub fn ra_rad(&self) -> f64 {
        self.ra * self.angle.to_rad()
    }

    /// Dec in radians.
    pub fn dec_rad(&self) -> f64 {
        self.dec * self.angle.to_rad()
    }

    /// Range in au: the geometric range the tool reported. Never derived from a light time,
    /// which may include a relativistic delay the geometry does not.
    pub fn range_au(&self) -> Option<f64> {
        self.range.map(|(r, u)| r * u.to_au())
    }

    /// The light time to compare with Horizons' Newtonian one: only a light time the tool
    /// labels as Newtonian (no `light_time_includes` label), so a delay the reference does not
    /// carry is never charged as an error.
    pub fn comparable_light_time_d(&self) -> Option<f64> {
        self.light_time_d
            .filter(|_| self.light_time_includes.is_none())
    }
}

/// Position offset from the reference in km (both ICRF about the SSB, au).
pub fn position_offset_km(pos_au: &[f64; 3], ref_au: &[f64; 3]) -> f64 {
    crate::compare::position_error_km(pos_au, ref_au)
}

/// Sky offsets of a tool's position from the reference position, in arcsec.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyOffsets {
    pub separation_arcsec: f64,
    /// dRA times the cosine of the tool's declination.
    pub d_ra_arcsec: f64,
    pub d_dec_arcsec: f64,
}

/// The offsets of (`ra`, `dec`) from (`ref_ra`, `ref_dec`), all radians. dRA is the plain
/// difference times the cosine of the tool's declination, the expression every channel and
/// the core reference use, and bit-identical to it except across RA = 0, where the difference
/// is brought into (-pi, pi] first so a pair on either side of the wrap is not a full-circle
/// offset.
pub fn sky_offsets(ra: f64, dec: f64, ref_ra: f64, ref_dec: f64) -> SkyOffsets {
    use std::f64::consts::{PI, TAU};
    let mut d_ra = ra - ref_ra;
    if d_ra > PI {
        d_ra -= TAU;
    } else if d_ra < -PI {
        d_ra += TAU;
    }
    SkyOffsets {
        separation_arcsec: angular_separation_arcsec(ra, dec, ref_ra, ref_dec),
        d_ra_arcsec: (d_ra * dec.cos()).to_degrees() * 3600.0,
        d_dec_arcsec: (dec - ref_dec).to_degrees() * 3600.0,
    }
}

/// Range offset in km.
pub fn range_offset_km(range_au: f64, ref_range_au: f64) -> f64 {
    (range_au - ref_range_au) * AU_KM
}

/// Light-time offset in seconds.
pub fn light_time_offset_s(light_time_d: f64, ref_light_time_d: f64) -> f64 {
    (light_time_d - ref_light_time_d) * DAY_S
}

/// Fill empyrean's own comparison with Horizons on a channel row from the position or
/// sky position the channel delivered. A channel writes `emp_pos_au` (propagation) or
/// `emp_ra_rad` / `emp_dec_rad` / `emp_rho_au` / `emp_light_time_d` (ephemeris), ICRF about
/// the SSB in au and radians by the schema's contract, and no difference. A row that
/// carries neither (a reference channel built before the delivered values were written)
/// keeps the numbers it arrived with; nothing is invented. Idempotent.
pub fn fill_empyrean_comparisons(r: &mut crate::schema::ValidationResult) {
    match r.test_type.as_str() {
        "propagation" => {
            if let (Some(p), Some(rf)) = (&r.emp_pos_au, &r.ref_pos_au) {
                r.emp_vs_horizons_km = Some(position_offset_km(p, rf));
            }
        }
        "ephemeris" => {
            if let (Some(ra), Some(dec), Some(rra), Some(rdec)) =
                (r.emp_ra_rad, r.emp_dec_rad, r.ref_ra_rad, r.ref_dec_rad)
            {
                let o = sky_offsets(ra, dec, rra, rdec);
                r.separation_arcsec = Some(o.separation_arcsec);
                r.d_ra_arcsec = Some(o.d_ra_arcsec);
                r.d_dec_arcsec = Some(o.d_dec_arcsec);
            }
            if let (Some(rho), Some(rrho)) = (r.emp_rho_au, r.ref_rho_au) {
                r.d_rho_km = Some(range_offset_km(rho, rrho));
            }
            if let (Some(lt), Some(rlt)) = (r.emp_light_time_d, r.ref_light_time_d) {
                r.d_light_time_s = Some(light_time_offset_s(lt, rlt));
            }
        }
        _ => {}
    }
}

/// The state a plan row hands one tool, already in the tool's native frame, origin,
/// time scale and units. The harness prepares it with the engine ([`prepare_inputs`])
/// and the runner passes it through.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolInput {
    /// `icrf` or `ecliptic_j2000`.
    pub frame: String,
    /// `ssb` or `sun`.
    pub origin: String,
    pub time_scale: Scale,
    pub distance_unit: Dist,
    /// The IC epoch, in `time_scale`.
    pub epoch_mjd: f64,
    /// The target epoch, in `time_scale`.
    pub target_mjd: f64,
    /// The target epoch as an MJD in UTC, for tools whose ephemeris task takes UTC.
    pub target_mjd_utc: Option<f64>,
    /// On an ephemeris row of a tool whose contract takes it
    /// ([`crate::adapter::ToolContract::takes_observer_position`]): the observer's position at
    /// the target epoch, ICRF about the SSB, au, from the engine (an MPC site's own position, the
    /// geocentre for code 500). The runner hands it to the tool and computes no observer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observer_ssb_au: Option<[f64; 3]>,
    pub pos: [f64; 3],
    /// au/day.
    pub vel: [f64; 3],
}

/// One plan row's prepared inputs, keyed by the row's identity. They travel in a sidecar
/// beside the plan, never on the plan rows: the empyrean-core replay reads the plan through
/// its own pinned schema, which refuses a key it does not know.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolInputsRecord {
    pub object: String,
    pub test_type: String,
    pub dt_days: f64,
    pub observer: Option<String>,
    /// Tool id -> its prepared input (empty on an orbit-determination record).
    #[serde(default)]
    pub tool_inputs: std::collections::BTreeMap<String, ToolInput>,
    /// On an `orbit_determination` record: the start the two tools that cannot start from
    /// observations alone (GRSS, OrbFit) are given, an IOD-sized random offset of JPL's orbit
    /// ([`crate::od_start`]). The same start, moved into each tool's basis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_start: Option<crate::od_start::OdStartRecord>,
    /// Why the object has no start (no measured scale, kete's IOD failed, no covariance): GRSS and
    /// OrbFit refuse the object by this reason, never from a default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od_start_error: Option<String>,
}

#[cfg(feature = "distribution")]
mod engine {
    use std::collections::BTreeMap;

    use empyrean::{Context, CoordinateState, Epoch, Frame, Orbit, Origin, Representation};

    use super::*;
    use crate::schema::ValidationResult;

    fn frame_of(f: FitFrame) -> Frame {
        match f {
            FitFrame::Icrf => Frame::ICRF,
            FitFrame::Ecliptic => Frame::EclipticJ2000,
        }
    }

    fn origin_of(o: FitOrigin) -> Origin {
        match o {
            FitOrigin::Ssb => Origin::SSB,
            FitOrigin::Sun => Origin::SUN,
        }
    }

    /// Carry a Cartesian state (au, au/day) between bases with the engine.
    pub fn move_state(
        ctx: &Context,
        epoch_mjd_tdb: f64,
        state: [f64; 6],
        from: (FitFrame, FitOrigin),
        to: (FitFrame, FitOrigin),
    ) -> Result<[f64; 6], String> {
        if from == to {
            return Ok(state);
        }
        let orbit = Orbit::new(CoordinateState {
            epoch: Epoch::from_mjd_tdb(epoch_mjd_tdb),
            elements: state,
            covariance: None,
            representation: Representation::Cartesian,
            frame: frame_of(from.0),
            origin: origin_of(from.1),
        });
        let out = ctx
            .transform_orbits(
                std::slice::from_ref(&orbit),
                Representation::Cartesian,
                frame_of(to.0),
                origin_of(to.1),
            )
            .map_err(|e| format!("engine transform: {e}"))?;
        out.orbits
            .into_iter()
            .next()
            .map(|o| o.state.elements)
            .ok_or_else(|| "engine transform returned no orbit".to_string())
    }

    impl NativeState {
        /// The position as ICRF about the SSB, au, at the epoch's TDB. A state already
        /// there is returned as labelled; any other basis is moved by the engine. A
        /// position needs no velocity, so a zero velocity is passed: the frame rotation
        /// and the origin shift of the position do not depend on it.
        pub fn to_icrf_ssb_au(&self, ctx: &Context) -> Result<[f64; 3], String> {
            let p = self.pos_au();
            let basis = (self.frame, self.origin);
            if basis == (FitFrame::Icrf, FitOrigin::Ssb) {
                return Ok(p);
            }
            let s = move_state(
                ctx,
                self.epoch_mjd_tdb(&crate::adapter::ContextEngine(ctx))?,
                [p[0], p[1], p[2], 0.0, 0.0, 0.0],
                basis,
                (FitFrame::Icrf, FitOrigin::Ssb),
            )?;
            Ok([s[0], s[1], s[2]])
        }
    }

    /// Prepares every adapter's input from a plan row's catalog state, through the adapter
    /// ([`crate::adapter::ToolAdapter::convert_inputs`]) and the engine: the state at the IC
    /// epoch moved to the tool's basis, the epochs in the tool's time scale.
    pub struct InputPreparer<'c> {
        engine: crate::adapter::ContextEngine<'c>,
    }

    impl<'c> InputPreparer<'c> {
        pub fn new(ctx: &'c Context) -> Self {
            Self {
                engine: crate::adapter::ContextEngine(ctx),
            }
        }

        /// The inputs of one row: `None` when the row carries no initial condition.
        pub fn inputs(
            &mut self,
            row: &ValidationResult,
        ) -> Result<Option<BTreeMap<String, ToolInput>>, String> {
            let (Some(p), Some(v)) = (row.ic_pos_au, row.ic_vel_au_d) else {
                return Ok(None);
            };
            let catalog = crate::adapter::CatalogState {
                epoch_mjd_tdb: row.epoch_mjd_tdb,
                target_mjd_tdb: row.t_mjd_tdb,
                pos: p,
                vel: v,
            };
            let mut out = BTreeMap::new();
            for a in crate::adapter::ADAPTERS
                .iter()
                .filter(|a| a.contract.starts_from_state)
            {
                let mut input = (a.convert_inputs)(&catalog, &self.engine)
                    .map_err(|e| format!("{}: {e}", a.contract.id))?;
                // A tool that takes the observer's position is handed the engine's, never one it
                // computes: the ephemeris rows only, at the target epoch, for the row's own site.
                if a.contract.takes_observer_position && row.test_type == "ephemeris" {
                    let code = row.observer.as_deref().ok_or_else(|| {
                        format!(
                            "{}: an ephemeris row with no observer code cannot be given an observer position",
                            a.contract.id
                        )
                    })?;
                    input.observer_ssb_au = Some(
                        crate::adapter::Engine::observer_ssb_au(&self.engine, code, row.t_mjd_tdb)
                            .map_err(|e| format!("{}: {e}", a.contract.id))?,
                    );
                }
                out.insert(a.contract.id.to_string(), input);
            }
            Ok(Some(out))
        }
    }
}

#[cfg(feature = "distribution")]
pub use engine::{InputPreparer, move_state};

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    /// The J2000 mean obliquity of the ecliptic the ecliptic frame is defined by (IAU 1976,
    /// the value JPL's ecliptic uses), arcsec.
    pub(super) const J2000_OBLIQUITY_ARCSEC: f64 = 84381.448;
    /// The IAU 2006 value, 0.042 arcsec smaller: a different frame, which the tolerance refuses.
    const IAU2006_OBLIQUITY_ARCSEC: f64 = 84381.406;
    /// Tolerance of a pure rotation of a 1 au vector, au: the conversion's precision (the
    /// measured deviation is 6e-17), with a margin of four orders of magnitude.
    pub(super) const ROTATION_TOL_AU: f64 = 1e-12;
    /// The ICRS frame bias, about 17 milliarcseconds in magnitude (8e-8 rad): what the ecliptic
    /// frame would carry if it were taken from the equinox frame rather than ICRF.
    const FRAME_BIAS_RAD: f64 = 8.0e-8;

    /// (sin, cos) of an obliquity given in arcsec.
    pub(super) fn obliquity_sin_cos(arcsec: f64) -> (f64, f64) {
        (arcsec * PI / 648_000.0).sin_cos()
    }

    /// The tolerance is tight enough to fail the errors it exists to catch: the IAU 2006
    /// obliquity (0.042 arcsec, 2e-7 rad) and an 8e-8 rad frame bias each move a 1 au vector by
    /// far more than 1e-12 au (a 1e-6 tolerance, the old one, passed both). The rotations are
    /// applied to the vector (0, 0.6, 0.8): both y and z move.
    #[test]
    fn a_wrong_obliquity_or_a_frame_bias_fails_the_tolerance() {
        let rot =
            |(s, c): (f64, f64), v: [f64; 3]| [v[0], c * v[1] + s * v[2], -s * v[1] + c * v[2]];
        let v = [0.0, 0.6, 0.8];
        let truth = rot(obliquity_sin_cos(J2000_OBLIQUITY_ARCSEC), v);
        let dist = |a: [f64; 3], b: [f64; 3]| {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
        };
        // IAU 2006 obliquity.
        let alt = rot(obliquity_sin_cos(IAU2006_OBLIQUITY_ARCSEC), v);
        let d = dist(alt, truth);
        assert!(
            d > 1e3 * ROTATION_TOL_AU && d < 1e-6,
            "IAU 2006 obliquity moves it {d:e}"
        );
        // A frame bias of 8e-8 rad: a small extra rotation about z of the ecliptic vector.
        let (s, c) = FRAME_BIAS_RAD.sin_cos();
        let w = [
            c * truth[0] - s * truth[1],
            s * truth[0] + c * truth[1],
            truth[2],
        ];
        let d = dist(w, truth);
        // A rotation about z moves a vector with x = 0, y = 0.4 by 3e-8 (the y component is
        // what turns), still 4 orders of magnitude over the tolerance.
        assert!(d > 1e3 * ROTATION_TOL_AU, "the frame bias moves it {d:e}");
        // Both would have passed the old 1e-6 tolerance.
        assert!(dist(alt, truth) < 1e-6 && d < 1e-6);
        // The J2000 value itself reproduces the constants the old test hard-coded.
        let (s0, c0) = obliquity_sin_cos(J2000_OBLIQUITY_ARCSEC);
        assert!((s0 - 0.397_777_155_931_913_7).abs() < 1e-15);
        assert!((c0 - 0.917_482_062_069_181_8).abs() < 1e-15);
    }

    use super::*;

    #[test]
    fn a_tt_label_needs_the_engine_and_a_tdb_label_does_not() {
        use crate::adapter::NoEngine;
        assert_eq!(Scale::Tdb.to_tdb(60000.5, &NoEngine), Ok(60000.5));
        assert_eq!(Scale::Tdb.from_tdb(60000.5, &NoEngine), Ok(60000.5));
        // No engine, no TT conversion: an error, never a series.
        assert!(Scale::Tt.to_tdb(60000.5, &NoEngine).is_err());
        assert!(Scale::Tt.from_tdb(60000.5, &NoEngine).is_err());
    }

    #[test]
    fn units_convert_to_au_and_radians() {
        assert_eq!(Dist::Au.to_au(), 1.0);
        assert!((Dist::Km.to_au() * AU_KM - 1.0).abs() < 1e-15);
        assert!((Angle::Deg.to_rad() - 0.017453292519943295).abs() < 1e-18);
        assert!((Angle::Arcsec.to_rad() * 3600.0 - Angle::Deg.to_rad()).abs() < 1e-18);
    }

    #[test]
    fn a_native_state_round_trips_through_its_json() {
        let s = NativeState {
            frame: FitFrame::Ecliptic,
            origin: FitOrigin::Sun,
            scale: Scale::Tt,
            dist: Dist::Km,
            epoch_mjd: 61200.5,
            pos: [1.5e8, -2.0e7, 3.0e6],
        };
        assert_eq!(NativeState::from_json(&s.to_json()).unwrap(), s);
        let au = s.pos_au();
        assert!((au[0] * AU_KM - 1.5e8).abs() < 1e-6);
    }

    #[test]
    fn an_unknown_or_missing_label_is_refused_by_name() {
        let mut j = serde_json::json!({
            "frame": "icrf", "origin": "ssb", "time_scale": "tdb",
            "distance_unit": "au", "epoch_mjd": 1.0, "pos": [1.0, 2.0, 3.0]
        });
        assert!(NativeState::from_json(&j).is_ok());
        j["frame"] = "galactic".into();
        assert!(NativeState::from_json(&j).unwrap_err().contains("galactic"));
        j["frame"] = "icrf".into();
        j.as_object_mut().unwrap().remove("origin");
        assert!(NativeState::from_json(&j).unwrap_err().contains("origin"));
        j["origin"] = "ssb".into();
        j.as_object_mut().unwrap().remove("time_scale");
        assert!(
            NativeState::from_json(&j)
                .unwrap_err()
                .contains("time_scale")
        );
    }

    #[test]
    fn a_sky_position_in_any_unit_is_the_same_sky_position() {
        let deg = serde_json::json!({"frame":"icrf","angle_unit":"deg","ra":123.456,
            "dec":-12.5,"range":1.5,"range_unit":"au","light_time_d":0.0087});
        let rad = serde_json::json!({"frame":"icrf","angle_unit":"rad",
            "ra":123.456_f64.to_radians(),"dec":(-12.5_f64).to_radians(),
            "range":1.5 * AU_KM,"range_unit":"km"});
        let a = NativeSky::from_json(&deg).unwrap();
        let b = NativeSky::from_json(&rad).unwrap();
        assert!((a.ra_rad() - b.ra_rad()).abs() < 1e-15);
        assert!((a.dec_rad() - b.dec_rad()).abs() < 1e-15);
        assert!((a.range_au().unwrap() - b.range_au().unwrap()).abs() < 1e-12);
        assert_eq!(a.light_time_d, Some(0.0087));
        let ecl =
            serde_json::json!({"frame":"ecliptic_j2000","angle_unit":"deg","ra":1.0,"dec":1.0});
        assert!(NativeSky::from_json(&ecl).is_err());
    }

    #[test]
    fn range_is_geometric_and_a_relativistic_light_time_is_never_compared() {
        let j = |extra: Value| {
            let mut v = serde_json::json!({"frame":"icrf","angle_unit":"deg","ra":1.0,"dec":2.0,
                "range":1.5,"range_unit":"au","light_time_d":0.0087});
            v.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            NativeSky::from_json(&v).unwrap()
        };
        // A Newtonian light time (no label) is compared; the range is the geometric one given.
        let newtonian = j(serde_json::json!({}));
        assert_eq!(newtonian.range_au(), Some(1.5));
        assert_eq!(newtonian.comparable_light_time_d(), Some(0.0087));
        // GRSS's carries the Shapiro delay Horizons' does not: not compared, range unaffected.
        let grss = j(serde_json::json!({"light_time_includes": "relativistic_delay"}));
        assert_eq!(grss.comparable_light_time_d(), None);
        assert_eq!(grss.range_au(), Some(1.5));
        // No range is never made up from a light time.
        let mut v = serde_json::json!({"frame":"icrf","angle_unit":"deg","ra":1.0,"dec":2.0,
            "light_time_d":0.0087});
        assert_eq!(NativeSky::from_json(&v).unwrap().range_au(), None);
        // A non-finite light time is refused by name, not dropped.
        v["light_time_d"] = Value::String("x".into());
        assert!(
            NativeSky::from_json(&v)
                .unwrap_err()
                .contains("light_time_d")
        );
    }

    #[test]
    fn sky_offsets_have_known_answers() {
        // One arcsecond in Dec.
        let o = sky_offsets(1.0, 0.5 + (1.0_f64 / 3600.0).to_radians(), 1.0, 0.5);
        assert!((o.separation_arcsec - 1.0).abs() < 1e-9);
        assert!((o.d_dec_arcsec - 1.0).abs() < 1e-9);
        assert!(o.d_ra_arcsec.abs() < 1e-12);
        // One arcsecond of RA at Dec = 60 degrees is cos(60) arcseconds of sky.
        let dec = 60.0_f64.to_radians();
        let o = sky_offsets(1.0 + (1.0_f64 / 3600.0).to_radians(), dec, 1.0, dec);
        assert!((o.d_ra_arcsec - 0.5).abs() < 1e-9, "{o:?}");
        assert!((o.separation_arcsec - 0.5).abs() < 1e-6);
        // Across RA = 0 the offset is two arcseconds, not a full circle.
        let eps = (1.0_f64 / 3600.0).to_radians();
        let o = sky_offsets(eps, 0.0, std::f64::consts::TAU - eps, 0.0);
        assert!((o.d_ra_arcsec - 2.0).abs() < 1e-9, "{o:?}");
    }

    #[test]
    fn position_range_and_light_time_offsets_have_known_answers() {
        let a = [1.0, 0.0, 0.0];
        let b = [1.0, 1e-6, 0.0];
        assert!((position_offset_km(&a, &b) - 1e-6 * AU_KM).abs() < 1e-6);
        assert!((range_offset_km(1.0 + 1e-6, 1.0) - 1e-6 * AU_KM).abs() < 1e-5);
        assert!((light_time_offset_s(0.5, 0.25) - 21_600.0).abs() < 1e-9);
    }

    const ARC: f64 = std::f64::consts::PI / 180.0 / 3600.0;
    #[test]
    fn a_channel_row_gets_its_comparison_from_the_delivered_values_and_nothing_invented() {
        use crate::schema::ValidationResult;
        let mut p = ValidationResult::empty();
        p.test_type = "propagation".into();
        p.emp_pos_au = Some([1.0, 0.0, 1e-7]);
        p.ref_pos_au = Some([1.0, 0.0, 0.0]);
        fill_empyrean_comparisons(&mut p);
        assert!((p.emp_vs_horizons_km.unwrap() - 1e-7 * AU_KM).abs() < 1e-6);
        let mut e = ValidationResult::empty();
        e.test_type = "ephemeris".into();
        (e.emp_ra_rad, e.emp_dec_rad, e.emp_rho_au) = (Some(0.5 + ARC), Some(0.25), Some(2.0));
        (e.ref_ra_rad, e.ref_dec_rad, e.ref_rho_au) = (Some(0.5), Some(0.25), Some(2.0));
        fill_empyrean_comparisons(&mut e);
        assert!((e.d_ra_arcsec.unwrap() - 0.25_f64.cos()).abs() < 1e-9);
        assert_eq!(e.d_dec_arcsec, Some(0.0));
        assert_eq!(e.d_rho_km, Some(0.0));
        assert_eq!(
            e.d_light_time_s, None,
            "no delivered light time, none invented"
        );
        // A row that delivered nothing keeps the numbers it arrived with.
        let mut core = ValidationResult::empty();
        core.test_type = "ephemeris".into();
        core.separation_arcsec = Some(0.123);
        fill_empyrean_comparisons(&mut core);
        assert_eq!(core.separation_arcsec, Some(0.123));
    }

    // ── Known answers with the engine (the registered kernels, offline) ──────────────
    #[cfg(feature = "kernel-tests")]
    mod with_engine {
        use super::*;
        use crate::compare::AU_KM;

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

        /// TDB - TT through the engine, pinned to the SOFA value written in the test: at MJD
        /// 60000.5 TDB the geocentric term is +1.2930 ms (erfa.dtdb, computed apart from this
        /// crate and from the engine); the two-term series used before gave +1.3152 ms, 22 us off.
        /// Tolerance 3 us: the engine's UTC-TDB in an f64 MJD resolves 0.6 us.
        #[test]
        fn tt_and_tdb_are_related_by_the_sofa_term_through_the_engine() {
            use crate::adapter::Engine;
            let ctx = ctx();
            let e = crate::adapter::ContextEngine(&ctx);
            let d = e.tdb_minus_tt_seconds(60000.5).unwrap();
            assert!((d - 1.2930e-3).abs() < 3.0e-6, "{d}");
            assert!(
                (d - 1.3152e-3).abs() > 1.0e-5,
                "the old series would pass: {d}"
            );
            // The TT epoch of the TDB one, and back.
            let tt = e.mjd_tt_of_tdb(60000.5).unwrap();
            assert!(((60000.5 - tt) * DAY_S - 1.2930e-3).abs() < 3.0e-6);
            assert!((e.mjd_tdb_of_tt(tt).unwrap() - 60000.5).abs() * DAY_S < 2.0e-6);
            // Near the term's negative extreme, MJD 55472.0 TDB: erfa.dtdb = -1.65853 ms.
            let d2 = e.tdb_minus_tt_seconds(55472.0).unwrap();
            assert!((d2 + 1.65853e-3).abs() < 3.0e-6, "{d2}");
        }

        /// Round trip: a catalog state moved to each tool's basis and brought back by
        /// `NativeState::to_icrf_ssb_au` is the state it started as, to 1e-13 au (1.5 cm,
        /// three orders above the rounding of a 1 au vector, 1e-16 au, through two transforms).
        #[test]
        fn every_tool_basis_round_trips_to_the_catalog_state() {
            let ctx = ctx();
            let state = [-0.9, 0.5, 0.18, -0.008, -0.011, -0.004];
            let epoch = 61200.25;
            for (tool, frame, origin, scale) in crate::adapter::ADAPTERS
                .iter()
                .map(|a| {
                    let b = a.contract.sky_input.unwrap_or(a.contract.input);
                    (a.contract.id, b.frame, b.origin, b.scale)
                })
                .chain([("kete", FitFrame::Ecliptic, FitOrigin::Ssb, Scale::Tdb)])
            {
                let out = move_state(
                    &ctx,
                    epoch,
                    state,
                    (FitFrame::Icrf, FitOrigin::Ssb),
                    (frame, origin),
                )
                .unwrap();
                let engine = crate::adapter::ContextEngine(&ctx);
                let (e, back) = (
                    scale.from_tdb(epoch, &engine).unwrap(),
                    NativeState {
                        frame,
                        origin,
                        scale,
                        dist: Dist::Au,
                        epoch_mjd: scale.from_tdb(epoch, &engine).unwrap(),
                        pos: [out[0], out[1], out[2]],
                    },
                );
                let _ = e;
                let p = back.to_icrf_ssb_au(&ctx).unwrap();
                for k in 0..3 {
                    assert!((p[k] - state[k]).abs() < 1e-13, "{tool} axis {k}: {p:?}");
                }
            }
            // The Sun is not at the barycentre: a heliocentric state really moved.
            let sun = move_state(
                &ctx,
                epoch,
                state,
                (FitFrame::Icrf, FitOrigin::Ssb),
                (FitFrame::Icrf, FitOrigin::Sun),
            )
            .unwrap();
            assert!((sun[0] - state[0]).abs() > 1e-4);
        }

        /// Known answers that do not use the engine's forward-and-back path: the ecliptic basis
        /// is the ICRF basis rotated about x by the J2000 obliquity, 84381.448 arcsec (the value
        /// JPL's ecliptic frame is defined by), computed here from that number alone. A sign, an
        /// obliquity or a swapped-axis error moves these. The tolerance is 1e-12 au on a 1 au
        /// vector, the conversion's own precision (measured deviation: 6e-17): the engine's
        /// ecliptic frame IS that pure rotation, with no ICRS frame bias on top, so the old 1e-6
        /// (which passed any obliquity error under 0.22 arcsec) is gone, and
        /// `a_wrong_obliquity_or_a_frame_bias_fails_the_tolerance` shows the discriminating power.
        #[test]
        fn the_ecliptic_basis_is_the_obliquity_rotation_of_icrf_written_out_by_hand() {
            let ctx = ctx();
            let (sin_e, cos_e) = super::obliquity_sin_cos(super::J2000_OBLIQUITY_ARCSEC);
            // ICRF (0, 1, 0) is ecliptic (0, cos e, -sin e); ICRF (0, 0, 1) is (0, sin e, cos e).
            let y = move_state(
                &ctx,
                60000.0,
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                (FitFrame::Icrf, FitOrigin::Ssb),
                (FitFrame::Ecliptic, FitOrigin::Ssb),
            )
            .unwrap();
            let z = move_state(
                &ctx,
                60000.0,
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                (FitFrame::Icrf, FitOrigin::Ssb),
                (FitFrame::Ecliptic, FitOrigin::Ssb),
            )
            .unwrap();
            for (got, want) in [(y[1], cos_e), (y[2], -sin_e), (z[1], sin_e), (z[2], cos_e)] {
                assert!(
                    (got - want).abs() < super::ROTATION_TOL_AU,
                    "{got} vs {want}"
                );
            }
            assert!(
                y[0].abs() < super::ROTATION_TOL_AU && z[0].abs() < super::ROTATION_TOL_AU,
                "x is the rotation axis"
            );
            // adam-core's prepared input for a real state is the same rotation, by hand.
            let doc: Value =
                serde_json::from_str(include_str!("../fixtures/known-answers/conversions.json"))
                    .unwrap();
            let k = &doc["orbfit_seed"];
            let p: Vec<f64> = k["ic_pos_au"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let mut row = crate::schema::ValidationResult::empty();
            row.epoch_mjd_tdb = k["epoch_mjd_tdb"].as_f64().unwrap();
            row.t_mjd_tdb = row.epoch_mjd_tdb;
            row.ic_pos_au = Some([p[0], p[1], p[2]]);
            row.ic_vel_au_d = Some([0.0, 0.0, 0.0]);
            let inputs = InputPreparer::new(&ctx).inputs(&row).unwrap().unwrap();
            let a = &inputs["adam-core-rust"];
            assert_eq!(
                (a.frame.as_str(), a.origin.as_str()),
                ("ecliptic_j2000", "ssb")
            );
            let by_hand = [
                p[0],
                cos_e * p[1] + sin_e * p[2],
                -sin_e * p[1] + cos_e * p[2],
            ];
            for (i, (got, want)) in a.pos.iter().zip(by_hand).enumerate() {
                assert!(
                    (got - want).abs() < super::ROTATION_TOL_AU,
                    "axis {i}: {got} vs {want}"
                );
            }
            // Mutation: a flipped rotation sign gives a different y/z mix.
            assert!(
                (a.pos[1] - (cos_e * p[1] - sin_e * p[2])).abs() > super::ROTATION_TOL_AU
                    || p[2].abs() < 1e-3
            );
        }

        /// `target_mjd_utc` is the engine's UTC for the TDB target, as an MJD whose fraction is the
        /// UTC day fraction (oorb's `--start-mjd-utc`). The targets at 0h TDB on the leap-second
        /// days (MJD 56109, 57204, 57754) are checked against the leap-second table written out
        /// by hand; the two conventions differ there by about 1 s, so the test pins the one used.
        #[test]
        fn the_utc_target_matches_the_leap_second_table_on_leap_second_days() {
            let ctx = ctx();
            // (mjd, TAI-UTC in effect at that 0h TDB, i.e. just after the leap second).
            for (mjd, tai_utc) in [(56109.0, 35.0), (57204.0, 36.0), (57754.0, 37.0)] {
                let mut row = crate::schema::ValidationResult::empty();
                row.epoch_mjd_tdb = mjd;
                row.t_mjd_tdb = mjd;
                row.ic_pos_au = Some([1.0, 0.0, 0.0]);
                row.ic_vel_au_d = Some([0.0, 0.0, 0.0]);
                let utc = InputPreparer::new(&ctx).inputs(&row).unwrap().unwrap()["oorb"]
                    .target_mjd_utc
                    .unwrap();
                // 0h TDB falls about 69 s before 0h UTC of the same MJD, so on a leap-second day
                // it is still the PREVIOUS day, with the TAI-UTC in effect before the step
                // (tai_utc - 1): the convention oorb takes is the UTC instant as an MJD with the
                // fraction of that preceding 86 400 s day. Equal to the hand table to 2 ms (the
                // TDB-TT term, at most 1.7 ms).
                let want = mjd - ((tai_utc - 1.0) + 32.184) / 86_400.0;
                assert!(
                    (utc - want).abs() * 86_400.0 < 0.002,
                    "MJD {mjd}: utc {utc} vs {want} ({} s)",
                    (utc - want) * 86_400.0
                );
            }
        }

        /// An ephemeris row's jorbit input carries the engine's own observer position for the row's
        /// site, ICRF about the SSB: the geocentre for `500`, a ground site offset from it by the
        /// Earth's radius or less, and nothing on a propagation row or for a tool that computes
        /// its own observer. Mutation: leave `observer_ssb_au` unset, take the site from another
        /// code, or fill it on every tool, and this fails.
        #[test]
        fn a_jorbit_ephemeris_row_carries_the_engines_observer_position() {
            let ctx = ctx();
            let t = 60030.0;
            let make = |test_type: &str, observer: Option<&str>| {
                let mut row = crate::schema::ValidationResult::empty();
                row.epoch_mjd_tdb = 60000.0;
                row.t_mjd_tdb = t;
                row.test_type = test_type.to_string();
                row.observer = observer.map(str::to_string);
                row.ic_pos_au = Some([1.0, 0.2, 0.1]);
                row.ic_vel_au_d = Some([0.0, 0.017, 0.0]);
                row
            };
            let at = |code: &str| {
                let got = ctx
                    .get_observers(
                        &[code],
                        &[empyrean::Epoch::from_mjd_tdb(t)],
                        empyrean::Frame::ICRF,
                        empyrean::Origin::SSB,
                    )
                    .unwrap();
                got[0].position
            };
            let mut seen = Vec::new();
            for code in ["500", "F51", "W84"] {
                let inputs = InputPreparer::new(&ctx)
                    .inputs(&make("ephemeris", Some(code)))
                    .unwrap()
                    .unwrap();
                let got = inputs["jorbit"]
                    .observer_ssb_au
                    .expect("the observer position");
                assert_eq!(got, at(code), "{code}");
                seen.push(got);
                for (tool, input) in &inputs {
                    assert!(
                        tool == "jorbit" || input.observer_ssb_au.is_none(),
                        "{tool} computes its own observer"
                    );
                }
            }
            // The geocentre is the Earth's centre: about 1 au from the SSB; a ground site is the
            // Earth's radius (4.3e-5 au) or less from it, and two sites differ.
            let dist = |a: [f64; 3], b: [f64; 3]| {
                ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
            };
            assert!((0.98..1.02).contains(&dist(seen[0], [0.0; 3])));
            for site in &seen[1..] {
                let off = dist(*site, seen[0]);
                assert!(off > 1e-6 && off < 4.3e-5, "{off}");
            }
            assert!(dist(seen[1], seen[2]) > 1e-6);
            // A propagation row has no observer to hand over.
            let inputs = InputPreparer::new(&ctx)
                .inputs(&make("propagation", None))
                .unwrap()
                .unwrap();
            assert!(inputs.values().all(|i| i.observer_ssb_au.is_none()));
            // An ephemeris row without a site is refused by name, never given the geocentre.
            let err = InputPreparer::new(&ctx)
                .inputs(&make("ephemeris", None))
                .unwrap_err();
            assert!(err.contains("no observer code"), "{err}");
            for code in ["500", "F51", "W84"] {
                let p = at(code);
                eprintln!(
                    "OBSERVER {code} {t} {:.17e} {:.17e} {:.17e}",
                    p[0], p[1], p[2]
                );
            }
        }

        /// OrbFit's seed: Bennu's catalog state made heliocentric ecliptic J2000 by the engine,
        /// against the step the OrbFit runner used to do itself (the Sun's DE440 state by SPK
        /// evaluation, `runners/sunstate`, recorded in the fixture, then the obliquity rotation
        /// written out by hand here). Position and velocity agree to 1e-12 (measured 1.4e-17 au
        /// and 1.7e-18 au/day: the Sun origin and the rotation both exact); the epoch is in TT.
        #[test]
        fn orbfits_seed_is_the_catalog_state_made_heliocentric_ecliptic() {
            let ctx = ctx();
            let doc: Value =
                serde_json::from_str(include_str!("../fixtures/known-answers/conversions.json"))
                    .unwrap();
            let k = &doc["orbfit_seed"];
            let v3 = |key: &str| -> [f64; 3] {
                let a = k[key].as_array().unwrap();
                [
                    a[0].as_f64().unwrap(),
                    a[1].as_f64().unwrap(),
                    a[2].as_f64().unwrap(),
                ]
            };
            let mut row = crate::schema::ValidationResult::empty();
            row.epoch_mjd_tdb = k["epoch_mjd_tdb"].as_f64().unwrap();
            row.t_mjd_tdb = k["t_mjd_tdb"].as_f64().unwrap();
            row.ic_pos_au = Some(v3("ic_pos_au"));
            row.ic_vel_au_d = Some(v3("ic_vel_au_d"));
            let inputs = InputPreparer::new(&ctx).inputs(&row).unwrap().unwrap();
            let o = &inputs["orbfit"];
            assert_eq!(
                (o.frame.as_str(), o.origin.as_str()),
                ("ecliptic_j2000", "sun")
            );
            assert_eq!(o.time_scale, Scale::Tt);
            assert!(
                (o.epoch_mjd
                    - Scale::Tt
                        .from_tdb(row.epoch_mjd_tdb, &crate::adapter::ContextEngine(&ctx))
                        .unwrap())
                .abs()
                    < 1e-12
            );
            // The fixture's heliocentric ICRF state, rotated about x by the obliquity by hand.
            let (sin_e, cos_e) = super::obliquity_sin_cos(super::J2000_OBLIQUITY_ARCSEC);
            let rot = |v: [f64; 3]| {
                [
                    v[0],
                    cos_e * v[1] + sin_e * v[2],
                    -sin_e * v[1] + cos_e * v[2],
                ]
            };
            for (got, want) in o.pos.iter().zip(rot(v3("helio_pos_au"))) {
                assert!(
                    (got - want).abs() < super::ROTATION_TOL_AU,
                    "pos {got} vs {want}"
                );
            }
            for (got, want) in o.vel.iter().zip(rot(v3("helio_vel_au_d"))) {
                assert!(
                    (got - want).abs() < super::ROTATION_TOL_AU,
                    "vel {got} vs {want}"
                );
            }
            // It really moved: the Sun is 0.003-0.01 au from the barycentre.
            let moved = (o.pos[0] - row.ic_pos_au.unwrap()[0]).abs();
            assert!(moved > 1e-4, "{moved}");
        }

        /// A real object, Bennu, from the 10-object catalog run, through every tool whose
        /// result the harness converts: the native record the runner wrote, converted and
        /// compared with Horizons by this module, against the number the old runner-side
        /// computation gave on the same row. The tolerance per tool is stated where it is set.
        #[test]
        fn bennu_native_results_reproduce_the_runner_side_comparisons() {
            let ctx = ctx();
            let raw = include_str!("../fixtures/known-answers/conversions.json");
            let doc: Value = serde_json::from_str(raw).unwrap();
            let mut checked = 0;
            for (tool, e) in doc["tools"].as_object().unwrap() {
                // Propagation, km. The runners that returned ICRF about the SSB (assist,
                // jorbit, grss, adam-core-rust) agree to the rounding of an au vector
                // (1e-6 km); kete's ecliptic position rotated by the engine instead of kete
                // agrees to 1e-4 km (the two rotations differ by a rounding of the obliquity);
                // oorb now carries its epochs in TT, which moves a 30 km/s object by up to
                // 1.7 ms * 30 km/s = 0.05 km, so its tolerance is 0.1 km.
                let tol_km = if tool == "oorb" { 0.1 } else { 1e-4 };
                if let Some(p) = e.get("propagation") {
                    let native = NativeState::from_json(&p["native"]).unwrap();
                    let pos = native.to_icrf_ssb_au(&ctx).unwrap();
                    let rf: Vec<f64> = p["ref_pos_au"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap())
                        .collect();
                    let d = position_offset_km(&pos, &[rf[0], rf[1], rf[2]]);
                    let old = p["run3_vs_horizons_km"].as_f64().unwrap();
                    assert!((d - old).abs() < tol_km, "{tool}: {d} vs {old}");
                    checked += 1;
                }
                // Ephemeris, arcsec: the runners that returned RA/Dec in degrees or radians
                // agree to 1e-9 arcsec; oorb's UTC epoch now comes from the engine, which
                // moves an object by less than 0.01 arcsec at Bennu's rate.
                let tol_as = if tool == "oorb" { 0.01 } else { 1e-6 };
                if let Some(p) = e.get("ephemeris") {
                    let sky = NativeSky::from_json(&p["native"]).unwrap();
                    let r: Vec<f64> = p["ref_sky"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap())
                        .collect();
                    let o = sky_offsets(sky.ra_rad(), sky.dec_rad(), r[0], r[1]);
                    let old = p["run3_separation_arcsec"].as_f64().unwrap();
                    assert!(
                        (o.separation_arcsec - old).abs() < tol_as,
                        "{tool}: {} vs {old}",
                        o.separation_arcsec
                    );
                    let old_dec = p["run3_d_dec_arcsec"].as_f64().unwrap();
                    assert!((o.d_dec_arcsec - old_dec).abs() < tol_as, "{tool} dDec");
                    checked += 1;
                }
            }
            assert!(
                checked >= 10,
                "every tool's propagation and sky were checked: {checked}"
            );
            let _ = AU_KM;
        }
    }
    /// GRSS's apparent target state is relative to the observer: the range is its length, and a
    /// vector labelled against any other origin, or a record that carries both forms, is refused.
    #[test]
    fn a_range_vector_relative_to_the_observer_is_the_range_by_its_length() {
        let sky = |extra: serde_json::Value| {
            let mut v = serde_json::json!({"frame":"icrf","angle_unit":"arcsec","ra":1.0,"dec":2.0,
                "range_unit":"au"});
            for (k, x) in extra.as_object().unwrap() {
                v[k] = x.clone();
            }
            NativeSky::from_json(&v)
        };
        let ok = sky(serde_json::json!({"range_vector":[0.3,0.4,1.2],"range_origin":"observer"}))
            .unwrap();
        assert_eq!(ok.range_au(), Some(1.3));
        let e = sky(serde_json::json!({"range_vector":[0.3,0.4,1.2],"range_origin":"ssb"}))
            .unwrap_err();
        assert!(e.contains("`ssb`") && e.contains("observer"), "{e}");
        let e = sky(serde_json::json!({"range_vector":[0.3,0.4,1.2]})).unwrap_err();
        assert!(e.contains("range_origin"), "{e}");
        let e = sky(serde_json::json!({"range":1.3,"range_vector":[0.3,0.4,1.2],
            "range_origin":"observer"}))
        .unwrap_err();
        assert!(e.contains("both"), "{e}");
        let e = sky(serde_json::json!({"range_vector":[0.3,0.4],"range_origin":"observer"}))
            .unwrap_err();
        assert!(e.contains("three numbers"), "{e}");
    }
}
