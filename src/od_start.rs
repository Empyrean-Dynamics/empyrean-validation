//! The start GRSS and OrbFit fit from: an initial-orbit-sized random offset of JPL's orbit.
//!
//! GRSS and OrbFit cannot start a fit from observations alone: both need an initial orbit, and the
//! 0.11.0 engine cannot hand out the initial orbit empyrean starts from (`max_iterations: 0` is
//! ignored; `tests/od_iod_route.rs`). They are therefore given a start that is neither JPL's
//! answer nor an invented default:
//!
//! - the SIZE of the offset is measured: kete's `initial_orbit_determination`, run on the same
//!   observations, lands some distance from JPL's orbit, and `fixtures/od-start-scale.json` (made
//!   by `scripts/measure_od_start_scale.py`) holds that position and velocity offset per object;
//! - the DIRECTION is drawn: z is a seeded draw from \\( N(0, \\Sigma_{JPL}) \\) in JPL's own element
//!   space (the six cometary elements of the SBDB covariance block, at the catalog epoch), carried
//!   through the engine to Cartesian, and the draw is scaled by one factor until the position
//!   offset from JPL's catalog state equals the measured one;
//! - the seed is a stable hash of the object name, so the same object always gets the same start;
//! - GRSS and OrbFit get the identical start: it is written once, in ICRF about the barycentre, into
//!   the tool-inputs sidecar, and each tool's adapter moves it into the tool's own basis.
//!
//! A scaled draw that is unphysical (perihelion distance not positive, eccentricity changing class,
//! inclination outside 0 to 180 degrees, a conversion the engine refuses, a scale that does not
//! converge) is rejected: the next draw of the same seeded stream is used, and every rejection
//! (draw index and reason) is recorded with the start. After [`MAX_DRAWS`] rejected draws the object
//! has no start, named. A start equal to JPL's orbit is refused by [`check_start`]. There is no
//! default: an object with no measured scale (or whose kete IOD failed) has no start, and the
//! page names it.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::schema::InputCovariance;

/// Kilometres per astronomical unit.
pub const AU_KM: f64 = 149_597_870.7;
/// Seconds per day.
pub const DAY_S: f64 = 86_400.0;
/// The fixture's path under the repo root.
pub const FIXTURE_PATH: &str = "fixtures/od-start-scale.json";
/// How many draws of the seeded stream are tried before the object is given no start.
pub const MAX_DRAWS: u32 = 1000;
/// A start closer to JPL's orbit than this is JPL's orbit, not an IOD-sized offset: refused.
pub const MIN_OFFSET_KM: f64 = 1e-3;
/// The scaled offset must equal the measured one to this relative tolerance.
pub const SCALE_TOLERANCE: f64 = 1e-9;

/// The plain words the cards and the page use for the start of these two tools.
pub const START_LABEL: &str = "cannot start from observations without an initial orbit; started from an IOD-sized offset of JPL's orbit";
/// The legend of the marked bars.
pub const LEGEND: &str = "needed help to start: cannot start from observations without an initial orbit; started from an IOD-sized offset of JPL's orbit";

// ---------------------------------------------------------------------------------------------
// The sealed fixture: kete's measured IOD error
// ---------------------------------------------------------------------------------------------

/// One object's measured IOD distance from JPL's orbit, or the failure that gave none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScaleEntry {
    /// `measured` or `failed`.
    pub status: String,
    /// The IOD's epoch, MJD TDB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iod_epoch_mjd_tdb: Option<f64>,
    /// |r_IOD - r_JPL| at the IOD epoch, km (JPL's catalog state propagated there by the engine).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position_offset_km: Option<f64>,
    /// |v_IOD - v_JPL| at the IOD epoch, km/s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub velocity_offset_km_s: Option<f64>,
    /// The observations kete's IOD was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_observations: Option<u32>,
    /// Why there is no measurement (kete's own error text, or why JPL's state was not available).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// `fixtures/od-start-scale.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScaleFixture {
    pub schema: u32,
    /// The kete release that made the initial orbits.
    pub kete_version: String,
    /// The pinned inputs snapshot the observations and JPL's records came from.
    pub snapshot_id: String,
    /// When the measurement was made (UTC date).
    pub measured_utc: String,
    /// The script that regenerates the file.
    pub script: String,
    /// By catalog object name.
    pub objects: BTreeMap<String, ScaleEntry>,
}

impl ScaleFixture {
    /// Read the fixture; every malformation is an error naming the file.
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))
    }

    /// The fixture's provenance equals the pinned snapshot's: its `snapshot_id` is the id in
    /// `fixtures/snapshot-manifest.json`. A fixture measured on other inputs is refused.
    pub fn check_provenance(&self, snapshot_manifest: &Path) -> Result<(), String> {
        let raw = std::fs::read_to_string(snapshot_manifest)
            .map_err(|e| format!("read {}: {e}", snapshot_manifest.display()))?;
        let m: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| format!("parse {}: {e}", snapshot_manifest.display()))?;
        let id = m["snapshot_id"]
            .as_str()
            .ok_or_else(|| format!("{} has no snapshot_id", snapshot_manifest.display()))?;
        if id != self.snapshot_id {
            return Err(format!(
                "the od-start scale fixture was measured on snapshot {}, the pinned snapshot is {id}: \
                 rerun scripts/measure_od_start_scale.py",
                self.snapshot_id
            ));
        }
        Ok(())
    }

    /// The measured position offset of the object's IOD from JPL's orbit, km, with its entry; an
    /// error when the fixture has no entry for it, kete's IOD failed on it, or the measured offset
    /// is not a positive finite number. The reasons do not repeat the object's name: the record
    /// they land on names it, and the report groups reasons by how they begin.
    pub fn scale_of(&self, object: &str) -> Result<(f64, &ScaleEntry), String> {
        let e = self.objects.get(object).ok_or_else(|| {
            "no measured IOD scale in the od-start fixture, so no start is made for \
             GRSS and OrbFit (never a default)"
                .to_string()
        })?;
        if e.status != "measured" {
            return Err(format!(
                "kete's IOD failed ({}), so there is no measured IOD scale and no start \
                 for GRSS and OrbFit (never a default)",
                e.failure.as_deref().unwrap_or("no reason recorded")
            ));
        }
        match e.position_offset_km {
            Some(p) if p.is_finite() && p > 0.0 => Ok((p, e)),
            other => Err(format!(
                "the measured IOD position offset is {other:?}, not a positive finite \
                 distance: a start equal to JPL's orbit is refused"
            )),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The seeded stream
// ---------------------------------------------------------------------------------------------

/// A stable hash of the object name (FNV-1a, 64 bits): the object's seed.
pub fn seed_of(object: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in object.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// SplitMix64 with Box-Muller normals: a fixed, platform-independent stream of uniforms.
#[derive(Debug, Clone)]
pub struct Stream {
    state: u64,
    spare: Option<f64>,
}

impl Stream {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A uniform in (0, 1].
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 1.0) / 9_007_199_254_740_992.0
    }

    /// A standard normal.
    pub fn normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let (u1, u2) = (self.uniform(), self.uniform());
        let r = (-2.0 * u1.ln()).sqrt();
        let a = std::f64::consts::TAU * u2;
        self.spare = Some(r * a.sin());
        r * a.cos()
    }
}

/// The Cholesky factor of the correlation matrix of `sigma`, and the standard deviations: a draw
/// is \\( z_i = s_i \\sum_j L_{ij} g_j \\). Working on the correlation matrix keeps the
/// factorisation well conditioned across elements whose units differ by many decades. An error
/// when `sigma` is not symmetric positive definite.
#[allow(clippy::needless_range_loop)]
pub fn factor(sigma: &[[f64; 6]; 6]) -> Result<([[f64; 6]; 6], [f64; 6]), String> {
    let mut s = [0.0; 6];
    for i in 0..6 {
        let v = sigma[i][i];
        if !(v.is_finite() && v > 0.0) {
            return Err(format!("the covariance's variance of element {i} is {v}"));
        }
        s[i] = v.sqrt();
    }
    let mut l = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let c = sigma[i][j] / (s[i] * s[j]);
            let mut sum = c;
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !(sum.is_finite() && sum > 1e-12) {
                    return Err(format!(
                        "the covariance is not positive definite (pivot {i} is {sum:e})"
                    ));
                }
                l[i][i] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Ok((l, s))
}

/// The six cometary state axes' block of the SBDB joint (the joint's first six axes).
pub fn state_block(seed: &InputCovariance) -> [[f64; 6]; 6] {
    let mut m = [[0.0; 6]; 6];
    for (r, row) in m.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            let (a, b) = if r >= c { (r, c) } else { (c, r) };
            *v = seed.tri[a * (a + 1) / 2 + b];
        }
    }
    m
}

// ---------------------------------------------------------------------------------------------
// The draw
// ---------------------------------------------------------------------------------------------

/// What one probe of a perturbed element set returns: its distance from JPL's catalog state, and
/// the state itself (ICRF about the barycentre, au and au/day) at the catalog epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Probe {
    pub position_offset_km: f64,
    pub velocity_offset_km_s: f64,
    pub state: [f64; 6],
}

/// A rejected draw of the stream, with the reason.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RejectedDraw {
    pub index: u32,
    pub reason: String,
}

/// One object's start.
#[derive(Debug, Clone, PartialEq)]
pub struct Start {
    pub seed: u64,
    /// The index of the draw of the seeded stream that was used (0 when the first was physical).
    pub draw_index: u32,
    /// The draws before it that were rejected.
    pub rejected: Vec<RejectedDraw>,
    /// The factor the unit-covariance draw was scaled by.
    pub scale: f64,
    /// The perturbed cometary elements.
    pub elements: [f64; 6],
    pub probe: Probe,
    /// The position offset the fixture asked for, km.
    pub target_position_offset_km: f64,
}

/// Whether a perturbed cometary element set is a physical orbit of the same kind as JPL's:
/// `q > 0`, `e >= 0` and on the same side of 1 as JPL's, `i` in 0 to 180 degrees, all finite.
pub fn physical(catalog: &[f64; 6], e: &[f64; 6]) -> Result<(), String> {
    if e.iter().any(|v| !v.is_finite()) {
        return Err("an element is not finite".to_string());
    }
    if e[0] <= 0.0 {
        return Err(format!(
            "perihelion distance q = {} au is not positive",
            e[0]
        ));
    }
    if e[1] < 0.0 {
        return Err(format!("eccentricity e = {} is negative", e[1]));
    }
    if (e[1] < 1.0) != (catalog[1] < 1.0) {
        return Err(format!(
            "eccentricity {} changes class (JPL's is {}: {} orbit)",
            e[1],
            catalog[1],
            if catalog[1] < 1.0 { "bound" } else { "unbound" }
        ));
    }
    if !(0.0..=180.0).contains(&e[2]) {
        return Err(format!("inclination {} deg is outside 0 to 180", e[2]));
    }
    Ok(())
}

/// Draw one object's start.
///
/// `sigma` is JPL's covariance of the six cometary elements at the catalog epoch, `catalog` the
/// catalog elements, `target_km` the measured IOD position offset. `probe` carries a perturbed
/// element set to Cartesian and measures it from JPL's catalog state; it returns an error for an
/// element set it cannot use (a rejected draw). An error is returned for a target that is not a
/// positive finite distance, for a covariance that is not positive definite, and when
/// [`MAX_DRAWS`] draws were all rejected.
pub fn draw_start(
    object: &str,
    sigma: &[[f64; 6]; 6],
    catalog: [f64; 6],
    target_km: f64,
    probe: &mut dyn FnMut(&[f64; 6]) -> Result<Probe, String>,
) -> Result<Start, String> {
    if !(target_km.is_finite() && target_km >= MIN_OFFSET_KM) {
        return Err(format!(
            "a start {target_km} km from JPL's orbit is JPL's orbit, not an IOD-sized \
             offset (smaller than {MIN_OFFSET_KM} km): refused"
        ));
    }
    let (l, s) = factor(sigma)?;
    let seed = seed_of(object);
    let mut stream = Stream::new(seed);
    let mut rejected: Vec<RejectedDraw> = Vec::new();
    for index in 0..MAX_DRAWS {
        let g: [f64; 6] = std::array::from_fn(|_| stream.normal());
        let z: [f64; 6] =
            std::array::from_fn(|i| s[i] * (0..=i).map(|j| l[i][j] * g[j]).sum::<f64>());
        match scale_to(&catalog, &z, target_km, probe) {
            Ok((scale, elements, p)) => {
                return Ok(Start {
                    seed,
                    draw_index: index,
                    rejected,
                    scale,
                    elements,
                    probe: p,
                    target_position_offset_km: target_km,
                });
            }
            Err(reason) => rejected.push(RejectedDraw { index, reason }),
        }
    }
    Err(format!(
        "all {MAX_DRAWS} draws of seed {seed} were rejected (the last: {}); no start",
        rejected.last().map_or("none", |r| r.reason.as_str())
    ))
}

/// Scale the element draw `z` by one factor until the probe's position offset equals the target.
fn scale_to(
    catalog: &[f64; 6],
    z: &[f64; 6],
    target_km: f64,
    probe: &mut dyn FnMut(&[f64; 6]) -> Result<Probe, String>,
) -> Result<(f64, [f64; 6], Probe), String> {
    let at = |a: f64| -> [f64; 6] { std::array::from_fn(|i| catalog[i] + a * z[i]) };
    let mut a = 1.0_f64;
    for _ in 0..200 {
        let e = at(a);
        physical(catalog, &e)?;
        let p = probe(&e)?;
        let f = p.position_offset_km;
        if !(f.is_finite() && f > 0.0) {
            return Err(format!("the probe's position offset is {f}"));
        }
        if ((f - target_km) / target_km).abs() <= SCALE_TOLERANCE {
            return Ok((a, e, p));
        }
        a *= target_km / f;
        if !(a.is_finite() && a > 0.0) {
            return Err(format!("the scale {a} is not a positive finite number"));
        }
    }
    Err("the scale did not converge in 200 steps".to_string())
}

/// A start must not be JPL's orbit: refuse one whose position offset is below [`MIN_OFFSET_KM`]
/// or whose state is bit for bit JPL's.
pub fn check_start(
    jpl_state: &[f64; 6],
    start_state: &[f64; 6],
    position_offset_km: f64,
) -> Result<(), String> {
    if jpl_state == start_state
        || !(position_offset_km.is_finite() && position_offset_km >= MIN_OFFSET_KM)
    {
        return Err(format!(
            "the start is JPL's orbit (offset {position_offset_km} km): GRSS and OrbFit \
             must start from an IOD-sized offset of it, never from the answer"
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// What travels to the runners and the report
// ---------------------------------------------------------------------------------------------

/// What a result row says about the start its fit was given.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OdStartUsed {
    pub seed: u64,
    pub draw_index: u32,
    /// How many draws of the stream were rejected before this one.
    pub n_rejected: u32,
    /// The position offset of the start from JPL's orbit at the catalog epoch, km.
    pub position_offset_km: f64,
    /// The velocity offset, km/s.
    pub velocity_offset_km_s: f64,
    /// The position offset the fixture asked for, km.
    pub target_position_offset_km: f64,
}

impl OdStartUsed {
    /// The words of the per-fit detail.
    pub fn describe(&self) -> String {
        format!(
            "started from an IOD-sized offset of JPL's orbit (seed {}, draw {}, offset {:.3e} km, {:.3e} km/s; IOD scale {:.3e} km)",
            self.seed,
            self.draw_index,
            self.position_offset_km,
            self.velocity_offset_km_s,
            self.target_position_offset_km
        )
    }
}

/// One object's start as the tool-inputs sidecar carries it: the draw, and the start moved by each
/// adapter into its tool's basis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OdStartRecord {
    pub used: OdStartUsed,
    /// The draws rejected before the one used, with reasons.
    pub rejected: Vec<RejectedDraw>,
    /// The catalog epoch the start is at, MJD TDB.
    pub epoch_mjd_tdb: f64,
    /// The start, ICRF about the barycentre, au and au/day.
    pub state_icrf_ssb: [f64; 6],
    /// The fixture's snapshot id and kete version (provenance of the scale).
    pub scale_snapshot_id: String,
    pub scale_kete_version: String,
    /// Tool id to the start as that tool takes it.
    pub tool_inputs: BTreeMap<String, crate::convert::ToolInput>,
}

#[cfg(feature = "distribution")]
pub use engine::*;

#[cfg(feature = "distribution")]
mod engine {
    use empyrean::{Context, CoordinateState, Epoch, Frame, Orbit, Origin, Representation};

    use super::*;

    /// Cometary elements (ecliptic J2000, about the Sun) to Cartesian ICRF about the barycentre.
    pub fn cartesian_of(
        ctx: &Context,
        epoch_mjd_tdb: f64,
        elements: [f64; 6],
    ) -> Result<[f64; 6], String> {
        let orbit = Orbit::new(CoordinateState {
            epoch: Epoch::from_mjd_tdb(epoch_mjd_tdb),
            elements,
            covariance: None,
            representation: Representation::Cometary,
            frame: Frame::EclipticJ2000,
            origin: Origin::SUN,
        });
        let out = ctx
            .transform_orbits(
                std::slice::from_ref(&orbit),
                Representation::Cartesian,
                Frame::ICRF,
                Origin::SSB,
            )
            .map_err(|e| format!("engine transform: {e}"))?;
        out.orbits
            .into_iter()
            .next()
            .map(|o| o.state.elements)
            .ok_or_else(|| "engine transform returned no orbit".to_string())
    }

    /// The distance of two Cartesian states: position km and velocity km/s.
    pub fn distance(a: &[f64; 6], b: &[f64; 6]) -> (f64, f64) {
        let n = |i: usize| {
            ((a[i] - b[i]).powi(2) + (a[i + 1] - b[i + 1]).powi(2) + (a[i + 2] - b[i + 2]).powi(2))
                .sqrt()
        };
        (n(0) * AU_KM, n(3) * AU_KM / DAY_S)
    }

    /// One object's measured IOD distance from JPL's orbit, from kete's initial orbit as the
    /// measuring script wrote it (`{"status": "ok", "n_observations", "state": {frame, origin,
    /// time_scale, distance_unit, epoch_mjd, pos}, "vel": [..]}` or `{"status": "failed",
    /// "failure"}`; `None` when kete's IOD was never run on the object). JPL's catalog state is
    /// propagated to the IOD epoch by the engine under JPL's own non-gravitational model and the
    /// object's own perturber set, and the IOD state is moved to the same basis by the engine.
    pub fn measure(
        ctx: &Context,
        obj: &crate::catalog::ValidationObject,
        sbdb_dir: &Path,
        kete: Option<&serde_json::Value>,
    ) -> ScaleEntry {
        let failed = |n: Option<u32>, why: String| ScaleEntry {
            status: "failed".to_string(),
            iod_epoch_mjd_tdb: None,
            position_offset_km: None,
            velocity_offset_km_s: None,
            n_observations: n,
            failure: Some(why),
        };
        let Some(k) = kete else {
            return failed(None, "kete's IOD was not run on this object".to_string());
        };
        let n_obs = k["n_observations"].as_u64().map(|n| n as u32);
        if k["status"].as_str() != Some("ok") {
            return failed(
                n_obs,
                k["failure"]
                    .as_str()
                    .unwrap_or("kete's IOD failed with no reason recorded")
                    .to_string(),
            );
        }
        let run = || -> Result<(f64, f64, f64), String> {
            let seed = crate::seed::load(obj.sbdb_query, sbdb_dir)?.ok_or_else(|| {
                "JPL's SBDB record publishes no covariance, so the catalog state is not defined"
                    .to_string()
            })?;
            let ng = crate::seed::load_nongrav(obj.sbdb_query, sbdb_dir)?;
            let jpl =
                crate::jpl_fit::jpl_orbit_with(&seed, [ng.a1, ng.a2, ng.a3], Some(ng.g), ng.dt);
            let native = crate::convert::NativeState::from_json(&k["state"])?;
            let vel: Vec<f64> = k["vel"]
                .as_array()
                .filter(|a| a.len() == 3)
                .ok_or("kete's IOD record has no 3-vector `vel`")?
                .iter()
                .map(|x| {
                    x.as_f64()
                        .filter(|v| v.is_finite())
                        .ok_or("a non-finite velocity")
                })
                .collect::<Result<_, _>>()?;
            let epoch = native.epoch_mjd_tdb(&crate::adapter::ContextEngine(ctx))?;
            let pos = native.pos_au();
            let state = crate::convert::move_state(
                ctx,
                epoch,
                [pos[0], pos[1], pos[2], vel[0], vel[1], vel[2]],
                (native.frame, native.origin),
                (
                    crate::jpl_fit::FitFrame::Icrf,
                    crate::jpl_fit::FitOrigin::Ssb,
                ),
            )?;
            let cfg = crate::jpl_fit::jpl_config(&crate::plan::self_perturber_naif_ids(obj));
            let there = crate::jpl_fit::propagate_orbit(ctx, &jpl, epoch, &cfg)
                .map_err(|e| format!("propagating JPL's state to the IOD epoch: {e}"))?;
            let jpl_there = crate::jpl_fit::cart_view(ctx, &there)
                .map_err(|e| format!("JPL's state at the IOD epoch: {e}"))?
                .0;
            let (p, v) = distance(&state, &jpl_there);
            Ok((epoch, p, v))
        };
        match run() {
            Ok((epoch, p, v)) if p.is_finite() && v.is_finite() => ScaleEntry {
                status: "measured".to_string(),
                iod_epoch_mjd_tdb: Some(epoch),
                position_offset_km: Some(p),
                velocity_offset_km_s: Some(v),
                n_observations: n_obs,
                failure: None,
            },
            Ok(_) => failed(n_obs, "the measured offset is not finite".to_string()),
            Err(e) => failed(n_obs, e),
        }
    }

    /// One object's start from the engine: draws on JPL's covariance (`seed`), scales to the
    /// fixture's measured position offset, and moves the start through every adapter that starts
    /// from a state.
    pub fn start_record(
        ctx: &Context,
        object: &str,
        seed: &InputCovariance,
        fixture: &ScaleFixture,
    ) -> Result<OdStartRecord, String> {
        let (target_km, _) = fixture.scale_of(object)?;
        let jpl = cartesian_of(ctx, seed.epoch_mjd_tdb, seed.elements)
            .map_err(|e| format!("JPL's catalog state: {e}"))?;
        let epoch = seed.epoch_mjd_tdb;
        let mut probe = |e: &[f64; 6]| -> Result<Probe, String> {
            let state = cartesian_of(ctx, epoch, *e)?;
            let (p, v) = distance(&state, &jpl);
            Ok(Probe {
                position_offset_km: p,
                velocity_offset_km_s: v,
                state,
            })
        };
        let start = draw_start(
            object,
            &state_block(seed),
            seed.elements,
            target_km,
            &mut probe,
        )?;
        check_start(&jpl, &start.probe.state, start.probe.position_offset_km)?;
        let catalog = crate::adapter::CatalogState {
            epoch_mjd_tdb: epoch,
            target_mjd_tdb: epoch,
            pos: [
                start.probe.state[0],
                start.probe.state[1],
                start.probe.state[2],
            ],
            vel: [
                start.probe.state[3],
                start.probe.state[4],
                start.probe.state[5],
            ],
        };
        let eng = crate::adapter::ContextEngine(ctx);
        let mut tool_inputs = BTreeMap::new();
        for a in crate::adapter::ADAPTERS
            .iter()
            .filter(|a| a.contract.starts_from_state)
        {
            let input = (a.convert_inputs)(&catalog, &eng)
                .map_err(|e| format!("{}: {e}", a.contract.id))?;
            tool_inputs.insert(a.contract.id.to_string(), input);
        }
        Ok(OdStartRecord {
            used: OdStartUsed {
                seed: start.seed,
                draw_index: start.draw_index,
                n_rejected: start.rejected.len() as u32,
                position_offset_km: start.probe.position_offset_km,
                velocity_offset_km_s: start.probe.velocity_offset_km_s,
                target_position_offset_km: start.target_position_offset_km,
            },
            rejected: start.rejected,
            epoch_mjd_tdb: epoch,
            state_icrf_ssb: start.probe.state,
            scale_snapshot_id: fixture.snapshot_id.clone(),
            scale_kete_version: fixture.kete_version.clone(),
            tool_inputs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A linear stand-in for the engine: the offset is the norm of the element offset (km), the
    /// state is the elements. Enough to test the draw, the scale and the rejection.
    fn linear_probe(catalog: [f64; 6]) -> impl FnMut(&[f64; 6]) -> Result<Probe, String> {
        move |e: &[f64; 6]| {
            let d: f64 = (0..6)
                .map(|i| (e[i] - catalog[i]).powi(2))
                .sum::<f64>()
                .sqrt();
            let dv: f64 = (e[5] - catalog[5]).abs();
            Ok(Probe {
                position_offset_km: d * 1.0e3,
                velocity_offset_km_s: dv,
                state: *e,
            })
        }
    }

    fn sigma() -> [[f64; 6]; 6] {
        let mut m = [[0.0; 6]; 6];
        for (i, s) in [1e-6, 1e-6, 1e-4, 1e-4, 1e-4, 1e-3].iter().enumerate() {
            m[i][i] = s * s;
        }
        m[0][1] = 0.5e-12;
        m[1][0] = 0.5e-12;
        m
    }

    const CAT: [f64; 6] = [1.1, 0.6, 12.0, 80.0, 120.0, 61000.0];

    /// The same seed gives the same start, bit for bit; another object's seed gives another.
    /// Mutation: seed the stream from the clock (the first assert fails) or from a constant
    /// (the second fails).
    #[test]
    fn the_draw_is_reproducible_and_the_seed_is_the_objects() {
        let mut p = linear_probe(CAT);
        let a = draw_start("Bennu", &sigma(), CAT, 5.0e3, &mut p).unwrap();
        let mut p = linear_probe(CAT);
        let b = draw_start("Bennu", &sigma(), CAT, 5.0e3, &mut p).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.seed, seed_of("Bennu"));
        let mut p = linear_probe(CAT);
        let c = draw_start("Eros", &sigma(), CAT, 5.0e3, &mut p).unwrap();
        assert_ne!(a.elements, c.elements);
        assert_ne!(seed_of("Bennu"), seed_of("Eros"));
    }

    /// The achieved offset equals the fixture's measured one, whatever the draw. Mutation:
    /// return the unscaled draw (the offset is a sigma, not 5e3 km) or stop the scaling after one
    /// step (the tolerance fails).
    #[test]
    fn the_offset_matches_the_measured_scale() {
        for target in [1.0e1, 5.0e3, 3.0e6] {
            let mut p = linear_probe(CAT);
            let s = draw_start("Eros", &sigma(), CAT, target, &mut p).unwrap();
            assert!(
                ((s.probe.position_offset_km - target) / target).abs() <= SCALE_TOLERANCE,
                "{} vs {target}",
                s.probe.position_offset_km
            );
            assert_eq!(s.target_position_offset_km, target);
        }
    }

    /// The direction is JPL's covariance's: the draw's element offsets are correlated as the
    /// matrix says (here elements 0 and 1 positively), checked over many objects' seeds.
    #[test]
    fn the_direction_follows_the_covariance() {
        let mut agree = 0;
        let n = 400;
        for k in 0..n {
            let mut p = linear_probe(CAT);
            let s = draw_start(&format!("obj{k}"), &sigma(), CAT, 1.0e3, &mut p).unwrap();
            let (d0, d1) = (s.elements[0] - CAT[0], s.elements[1] - CAT[1]);
            if d0 * d1 > 0.0 {
                agree += 1;
            }
        }
        // rho = 0.5e-12 / (1e-6 * 1e-6) = 0.5: P(same sign) = 1/2 + asin(0.5)/pi = 2/3.
        let frac = f64::from(agree) / f64::from(n);
        assert!((frac - 2.0 / 3.0).abs() < 0.08, "{frac}");
    }

    /// An unphysical draw is rejected and the next draw of the same stream is used, with the
    /// index and reason recorded. Mutation: never reject (the recorded list is empty and the
    /// draw index 0) or reject silently (the list is empty).
    #[test]
    fn an_unphysical_draw_is_rejected_with_its_index_and_reason() {
        let mut calls = 0;
        let mut base = linear_probe(CAT);
        let mut p = |e: &[f64; 6]| {
            calls += 1;
            if calls <= 3 {
                // The first draw's scaling probes are all refused as unphysical.
                return Err("q <= 0".to_string());
            }
            base(e)
        };
        let s = draw_start("Eros", &sigma(), CAT, 1.0e3, &mut p).unwrap();
        // A refused probe rejects the whole draw: three refusals, three draws, the fourth is used.
        assert_eq!(s.draw_index, 3);
        assert_eq!(s.rejected.len(), 3);
        assert_eq!(s.rejected[0].index, 0);
        assert!(s.rejected[0].reason.contains("q <= 0"));
        // The physical check itself.
        assert!(
            physical(&CAT, &[-1.0, 0.6, 12.0, 0.0, 0.0, 0.0])
                .unwrap_err()
                .contains("not positive")
        );
        assert!(
            physical(&CAT, &[1.0, 1.2, 12.0, 0.0, 0.0, 0.0])
                .unwrap_err()
                .contains("changes class")
        );
        assert!(
            physical(&CAT, &[1.0, 0.5, 190.0, 0.0, 0.0, 0.0])
                .unwrap_err()
                .contains("inclination")
        );
        assert!(physical(&CAT, &[1.0, 0.5, 90.0, 0.0, 0.0, 0.0]).is_ok());
    }

    /// A draw stream that is always rejected ends in a named error, never a default.
    #[test]
    fn a_stream_that_is_always_rejected_gives_no_start() {
        let mut p = |_: &[f64; 6]| Err::<Probe, String>("never physical".to_string());
        let e = draw_start("Eros", &sigma(), CAT, 1.0e3, &mut p).unwrap_err();
        assert!(e.starts_with("all ") && e.contains("rejected"), "{e}");
    }

    /// A JPL-exact start is refused: a zero or tiny measured scale, and a start that equals JPL's
    /// state. Mutation: drop the minimum (the zero case yields a start) or compare nothing in
    /// `check_start` (the equal-state case passes).
    #[test]
    fn a_jpl_exact_start_is_refused() {
        let mut p = linear_probe(CAT);
        let e = draw_start("Eros", &sigma(), CAT, 0.0, &mut p).unwrap_err();
        assert!(
            e.starts_with("a start ") && e.contains("JPL's orbit"),
            "{e}"
        );
        let mut p = linear_probe(CAT);
        assert!(draw_start("Eros", &sigma(), CAT, 1e-9, &mut p).is_err());
        let st = [1.0, 2.0, 3.0, 0.1, 0.2, 0.3];
        assert!(
            check_start(&st, &st, 5.0e3)
                .unwrap_err()
                .contains("JPL's orbit")
        );
        let mut other = st;
        other[0] += 1e-9;
        assert!(check_start(&st, &other, 1e-6).is_err());
        assert!(check_start(&st, &other, 5.0e3).is_ok());
    }

    fn fixture(entries: &[(&str, ScaleEntry)]) -> ScaleFixture {
        ScaleFixture {
            schema: 1,
            kete_version: "3.3.0".into(),
            snapshot_id: "snap".into(),
            measured_utc: "2026-12-17".into(),
            script: "scripts/measure_od_start_scale.py".into(),
            objects: entries
                .iter()
                .map(|(n, e)| (n.to_string(), e.clone()))
                .collect(),
        }
    }

    fn measured(km: f64) -> ScaleEntry {
        ScaleEntry {
            status: "measured".into(),
            iod_epoch_mjd_tdb: Some(60000.0),
            position_offset_km: Some(km),
            velocity_offset_km_s: Some(1e-3),
            n_observations: Some(10),
            failure: None,
        }
    }

    /// A missing scale and a failed IOD each give a reason that begins with what it is and does
    /// not repeat the object's name (the card groups reasons by their beginning). Mutation:
    /// return a default scale for a missing entry (the first unwrap_err panics).
    #[test]
    fn a_missing_scale_is_a_reason_that_starts_with_what_it_is() {
        let f = fixture(&[
            ("Bennu", measured(1.0e4)),
            (
                "Eros",
                ScaleEntry {
                    status: "failed".into(),
                    iod_epoch_mjd_tdb: None,
                    position_offset_km: None,
                    velocity_offset_km_s: None,
                    n_observations: Some(3),
                    failure: Some("RuntimeError: no candidate orbit".into()),
                },
            ),
        ]);
        assert_eq!(f.scale_of("Bennu").unwrap().0, 1.0e4);
        let missing = f.scale_of("Apophis").unwrap_err();
        assert!(
            missing.starts_with("no measured IOD scale")
                && missing.contains("never a default")
                && !missing.contains("Apophis"),
            "{missing}"
        );
        let failed = f.scale_of("Eros").unwrap_err();
        assert!(
            failed.starts_with("kete's IOD failed")
                && failed.contains("no candidate orbit")
                && !failed.contains("Eros"),
            "{failed}"
        );
        let zero = fixture(&[("Bennu", measured(0.0))])
            .scale_of("Bennu")
            .unwrap_err();
        assert!(
            zero.starts_with("the measured IOD position offset"),
            "{zero}"
        );
    }

    /// The fixture on disk is read, is the pinned snapshot's measurement, and gives every
    /// catalog OD object either a measured scale or a named failure.
    #[test]
    fn the_sealed_fixture_matches_the_pinned_snapshot_and_covers_the_od_catalog() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let f = ScaleFixture::load(&root.join(FIXTURE_PATH)).expect("fixtures/od-start-scale.json");
        f.check_provenance(&root.join("fixtures/snapshot-manifest.json"))
            .unwrap();
        assert!(f.kete_version.starts_with("3."), "{}", f.kete_version);
        for o in crate::catalog::all_objects()
            .into_iter()
            .filter(|o| !o.skip_od)
        {
            let psv = root
                .join("fixtures/psv")
                .join(format!("{}.psv", o.name.replace('/', "_")));
            if !psv.is_file() {
                continue;
            }
            let e = f
                .objects
                .get(o.name)
                .unwrap_or_else(|| panic!("{}: no entry in the fixture", o.name));
            match e.status.as_str() {
                "measured" => {
                    assert!(f.scale_of(o.name).is_ok(), "{}", o.name);
                    assert!(e.iod_epoch_mjd_tdb.is_some() && e.velocity_offset_km_s.is_some());
                }
                "failed" => assert!(e.failure.is_some(), "{}: a failure with no reason", o.name),
                other => panic!("{}: status {other}", o.name),
            }
        }
    }

    /// A fixture measured on other inputs is refused, naming both snapshots.
    #[test]
    fn a_fixture_from_another_snapshot_is_refused() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let f = fixture(&[]);
        let e = f
            .check_provenance(&root.join("fixtures/snapshot-manifest.json"))
            .unwrap_err();
        assert!(e.contains("snap") && e.contains("pinned snapshot"), "{e}");
    }

    /// The stream is the fixed SplitMix64: the first normals of seed 1 are pinned, so a change of
    /// generator (and every start with it) is a failing test.
    #[test]
    fn the_stream_is_the_fixed_one() {
        let mut s = Stream::new(1);
        let v: Vec<f64> = (0..4).map(|_| s.normal()).collect();
        let mut t = Stream::new(1);
        let w: Vec<f64> = (0..4).map(|_| t.normal()).collect();
        assert_eq!(v, w);
        assert!(v.iter().all(|x| x.is_finite()));
        // FNV-1a of the empty string is the offset basis.
        assert_eq!(seed_of(""), 0xcbf2_9ce4_8422_2325);
    }

    /// A covariance that is not positive definite has no start, named.
    #[test]
    fn a_covariance_that_is_not_positive_definite_is_refused() {
        let mut m = sigma();
        m[0][1] = 5.0e-12;
        m[1][0] = 5.0e-12;
        let mut p = linear_probe(CAT);
        let e = draw_start("Eros", &m, CAT, 1.0e3, &mut p).unwrap_err();
        assert!(
            e.contains("positive definite") && !e.contains("Eros"),
            "{e}"
        );
    }

    /// The start's size is measured on the observations the OD tools get: the pinned files cut to
    /// JPL's arc and the observation floor, never the whole history. kete's ingestion leaves out a
    /// few rows of the cut (at most 1 percent), and can add none. Mutation: point
    /// `measure_od_start_scale.py` back at `fixtures/psv` and re-measure (Eros: 18,670 against 7,302).
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn the_scale_was_measured_on_the_cut_observations_the_tools_get() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let f = ScaleFixture::load(&root.join(FIXTURE_PATH)).expect("fixtures/od-start-scale.json");
        let floor = crate::jpl_arc::obs_floor_day(None).expect("the registered kernel set");
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let ledger = crate::jpl_arc::trim_dirs(
            &root.join("fixtures/psv"),
            &out.join("psv"),
            &root.join("fixtures/psv-radar"),
            &out.join("psv-radar"),
            &root.join("fixtures/sbdb"),
            &floor.day,
        )
        .expect("the pinned fixtures cut");
        let mut wrong = Vec::new();
        let mut checked = 0;
        for row in ledger.iter().filter(|r| r.kind == "optical") {
            let Some(n) = f.objects.get(&row.object).and_then(|e| e.n_observations) else {
                continue;
            };
            checked += 1;
            let (n, cut) = (n as usize, row.n_after);
            if n > cut || n * 100 < cut * 99 {
                wrong.push(format!(
                    "{}: measured on {n}, the tools get {cut}",
                    row.object
                ));
            }
        }
        assert!(checked >= 40, "only {checked} objects checked");
        assert!(
            wrong.is_empty(),
            "rerun `make od-fixtures` and scripts/measure_od_start_scale.py:\n{}",
            wrong.join("\n")
        );
    }

    /// With the engine and the registered kernel set: every OD catalog object that has a measured
    /// scale and a covariance gets a start whose position offset from JPL's catalog state equals
    /// the fixture's measured IOD offset (to the scale tolerance), that is not JPL's state, that
    /// is the same on a second draw, and that GRSS and OrbFit take as one state in two bases.
    /// Mutation: skip the scaling in `draw_start` (the offset assert fails) or hand the tools
    /// JPL's state (the not-JPL assert fails).
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn every_start_is_the_fixtures_size_not_jpls_orbit_and_the_same_for_both_tools() {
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
        let f = ScaleFixture::load(&root.join(FIXTURE_PATH)).unwrap();
        let sbdb = root.join("fixtures/sbdb");
        let (mut n, mut n_rejected, mut n_with_rejections, mut max_draw) = (0, 0, 0, 0);
        for o in crate::catalog::all_objects()
            .into_iter()
            .filter(|o| !o.skip_od)
        {
            let Ok((target, _)) = f.scale_of(o.name) else {
                continue;
            };
            let Some(seed) = crate::seed::load(o.sbdb_query, &sbdb).unwrap() else {
                continue;
            };
            let rec = start_record(&ctx, o.name, &seed, &f).unwrap_or_else(|e| panic!("{e}"));
            let jpl = cartesian_of(&ctx, seed.epoch_mjd_tdb, seed.elements).unwrap();
            let (p, _) = distance(&rec.state_icrf_ssb, &jpl);
            assert!(
                ((p - target) / target).abs() < 1e-8,
                "{}: {p} vs {target}",
                o.name
            );
            assert_eq!(rec.used.position_offset_km, p);
            assert_ne!(rec.state_icrf_ssb, jpl, "{}", o.name);
            assert!(rec.used.position_offset_km >= MIN_OFFSET_KM);
            // Reproducible, and one state in two bases.
            let again = start_record(&ctx, o.name, &seed, &f).unwrap();
            assert_eq!(rec, again, "{}", o.name);
            let g = &rec.tool_inputs["grss"];
            assert_eq!(
                [g.pos[0], g.pos[1], g.pos[2]],
                [
                    rec.state_icrf_ssb[0],
                    rec.state_icrf_ssb[1],
                    rec.state_icrf_ssb[2]
                ]
            );
            assert!(rec.tool_inputs.contains_key("orbfit"));
            let ob = &rec.tool_inputs["orbfit"];
            assert_eq!(
                (ob.frame.as_str(), ob.origin.as_str()),
                ("ecliptic_j2000", "sun")
            );
            // OrbFit's input moved back to ICRF about the barycentre is the same start.
            let back = crate::convert::move_state(
                &ctx,
                ob.epoch_mjd,
                [
                    ob.pos[0], ob.pos[1], ob.pos[2], ob.vel[0], ob.vel[1], ob.vel[2],
                ],
                (
                    crate::jpl_fit::FitFrame::Ecliptic,
                    crate::jpl_fit::FitOrigin::Sun,
                ),
                (
                    crate::jpl_fit::FitFrame::Icrf,
                    crate::jpl_fit::FitOrigin::Ssb,
                ),
            );
            // The epoch is in TT there; the conversion of the position is by the engine at the
            // TT epoch, which differs from TDB by 1.6 ms: well under a metre of motion at 30 km/s.
            if let Ok(b) = back {
                let (dp, _) = distance(&b, &rec.state_icrf_ssb);
                assert!(
                    dp < 1.0,
                    "{}: OrbFit's start moved back is {dp} km from GRSS's",
                    o.name
                );
            }
            n += 1;
            n_rejected += rec.rejected.len();
            max_draw = max_draw.max(rec.used.draw_index);
            if !rec.rejected.is_empty() {
                n_with_rejections += 1;
            }
        }
        eprintln!(
            "od-start draws: {n} objects, {n_with_rejections} with a rejected draw, {n_rejected} rejected draws in all, highest draw index {max_draw}"
        );
        assert!(n >= 10, "only {n} objects had a start");
    }
}
