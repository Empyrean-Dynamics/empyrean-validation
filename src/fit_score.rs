//! Every tool's fitted orbit scored against the observations.
//!
//! The report judges every fitted orbit by how well it matches the observed sky: the
//! observations each fit was given (the `fit` set) and the later ones no fit saw (the `unseen`
//! set: the pinned rows dated after JPL's last observation day). The method is one for every tool, and for JPL's own catalog orbit
//! (tool id `jpl`):
//!
//! 1. The engine carries the orbit to every optical observation and predicts the sky position
//!    from the observing station: the standard force model, the object's own perturber left
//!    out, never swapped for an SPK ephemeris, under the non-gravitational terms the tool
//!    solved (JPL's, for JPL's orbit).
//! 2. The residual is observed minus predicted, \\( (\Delta\alpha\cos\delta, \Delta\delta) \\)
//!    in arcsec. The observed position is debiased once, the same for every tool
//!    ([`crate::debias`]).
//! 3. A row is left out for every tool alike, and counted by cause: its station cannot be
//!    placed (the station is named), or the object is closer than [`MIN_RANGE_AU`] to the
//!    observer on JPL's orbit. A row is never left out because of its residual.
//! 4. Each residual component is clipped to \\( \pm \\)[`CLIP_ARCSEC`] and the rows are
//!    averaged by station and local observing night. The night is the unit from here on.
//! 5. The RMS of an object, set and tool is
//!    \\( \sqrt{\sum w (a^2 + d^2) / \sum w} \\) over nights with
//!    \\( w = 1/(\sigma^2 + s^2) \\), s = [`NIGHT_SIGMA_ARCSEC`] and \\( \sigma \\) the
//!    night's median scoring sigma ([`crate::weights::pinned_scoring_sigma`]). `rms_raw` is
//!    the same with the observed positions not debiased and \\( w = 1 \\). Fewer than
//!    [`MIN_NIGHTS_RMS`] nights gives no RMS.
//! 6. empyrean against each tool, where there are [`MIN_NIGHTS_COMPARE`] nights or more: the
//!    ratio of the two RMS values, and the p-value of a paired sign-flip permutation test on
//!    \\( w (e^2 - t^2) \\) over the nights. The seed of the permutation is derived from
//!    the object, the set and the tool alone, so adding a tool changes no other number.
//!    Benjamini-Hochberg at [`FDR_ALPHA`] over every comparison made; a call
//!    (`lower`, `higher`) needs both the corrected p and a ratio beyond [`RATIO_BAND`].
//!
//! The arithmetic of steps 3 to 6 is plain code on residuals and is tested without an engine;
//! the engine half (the observers, the predictions, the files) is behind the `distribution`
//! feature.

use std::collections::BTreeMap;

use serde::Serialize;

/// Version of the `fit_scores.json` layout.
pub const SCHEMA_VERSION: u32 = 1;
/// Each residual component is clipped to plus or minus this, arcsec, before the rows are averaged.
pub const CLIP_ARCSEC: f64 = 5.0;
/// The error every station-night carries on top of its rows' stated one, arcsec, added in
/// quadrature. Rows of one night share errors no stated sigma covers, and a few rows state next
/// to none: without this a single night can outweigh thousands.
pub const NIGHT_SIGMA_ARCSEC: f64 = 0.1;
/// A row whose object is closer than this to the observer on JPL's orbit is left out, au.
pub const MIN_RANGE_AU: f64 = 0.05;
/// Fewer nights than this gives no RMS.
pub const MIN_NIGHTS_RMS: usize = 3;
/// empyrean is compared with a tool only where there are at least this many nights.
pub const MIN_NIGHTS_COMPARE: usize = 15;
/// Draws of the sign-flip permutation test.
pub const PERMUTATION_DRAWS: usize = 4000;
/// False discovery rate of the Benjamini-Hochberg correction.
pub const FDR_ALPHA: f64 = 0.05;
/// A call needs the RMS ratio to differ from one by more than this fraction (in log).
pub const RATIO_BAND: f64 = 0.05;
/// The tool id of JPL's own catalog orbit.
pub const JPL: &str = "jpl";
/// The tool id of empyrean, the one every other tool is compared with.
pub const EMPYREAN: &str = "empyrean";

/// One observation row after the engine has placed it: what the scoring needs of it, with
/// no engine type in sight.
#[derive(Debug, Clone, PartialEq)]
pub struct RowInput {
    /// MPC station code.
    pub stn: String,
    /// The UTC calendar day of the observation, `YYYYMMDD`.
    pub utc_day: i32,
    /// The engine's local observing night, `YYYYMMDD`, or `-1` where the engine has none.
    pub observing_night: i32,
    /// The scoring sigma of the row, arcsec.
    pub sigma: f64,
    /// The topocentric distance on JPL's orbit, au.
    pub rho_au: f64,
    /// Observed position, degrees: right ascension, declination.
    pub obs_deg: [f64; 2],
    /// The catalog-bias correction of the observed position, arcsec (RA already scaled by
    /// \\( \cos\delta \\)), where the table answers.
    pub correction: Option<[f64; 2]>,
}

/// Where a station's rows were lost, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StationLoss {
    /// Rows left out.
    pub rows: usize,
    /// The engine's words for why the station could not be placed.
    pub reason: String,
}

/// The rows left out of a set, counted by cause.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct LeftOut {
    /// Rows of a station the engine cannot place, by station.
    pub station_not_placed: BTreeMap<String, StationLoss>,
    /// Rows where the object is closer than [`MIN_RANGE_AU`] to the observer on JPL's orbit.
    pub too_close: usize,
}

/// The nights of a set, in columns: the station, the night, the median scoring sigma and the
/// rows averaged into it.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Nights {
    pub stn: Vec<String>,
    /// `YYYYMMDD`.
    pub night: Vec<i32>,
    /// Arcsec.
    pub sigma: Vec<f64>,
    pub rows: Vec<u32>,
}

impl Nights {
    /// How many nights.
    pub fn len(&self) -> usize {
        self.stn.len()
    }

    /// No nights.
    pub fn is_empty(&self) -> bool {
        self.stn.is_empty()
    }
}

/// One tool's scores on a set.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ToolScore {
    /// The night residuals, right ascension times cosine of declination, integer milliarcseconds.
    pub ra_mas: Vec<i32>,
    /// The night residuals in declination, integer milliarcseconds.
    pub dec_mas: Vec<i32>,
    /// Weighted RMS, arcsec, on the debiased positions.
    pub rms: Option<f64>,
    /// RMS with the observed positions not debiased and every weight one, arcsec.
    pub rms_raw: Option<f64>,
}

/// empyrean against one tool on one set.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Comparison {
    /// empyrean's RMS over the tool's.
    pub ratio: f64,
    /// The p-value of the paired sign-flip permutation test.
    pub p: f64,
    /// `lower` (empyrean's RMS is lower), `higher`, or `none`.
    pub call: String,
}

/// One set (`fit` or `unseen`) of one object.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SetScore {
    /// Rows read.
    pub n_rows: usize,
    /// Rows scored: read, placed and not too close.
    pub n_scored_rows: usize,
    /// Rows kept whose observed position the debias table could not answer for (scored as observed).
    pub not_debiased: usize,
    pub left_out: LeftOut,
    pub nights: Nights,
    /// The nights of every row read and placed, the rows left out for being too close among
    /// them: the dates an object seen only that close is plotted on. Written only where rows were
    /// left out for that cause; otherwise `nights` holds them all.
    #[serde(skip_serializing_if = "Nights::is_empty")]
    pub observed: Nights,
    pub tools: BTreeMap<String, ToolScore>,
    pub comparisons: BTreeMap<String, Comparison>,
}

/// One object.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ObjectScore {
    /// The last observation day of JPL's solution: the fit set ends here, the unseen set begins after.
    pub cut: String,
    /// Why JPL's orbit is not scored for this object.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jpl_not_scored: Option<String>,
    /// A tool whose orbit was given but could not be carried to the observations, and why.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub tools_not_scored: BTreeMap<String, String>,
    pub sets: BTreeMap<String, SetScore>,
}

/// The constants the file was made with.
#[derive(Debug, Clone, Serialize)]
pub struct Constants {
    pub clip_arcsec: f64,
    pub night_sigma_arcsec: f64,
    pub min_range_au: f64,
    pub min_nights_rms: usize,
    pub min_nights_compare: usize,
    pub permutation_draws: usize,
    pub fdr_alpha: f64,
    pub ratio_band: f64,
    /// Whether the night is the UTC day instead of the local observing night (a test switch).
    pub utc_nights: bool,
}

impl Constants {
    /// The constants in force.
    pub fn current(utc_nights: bool) -> Self {
        Constants {
            clip_arcsec: CLIP_ARCSEC,
            night_sigma_arcsec: NIGHT_SIGMA_ARCSEC,
            min_range_au: MIN_RANGE_AU,
            min_nights_rms: MIN_NIGHTS_RMS,
            min_nights_compare: MIN_NIGHTS_COMPARE,
            permutation_draws: PERMUTATION_DRAWS,
            fdr_alpha: FDR_ALPHA,
            ratio_band: RATIO_BAND,
            utc_nights,
        }
    }
}

/// The multiple-comparison correction applied to every call.
#[derive(Debug, Clone, Serialize)]
pub struct MultipleTesting {
    pub method: &'static str,
    pub alpha: f64,
    /// Comparisons made: every object, set and tool with enough nights.
    pub n_comparisons: usize,
    /// The largest p-value Benjamini-Hochberg lets through; zero when none passes.
    pub p_limit: f64,
}

/// The file `score-fits` writes.
#[derive(Debug, Clone, Serialize)]
pub struct FitScores {
    pub schema_version: u32,
    pub constants: Constants,
    pub multiple_testing: MultipleTesting,
    pub objects: BTreeMap<String, ObjectScore>,
    /// An object that could not be scored at all, and why. A nonempty map fails the job.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub errors: BTreeMap<String, String>,
}

// ---------------------------------------------------------------------------
// Residuals
// ---------------------------------------------------------------------------

/// The residual of one row, observed minus predicted, arcsec, both as observed (`raw`) and with the
/// observed position debiased (`debiased`): the correction is subtracted from the observed
/// position, so it is subtracted from the residual. One function for every tool.
pub fn residual(
    obs_deg: [f64; 2],
    pred_deg: [f64; 2],
    correction: Option<[f64; 2]>,
) -> (Option<[f64; 2]>, Option<[f64; 2]>) {
    if !(obs_deg.iter().chain(pred_deg.iter()).all(|v| v.is_finite())) {
        return (None, None);
    }
    let dra = (obs_deg[0] - pred_deg[0] + 180.0).rem_euclid(360.0) - 180.0;
    let raw = [
        dra * obs_deg[1].to_radians().cos() * 3600.0,
        (obs_deg[1] - pred_deg[1]) * 3600.0,
    ];
    let deb = match correction {
        Some(c) => [raw[0] - c[0], raw[1] - c[1]],
        None => raw,
    };
    (Some(raw), Some(deb))
}

fn clip(v: f64) -> f64 {
    v.clamp(-CLIP_ARCSEC, CLIP_ARCSEC)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// The night a row belongs to: the engine's local observing night, or the UTC day where the
/// engine has none (or where the UTC day is asked for).
fn night_of(r: &RowInput, utc_nights: bool) -> i32 {
    if utc_nights || r.observing_night < 0 {
        r.utc_day
    } else {
        r.observing_night
    }
}

/// The rows of a set grouped into station-nights, in station then night order. Returns the nights
/// and, for each row, the index of its night.
fn group_nights(rows: &[&RowInput], utc_nights: bool) -> (Nights, Vec<usize>) {
    let mut keys: BTreeMap<(String, i32), Vec<usize>> = BTreeMap::new();
    for (i, r) in rows.iter().enumerate() {
        keys.entry((r.stn.clone(), night_of(r, utc_nights)))
            .or_default()
            .push(i);
    }
    let mut nights = Nights::default();
    let mut group = vec![0usize; rows.len()];
    for (g, ((stn, night), idx)) in keys.into_iter().enumerate() {
        nights.stn.push(stn);
        nights.night.push(night);
        nights
            .sigma
            .push(median(idx.iter().map(|&i| rows[i].sigma).collect()));
        nights.rows.push(idx.len() as u32);
        for i in idx {
            group[i] = g;
        }
    }
    (nights, group)
}

/// Clip each component and average rows by night.
fn average(res: &[[f64; 2]], group: &[usize], n_nights: usize) -> Vec<[f64; 2]> {
    let mut sum = vec![[0.0; 2]; n_nights];
    let mut n = vec![0usize; n_nights];
    for (r, &g) in res.iter().zip(group) {
        sum[g][0] += clip(r[0]);
        sum[g][1] += clip(r[1]);
        n[g] += 1;
    }
    sum.iter()
        .zip(&n)
        .map(|(s, &k)| [s[0] / k as f64, s[1] / k as f64])
        .collect()
}

/// The weight of a night whose rows state `sigma`, arcsec.
pub fn night_weight(sigma: f64) -> f64 {
    1.0 / (sigma * sigma + NIGHT_SIGMA_ARCSEC * NIGHT_SIGMA_ARCSEC)
}

/// \\( \sqrt{\sum w (a^2 + d^2) / \sum w} \\) over the nights, weights [`night_weight`] or all one.
/// `None` for fewer than [`MIN_NIGHTS_RMS`] nights.
pub fn rms(sigma: &[f64], night_resid: &[[f64; 2]], weighted: bool) -> Option<f64> {
    if night_resid.len() < MIN_NIGHTS_RMS {
        return None;
    }
    let (mut num, mut den) = (0.0, 0.0);
    for (s, r) in sigma.iter().zip(night_resid) {
        let w = if weighted { night_weight(*s) } else { 1.0 };
        num += w * (r[0] * r[0] + r[1] * r[1]);
        den += w;
    }
    Some((num / den).sqrt())
}

fn mas(v: f64) -> i32 {
    (v * 1000.0).round() as i32
}

/// One set before the comparisons: the left-out counts, the nights and each tool's scores.
#[derive(Debug, Clone, PartialEq)]
pub struct SetCore {
    pub set: SetScore,
    /// The night residuals of each tool, arcsec, debiased and clipped, for the comparisons.
    pub night_resid: BTreeMap<String, Vec<[f64; 2]>>,
}

/// Score one set: leave out the rows that are left out for every tool alike, group the rest into
/// nights, and score every tool on the same nights.
///
/// `preds` holds each tool's predicted position (degrees: right ascension, declination), one per
/// row of `rows`. `not_placed` is what the caller lost before placement, by station.
pub fn score_set(
    rows: &[RowInput],
    preds: &BTreeMap<String, Vec<[f64; 2]>>,
    not_placed: BTreeMap<String, StationLoss>,
    utc_nights: bool,
) -> SetCore {
    let n_lost: usize = not_placed.values().map(|l| l.rows).sum();
    let mut left_out = LeftOut {
        station_not_placed: not_placed,
        too_close: 0,
    };
    let mut kept: Vec<usize> = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        // A range that is not a number is left out as well.
        if !r.rho_au.is_finite() || r.rho_au < MIN_RANGE_AU {
            left_out.too_close += 1;
        } else {
            kept.push(i);
        }
    }
    let kept_rows: Vec<&RowInput> = kept.iter().map(|&i| &rows[i]).collect();
    let (nights, group) = group_nights(&kept_rows, utc_nights);
    let observed = if left_out.too_close > 0 {
        let all: Vec<&RowInput> = rows.iter().collect();
        group_nights(&all, utc_nights).0
    } else {
        Nights::default()
    };
    let not_debiased = kept_rows.iter().filter(|r| r.correction.is_none()).count();
    let mut tools = BTreeMap::new();
    let mut night_resid = BTreeMap::new();
    for (tool, pred) in preds {
        let mut deb = Vec::with_capacity(kept.len());
        let mut raw = Vec::with_capacity(kept.len());
        for &i in &kept {
            let (rw, db) = residual(rows[i].obs_deg, pred[i], rows[i].correction);
            // A prediction that is not a number cannot be averaged: callers refuse the tool first.
            deb.push(db.unwrap_or([f64::NAN; 2]));
            raw.push(rw.unwrap_or([f64::NAN; 2]));
        }
        let nd = average(&deb, &group, nights.len());
        let nr = average(&raw, &group, nights.len());
        tools.insert(
            tool.clone(),
            ToolScore {
                ra_mas: nd.iter().map(|r| mas(r[0])).collect(),
                dec_mas: nd.iter().map(|r| mas(r[1])).collect(),
                rms: rms(&nights.sigma, &nd, true),
                rms_raw: rms(&nights.sigma, &nr, false),
            },
        );
        night_resid.insert(tool.clone(), nd);
    }
    SetCore {
        set: SetScore {
            n_rows: rows.len() + n_lost,
            n_scored_rows: kept.len(),
            not_debiased,
            left_out,
            nights,
            observed,
            tools,
            comparisons: BTreeMap::new(),
        },
        night_resid,
    }
}

// ---------------------------------------------------------------------------
// Comparisons
// ---------------------------------------------------------------------------

pub(crate) fn fnv1a(parts: &[&str]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in parts {
        for b in p.bytes().chain(std::iter::once(0u8)) {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

pub(crate) struct SplitMix64(pub(crate) u64);

impl SplitMix64 {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// The p-value of a paired sign-flip permutation test of \\( \sum d \\) against zero: the share of
/// random sign assignments whose \\( |\sum \pm d| \\) reaches the observed one, with the observed
/// assignment counted. The seed is a hash of `parts`.
pub fn sign_flip_p(d: &[f64], parts: &[&str], draws: usize) -> f64 {
    let observed = d.iter().sum::<f64>().abs();
    let slack = 1e-12 * d.iter().map(|x| x.abs()).sum::<f64>();
    let mut rng = SplitMix64(fnv1a(parts));
    let mut at_least = 0usize;
    for _ in 0..draws {
        let (mut s, mut bits, mut left) = (0.0, 0u64, 0u32);
        for &x in d {
            if left == 0 {
                bits = rng.next();
                left = 64;
            }
            s += if bits & 1 == 1 { x } else { -x };
            bits >>= 1;
            left -= 1;
        }
        if s.abs() + slack >= observed {
            at_least += 1;
        }
    }
    (at_least + 1) as f64 / (draws + 1) as f64
}

/// empyrean against `tool` on one set, or `None` where the set has too few nights or either has no
/// scores. The `call` is left at `none` until the correction over every comparison is known.
pub fn compare(
    object: &str,
    set_name: &str,
    tool: &str,
    sigma: &[f64],
    emp: &[[f64; 2]],
    other: &[[f64; 2]],
) -> Option<Comparison> {
    if emp.len() < MIN_NIGHTS_COMPARE || emp.len() != other.len() {
        return None;
    }
    let (re, rt) = (rms(sigma, emp, true)?, rms(sigma, other, true)?);
    let d: Vec<f64> = sigma
        .iter()
        .zip(emp.iter().zip(other))
        .map(|(s, (e, t))| {
            (e[0] * e[0] + e[1] * e[1] - t[0] * t[0] - t[1] * t[1]) * night_weight(*s)
        })
        .collect();
    Some(Comparison {
        ratio: re / rt,
        p: sign_flip_p(&d, &[object, set_name, tool], PERMUTATION_DRAWS),
        call: "none".to_string(),
    })
}

/// The largest p-value Benjamini-Hochberg lets through at `alpha` over `p`, zero when none passes.
pub fn benjamini_hochberg_limit(p: &[f64], alpha: f64) -> f64 {
    let mut s: Vec<f64> = p.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let m = s.len();
    let mut limit = 0.0;
    for (k, v) in s.iter().enumerate() {
        if *v <= alpha * (k + 1) as f64 / m as f64 {
            limit = *v;
        }
    }
    limit
}

/// Fill in every object's comparisons, then the calls under one Benjamini-Hochberg correction over
/// all of them. Returns the correction that was applied.
pub fn compare_all(
    objects: &mut BTreeMap<String, ObjectScore>,
    cores: &BTreeMap<(String, String), SetCore>,
) -> MultipleTesting {
    // Every comparison made, in a fixed order (object, set, tool).
    let mut made: Vec<(String, String, String, Comparison)> = Vec::new();
    for ((object, set_name), core) in cores {
        let Some(emp) = core.night_resid.get(EMPYREAN) else {
            continue;
        };
        for (tool, other) in &core.night_resid {
            if tool == EMPYREAN {
                continue;
            }
            if let Some(c) = compare(object, set_name, tool, &core.set.nights.sigma, emp, other) {
                made.push((object.clone(), set_name.clone(), tool.clone(), c));
            }
        }
    }
    let limit =
        benjamini_hochberg_limit(&made.iter().map(|m| m.3.p).collect::<Vec<_>>(), FDR_ALPHA);
    let n = made.len();
    for (object, set_name, tool, mut c) in made {
        let beyond = c.ratio.ln().abs() >= (1.0 + RATIO_BAND).ln();
        c.call = if c.p <= limit && limit > 0.0 && beyond {
            if c.ratio < 1.0 { "lower" } else { "higher" }.to_string()
        } else {
            "none".to_string()
        };
        if let Some(set) = objects
            .get_mut(&object)
            .and_then(|o| o.sets.get_mut(&set_name))
        {
            set.comparisons.insert(tool, c);
        }
    }
    MultipleTesting {
        method: "benjamini-hochberg",
        alpha: FDR_ALPHA,
        n_comparisons: n,
        p_limit: limit,
    }
}

// ---------------------------------------------------------------------------
// JPL's own orbit: when it is not scored
// ---------------------------------------------------------------------------

#[cfg(feature = "distribution")]
pub use engine::*;

/// The engine half: the observers, the predictions, and the files of one run.
#[cfg(feature = "distribution")]
mod engine {
    use std::collections::BTreeMap;
    use std::path::Path;

    use empyrean::{
        Context, EphemerisConfig, EphemerisEntry, EphemerisOverlapPolicy, Epoch, Frame, Observer,
        Orbit, Origin,
    };

    use super::*;
    use crate::debias::DebiasTable;
    use crate::jpl_arc::ArcRow;
    use crate::jpl_fit::{self, Outcome, ToolFit};
    use crate::schema::ValidationResult;
    use crate::weights::pinned_scoring_sigma;
    use crate::windows::{RawObs, parse_psv, resolve_fixture};

    /// The ephemeris configuration of every orbit scored: the standard force model with the
    /// object's own perturber left out and never replaced by its SPK ephemeris; no covariance, so
    /// the plain position path.
    pub fn ephemeris_config(excluded_naif: &[i32]) -> EphemerisConfig {
        let mut propagation = jpl_fit::jpl_config(excluded_naif);
        propagation.ephemeris_overlap_policy = EphemerisOverlapPolicy::ExcludeAndIntegrate;
        EphemerisConfig {
            propagation,
            compute_diagnostics: false,
            ..EphemerisConfig::default()
        }
    }

    /// Row index to (station, the engine's words) for every row of a station that failed.
    pub type LostRows = BTreeMap<usize, (String, String)>;

    /// The observers of `rows`, one engine call per station so that a station the engine cannot
    /// place is named and counted instead of ending the whole object. Returns the placed rows as
    /// `(index into rows, observer)`, in time order, and the stations lost with their rows.
    pub fn place_observers(ctx: &Context, rows: &[&RawObs]) -> (Vec<(usize, Observer)>, LostRows) {
        let mut by_station: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (i, r) in rows.iter().enumerate() {
            by_station.entry(r.stn.as_str()).or_default().push(i);
        }
        let mut placed: Vec<(usize, Observer)> = Vec::with_capacity(rows.len());
        // Row index -> (station, the engine's words), for every row of a station that failed.
        let mut lost: BTreeMap<usize, (String, String)> = BTreeMap::new();
        for (stn, idx) in by_station {
            let codes = [stn];
            let epochs: Vec<Epoch> = idx
                .iter()
                .map(|&i| Epoch::from_mjd_utc(rows[i].mjd_utc))
                .collect();
            // One code against its epochs: the engine takes the product of the two lists.
            let got = ctx.get_observers(&codes, &epochs, Frame::ICRF, Origin::SSB);
            match got {
                Ok(obs) if obs.len() == idx.len() => {
                    placed.extend(idx.into_iter().zip(obs));
                }
                Ok(obs) => {
                    let why = format!(
                        "the engine returned {} observers for {} rows",
                        obs.len(),
                        idx.len()
                    );
                    for i in idx {
                        lost.insert(i, (stn.to_string(), why.clone()));
                    }
                }
                Err(e) => {
                    for i in idx {
                        lost.insert(i, (stn.to_string(), e.message.clone()));
                    }
                }
            }
        }
        placed.sort_by(|a, b| {
            rows[a.0]
                .mjd_utc
                .total_cmp(&rows[b.0].mjd_utc)
                .then(a.0.cmp(&b.0))
        });
        (placed, lost)
    }

    /// The predicted sky position of `orbit` at each observer, in observer order.
    pub fn predict(
        ctx: &Context,
        orbit: &Orbit,
        observers: &[Observer],
        cfg: &EphemerisConfig,
    ) -> Result<Vec<EphemerisEntry>, String> {
        let res = ctx
            .generate_ephemeris(std::slice::from_ref(orbit), observers, cfg)
            .map_err(|e| e.message)?;
        let rows = res
            .rows_for(0)
            .ok_or_else(|| "the engine delivered no ephemeris for the orbit".to_string())?;
        if rows.len() != observers.len() {
            return Err(format!(
                "the engine returned {} predictions for {} observers",
                rows.len(),
                observers.len()
            ));
        }
        for (e, o) in rows.iter().zip(observers) {
            if e.obs_code != o.obs_code {
                return Err(format!(
                    "a prediction is for station {} where the observer is {}",
                    e.obs_code, o.obs_code
                ));
            }
        }
        Ok(rows.to_vec())
    }

    /// The two sets of one object's arc, scored.
    #[derive(Debug, Default)]
    pub struct ArcScores {
        pub fit: Option<SetCore>,
        pub unseen: Option<SetCore>,
        /// Tools whose orbit could not be carried to the observations, and why.
        pub tools_not_scored: BTreeMap<String, String>,
    }

    /// What one arc is scored under besides its rows and orbits.
    #[derive(Clone, Copy)]
    pub struct ScoreOptions<'a> {
        /// The perturbers the object's own orbit leaves out of the force model.
        pub excluded_naif: &'a [i32],
        /// The debiasing table; `None` leaves the observed positions as published.
        pub debias: Option<&'a DebiasTable>,
        /// Group nights by UTC date even where the engine has a local night (oracle checks only).
        pub utc_nights: bool,
    }

    /// Score `orbits` (tool id to orbit) on the `fit` and `unseen` rows. `geometry` is JPL's
    /// orbit, which decides the 0.05 au rule for every tool alike; it is scored only if it is among
    /// `orbits`. The same observers and the same rows go to every tool.
    pub fn score_arc(
        ctx: &Context,
        fit_rows: &[RawObs],
        unseen_rows: &[RawObs],
        orbits: &BTreeMap<String, Orbit>,
        geometry: &Orbit,
        opts: &ScoreOptions,
    ) -> Result<ArcScores, String> {
        let ScoreOptions {
            excluded_naif,
            debias,
            utc_nights,
        } = *opts;
        let all: Vec<&RawObs> = fit_rows.iter().chain(unseen_rows.iter()).collect();
        let n_fit = fit_rows.len();
        let (placed, lost) = place_observers(ctx, &all);
        let observers: Vec<Observer> = placed.iter().map(|(_, o)| o.clone()).collect();
        let cfg = ephemeris_config(excluded_naif);
        let mut out = ArcScores::default();

        // Where every row of the geometry orbit is, for the 0.05 au rule.
        let geo = if observers.is_empty() {
            Vec::new()
        } else {
            predict(ctx, geometry, &observers, &cfg)
                .map_err(|e| format!("JPL's orbit could not be carried to the observations: {e}"))?
        };
        let mut preds: BTreeMap<String, Vec<EphemerisEntry>> = BTreeMap::new();
        for (tool, orbit) in orbits {
            if observers.is_empty() {
                break;
            }
            let got = if tool == JPL && !geo.is_empty() {
                Ok(geo.clone())
            } else {
                predict(ctx, orbit, &observers, &cfg)
            };
            match got {
                Ok(p) => {
                    let bad = p
                        .iter()
                        .filter(|e| !(e.ra_deg.is_finite() && e.dec_deg.is_finite()))
                        .count();
                    if bad > 0 {
                        out.tools_not_scored.insert(
                            tool.clone(),
                            format!("{bad} of {} predictions are not numbers", p.len()),
                        );
                    } else {
                        preds.insert(tool.clone(), p);
                    }
                }
                Err(e) => {
                    out.tools_not_scored.insert(tool.clone(), e);
                }
            }
        }

        for (set_name, range) in [("fit", 0..n_fit), ("unseen", n_fit..all.len())] {
            if range.is_empty() {
                continue;
            }
            let mut rows: Vec<RowInput> = Vec::new();
            let mut idx: Vec<usize> = Vec::new(); // position in `placed`
            for (k, (i, o)) in placed.iter().enumerate() {
                if !range.contains(i) {
                    continue;
                }
                let r = all[*i];
                let s = pinned_scoring_sigma(&r.stn, r.rms_ra, r.rms_dec, r.rms_corr);
                rows.push(RowInput {
                    stn: r.stn.clone(),
                    utc_day: utc_day_of(&r.obs_time)?,
                    observing_night: o.observing_night,
                    sigma: (0.5 * (s.ra_arcsec.powi(2) + s.dec_arcsec.powi(2))).sqrt(),
                    rho_au: geo.get(k).map_or(f64::NAN, |e| e.rho_au),
                    obs_deg: [r.ra_deg, r.dec_deg],
                    correction: debias
                        .and_then(|d| d.correction(r.ra_deg, r.dec_deg, r.mjd_utc, &r.ast_cat))
                        .map(|c| [c.dra_arcsec, c.ddec_arcsec]),
                });
                idx.push(k);
            }
            let mut not_placed: BTreeMap<String, StationLoss> = BTreeMap::new();
            for (i, (stn, why)) in &lost {
                if range.contains(i) {
                    let l = not_placed.entry(stn.clone()).or_insert(StationLoss {
                        rows: 0,
                        reason: why.clone(),
                    });
                    l.rows += 1;
                }
            }
            let tool_preds: BTreeMap<String, Vec<[f64; 2]>> = preds
                .iter()
                .map(|(t, p)| {
                    (
                        t.clone(),
                        idx.iter().map(|&k| [p[k].ra_deg, p[k].dec_deg]).collect(),
                    )
                })
                .collect();
            let core = score_set(&rows, &tool_preds, not_placed, utc_nights);
            match set_name {
                "fit" => out.fit = Some(core),
                _ => out.unseen = Some(core),
            }
        }
        Ok(out)
    }

    /// `YYYYMMDD` of an ADES `obsTime`.
    fn utc_day_of(obs_time: &str) -> Result<i32, String> {
        let d = obs_time.get(..10).unwrap_or(obs_time);
        d.replace('-', "")
            .parse::<i32>()
            .map_err(|_| format!("obsTime {obs_time:?} does not begin with a YYYY-MM-DD day"))
    }

    /// Why JPL's orbit is not scored for the object, or `None` where it is: the object's SBDB
    /// solution holds a term the engine's force model does not (the contract in
    /// [`crate::adapter`]).
    pub fn jpl_not_scored(query: &str, sbdb_dir: &Path) -> Result<Option<String>, String> {
        let terms = crate::seed::load_nongrav(query, sbdb_dir)?.required_terms();
        let rust = crate::adapter::adapter("rust")
            .ok_or_else(|| "the adapter table has no rust channel".to_string())?;
        Ok(crate::adapter::force_model_exclusion(rust.contract, &terms))
    }

    /// An orbit as the engine takes it for scoring: the fit's state under its own non-gravitational
    /// model, with no covariance (the plain position path).
    pub fn tool_orbit(ctx: &Context, fit: &ToolFit) -> Result<Orbit, String> {
        let mut bare = fit.clone();
        bare.cov = None;
        let orbit = jpl_fit::fit_orbit(ctx, &bare).map_err(|e| e.message)?;
        Ok(jpl_fit::with_model(orbit, &fit.nongrav))
    }

    /// JPL's catalog orbit as the plan carries it: SBDB's state at its covariance epoch converted
    /// by the engine to Cartesian, ICRF about the SSB (the conversion every plan row starts from),
    /// under JPL's own non-gravitational terms, with no covariance.
    pub fn jpl_catalog_orbit(
        ctx: &Context,
        seed: &crate::schema::InputCovariance,
        plan: &ValidationResult,
    ) -> Result<Orbit, String> {
        let marsden = [
            plan.ic_a1.unwrap_or(0.0),
            plan.ic_a2.unwrap_or(0.0),
            plan.ic_a3.unwrap_or(0.0),
        ];
        let g = match (
            plan.ic_g_alpha,
            plan.ic_g_r0,
            plan.ic_g_m,
            plan.ic_g_n,
            plan.ic_g_k,
        ) {
            (Some(a), Some(r0), Some(m), Some(n), Some(k)) => Some([a, r0, m, n, k]),
            _ => None,
        };
        if g.is_none() && marsden.iter().any(|a| *a != 0.0) {
            return Err(
                "the plan carries JPL's A terms but no g(r) law: not guessed here".to_string(),
            );
        }
        let state = jpl_fit::catalog_state(ctx, seed, marsden, g, plan.ic_non_grav_dt)
            .map_err(|e| format!("JPL's catalog state: {}", e.message))?;
        let nongrav = jpl_fit::NonGrav::Fitted {
            a: marsden,
            // With every A term zero the law is never used; the inverse-square one stands in.
            g: g.unwrap_or([1.0, 1.0, 2.0, 0.0, 0.0]),
            dt: plan.ic_non_grav_dt,
        };
        let fit = ToolFit {
            tool: "jpl",
            epoch_mjd_tdb: seed.epoch_mjd_tdb,
            state,
            frame: jpl_fit::FitFrame::Icrf,
            origin: jpl_fit::FitOrigin::Ssb,
            cov: None,
            cov_frame: jpl_fit::FitFrame::Icrf,
            position_only: false,
            nongrav,
            note: None,
        };
        tool_orbit(ctx, &fit)
    }

    /// Everything one run reads.
    pub struct Sources<'a> {
        /// The merged core rows.
        pub rows: &'a [ValidationResult],
        /// empyrean's captured orbits and its plain rows (see [`jpl_fit`]).
        pub emp_orbits: &'a std::collections::HashMap<String, ToolFit>,
        pub emp_rows: &'a std::collections::HashMap<String, jpl_fit::EmpyreanFitRow>,
        pub sbdb_dir: &'a Path,
        /// The arc ledger.
        pub arcs: &'a [ArcRow],
        /// The observations the fits were given, cut to JPL's arc.
        pub cut_dir: &'a Path,
        /// The pinned observations, the whole history.
        pub pinned_dir: &'a Path,
        pub debias: &'a DebiasTable,
        pub utc_nights: bool,
    }

    fn read_rows(dir: &Path, name: &str, designation: &str) -> Result<Vec<RawObs>, String> {
        let path = resolve_fixture(dir, name, designation)?;
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        parse_psv(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Score every catalog object that has an orbit-determination row.
    pub fn score_fits(ctx: &Context, src: &Sources) -> Result<FitScores, String> {
        let engine = crate::adapter::ContextEngine(ctx);
        let mut plan_of: std::collections::HashMap<&str, &ValidationResult> = Default::default();
        for r in src.rows {
            if r.channel == "core" && r.test_type == "propagation" {
                plan_of.entry(r.object.as_str()).or_insert(r);
            }
        }
        let catalog = crate::catalog::all_objects();
        let mut objects: BTreeMap<String, ObjectScore> = BTreeMap::new();
        let mut cores: BTreeMap<(String, String), SetCore> = BTreeMap::new();
        let mut errors: BTreeMap<String, String> = BTreeMap::new();
        for r in src.rows {
            if r.channel != "core"
                || r.test_type != "orbit_determination"
                || r.propagation_uncertainty.is_some()
                || objects.contains_key(&r.object)
                || errors.contains_key(&r.object)
            {
                continue;
            }
            let name = r.object.clone();
            let done = (|| -> Result<(ObjectScore, ArcScores), String> {
                let obj = catalog
                    .iter()
                    .find(|o| o.name == name)
                    .ok_or("the object is not in the catalog")?;
                let plan = plan_of
                    .get(name.as_str())
                    .ok_or("the plan carries no propagation row for the object")?;
                let seed = crate::seed::load(obj.sbdb_query, src.sbdb_dir)?
                    .ok_or("JPL's SBDB record publishes no covariance, so there is no orbit of JPL's to score")?;
                let arc = src
                    .arcs
                    .iter()
                    .find(|a| a.object == name && a.kind == "optical")
                    .ok_or("the arc ledger has no optical row for the object")?;
                let fit_rows = read_rows(src.cut_dir, obj.name, obj.mpc_designation)?;
                let unseen_rows: Vec<RawObs> =
                    read_rows(src.pinned_dir, obj.name, obj.mpc_designation)?
                        .into_iter()
                        .filter(|o| {
                            o.obs_time
                                .get(..10)
                                .is_some_and(|d| d > arc.jpl_last.as_str())
                        })
                        .collect();

                let mut orbits: BTreeMap<String, Orbit> = BTreeMap::new();
                let mut not_scored: BTreeMap<String, String> = BTreeMap::new();
                for (tool, outcome) in jpl_fit::tool_outcomes(
                    r,
                    src.emp_orbits.get(&name),
                    src.emp_rows.get(&name),
                    &engine,
                ) {
                    let Outcome::Fit(fit) = outcome else {
                        continue;
                    };
                    if fit.position_only {
                        not_scored.insert(
                            tool.to_string(),
                            "the fit is a position only: it has no velocity to carry".to_string(),
                        );
                        continue;
                    }
                    match tool_orbit(ctx, &fit) {
                        Ok(o) => {
                            orbits.insert(tool.to_string(), o);
                        }
                        Err(e) => {
                            not_scored.insert(tool.to_string(), e);
                        }
                    }
                }
                let geometry = jpl_catalog_orbit(ctx, &seed, plan)?;
                let jpl_why = jpl_not_scored(obj.sbdb_query, src.sbdb_dir)?;
                if jpl_why.is_none() {
                    orbits.insert(JPL.to_string(), geometry.clone());
                }
                let scored = score_arc(
                    ctx,
                    &fit_rows,
                    &unseen_rows,
                    &orbits,
                    &geometry,
                    &ScoreOptions {
                        excluded_naif: &plan.excluded_perturbers_naif,
                        debias: Some(src.debias),
                        utc_nights: src.utc_nights,
                    },
                )?;
                let mut tools_not_scored = not_scored;
                tools_not_scored.extend(scored.tools_not_scored.clone());
                let score = ObjectScore {
                    cut: arc.jpl_last.clone(),
                    jpl_not_scored: jpl_why,
                    tools_not_scored,
                    sets: BTreeMap::new(),
                };
                Ok((score, scored))
            })();
            match done {
                Ok((mut score, scored)) => {
                    for (set_name, core) in [("fit", scored.fit), ("unseen", scored.unseen)] {
                        if let Some(core) = core {
                            score.sets.insert(set_name.to_string(), core.set.clone());
                            cores.insert((name.clone(), set_name.to_string()), core);
                        }
                    }
                    objects.insert(name, score);
                }
                Err(e) => {
                    eprintln!("score-fits: {name}: {e}");
                    errors.insert(name, e);
                }
            }
        }
        let multiple_testing = compare_all(&mut objects, &cores);
        Ok(FitScores {
            schema_version: SCHEMA_VERSION,
            constants: Constants::current(src.utc_nights),
            multiple_testing,
            objects,
            errors,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(stn: &str, utc_day: i32, night: i32, sigma: f64, rho: f64) -> RowInput {
        RowInput {
            stn: stn.to_string(),
            utc_day,
            observing_night: night,
            sigma,
            rho_au: rho,
            obs_deg: [10.0, 0.0],
            correction: None,
        }
    }

    /// Predictions that sit `dec_arcsec` below the observation in declination.
    fn off_by(n: usize, dec_arcsec: f64) -> Vec<[f64; 2]> {
        vec![[10.0, -dec_arcsec / 3600.0]; n]
    }

    #[test]
    fn a_residual_is_observed_minus_predicted_on_the_sky() {
        // 1 arcsec in right ascension at declination 60 degrees is 0.5 arcsec on the sky.
        let (raw, deb) = residual([10.0, 60.0], [10.0 - 1.0 / 3600.0, 60.0], None);
        let raw = raw.unwrap();
        assert!((raw[0] - 0.5).abs() < 1e-9 && raw[1].abs() < 1e-12);
        assert_eq!(deb.unwrap(), raw);
        // Across the wrap at 0/360.
        let (raw, _) = residual([0.0001, 0.0], [359.9999, 0.0], None);
        assert!((raw.unwrap()[0] - 0.72).abs() < 1e-6);
        assert_eq!(residual([f64::NAN, 0.0], [0.0, 0.0], None), (None, None));
    }

    #[test]
    fn debiasing_moves_every_tool_by_the_same_correction() {
        let mut r = row("F51", 20200101, 20200101, 1.0, 1.0);
        r.correction = Some([0.3, -0.2]);
        let rows = vec![r; 4];
        let mut preds = BTreeMap::new();
        preds.insert("a".to_string(), off_by(4, 1.0));
        preds.insert("b".to_string(), off_by(4, 2.5));
        let core = score_set(&rows, &preds, BTreeMap::new(), true);
        for (tool, dec) in [("a", 1.0), ("b", 2.5)] {
            let s = &core.set.tools[tool];
            // One night: observed minus predicted minus the correction.
            assert_eq!(s.ra_mas, vec![-300]);
            assert_eq!(s.dec_mas, vec![mas(dec + 0.2)]);
            // One night is too few for an RMS.
            assert!(s.rms.is_none() && s.rms_raw.is_none());
        }
        // The rule: without the correction the numbers would differ.
        let mut plain = rows.clone();
        for p in &mut plain {
            p.correction = None;
        }
        let none = score_set(&plain, &preds, BTreeMap::new(), true);
        assert_ne!(none.set.tools["a"].ra_mas, core.set.tools["a"].ra_mas);
        assert_eq!(core.set.not_debiased, 0);
        assert_eq!(none.set.not_debiased, 4);
    }

    #[test]
    fn raw_rms_is_not_debiased_and_unweighted() {
        // Three nights, residual 1 arcsec in declination, a correction of 1 arcsec on the second
        // night only: the debiased night is zero, the raw night is 1.
        let mut rows = Vec::new();
        for (i, c) in [None, Some([0.0, 1.0]), None].into_iter().enumerate() {
            let mut r = row(
                "F51",
                20200101 + i as i32,
                20200101 + i as i32,
                1.0 + i as f64,
                1.0,
            );
            r.correction = c;
            rows.push(r);
        }
        let mut preds = BTreeMap::new();
        preds.insert("t".to_string(), off_by(3, 1.0));
        let s = &score_set(&rows, &preds, BTreeMap::new(), false).set.tools["t"];
        // Raw: every night residual is 1, every weight one.
        assert!((s.rms_raw.unwrap() - 1.0).abs() < 1e-9);
        // Weighted debiased: nights 1, 0, 1 with sigma 1, 2, 3 and 0.1 added in quadrature.
        let (a, b, c) = (1.0f64 / 1.01, 1.0 / 4.01, 1.0 / 9.01);
        let want = ((a + c) / (a + b + c)).sqrt();
        assert!((s.rms.unwrap() - want).abs() < 1e-9, "{:?} {want}", s.rms);
    }

    /// Mutation: weigh a night by its stated sigma alone and one bad night with a tiny one sets the RMS.
    #[test]
    fn one_night_that_states_almost_no_error_does_not_set_the_rms() {
        let mut sigma = vec![0.3; 1000];
        let mut nights = vec![[0.1, 0.1]; 1000];
        sigma.push(0.001);
        nights.push([5.0, 0.0]);
        let got = rms(&sigma, &nights, true).unwrap();
        let want =
            ((1000.0_f64 * 0.02 / 0.1 + 25.0 / 0.010001) / (1000.0 / 0.1 + 1.0 / 0.010001)).sqrt();
        assert!((got - want).abs() < 1e-9 && got < 0.6, "{got} {want}");
    }

    #[test]
    fn a_row_closer_than_five_hundredths_of_an_au_is_left_out_for_every_tool() {
        let rows = vec![
            row("F51", 20200101, 20200101, 1.0, 0.0499),
            row("F51", 20200102, 20200102, 1.0, 0.05),
            row("F51", 20200103, 20200103, 1.0, 0.5),
            row("F51", 20200104, 20200104, 1.0, f64::NAN),
            row("F51", 20200105, 20200105, 1.0, 2.0),
        ];
        let mut preds = BTreeMap::new();
        preds.insert("a".to_string(), off_by(5, 1.0));
        preds.insert("b".to_string(), off_by(5, 100.0));
        let core = score_set(&rows, &preds, BTreeMap::new(), true);
        // The 0.0499 au row and the one with no range are out; 0.05 is the first one in.
        assert_eq!(core.set.left_out.too_close, 2);
        assert_eq!(core.set.n_scored_rows, 3);
        assert_eq!(core.set.nights.len(), 3);
        // Every tool is scored on the same three nights, however far off its prediction is.
        assert_eq!(core.set.tools["a"].ra_mas.len(), 3);
        assert_eq!(core.set.tools["b"].ra_mas.len(), 3);
        // Nothing is left out for a residual: the 100 arcsec tool keeps every night (clipped).
        assert_eq!(core.set.tools["b"].dec_mas, vec![5000; 3]);
        // The dates of the rows left out are kept: every night read, in the file's `observed`.
        assert_eq!(core.set.observed.len(), 5);
        assert_eq!(core.set.observed.night[0], 20200101);
        let json = serde_json::to_value(&core.set).unwrap();
        assert_eq!(json["observed"]["night"].as_array().unwrap().len(), 5);
        // Where nothing was left out for range, the nights are all there is and `observed` is absent.
        let near_none = score_set(&rows[2..3], &preds_for(1), BTreeMap::new(), true);
        assert!(near_none.set.observed.is_empty());
        assert!(
            serde_json::to_value(&near_none.set)
                .unwrap()
                .get("observed")
                .is_none()
        );
    }

    fn preds_for(n: usize) -> BTreeMap<String, Vec<[f64; 2]>> {
        let mut p = BTreeMap::new();
        p.insert("a".to_string(), off_by(n, 1.0));
        p
    }

    #[test]
    fn a_station_that_cannot_be_placed_is_counted_by_name() {
        let rows = vec![row("F51", 20200101, 20200101, 1.0, 1.0)];
        let mut lost = BTreeMap::new();
        lost.insert(
            "ZZZ".to_string(),
            StationLoss {
                rows: 7,
                reason: "unknown observatory code".to_string(),
            },
        );
        let mut preds = BTreeMap::new();
        preds.insert("a".to_string(), off_by(1, 1.0));
        let core = score_set(&rows, &preds, lost, true);
        assert_eq!(core.set.n_rows, 8);
        assert_eq!(core.set.n_scored_rows, 1);
        assert_eq!(core.set.left_out.station_not_placed["ZZZ"].rows, 7);
        let json = serde_json::to_value(&core.set).unwrap();
        assert_eq!(json["left_out"]["station_not_placed"]["ZZZ"]["rows"], 7);
    }

    #[test]
    fn rows_are_averaged_by_station_and_local_night() {
        // Two rows either side of UTC midnight belong to one local night; a null local night
        // falls back to the UTC day; another station's night is its own.
        let rows = vec![
            row("703", 20200101, 20200101, 1.0, 1.0),
            row("703", 20200102, 20200101, 3.0, 1.0),
            row("703", 20200103, -1, 1.0, 1.0),
            row("F51", 20200101, 20200101, 1.0, 1.0),
        ];
        let mut preds = BTreeMap::new();
        preds.insert("a".to_string(), off_by(4, 1.0));
        let local = score_set(&rows, &preds, BTreeMap::new(), false).set.nights;
        assert_eq!(local.stn, vec!["703", "703", "F51"]);
        assert_eq!(local.night, vec![20200101, 20200103, 20200101]);
        assert_eq!(local.rows, vec![2, 1, 1]);
        // The night's sigma is the median of its rows (two rows: their mean).
        assert_eq!(local.sigma[0], 2.0);
        // The UTC switch uses the UTC day for every row.
        let utc = score_set(&rows, &preds, BTreeMap::new(), true).set.nights;
        assert_eq!(utc.len(), 4);
    }

    #[test]
    fn each_component_is_clipped_to_five_arcsec_before_averaging() {
        let rows = vec![
            row("F51", 20200101, 20200101, 1.0, 1.0),
            row("F51", 20200101, 20200101, 1.0, 1.0),
        ];
        let mut preds = BTreeMap::new();
        // One row 1000 arcsec off, one on the observation: clipped to 5, then averaged to 2.5.
        preds.insert("a".to_string(), vec![[10.0, -1000.0 / 3600.0], [10.0, 0.0]]);
        let s = &score_set(&rows, &preds, BTreeMap::new(), true).set.tools["a"];
        assert_eq!(s.dec_mas, vec![2500]);
    }

    #[test]
    fn fewer_than_three_nights_has_no_rms() {
        let rows: Vec<RowInput> = (0..2)
            .map(|i| row("F51", 20200101 + i, 20200101 + i, 1.0, 1.0))
            .collect();
        let mut preds = BTreeMap::new();
        preds.insert("a".to_string(), off_by(2, 1.0));
        let s = &score_set(&rows, &preds, BTreeMap::new(), true).set.tools["a"];
        assert_eq!((s.rms, s.rms_raw), (None, None));
        assert_eq!(s.ra_mas.len(), 2);
        let rows: Vec<RowInput> = (0..3)
            .map(|i| row("F51", 20200101 + i, 20200101 + i, 1.0, 1.0))
            .collect();
        preds.insert("a".to_string(), off_by(3, 1.0));
        let s = &score_set(&rows, &preds, BTreeMap::new(), true).set.tools["a"];
        assert!((s.rms.unwrap() - 1.0).abs() < 1e-9);
    }

    /// `n` nights, empyrean at `e` arcsec and the tool at `t` arcsec in declination, with a little
    /// scatter so the permutation has something to flip.
    fn nights_at(e: f64, t: f64, n: usize) -> (Vec<f64>, Vec<[f64; 2]>, Vec<[f64; 2]>) {
        let wob = |i: usize| 1.0 + 0.1 * ((i % 5) as f64 - 2.0);
        (
            vec![1.0; n],
            (0..n).map(|i| [0.0, e * wob(i)]).collect(),
            (0..n).map(|i| [0.0, t * wob(i)]).collect(),
        )
    }

    #[test]
    fn a_comparison_needs_fifteen_nights() {
        let (s, e, t) = nights_at(0.5, 1.0, 14);
        assert!(compare("o", "fit", "x", &s, &e, &t).is_none());
        let (s, e, t) = nights_at(0.5, 1.0, 15);
        let c = compare("o", "fit", "x", &s, &e, &t).unwrap();
        assert!((c.ratio - 0.5).abs() < 1e-9);
        assert!(c.p < 0.01, "{}", c.p);
        assert_eq!(c.call, "none", "the call waits for the correction");
        // The same series are indistinguishable: p is one.
        let c = compare("o", "fit", "x", &s, &e, &e).unwrap();
        assert!((c.p - 1.0).abs() < 1e-12 && (c.ratio - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_permutation_seed_depends_on_object_set_and_tool_alone() {
        // Mixed-sign differences, so the p-value is not pinned at its floor.
        let sigma = vec![1.0; 40];
        let emp: Vec<[f64; 2]> = vec![[0.0, 1.0]; 40];
        let other: Vec<[f64; 2]> = (0..40)
            .map(|i: u32| [0.0, if i.is_multiple_of(2) { 0.9 } else { 1.12 }])
            .collect();
        let a = compare("o", "fit", "x", &sigma, &emp, &other).unwrap();
        let b = compare("o", "fit", "x", &sigma, &emp, &other).unwrap();
        assert_eq!(a, b);
        assert!(a.p > 0.01 && a.p < 1.0, "{}", a.p);
        // A different tool name draws different signs: the p-value of the same data differs.
        let c = compare("o", "fit", "y", &sigma, &emp, &other).unwrap();
        assert_ne!(a.p, c.p);
        let d = compare("o", "unseen", "x", &sigma, &emp, &other).unwrap();
        assert_ne!(a.p, d.p);
    }

    #[test]
    fn benjamini_hochberg_limit_is_the_largest_p_under_its_line() {
        // m = 4, alpha = .05: lines .0125 .025 .0375 .05. p = .01 .02 .03 .5: the third is under.
        assert_eq!(
            benjamini_hochberg_limit(&[0.5, 0.03, 0.01, 0.02], 0.05),
            0.03
        );
        // The first is over its line but the second passes: BH takes the largest k that does.
        assert_eq!(
            benjamini_hochberg_limit(&[0.013, 0.4, 0.02, 0.9], 0.05),
            0.02
        );
        // Under alpha alone but not under the correction: nothing passes.
        assert_eq!(
            benjamini_hochberg_limit(&[0.04, 0.045, 0.9, 0.9], 0.05),
            0.0
        );
        assert_eq!(benjamini_hochberg_limit(&[0.2, 0.3], 0.05), 0.0);
        assert_eq!(benjamini_hochberg_limit(&[], 0.05), 0.0);
    }

    fn object_with(
        tools: &[(&str, f64)],
        n: usize,
    ) -> (
        BTreeMap<String, ObjectScore>,
        BTreeMap<(String, String), SetCore>,
    ) {
        let rows: Vec<RowInput> = (0..n)
            .map(|i| row("F51", 20200101 + i as i32, 20200101 + i as i32, 1.0, 1.0))
            .collect();
        let mut preds = BTreeMap::new();
        for (name, off) in tools {
            // The off-set varies a little from night to night, the same way for every tool.
            let p: Vec<[f64; 2]> = (0..n)
                .map(|i| [10.0, -off * (1.0 + 0.1 * ((i % 5) as f64 - 2.0)) / 3600.0])
                .collect();
            preds.insert(name.to_string(), p);
        }
        let core = score_set(&rows, &preds, BTreeMap::new(), true);
        let obj = ObjectScore {
            cut: "2020-01-01".to_string(),
            jpl_not_scored: None,
            tools_not_scored: BTreeMap::new(),
            sets: BTreeMap::from([("fit".to_string(), core.set.clone())]),
        };
        (
            BTreeMap::from([("o".to_string(), obj)]),
            BTreeMap::from([(("o".to_string(), "fit".to_string()), core)]),
        )
    }

    /// One object whose tools are off the observations by an explicit arcsec pattern per night.
    fn object_with_patterns(
        tools: &[(&str, &dyn Fn(usize) -> f64)],
        n: usize,
    ) -> (
        BTreeMap<String, ObjectScore>,
        BTreeMap<(String, String), SetCore>,
    ) {
        let rows: Vec<RowInput> = (0..n)
            .map(|i| row("F51", 20200101 + i as i32, 20200101 + i as i32, 1.0, 1.0))
            .collect();
        let mut preds = BTreeMap::new();
        for (name, off) in tools {
            let p: Vec<[f64; 2]> = (0..n).map(|i| [10.0, -off(i) / 3600.0]).collect();
            preds.insert(name.to_string(), p);
        }
        let core = score_set(&rows, &preds, BTreeMap::new(), true);
        let obj = ObjectScore {
            cut: "2020-01-01".to_string(),
            jpl_not_scored: None,
            tools_not_scored: BTreeMap::new(),
            sets: BTreeMap::from([("fit".to_string(), core.set.clone())]),
        };
        (
            BTreeMap::from([("o".to_string(), obj)]),
            BTreeMap::from([(("o".to_string(), "fit".to_string()), core)]),
        )
    }

    #[test]
    fn a_tool_added_changes_no_other_tools_numbers() {
        // Mixed-sign differences, so every p-value depends on its permutation draws.
        let emp = |_: usize| 1.0;
        let a = |i: usize| if i.is_multiple_of(2) { 0.9 } else { 1.12 };
        let b = |i: usize| if i.is_multiple_of(3) { 1.2 } else { 0.95 };
        let c = |i: usize| 1.0 + 0.1 * ((i % 7) as f64 - 3.0);
        let (mut two, c2) = object_with_patterns(&[(EMPYREAN, &emp), ("a", &a), ("b", &b)], 40);
        let (mut three, c3) =
            object_with_patterns(&[(EMPYREAN, &emp), ("a", &a), ("b", &b), ("c", &c)], 40);
        compare_all(&mut two, &c2);
        compare_all(&mut three, &c3);
        let (a2, a3) = (&two["o"].sets["fit"], &three["o"].sets["fit"]);
        assert_eq!(a2.tools[EMPYREAN], a3.tools[EMPYREAN]);
        for t in ["a", "b"] {
            assert_eq!(a2.tools[t], a3.tools[t]);
            assert_eq!(a2.comparisons[t], a3.comparisons[t]);
            assert!(
                a2.comparisons[t].p > 0.01,
                "the case must be sensitive to its draws"
            );
        }
        assert_eq!(a2.nights, a3.nights);
        assert!(a3.comparisons.contains_key("c") && !a2.comparisons.contains_key("c"));
    }

    #[test]
    fn calls_need_the_corrected_p_and_a_ratio_beyond_five_percent() {
        // a is twice as bad: lower. b is within 3 percent of empyrean: none however small p is.
        // c is better than empyrean: higher.
        let (mut obj, cores) = object_with(
            &[(EMPYREAN, 0.5), ("a", 1.0), ("b", 0.515), ("c", 0.25)],
            60,
        );
        let mt = compare_all(&mut obj, &cores);
        let cmp = &obj["o"].sets["fit"].comparisons;
        assert_eq!(cmp["a"].call, "lower");
        assert_eq!(cmp["b"].call, "none");
        assert_eq!(cmp["c"].call, "higher");
        assert_eq!(mt.n_comparisons, 3);
        assert!(mt.p_limit > 0.0);
        // A set with 14 nights makes no comparison at all.
        let (mut short, cores) = object_with(&[(EMPYREAN, 0.5), ("a", 1.0)], 14);
        let mt = compare_all(&mut short, &cores);
        assert_eq!(mt.n_comparisons, 0);
        assert!(short["o"].sets["fit"].comparisons.is_empty());
    }

    #[test]
    fn the_scores_serialise_under_the_documented_names() {
        let (obj, _) = object_with(&[(EMPYREAN, 0.5)], 3);
        let v = serde_json::to_value(&obj["o"]).unwrap();
        let fit = &v["sets"]["fit"];
        for k in [
            "n_rows",
            "n_scored_rows",
            "left_out",
            "nights",
            "tools",
            "comparisons",
        ] {
            assert!(fit.get(k).is_some(), "{k}");
        }
        assert!(fit["tools"][EMPYREAN]["ra_mas"].is_array());
        assert!(fit["tools"][EMPYREAN].get("rms_raw").is_some());
        assert!(fit["nights"]["night"][0].is_i64());
        assert!(v.get("jpl_not_scored").is_none(), "absent, not null");
    }

    // Everything below builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    mod with_engine {
        /// No excluded perturbers, no debiasing, local nights.
        const NO_OPTS: ScoreOptions<'static> = ScoreOptions {
            excluded_naif: &[],
            debias: None,
            utc_nights: false,
        };

        use super::*;
        use crate::windows::RawObs;
        use empyrean::{CoordinateState, Epoch, Frame, Orbit, Origin, Representation};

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

        /// MJD of 2020-01-01.
        const DAY0: f64 = 58849.0;

        fn orbit(state: [f64; 6]) -> Orbit {
            Orbit::new(CoordinateState {
                epoch: Epoch::from_mjd_tdb(DAY0),
                elements: state,
                covariance: None,
                representation: Representation::Cartesian,
                frame: Frame::ICRF,
                origin: Origin::SSB,
            })
        }

        /// A hardcoded main-belt-like state at 1.5 au from the Sun, ICRF about the SSB, au and au/day.
        fn asteroid() -> Orbit {
            orbit([1.3, -0.8, -0.3, 0.00722, 0.01173, 0.0])
        }

        fn raw(stn: &str, day: usize, ra: f64, dec: f64) -> RawObs {
            RawObs {
                stn: stn.to_string(),
                obs_time: format!("2020-01-{:02}T03:00:00Z", 1 + day),
                ra_raw: ra.to_string(),
                dec_raw: dec.to_string(),
                ra_deg: ra,
                dec_deg: dec,
                rms_ra: Some(0.5),
                rms_dec: Some(0.5),
                rms_corr: None,
                ast_cat: "Gaia2".to_string(),
                mode: "CCD".to_string(),
                space_based: false,
                mjd_utc: DAY0 + day as f64 + 0.125,
            }
        }

        /// Rows at `stn` on the given days, with the sky position `truth` puts there.
        fn rows_of(
            ctx: &empyrean::Context,
            truth: &Orbit,
            stn: &str,
            days: &[usize],
        ) -> Vec<RawObs> {
            let blank: Vec<RawObs> = days.iter().map(|&d| raw(stn, d, 0.0, 0.0)).collect();
            let refs: Vec<&RawObs> = blank.iter().collect();
            let (placed, lost) = place_observers(ctx, &refs);
            assert!(lost.is_empty(), "{lost:?}");
            let obs: Vec<empyrean::Observer> = placed.iter().map(|(_, o)| o.clone()).collect();
            let p = predict(ctx, truth, &obs, &ephemeris_config(&[])).unwrap();
            placed
                .iter()
                .zip(&p)
                .map(|((i, _), e)| raw(stn, days[*i], e.ra_deg, e.dec_deg))
                .collect()
        }

        fn nudged(by: f64) -> Orbit {
            orbit([1.3, -0.8, -0.3, 0.00722 + by, 0.01173, 0.0])
        }

        #[test]
        fn an_orbit_scores_zero_on_the_sky_it_made_and_a_wrong_one_does_not() {
            let ctx = ctx();
            let truth = asteroid();
            let days: Vec<usize> = (0..24).collect();
            let rows = rows_of(&ctx, &truth, "F51", &days);
            let orbits = BTreeMap::from([
                ("same".to_string(), truth.clone()),
                ("off".to_string(), nudged(2.0e-7)),
            ]);
            let got = score_arc(&ctx, &rows, &[], &orbits, &truth, &NO_OPTS).unwrap();
            let set = &got.fit.expect("the fit set").set;
            assert_eq!(set.n_scored_rows, 24);
            assert!(got.unseen.is_none());
            // The orbit that made the sky is on it, to the engine's own repeatability.
            assert!(
                set.tools["same"].rms_raw.unwrap() < 1e-3,
                "{:?}",
                set.tools["same"]
            );
            // A velocity error of 2e-7 au/day over 24 days is arcsec-scale on the sky.
            let off = set.tools["off"].rms_raw.unwrap();
            assert!(off > 0.05, "{off}");
            assert!(set.tools["same"].rms_raw.unwrap() < off / 20.0);
        }

        #[test]
        fn adding_a_tool_changes_no_other_tools_numbers_through_the_engine() {
            let ctx = ctx();
            let truth = asteroid();
            let rows = rows_of(&ctx, &truth, "F51", &(0..20).collect::<Vec<_>>());
            let two = BTreeMap::from([
                ("a".to_string(), nudged(1.0e-7)),
                ("b".to_string(), nudged(3.0e-7)),
            ]);
            let mut three = two.clone();
            three.insert("c".to_string(), nudged(-5.0e-7));
            let x = score_arc(&ctx, &rows, &[], &two, &truth, &NO_OPTS).unwrap();
            let y = score_arc(&ctx, &rows, &[], &three, &truth, &NO_OPTS).unwrap();
            let (x, y) = (x.fit.unwrap().set, y.fit.unwrap().set);
            assert_eq!(x.tools["a"], y.tools["a"]);
            assert_eq!(x.tools["b"], y.tools["b"]);
            assert_eq!(x.nights, y.nights);
            assert!(y.tools.contains_key("c") && !x.tools.contains_key("c"));
        }

        #[test]
        fn a_station_the_engine_cannot_place_is_counted_by_name() {
            let ctx = ctx();
            let truth = asteroid();
            let mut rows = rows_of(&ctx, &truth, "F51", &(0..5).collect::<Vec<_>>());
            for d in 0..3 {
                rows.push(raw("Q9Q", d, 10.0, 10.0));
            }
            let orbits = BTreeMap::from([("same".to_string(), truth.clone())]);
            let got = score_arc(&ctx, &rows, &[], &orbits, &truth, &NO_OPTS).unwrap();
            let set = got.fit.unwrap().set;
            assert_eq!(set.n_rows, 8);
            assert_eq!(set.n_scored_rows, 5);
            let lost = &set.left_out.station_not_placed;
            assert_eq!(lost.keys().collect::<Vec<_>>(), vec!["Q9Q"]);
            assert_eq!(lost["Q9Q"].rows, 3);
            assert!(!lost["Q9Q"].reason.is_empty());
        }

        #[test]
        fn a_row_with_the_object_inside_five_hundredths_of_an_au_is_left_out_through_the_engine() {
            let ctx = ctx();
            // An orbit that starts 0.02 au from the geocentre and drifts from it at 0.002 au/day: the first
            // nights are inside the limit, and it is out of it within a month.
            let g = ctx
                .get_observers(
                    &["500"],
                    &[Epoch::from_mjd_tdb(DAY0)],
                    Frame::ICRF,
                    Origin::SSB,
                )
                .unwrap();
            let (p, v) = (g[0].position, g[0].velocity);
            let near = orbit([p[0] + 0.02, p[1], p[2], v[0], v[1] + 0.002, v[2]]);
            let rows = rows_of(&ctx, &near, "F51", &[0, 1, 28, 29, 30]);
            let refs: Vec<&RawObs> = rows.iter().collect();
            let (placed, _) = place_observers(&ctx, &refs);
            let obs: Vec<empyrean::Observer> = placed.iter().map(|(_, o)| o.clone()).collect();
            let rho: Vec<f64> = predict(&ctx, &near, &obs, &ephemeris_config(&[]))
                .unwrap()
                .iter()
                .map(|e| e.rho_au)
                .collect();
            let want_out = rho.iter().filter(|r| **r < MIN_RANGE_AU).count();
            assert!(
                want_out >= 1 && want_out < rho.len(),
                "the case must have both: {rho:?}"
            );
            // A second orbit, far off, is scored on the same rows: the rule is JPL's orbit's alone.
            let far = BTreeMap::from([
                ("near".to_string(), near.clone()),
                ("far".to_string(), nudged(1.0e-6)),
            ]);
            let got = score_arc(&ctx, &rows, &[], &far, &near, &NO_OPTS).unwrap();
            let set = got.fit.unwrap().set;
            assert_eq!(set.left_out.too_close, want_out);
            assert_eq!(set.n_scored_rows, rho.len() - want_out);
        }
    }
}
