//! The covariance every uncertainty row starts from: the object's own JPL SBDB
//! solution, read from the pinned inputs snapshot.
//!
//! The suite never makes a covariance up. Every propagation and ephemeris row
//! that runs an uncertainty method is seeded by [`load`], which returns the
//! object's SBDB covariance with the state it belongs to
//! ([`InputCovariance`]), or `None` when the record publishes no covariance, in
//! which case the object's uncertainty rows are not run (the dropped-row reason
//! is [`input_cov_source::NOT_RUN_NO_COVARIANCE`]).
//!
//! # The pair
//!
//! SBDB's covariance is defined at its own epoch, which is usually not the
//! epoch of the orbit elements the record lists. The matrix is the covariance
//! of the elements of *its* epoch, so the state is taken from the covariance
//! block: `covariance.elements` at `covariance.epoch` when SBDB lists them, the
//! orbit's own elements when the two epochs are one (and a record where they
//! are not, with no elements to pair, is an error rather than a guess). The
//! engine's SBDB loader attaches the matrix to the orbit-epoch elements
//! (bead empyrean-enfvd), so only the matrix and its axis layout are read from
//! it; the state and the epoch come from the snapshot's JSON.

use std::path::Path;

use serde_json::Value;

use crate::inputs::cache_file_name;
use crate::schema::{InputCovariance, input_cov_source};

/// Offset between a Julian date and a modified Julian date.
const JD_MINUS_MJD: f64 = 2_400_000.5;

/// Read an SBDB JSON number that the API serializes as a string (`".19152"`).
fn num(v: &Value, what: &str) -> Result<f64, String> {
    let x = match v {
        Value::String(s) => s
            .trim()
            .parse::<f64>()
            .map_err(|e| format!("{what}: `{s}` is not a number ({e})"))?,
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| format!("{what}: {n} is not an f64"))?,
        other => return Err(format!("{what}: expected a number, found {other}")),
    };
    if x.is_finite() {
        Ok(x)
    } else {
        Err(format!("{what}: {x} is not finite"))
    }
}

/// The engine's cometary state order, `[q, e, i, node, peri, tp]`, read from a
/// list of SBDB element records (`{"name": "q", "value": "..."}`). `tp` is a
/// Julian date in SBDB and a modified Julian date in the engine.
fn cometary_from(list: &Value, what: &str) -> Result<[f64; 6], String> {
    let arr = list
        .as_array()
        .ok_or_else(|| format!("{what}: not a list of elements"))?;
    let find = |name: &str| -> Result<f64, String> {
        let e = arr
            .iter()
            .find(|e| e["name"].as_str() == Some(name))
            .ok_or_else(|| format!("{what}: no `{name}` element"))?;
        num(&e["value"], &format!("{what}.{name}"))
    };
    Ok([
        find("q")?,
        find("e")?,
        find("i")?,
        find("om")?,
        find("w")?,
        find("tp")? - JD_MINUS_MJD,
    ])
}

/// The SBDB solution's covariance pair from one record's `orbit` block:
/// `(orbit_id, epoch MJD TDB, cometary elements)`; `None` when the record
/// publishes no covariance.
pub fn solution_pair(record: &Value) -> Result<Option<(String, f64, [f64; 6])>, String> {
    let orbit = &record["response"]["orbit"];
    let cov = &orbit["covariance"];
    let has_matrix = cov["data"].as_array().is_some_and(|d| !d.is_empty());
    if !has_matrix {
        return Ok(None);
    }
    let orbit_id = orbit["orbit_id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("the SBDB orbit has no orbit_id to name the covariance's source")?
        .to_string();
    let cov_epoch = num(&cov["epoch"], "covariance.epoch")? - JD_MINUS_MJD;
    let elements = if cov["elements"].is_array() {
        cometary_from(&cov["elements"], "covariance.elements")?
    } else {
        let orbit_epoch = num(&orbit["epoch"], "orbit.epoch")? - JD_MINUS_MJD;
        if (orbit_epoch - cov_epoch).abs() > 1e-9 {
            return Err(format!(
                "the SBDB covariance is at MJD {cov_epoch} but the orbit elements are at \
                 MJD {orbit_epoch} and the covariance block lists no elements of its own: \
                 the pair cannot be formed"
            ));
        }
        cometary_from(&orbit["elements"], "orbit.elements")?
    };
    Ok(Some((orbit_id, cov_epoch, elements)))
}

/// The non-gravitational axes of the engine's joint, in its column order (the
/// bit order of its axis-presence mask), with the SBDB label each one reads.
const PARAM_AXES: [&str; 5] = ["A1", "A2", "A3", "DT", "AMRAT"];

/// The joint's axis-presence mask for an SBDB label set: the three Marsden
/// columns together when SBDB fits any of A1, A2 or A3 (an unfitted one is a
/// zero row and column, as the engine's own reader carries it), the DT column
/// when SBDB fits a time delay, the AMRAT column when it fits an area-to-mass
/// ratio. SBDB's bulk density (RHO) has no axis.
fn layout_present(labels: &[&str]) -> u32 {
    let has = |n: &str| labels.contains(&n);
    let mut present = 0u32;
    if has("A1") || has("A2") || has("A3") {
        present |= 0b111;
    }
    if has("DT") {
        present |= 1 << 3;
    }
    if has("AMRAT") {
        present |= 1 << 4;
    }
    present
}

/// The object's own SBDB covariance, as one consistent pair, from the pinned
/// snapshot's SBDB directory.
///
/// The matrix is SBDB's own, entry for entry, in the engine's joint axis order:
/// the six cometary state axes `[q, e, i, node, peri, tp]`, then the present
/// non-gravitational axes. Every cross term SBDB publishes is kept, including
/// the state-to-DT and state-to-AMRAT terms the engine's SBDB reader drops (its
/// documented block-diagonal convention); a seed that dropped them would not be
/// the published covariance.
///
/// `Ok(None)`: the record carries no covariance, so the object's uncertainty
/// rows are not run. `Err`: the snapshot is missing the record or the record is
/// malformed (the caller names the object).
pub fn load(sbdb_query: &str, sbdb_cache_dir: &Path) -> Result<Option<InputCovariance>, String> {
    let path = sbdb_cache_dir.join(cache_file_name(sbdb_query));
    let raw =
        std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let record: Value =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
    let Some((orbit_id, epoch_mjd_tdb, elements)) = solution_pair(&record)? else {
        return Ok(None);
    };
    let orbit = &record["response"]["orbit"];
    let cov = &orbit["covariance"];
    let labels: Vec<&str> = cov["labels"]
        .as_array()
        .ok_or("covariance.labels is not a list")?
        .iter()
        .map(|l| l.as_str().ok_or("a covariance label is not a string"))
        .collect::<Result<_, _>>()?;
    let n = labels.len();
    let data = cov["data"]
        .as_array()
        .ok_or("covariance.data is not a list")?;
    if data.len() != n
        || data
            .iter()
            .any(|r| r.as_array().map(|r| r.len()) != Some(n))
    {
        return Err(format!(
            "{}: covariance.data is not {n}x{n} to match its labels",
            path.display()
        ));
    }
    // SBDB label of each engine axis: the state axes first (SBDB names the
    // angles `node` and `peri`), then the present parameter axes.
    let present = layout_present(&labels);
    let mut axes: Vec<&str> = vec!["q", "e", "i", "node", "peri", "tp"];
    for (bit, name) in PARAM_AXES.iter().enumerate() {
        if present & (1 << bit) != 0 {
            axes.push(name);
        }
    }
    for a in &axes[..6] {
        if !labels.contains(a) {
            return Err(format!("{}: covariance has no `{a}` axis", path.display()));
        }
    }
    let entry = |a: &str, b: &str| -> Result<f64, String> {
        // An unfitted Marsden axis the joint carries anyway is a zero row and
        // column.
        let (Some(i), Some(j)) = (
            labels.iter().position(|l| *l == a),
            labels.iter().position(|l| *l == b),
        ) else {
            return Ok(0.0);
        };
        num(&data[i][j], &format!("covariance[{a}][{b}]"))
    };
    let width = axes.len();
    let mut tri = Vec::with_capacity(width * (width + 1) / 2);
    for r in 0..width {
        for c in 0..=r {
            tri.push(entry(axes[r], axes[c])?);
        }
    }
    // The AMRAT value the dynamics need beside the covariance's AMRAT axis.
    let srp_amrat = if present & (1 << 4) != 0 {
        let p = orbit["model_pars"]
            .as_array()
            .and_then(|m| m.iter().find(|p| p["name"].as_str() == Some("AMRAT")))
            .ok_or_else(|| {
                format!(
                    "{}: AMRAT is in the covariance but not in model_pars",
                    path.display()
                )
            })?;
        Some(num(&p["value"], "model_pars.AMRAT")?)
    } else {
        None
    };
    Ok(Some(InputCovariance {
        orbit_id,
        epoch_mjd_tdb,
        elements,
        layout_present: present,
        width: width as u32,
        tri,
        srp_amrat,
    }))
}

/// The seed as engine types: the coordinate state at the covariance's epoch
/// (cometary, ecliptic J2000, Sun centered, no covariance of its own) and the
/// packed joint, tagged as SBDB-asserted exactly as the engine's SBDB reader
/// tags its own. Every channel that runs on the engine's Rust wrapper builds the
/// orbit from this one constructor, so they start from the same bits.
///
/// Needs the `distribution` feature: the engine types live in `empyrean`.
#[cfg(feature = "distribution")]
pub fn engine_state_and_joint(
    seed: &InputCovariance,
) -> (empyrean::CoordinateState, empyrean::PackedJoint) {
    use empyrean::{
        AssertedSource, AxisLayout, CovarianceKind, Epoch, Frame, JointFunctional, JointProvenance,
        JointQuality, Origin, PackedJoint, Representation,
    };
    let state = empyrean::CoordinateState {
        epoch: Epoch::from_mjd_tdb(seed.epoch_mjd_tdb),
        elements: seed.elements,
        covariance: None,
        representation: Representation::Cometary,
        frame: Frame::EclipticJ2000,
        origin: Origin::Sun,
    };
    let joint = PackedJoint {
        layout: AxisLayout {
            present: seed.layout_present,
            considered: 0,
            marginalized: 0,
        },
        width: seed.width as u8,
        tri: seed.tri.clone(),
        kind: CovarianceKind::Linear,
        // Re-derived by the engine on ingestion.
        quality: JointQuality::PositiveDefinite,
        functional: JointFunctional::State,
        provenance: JointProvenance::Asserted,
        asserted_source: Some(AssertedSource::SBDB),
    };
    (state, joint)
}

/// The line protocol the daemon channels (c, cli) take a seed in, after the
/// method token: `ORBIT_ID EPOCH Q E I NODE PERI TP PRESENT WIDTH SRP TRI`, with
/// `SRP` the AMRAT or `-` and `TRI` the packed lower triangle, comma-separated.
/// Numbers are Rust's shortest round-trip form, so a seed survives the wire
/// bit for bit.
pub fn to_wire(seed: &InputCovariance) -> String {
    let tri: Vec<String> = seed.tri.iter().map(|v| format!("{v:?}")).collect();
    let srp = seed.srp_amrat.map_or("-".to_string(), |a| format!("{a:?}"));
    format!(
        "{} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {} {} {} {}",
        seed.orbit_id,
        seed.epoch_mjd_tdb,
        seed.elements[0],
        seed.elements[1],
        seed.elements[2],
        seed.elements[3],
        seed.elements[4],
        seed.elements[5],
        seed.layout_present,
        seed.width,
        srp,
        tri.join(","),
    )
}

/// Parse a seed from its [`to_wire`] tokens. Every malformation is refused by
/// name; there is no default seed.
pub fn from_wire<'a>(
    tokens: &mut impl Iterator<Item = &'a str>,
) -> Result<InputCovariance, String> {
    let mut next = |what: &str| {
        tokens
            .next()
            .ok_or_else(|| format!("input_cov_seed_incomplete: no {what}"))
    };
    let f = |t: &str, what: &str| -> Result<f64, String> {
        t.parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("input_cov_seed: `{t}` is not a finite {what}"))
    };
    let orbit_id = next("orbit id")?.to_string();
    let epoch_mjd_tdb = f(next("epoch")?, "epoch")?;
    let mut elements = [0.0; 6];
    for (i, e) in elements.iter_mut().enumerate() {
        *e = f(next("element")?, &format!("element {i}"))?;
    }
    let layout_present: u32 = next("layout")?
        .parse()
        .map_err(|_| "input_cov_seed: bad layout".to_string())?;
    let width: u32 = next("width")?
        .parse()
        .map_err(|_| "input_cov_seed: bad width".to_string())?;
    let srp = next("srp")?;
    let srp_amrat = if srp == "-" {
        None
    } else {
        Some(f(srp, "AMRAT")?)
    };
    let tri: Vec<f64> = next("triangle")?
        .split(',')
        .map(|t| f(t, "triangle entry"))
        .collect::<Result<_, _>>()?;
    let w = width as usize;
    if !(6..=20).contains(&w) || tri.len() != w * (w + 1) / 2 {
        return Err(format!(
            "input_cov_seed_triangle_length: width {width} needs {} entries, found {}",
            w * (w + 1) / 2,
            tri.len()
        ));
    }
    Ok(InputCovariance {
        orbit_id,
        epoch_mjd_tdb,
        elements,
        layout_present,
        width,
        tri,
        srp_amrat,
    })
}

/// The orbit a covariance-bearing row propagates, before the caller adds the
/// object's non-gravitational model: the seed's state at its own epoch, its
/// packed joint, and the solution's area-to-mass ratio when it has one. The one
/// constructor every Rust-wrapper channel (rust, cli) builds its orbit with.
///
/// Needs the `distribution` feature, like [`engine_state_and_joint`].
#[cfg(feature = "distribution")]
pub fn engine_orbit(seed: &InputCovariance) -> empyrean::Orbit {
    let (state, joint) = engine_state_and_joint(seed);
    let mut orbit = empyrean::Orbit::new(state).with_covariance(joint);
    if let Some(amrat) = seed.srp_amrat {
        orbit = orbit.with_srp(amrat, 1.0);
    }
    orbit
}

/// The `input_cov_source` of a seed, or `none` for an absent one.
pub fn source_of(seed: Option<&InputCovariance>) -> String {
    match seed {
        Some(s) => input_cov_source::sbdb(&s.orbit_id),
        None => input_cov_source::NONE.to_string(),
    }
}

/// The SBDB orbit id of every catalog object's record in the snapshot, by
/// object name: what an uncertainty row's `input_cov_source` must name.
/// An object whose record publishes no covariance has no entry (its
/// uncertainty rows are not run, so none exists to check).
pub fn snapshot_orbit_ids(
    sbdb_cache_dir: &Path,
) -> Result<std::collections::HashMap<String, String>, String> {
    let mut ids = std::collections::HashMap::new();
    for o in crate::catalog::all_objects() {
        if let Some(seed) =
            load(o.sbdb_query, sbdb_cache_dir).map_err(|e| format!("{}: {e}", o.name))?
        {
            ids.insert(o.name.to_string(), seed.orbit_id);
        }
    }
    Ok(ids)
}

/// Whether a row is an uncertainty row the input-covariance gate judges: a
/// propagation or ephemeris row under any method but `none`. (OD rows start
/// from observations, and a `none` row attaches nothing.)
fn is_gated_uncertainty_row(r: &crate::schema::ValidationResult) -> bool {
    use crate::schema::{test_types, uncertainty_modes};
    (r.test_type == test_types::PROPAGATION || r.test_type == test_types::EPHEMERIS)
        && r.propagation_uncertainty
            .as_deref()
            .and_then(uncertainty_modes::method_of)
            .is_some_and(method_carries_covariance)
}

/// The rows the input-covariance gate fails, each named: every propagation and
/// ephemeris row that runs an uncertainty method must carry
/// `input_cov_source = sbdb:<orbit_id>`, the orbit id being the pinned
/// snapshot's for that object (when `expected` is given), and its seed must be
/// present. A missing source, `none`, or anything else (a synthetic or
/// placeholder label included) fails by name.
pub fn input_cov_failures(
    rows: &[crate::schema::ValidationResult],
    expected: Option<&std::collections::HashMap<String, String>>,
) -> Vec<String> {
    let mut out = Vec::new();
    for r in rows.iter().filter(|r| is_gated_uncertainty_row(r)) {
        let name = format!(
            "{}: {} / {} / {} dt={}{}",
            r.channel,
            r.object,
            r.test_type,
            r.propagation_uncertainty.as_deref().unwrap_or("?"),
            r.dt_days,
            r.observer
                .as_deref()
                .map(|o| format!(" / {o}"))
                .unwrap_or_default(),
        );
        let why = match r.input_cov_source.as_deref() {
            None => Some("input_cov_source is missing".to_string()),
            Some(src) => match input_cov_source::sbdb_orbit_id(src) {
                None => Some(format!(
                    "input_cov_source `{src}` is not `sbdb:<orbit_id>` (an uncertainty row \
                     starts from the object's own SBDB covariance, never anything else)"
                )),
                Some(id) => match expected.map(|e| e.get(&r.object)) {
                    Some(Some(want)) if want != id => Some(format!(
                        "input_cov_source `{src}` names orbit {id}, the pinned snapshot's \
                         record for this object is orbit {want}"
                    )),
                    Some(None) => Some(format!(
                        "input_cov_source `{src}`, but the pinned snapshot's record for this \
                         object publishes no covariance"
                    )),
                    _ => match &r.input_cov {
                        None => Some(format!("input_cov_source `{src}` carries no seed")),
                        Some(c) if c.orbit_id != id => Some(format!(
                            "the seed is orbit {} but input_cov_source names {id}",
                            c.orbit_id
                        )),
                        Some(_) => None,
                    },
                },
            },
        };
        if let Some(why) = why {
            out.push(format!("{name}: {why}"));
        }
    }
    out
}

/// Stamp a propagation or ephemeris row with its input covariance: the seed
/// and its source on a row that runs an uncertainty method, the source `none`
/// (and no seed) on a `none` row. A method row of an object with no seed is
/// stamped `none` here but is never run: the callers drop it with
/// [`input_cov_source::NOT_RUN_NO_COVARIANCE`].
pub fn stamp(
    row: &mut crate::schema::ValidationResult,
    method: &str,
    seed: Option<&InputCovariance>,
) {
    if method_carries_covariance(method) {
        row.input_cov_source = Some(source_of(seed));
        row.input_cov = seed.cloned();
    } else {
        row.input_cov_source = Some(input_cov_source::NONE.to_string());
        row.input_cov = None;
    }
}

/// Whether a plan / result method prefix runs an uncertainty method, that is
/// whether its rows carry an input covariance. Every method but `none`.
pub fn method_carries_covariance(method: &str) -> bool {
    method != crate::schema::uncertainty_modes::NONE
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/sbdb")
    }

    fn record(name: &str) -> Value {
        let p = snapshot_dir().join(cache_file_name(name));
        serde_json::from_str(
            &std::fs::read_to_string(&p)
                .unwrap_or_else(|e| panic!("{}: {e} (run `make fixtures`)", p.display())),
        )
        .unwrap()
    }

    /// The independent reading of the snapshot's matrix: the state block and
    /// the non-gravitational axes in the order the engine's joint uses, built
    /// straight from SBDB's `labels` / `data`, never through the engine.
    fn expected_joint(rec: &Value, present: u32, width: usize) -> Vec<f64> {
        let cov = &rec["response"]["orbit"]["covariance"];
        let labels: Vec<&str> = cov["labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l.as_str().unwrap())
            .collect();
        let at = |a: &str, b: &str| -> f64 {
            let (Some(i), Some(j)) = (
                labels.iter().position(|l| *l == a),
                labels.iter().position(|l| *l == b),
            ) else {
                return 0.0;
            };
            num(&cov["data"][i][j], "data").unwrap()
        };
        let mut axes: Vec<&str> = vec!["q", "e", "i", "node", "peri", "tp"];
        for (bit, name) in ["A1", "A2", "A3", "DT", "AMRAT"].iter().enumerate() {
            if present & (1 << bit) != 0 {
                axes.push(name);
            }
        }
        assert_eq!(axes.len(), width, "layout bits vs width");
        let mut tri = Vec::new();
        for r in 0..width {
            for c in 0..=r {
                tri.push(at(axes[r], axes[c]));
            }
        }
        tri
    }

    /// The seed of every catalog object is the snapshot's own matrix (all 50
    /// publish one), paired with a state of the covariance's own epoch, under
    /// a source that names the record's orbit id.
    #[test]
    fn seed_equals_the_snapshots_sbdb_covariance_for_every_object() {
        let dir = snapshot_dir();
        let mut n = 0;
        let mut failures: Vec<String> = Vec::new();
        for o in crate::catalog::all_objects() {
            let rec = record(o.sbdb_query);
            let seed = load(o.sbdb_query, &dir)
                .unwrap_or_else(|e| panic!("{}: {e}", o.name))
                .unwrap_or_else(|| panic!("{}: the snapshot publishes a covariance", o.name));
            let orbit = &rec["response"]["orbit"];
            assert_eq!(
                source_of(Some(&seed)),
                format!("sbdb:{}", orbit["orbit_id"].as_str().unwrap()),
                "{}",
                o.name
            );
            let cov_epoch = num(&orbit["covariance"]["epoch"], "epoch").unwrap() - JD_MINUS_MJD;
            assert!((seed.epoch_mjd_tdb - cov_epoch).abs() < 1e-9, "{}", o.name);
            let want = expected_joint(&rec, seed.layout_present, seed.width as usize);
            assert_eq!(seed.tri.len(), want.len(), "{}", o.name);
            let mut bad: Vec<String> = Vec::new();
            for (k, (a, b)) in seed.tri.iter().zip(&want).enumerate() {
                let scale = a.abs().max(b.abs()).max(1e-300);
                if (a - b).abs() > 1e-12 * scale {
                    bad.push(format!("entry {k}: seed {a:e} vs snapshot {b:e}"));
                }
            }
            if !bad.is_empty() {
                failures.push(format!("{}: {}", o.name, bad.join("; ")));
            }
            n += 1;
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
        assert_eq!(n, crate::catalog::all_objects().len());
    }

    /// The engine's own SBDB reader agrees with the seed on the axis layout and
    /// on every entry it keeps; where it differs, it is a zero in the engine
    /// (its block-diagonal convention drops the state-to-DT and state-to-AMRAT
    /// terms) against SBDB's published value in the seed.
    #[cfg(feature = "distribution")]
    #[test]
    fn engine_reader_agrees_except_for_the_cross_terms_it_drops() {
        let dir = snapshot_dir();
        let mut dropped_total = 0;
        for o in crate::catalog::all_objects() {
            let seed = load(o.sbdb_query, &dir).unwrap().unwrap();
            let batch = empyrean::query_sbdb(&[o.sbdb_query], Some(&dir)).unwrap();
            let engine = batch.orbits[0].covariance.as_ref().unwrap();
            assert_eq!(
                engine.layout.present, seed.layout_present,
                "{}: layout",
                o.name
            );
            assert_eq!(engine.width as u32, seed.width, "{}: width", o.name);
            // Row/column of each tri entry.
            let mut k = 0;
            for r in 0..seed.width as usize {
                for c in 0..=r {
                    let (a, b) = (seed.tri[k], engine.tri[k]);
                    if (a - b).abs() > 1e-12 * a.abs().max(b.abs()).max(1e-300) {
                        // Only an off-diagonal entry on the DT (axis 9 when
                        // A1..A3 are present) or AMRAT axis may differ, and the
                        // engine's side is exactly zero.
                        assert_ne!(r, c, "{}: a diagonal differs", o.name);
                        assert_eq!(b, 0.0, "{}: engine {b} vs seed {a}", o.name);
                        assert!(r >= 6, "{}: a state-block entry differs", o.name);
                        dropped_total += 1;
                    }
                    k += 1;
                }
            }
        }
        assert!(
            dropped_total > 0,
            "the engine drops some DT / AMRAT cross terms"
        );
    }

    fn gated_row(source: Option<&str>, seeded: bool) -> crate::schema::ValidationResult {
        let mut r = crate::schema::ValidationResult::empty();
        r.object = "Apophis".to_string();
        r.channel = "rust".to_string();
        r.test_type = "propagation".to_string();
        r.dt_days = 365.0;
        r.propagation_uncertainty = Some("first_order_detection_on".to_string());
        r.input_cov_source = source.map(str::to_string);
        if seeded {
            r.input_cov = load("Apophis", &snapshot_dir()).unwrap();
        }
        r
    }

    /// The input-covariance gate passes a row that names the snapshot's own
    /// orbit id with its seed, and fails, by name, a row whose source is
    /// missing, `none`, synthetic, another orbit's, or carries no seed. `none`
    /// rows and OD rows are not judged. Mutations (each turns a case red): stop
    /// checking the prefix (the synthetic case passes), stop comparing the id to
    /// the snapshot's, stop requiring the seed, judge `none` rows.
    #[test]
    fn the_gate_fails_a_row_with_a_missing_or_synthetic_source_by_name() {
        let expected = snapshot_orbit_ids(&snapshot_dir()).unwrap();
        assert_eq!(expected.get("Apophis").map(String::as_str), Some("220"));
        let good = gated_row(Some("sbdb:220"), true);
        assert!(input_cov_failures(std::slice::from_ref(&good), Some(&expected)).is_empty());

        let cases = [
            (gated_row(None, true), "input_cov_source is missing"),
            (gated_row(Some("none"), true), "is not `sbdb:<orbit_id>`"),
            (
                gated_row(Some("synthetic:1km-1mms"), true),
                "is not `sbdb:<orbit_id>`",
            ),
            (gated_row(Some("sbdb:"), true), "is not `sbdb:<orbit_id>`"),
            (
                gated_row(Some("sbdb:999"), true),
                "snapshot's record for this object is orbit 220",
            ),
            (gated_row(Some("sbdb:220"), false), "carries no seed"),
        ];
        for (row, why) in cases {
            let f = input_cov_failures(std::slice::from_ref(&row), Some(&expected));
            assert_eq!(f.len(), 1, "{why}: {f:?}");
            assert!(f[0].contains(why), "{f:?}");
            // The row is named.
            assert!(
                f[0].contains("Apophis") && f[0].contains("first_order_detection_on"),
                "{f:?}"
            );
        }
        // Not judged: a `none` row, and an OD row.
        let mut none = gated_row(None, false);
        none.propagation_uncertainty = Some("none_detection_on".to_string());
        let mut od = gated_row(None, false);
        od.test_type = "orbit_determination".to_string();
        assert!(input_cov_failures(&[none, od], Some(&expected)).is_empty());
        // Without the snapshot to compare to, the form and the seed are still required.
        assert_eq!(
            input_cov_failures(&[gated_row(Some("sbdb:999"), true)], None).len(),
            1
        );
    }

    /// The wire the daemon channels take a seed in carries it bit for bit.
    #[test]
    fn the_wire_round_trips_every_seed_bit_for_bit() {
        let dir = snapshot_dir();
        for o in crate::catalog::all_objects() {
            let seed = load(o.sbdb_query, &dir).unwrap().unwrap();
            let wire = to_wire(&seed);
            let back = from_wire(&mut wire.split_whitespace()).unwrap();
            assert_eq!(back, seed, "{}", o.name);
        }
        assert!(from_wire(&mut "".split_whitespace()).is_err());
    }

    /// The seed the python channel tests read (`runners/seed_golden/apophis.json`,
    /// the `input_cov` of an Apophis row) is the snapshot's own, so it cannot
    /// drift from what the rust channel writes. Regenerate with
    /// `UPDATE_SEED_GOLDEN=1 cargo test --lib seed::tests::the_golden`.
    #[test]
    fn the_golden_seed_the_channel_tests_read_is_the_snapshots() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("runners/seed_golden/apophis.json");
        let want =
            serde_json::to_value(load("Apophis", &snapshot_dir()).unwrap().unwrap()).unwrap();
        if std::env::var("UPDATE_SEED_GOLDEN").is_ok() {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, serde_json::to_string_pretty(&want).unwrap() + "\n").unwrap();
        }
        let got: Value = serde_json::from_str(
            &std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())),
        )
        .unwrap();
        assert_eq!(got, want, "regenerate with UPDATE_SEED_GOLDEN=1");
    }

    /// The state is the covariance block's own elements where SBDB lists them
    /// (Apophis: the orbit-epoch elements are a different, later solution
    /// state), and the orbit's elements where the two epochs are one.
    #[test]
    fn state_is_the_covariance_epochs_not_the_orbit_epochs() {
        let apophis = record("Apophis");
        let (id, epoch, el) = solution_pair(&apophis).unwrap().unwrap();
        assert_eq!(id, "220");
        assert!(
            (epoch - 59215.0).abs() < 1e-9,
            "covariance epoch, not 61200"
        );
        let cov_elements = &apophis["response"]["orbit"]["covariance"]["elements"];
        assert_eq!(el, cometary_from(cov_elements, "t").unwrap());
        let orbit_elements = cometary_from(&apophis["response"]["orbit"]["elements"], "t").unwrap();
        assert_ne!(el, orbit_elements, "the two solutions' states differ");

        let bennu = record("Bennu");
        let (_, e2, el2) = solution_pair(&bennu).unwrap().unwrap();
        let orb = &bennu["response"]["orbit"];
        assert!((e2 - (num(&orb["epoch"], "e").unwrap() - JD_MINUS_MJD)).abs() < 1e-9);
        assert_eq!(el2, cometary_from(&orb["elements"], "t").unwrap());
    }

    /// An object without a published covariance has no seed: its uncertainty
    /// rows are not run, never run with something else.
    #[test]
    fn a_record_without_a_covariance_yields_no_seed() {
        let mut rec = record("Duende");
        rec["response"]["orbit"]["covariance"] = serde_json::json!(null);
        assert_eq!(solution_pair(&rec).unwrap(), None);
        let mut empty = record("Duende");
        empty["response"]["orbit"]["covariance"]["data"] = serde_json::json!([]);
        assert_eq!(solution_pair(&empty).unwrap(), None);
        assert_eq!(source_of(None), "none");
    }

    /// A covariance at a different epoch than the elements, with no elements of
    /// its own to pair, is refused rather than paired by guesswork.
    #[test]
    fn an_unpairable_record_is_an_error() {
        let mut rec = record("Bennu");
        rec["response"]["orbit"]["covariance"]["epoch"] = serde_json::json!("2459000.5");
        let e = solution_pair(&rec).unwrap_err();
        assert!(e.contains("cannot be formed"), "{e}");
    }
}
