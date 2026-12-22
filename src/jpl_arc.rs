//! JPL's solution arc, and the observations cut to it.
//!
//! Every orbit-determination tool is handed the observations JPL's own solution used: the ADES
//! files cut to the first and last observation dates of the object's SBDB record (`first_obs`,
//! `last_obs`, both days), optical and radar, by one rule applied here and nowhere else. The
//! pinned files hold the object's whole history; without the cut the distance from JPL's orbit on
//! comets, interstellar objects and Didymos measures the arc mismatch for every tool (2P/Encke:
//! 19,429 d and 5,860 observations against JPL's 2,960 d and 2,045).
//!
//! The cut can only remove observations. Where the pinned file does not reach JPL's first or last
//! date (3I/ATLAS ends in 2026-04 while JPL's arc runs to 2026-10) the arc the tools fit is
//! shorter than JPL's, and the ledger says so by name ([`ArcRow::covers_jpl_arc`]): the comparison
//! is then against a different arc, never silently.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The observation floor: the first UTC day the registered Earth-orientation file serves.
///
/// Below it the engine does not use the file: epochs before the Earth-orientation mandate floor
/// (MJD 37696 TDB, 1962-02-01, a fortnight inside the historical kernel's own start) are served
/// by the analytic IAU 2006 fallback, and before 1960-01-01 empyrean 0.11.0 refuses the whole
/// object ("UTC is undefined", measured 2026-12-21 on Eros). A fit on the fallback is a fit of a
/// different Earth, so the floor is the day the FILE starts to serve, and it is read from the file
/// at plan time ([`obs_floor_day`]), never written down here. The inputs snapshot holds every
/// object's whole history; this floor is applied to every consumer of the observations alike
/// (the OD cut [`trim_dirs`], the window manifest, the walk and the synthetic fixtures, through
/// [`floor_psv`]), recorded on every row of the ledger and named once in the OD details.
///
/// `day` is `YYYY-MM-DD`. `kernel` is the file name it was read from, `kernel_start_mjd_tdb` the
/// file's own coverage start and `required_floor_mjd_tdb` the engine's mandate floor for the role.
#[derive(Debug, Clone, PartialEq)]
pub struct ObsFloor {
    pub day: String,
    pub kernel: String,
    pub kernel_start_mjd_tdb: f64,
    pub required_floor_mjd_tdb: f64,
}

/// The first whole UTC day on or after an epoch given as MJD TDB. TDB runs ahead of UTC by more
/// than half a minute in this era, so a UTC midnight on that MJD is already inside the coverage.
pub fn day_on_or_after_mjd(mjd: f64) -> Result<String, String> {
    if !mjd.is_finite() || !(0.0..=100_000.0).contains(&mjd) {
        return Err(format!("MJD {mjd} is not a plausible epoch"));
    }
    let day = mjd.ceil() as i64;
    let epoch = chrono::NaiveDate::from_ymd_opt(1858, 11, 17).expect("MJD 0");
    let d = epoch
        .checked_add_signed(chrono::Duration::days(day))
        .ok_or_else(|| format!("MJD {mjd} is out of range"))?;
    Ok(d.format("%Y-%m-%d").to_string())
}

/// The historical Earth-orientation file of a kernel directory: the one `earth_620120_*.bpc` file
/// at its top level. Zero or several is an error naming the directory.
#[cfg(feature = "distribution")]
fn historical_bpc(dir: &Path) -> Result<std::path::PathBuf, String> {
    let rd =
        std::fs::read_dir(dir).map_err(|e| format!("kernel directory {}: {e}", dir.display()))?;
    let mut found: Vec<std::path::PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("earth_620120_") && n.ends_with(".bpc"))
        })
        .collect();
    found.sort();
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => Err(format!(
            "the registered kernel set at {} holds no earth_620120_*.bpc (the historical \
             Earth-orientation file): the observation floor cannot be derived",
            dir.display()
        )),
        n => Err(format!(
            "the kernel directory {} holds {n} earth_620120_*.bpc files, expected one",
            dir.display()
        )),
    }
}

/// Derive the observation floor from the registered kernel set: read the historical
/// Earth-orientation file's coverage through the engine's own reader
/// (`empyrean::earth_orientation_kernel_coverage`), require the engine's verdict that the file
/// satisfies its role, and take the first UTC day at or after the engine's mandate floor.
/// `data_dir` of `None` resolves the directory the way the engine does (`EMPYREAN_DATA_DIR`).
/// A missing file, an unreadable one or a file that does not satisfy its role is an error.
#[cfg(feature = "distribution")]
pub fn obs_floor_day(data_dir: Option<&Path>) -> Result<ObsFloor, String> {
    let dir = match data_dir {
        Some(d) => d.to_path_buf(),
        None => empyrean::default_data_dir().map_err(|e| format!("kernel directory: {e}"))?,
    };
    let file = historical_bpc(&dir)?;
    let cov = empyrean::earth_orientation_kernel_coverage(
        &file,
        empyrean::EarthOrientationKernelRole::Historical,
    )
    .map_err(|e| format!("{}: {e}", file.display()))?;
    if !cov.satisfied {
        return Err(format!(
            "{} does not satisfy the historical Earth-orientation role (starts MJD {}, the engine \
             requires MJD {} or earlier)",
            file.display(),
            cov.start.mjd(),
            cov.required_floor.mjd()
        ));
    }
    let required = cov.required_floor.mjd();
    Ok(ObsFloor {
        day: day_on_or_after_mjd(required)?,
        kernel: file
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        kernel_start_mjd_tdb: cov.start.mjd(),
        required_floor_mjd_tdb: required,
    })
}

/// The last day any cut can hold: a bound no observation passes.
const NO_LAST_DAY: &str = "9999-12-31";

/// An ADES PSV text cut to the floor alone: every observation row of every table dated before
/// `floor` is dropped, nothing else moves. The one function every consumer of the whole history
/// (the window manifest, the walk, the synthetic fixtures) reads the observations through, so no
/// consumer sees past the floor.
pub fn floor_psv(text: &str, floor: &str) -> Result<Trimmed, String> {
    trim_psv(
        text,
        &JplArc {
            first: floor.to_string(),
            last: NO_LAST_DAY.to_string(),
        },
    )
}

/// Read a PSV file through [`floor_psv`].
pub fn read_floored_psv(path: &Path, floor: &str) -> Result<String, String> {
    let text =
        std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(floor_psv(&text, floor)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .text)
}

/// JPL's data arc for one object: the first and last observation DAY of its SBDB solution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JplArc {
    /// `YYYY-MM-DD`.
    pub first: String,
    /// `YYYY-MM-DD`.
    pub last: String,
}

/// The arc of a raw SBDB record (`response.orbit.first_obs`, `last_obs`).
pub fn jpl_arc_of(record: &Value) -> Result<JplArc, String> {
    let orbit = &record["response"]["orbit"];
    let day = |k: &str| -> Result<String, String> {
        let s = orbit[k]
            .as_str()
            .ok_or_else(|| format!("the SBDB record has no orbit.{k}"))?;
        let ok = s.len() == 10
            && s.as_bytes()[4] == b'-'
            && s.as_bytes()[7] == b'-'
            && s.bytes()
                .enumerate()
                .all(|(i, b)| i == 4 || i == 7 || b.is_ascii_digit());
        if ok {
            Ok(s.to_string())
        } else {
            Err(format!("orbit.{k} is {s:?}, not a YYYY-MM-DD day"))
        }
    };
    let arc = JplArc {
        first: day("first_obs")?,
        last: day("last_obs")?,
    };
    if arc.first > arc.last {
        return Err(format!(
            "JPL's arc is reversed: {} after {}",
            arc.first, arc.last
        ));
    }
    Ok(arc)
}

/// What the cut did to one PSV text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trimmed {
    pub text: String,
    /// Observation rows (every table) before and after.
    pub n_before: usize,
    pub n_after: usize,
    /// The first and last observation day the file held before the cut, `None` when it held none.
    pub span_before: Option<(String, String)>,
}

/// Cut an ADES PSV text to `arc`: comment lines, header rows and blank lines are kept; an
/// observation row of any table is kept when its `obsTime` day lies in `arc.first..=arc.last`.
/// A row whose time is missing is an error: an observation with no time has no place on an arc.
pub fn trim_psv(text: &str, arc: &JplArc) -> Result<Trimmed, String> {
    let mut out = String::with_capacity(text.len());
    let mut col: Option<usize> = None;
    let (mut n_before, mut n_after) = (0usize, 0usize);
    let mut span: Option<(String, String)> = None;
    for line in text.split_inclusive('\n') {
        let body = line.trim_end_matches(['\n', '\r']);
        if body.trim().is_empty() || body.starts_with('#') {
            out.push_str(line);
            continue;
        }
        let fields: Vec<&str> = body.split('|').map(str::trim).collect();
        if let Some(i) = fields.iter().position(|f| *f == "obsTime") {
            col = Some(i);
            out.push_str(line);
            continue;
        }
        let Some(i) = col else {
            return Err("an observation row precedes any header row naming obsTime".to_string());
        };
        let day = fields
            .get(i)
            .map(|f| f.get(..10).unwrap_or(f))
            .filter(|f| !f.is_empty())
            .ok_or_else(|| format!("an observation row has no obsTime: {body:?}"))?
            .to_string();
        n_before += 1;
        span = Some(match span {
            None => (day.clone(), day.clone()),
            Some((a, b)) => (a.min(day.clone()), b.max(day.clone())),
        });
        if day >= arc.first && day <= arc.last {
            n_after += 1;
            out.push_str(line);
        }
    }
    Ok(Trimmed {
        text: out,
        n_before,
        n_after,
        span_before: span,
    })
}

/// One object's line of the arc ledger (`results/od-arcs.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArcRow {
    pub object: String,
    /// `optical` (the OD fixture) or `radar` (the radar-augmented fixture).
    pub kind: String,
    pub jpl_first: String,
    pub jpl_last: String,
    pub pinned_first: Option<String>,
    pub pinned_last: Option<String>,
    pub n_before: usize,
    pub n_after: usize,
    /// The tools fit JPL's whole arc: the pinned observations reach both of JPL's end dates and
    /// the floor cut nothing from it. When false the tools fit a shorter arc than JPL's and the
    /// comparison must say so.
    pub covers_jpl_arc: bool,
    /// The observation floor in force ([`ObsFloor::day`]), recorded on every row.
    pub floor: String,
    /// Observations inside JPL's arc that the floor removed (every table).
    pub n_floored: usize,
}

/// The cut for a floor: JPL's arc with its first day moved up to `floor` when JPL's is earlier.
pub fn floored_arc(arc: &JplArc, floor: &str) -> JplArc {
    JplArc {
        first: arc.first.as_str().max(floor).to_string(),
        last: arc.last.clone(),
    }
}

/// The ledger row of one cut. `t` is the cut that was written (to the floored arc), `in_jpl_arc`
/// the same text cut to JPL's arc alone: the difference is what the floor removed.
pub fn ledger_row(
    object: &str,
    kind: &str,
    arc: &JplArc,
    t: &Trimmed,
    in_jpl_arc: &Trimmed,
    floor: &str,
) -> ArcRow {
    let (pf, pl) = match &t.span_before {
        Some((a, b)) => (Some(a.clone()), Some(b.clone())),
        None => (None, None),
    };
    let n_floored = in_jpl_arc.n_after - t.n_after;
    let reaches = matches!((&pf, &pl), (Some(a), Some(b)) if *a <= arc.first && *b >= arc.last);
    let covers = reaches && n_floored == 0;
    ArcRow {
        object: object.to_string(),
        kind: kind.to_string(),
        jpl_first: arc.first.clone(),
        jpl_last: arc.last.clone(),
        pinned_first: pf,
        pinned_last: pl,
        n_before: t.n_before,
        n_after: t.n_after,
        covers_jpl_arc: covers,
        floor: floor.to_string(),
        n_floored,
    }
}

/// Cut every catalog object's PSV in `psv_dir` (and `psv_radar_dir`, when it holds the file) to
/// its SBDB arc and write the cut files to `out_dir` / `out_radar_dir`, one file per input file.
/// An object with no PSV in a directory is skipped (not every object has a radar file); a PSV
/// whose object has no SBDB record in `sbdb_dir` is an error. Returns the ledger, one row per cut.
pub fn trim_dirs(
    psv_dir: &Path,
    out_dir: &Path,
    psv_radar_dir: &Path,
    out_radar_dir: &Path,
    sbdb_dir: &Path,
    floor: &str,
) -> Result<Vec<ArcRow>, String> {
    let mut ledger = Vec::new();
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    std::fs::create_dir_all(out_radar_dir)
        .map_err(|e| format!("{}: {e}", out_radar_dir.display()))?;
    for o in crate::catalog::all_objects() {
        let stem = format!("{}.psv", o.name.replace('/', "_"));
        let sbdb = sbdb_dir.join(crate::inputs::cache_file_name(o.sbdb_query));
        let mut arc: Option<JplArc> = None;
        for (kind, src, dst) in [
            ("optical", psv_dir, out_dir),
            ("radar", psv_radar_dir, out_radar_dir),
        ] {
            let p = src.join(&stem);
            if !p.is_file() {
                continue;
            }
            if arc.is_none() {
                let raw = std::fs::read_to_string(&sbdb)
                    .map_err(|e| format!("{}: read {}: {e}", o.name, sbdb.display()))?;
                let rec: Value = serde_json::from_str(&raw)
                    .map_err(|e| format!("{}: parse {}: {e}", o.name, sbdb.display()))?;
                arc = Some(jpl_arc_of(&rec).map_err(|e| format!("{}: {e}", o.name))?);
            }
            let a = arc.as_ref().expect("set above");
            let text = std::fs::read_to_string(&p)
                .map_err(|e| format!("{}: read {}: {e}", o.name, p.display()))?;
            let in_jpl_arc =
                trim_psv(&text, a).map_err(|e| format!("{}: {}: {e}", o.name, p.display()))?;
            let t = trim_psv(&text, &floored_arc(a, floor))
                .map_err(|e| format!("{}: {}: {e}", o.name, p.display()))?;
            std::fs::write(dst.join(&stem), &t.text)
                .map_err(|e| format!("{}: write: {e}", o.name))?;
            ledger.push(ledger_row(o.name, kind, a, &t, &in_jpl_arc, floor));
        }
    }
    Ok(ledger)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A floor for the logic tests below: the cut's behaviour does not depend on its value.
    const OBS_FLOOR_DAY: &str = "1960-01-01";

    const PSV: &str = "# version=2017\n permID|provID|obsTime|ra\n  1|a|1990-01-01T00:00:00.000Z|1.0\n  1|a|2000-06-15T12:00:00.000Z|2.0\n  1|a|2001-01-01T00:00:00.000Z|3.0\n  1|a|2010-01-01T00:00:00.000Z|4.0\n permID|trx|obsTime|delay\n  1|x|2000-07-01T00:00:00Z|5.0\n  1|x|2020-07-01T00:00:00Z|6.0\n";

    fn arc(a: &str, b: &str) -> JplArc {
        JplArc {
            first: a.into(),
            last: b.into(),
        }
    }

    /// The cut keeps the rows on JPL's days, ends included, in every table, and nothing else
    /// moves. Mutation: make either bound exclusive (`>`/`<`) and the end rows are lost.
    #[test]
    fn the_cut_is_inclusive_on_both_jpl_days_and_covers_every_table() {
        let t = trim_psv(PSV, &arc("2000-06-15", "2001-01-01")).unwrap();
        assert_eq!((t.n_before, t.n_after), (6, 3));
        assert!(t.text.contains("2000-06-15T12") && t.text.contains("2001-01-01T00"));
        assert!(t.text.contains("2000-07-01"));
        assert!(!t.text.contains("1990-01-01") && !t.text.contains("2010-01-01"));
        assert!(!t.text.contains("2020-07-01"));
        assert!(
            t.text
                .starts_with("# version=2017\n permID|provID|obsTime|ra\n")
        );
        assert_eq!(
            t.span_before,
            Some(("1990-01-01".into(), "2020-07-01".into()))
        );
    }

    /// An arc the file reaches is covered; an arc that outruns the file is named as not covered
    /// (3I/ATLAS). Mutation: always return `true` and the second assertion fails.
    #[test]
    fn a_file_that_stops_short_of_jpls_arc_is_named() {
        let a = arc("2000-01-01", "2005-01-01");
        let t = trim_psv(PSV, &a).unwrap();
        assert!(
            ledger_row("X", "optical", &a, &t, &t, OBS_FLOOR_DAY).covers_jpl_arc,
            "the file spans 1990 to 2020"
        );
        let long = arc("1980-01-01", "2030-01-01");
        let t = trim_psv(PSV, &long).unwrap();
        let row = ledger_row("X", "optical", &long, &t, &t, OBS_FLOOR_DAY);
        assert!(!row.covers_jpl_arc);
        assert_eq!((row.n_before, row.n_after), (6, 6));
    }

    /// The identical cut for every tool: the same text and arc give the same bytes.
    #[test]
    fn the_cut_is_deterministic() {
        let a = arc("2000-06-15", "2001-01-01");
        assert_eq!(trim_psv(PSV, &a).unwrap(), trim_psv(PSV, &a).unwrap());
    }

    /// The floor moves only the first bound, only forward, and the ledger counts what it removed
    /// and stops claiming JPL's arc is covered. Mutations: drop `max` (the floor is ignored) or
    /// take it for the last bound.
    #[test]
    fn the_floor_is_the_later_first_bound_and_is_counted_and_named() {
        let jpl = arc("1900-01-01", "1980-01-01");
        assert_eq!(
            floored_arc(&jpl, "1960-01-01"),
            arc("1960-01-01", "1980-01-01")
        );
        let late = arc("1970-01-01", "1980-01-01");
        assert_eq!(
            floored_arc(&late, "1960-01-01"),
            late,
            "a floor before JPL's first day moves nothing"
        );
        let text = "# version=2017\n permID|obsTime|ra\n 1|1900-01-01T00:00:00Z|1\n 1|1959-12-31T23:59:59Z|2\n 1|1960-01-01T00:00:00Z|3\n 1|1980-01-01T00:00:00Z|4\n";
        let in_jpl = trim_psv(text, &jpl).unwrap();
        let cut = trim_psv(text, &floored_arc(&jpl, "1960-01-01")).unwrap();
        assert_eq!((in_jpl.n_after, cut.n_after), (4, 2));
        assert!(!cut.text.contains("1959-12-31") && cut.text.contains("1960-01-01T00"));
        let row = ledger_row("X", "optical", &jpl, &cut, &in_jpl, "1960-01-01");
        assert_eq!((row.n_floored, row.floor.as_str()), (2, "1960-01-01"));
        assert!(
            !row.covers_jpl_arc,
            "the file reaches JPL's first day but the floor cut the fit short of it"
        );
        let in_late = trim_psv(text, &late).unwrap();
        let unfloored = ledger_row("X", "optical", &late, &in_late, &in_late, "1960-01-01");
        assert_eq!(unfloored.n_floored, 0);
        assert!(
            unfloored.covers_jpl_arc,
            "the floor cut nothing and the file spans JPL's arc"
        );
    }

    /// The floor day is the first UTC day at or after the engine's mandate floor epoch.
    /// Mutation: round down (`floor`) and a fractional epoch gives the day before.
    #[test]
    fn the_floor_day_is_the_first_whole_day_at_or_after_the_epoch() {
        assert_eq!(day_on_or_after_mjd(37696.0).unwrap(), "1962-02-01");
        assert_eq!(day_on_or_after_mjd(37696.25).unwrap(), "1962-02-02");
        assert_eq!(day_on_or_after_mjd(37684.0).unwrap(), "1962-01-20");
        assert!(day_on_or_after_mjd(f64::NAN).is_err());
    }

    /// The history consumers' one function: rows before the floor go, rows on and after stay, in
    /// every table, and headers and comments are untouched. Mutation: make the bound exclusive
    /// (`>`) and the floor-day row is lost; drop the call in a consumer and its test below fails.
    #[test]
    fn floor_psv_drops_only_the_rows_before_the_floor() {
        let text = "# version=2017\n permID|obsTime|ra\n 1|1900-01-01T00:00:00Z|1\n 1|1962-01-31T23:59:59Z|2\n 1|1962-02-01T00:00:00Z|3\n 1|2020-01-01T00:00:00Z|4\n permID|trx|obsTime|delay\n 1|x|1955-07-01T00:00:00Z|5\n 1|x|1970-07-01T00:00:00Z|6\n";
        let t = floor_psv(text, "1962-02-01").unwrap();
        assert_eq!((t.n_before, t.n_after), (6, 3));
        assert!(
            !t.text.contains("1900-01-01")
                && !t.text.contains("1962-01-31")
                && !t.text.contains("1955-07-01")
        );
        assert!(
            t.text.contains("1962-02-01T00")
                && t.text.contains("2020-01-01")
                && t.text.contains("1970-07-01")
        );
        assert!(t.text.starts_with("# version=2017\n permID|obsTime|ra\n"));
    }

    /// A kernel directory without the historical file is refused by name; there is no default.
    #[cfg(feature = "distribution")]
    #[test]
    fn a_kernel_set_without_the_historical_file_has_no_floor() {
        let dir = tempfile::tempdir().unwrap();
        let err = obs_floor_day(Some(dir.path())).unwrap_err();
        assert!(err.contains("earth_620120_*.bpc"), "{err}");
        std::fs::write(dir.path().join("earth_620120_a.bpc"), b"x").unwrap();
        std::fs::write(dir.path().join("earth_620120_b.bpc"), b"x").unwrap();
        let err = obs_floor_day(Some(dir.path())).unwrap_err();
        assert!(err.contains("expected one"), "{err}");
    }

    /// The floor derived from the REGISTERED kernel set (EMPYREAN_DATA_DIR, fails loudly when it
    /// is unset or short): 1962-02-01, the engine's mandate floor MJD 37696, a fortnight inside
    /// the file's own start (MJD 37684). Never skipped.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn the_floor_is_derived_from_the_registered_earth_orientation_file() {
        let f = obs_floor_day(None).expect("the registered kernel set must hold the file");
        assert_eq!(f.day, "1962-02-01", "{f:?}");
        assert!(f.kernel.starts_with("earth_620120_"), "{f:?}");
        assert_eq!(f.required_floor_mjd_tdb, 37696.0);
        assert!(f.kernel_start_mjd_tdb <= f.required_floor_mjd_tdb, "{f:?}");
    }

    #[test]
    fn a_row_without_a_time_or_before_any_header_is_refused() {
        let a = arc("2000-01-01", "2001-01-01");
        assert!(trim_psv(" permID|obsTime|ra\n  1||2.0\n", &a).is_err());
        assert!(trim_psv("  1|2000-01-01|2.0\n", &a).is_err());
    }

    #[test]
    fn the_arc_is_read_from_the_sbdb_record() {
        let rec = serde_json::json!({"response": {"orbit": {"first_obs": "2008-05-05", "last_obs": "2025-04-28"}}});
        assert_eq!(jpl_arc_of(&rec).unwrap(), arc("2008-05-05", "2025-04-28"));
        let bad = serde_json::json!({"response": {"orbit": {"first_obs": "2008-05", "last_obs": "2025-04-28"}}});
        assert!(jpl_arc_of(&bad).is_err());
        assert!(jpl_arc_of(&serde_json::json!({"response": {"orbit": {}}})).is_err());
    }
}
