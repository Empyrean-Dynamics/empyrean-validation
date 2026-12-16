//! The suite's own reader for the sealed Horizons references.
//!
//! Validation contract rule 4: a reference must be independent of the code under test. The
//! references are minted by the suite's own client (`scripts/horizons_mint.py`) and sealed in the
//! pinned inputs snapshot. This module reads them back, and it is the only place the harness and
//! the rust runner read a Horizons reference: nothing here calls an empyrean query or parse
//! function. (The engine's Horizons client expects its own convention for observer tables, a TDB
//! value sent labelled TT, bead empyrean-uod9g, so it cannot read a correctly minted table.)
//!
//! One thing comes from the engine, correctly under contract rule 2: the time conversion. The
//! observer tables are requested at the TT instant of each TDB epoch, and that instant is
//! [`Engine::mjd_tt_of_tdb`] (the engine's `tdb_minus_tt_seconds`), like the rest of the harness.
//!
//! # What an entry is
//!
//! A snapshot file `horizons/<sanitized key>.json` holds `{key, response: {result, signature}}`.
//! The keys are the mint's: vectors `<command>|<MJD TDB, 8 decimals>`, observer tables
//! `<command>|<observer>|<JD TDB, 10 decimals>` (see [`crate::inputs`]). Each holds one epoch.
//!
//! # What is checked
//!
//! * **Vectors**: the header names `Reference frame : ICRF`, the Solar System Barycenter as centre,
//!   `JDTDB`, `Output units : AU-D`, output format 2. The table has one epoch and its state.
//! * **Observer tables**: the header names `JDTT`, the astrometric `R.A.___(ICRF)` and
//!   `DEC____(ICRF)` columns (the wide, extra-precision spelling), `Time format : JD`, RA in
//!   degrees, comma-separated values, an Earth centre. The columns `delta` (au) and
//!   `1-way_down_LT` (minutes) are read and cross-checked against each other (light time is
//!   `delta / c`).
//! * **Epochs**: the printed epoch equals the instant requested, within half the printed step
//!   (the printed Julian date has nine decimals). A vector's instant is the key's TDB epoch; an
//!   observer table's is its TT instant. A printed JDTT that equals the TDB value instead is the
//!   old convention and is refused as an epoch scale mismatch.
//!
//! Anything else is refused by name: file, key, field, what was expected and what was found. A file
//! that is absent is [`RefError::Missing`], which the callers report as a gap in the pinned inputs.

use std::path::{Path, PathBuf};

use crate::adapter::Engine;
use crate::inputs::{InputProduct, cache_file_name, jd_key_string, missing_input, vectors_key};

/// Julian date minus modified Julian date.
const MJD_TO_JD: f64 = 2_400_000.5;
/// Units of an epoch comparison: 1e-10 day (8.64 us), the mint's key resolution.
const UNIT_DAYS: f64 = 1.0e-10;
/// The JD-MJD offset in epoch units.
const MJD_OFFSET_UNITS: i128 = 24_000_005_000_000_000;
/// Half of the printed step: Horizons prints a Julian date to nine decimals (1e-9 d), so a printed
/// epoch is within 5e-10 d (43.2 us) of the instant requested.
const HALF_PRINTED_STEP_UNITS: f64 = 5.0;
/// The mint sends a TT Julian date to ten decimals: the instant it asks for is within 5e-11 d of
/// the engine's TT instant, which adds to the printed half step for an observer table.
const SENT_ROUNDING_UNITS: f64 = 0.5;
/// Kilometres per au (IAU 2012, the value the table header's unit line states).
const AU_KM: f64 = 149_597_870.7;
/// Speed of light in km/s (exact).
const C_KM_S: f64 = 299_792.458;
/// The relative agreement required between the table's light time and its range over c. Both are
/// printed by Horizons from the same quantity; this checks the unit (minutes), not the physics.
const LIGHT_TIME_RELATIVE_TOLERANCE: f64 = 1.0e-5;

/// A vector reference: the barycentric ICRF state in au and au/day.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VectorRef {
    pub pos_au: [f64; 3],
    pub vel_au_d: [f64; 3],
}

/// An observer-table reference: the astrometric position of the target from the observing site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObserverRef {
    /// Astrometric right ascension (ICRF), degrees.
    pub ra_deg: f64,
    /// Astrometric declination (ICRF), degrees.
    pub dec_deg: f64,
    /// Apparent range from the observer, au.
    pub rho_au: f64,
    /// One-way light time, days.
    pub light_time_days: f64,
    /// Printed JDTT minus the engine's TT instant of the TDB epoch, in microseconds. Within
    /// half a printed step by construction; kept so a test can state the margin.
    pub epoch_offset_us: f64,
}

/// A reference that cannot be read.
#[derive(Debug, Clone, PartialEq)]
pub enum RefError {
    /// The snapshot holds no file for the key.
    Missing {
        file: PathBuf,
        key: String,
        dir: PathBuf,
        cause: String,
    },
    /// The file is there and is not the reference asked for.
    Refused {
        file: String,
        key: String,
        field: &'static str,
        expected: String,
        found: String,
    },
}

impl std::fmt::Display for RefError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RefError::Missing {
                file, key, cause, ..
            } => write!(f, "{}: key `{key}`: {cause}", file.display()),
            RefError::Refused {
                file,
                key,
                field,
                expected,
                found,
            } => write!(
                f,
                "Horizons reference refused: file {file}, key `{key}`, field `{field}`: \
                 expected {expected}; found {found}"
            ),
        }
    }
}

impl std::error::Error for RefError {}

impl RefError {
    /// The error a plan or run raises for an object: a missing file is a gap in the pinned inputs
    /// ([`missing_input`]), a refused one carries its own full account.
    pub fn for_object(self, object: &str, product: InputProduct) -> String {
        match self {
            RefError::Missing {
                key, dir, cause, ..
            } => missing_input(object, product, &key, &dir, &cause),
            refused @ RefError::Refused { .. } => format!("{object}: {refused}"),
        }
    }
}

fn refuse(
    file: &str,
    key: &str,
    field: &'static str,
    expected: impl Into<String>,
    found: impl Into<String>,
) -> RefError {
    RefError::Refused {
        file: file.to_string(),
        key: key.to_string(),
        field,
        expected: expected.into(),
        found: found.into(),
    }
}

/// The vector reference for `command` at `mjd_tdb` from the snapshot's `horizons/` directory.
pub fn read_vectors(dir: &Path, command: &str, mjd_tdb: f64) -> Result<VectorRef, RefError> {
    let key = vectors_key(command, mjd_tdb);
    let (file, entry) = open_entry(dir, &key)?;
    parse_vectors(&file, &key, &entry, &jd_key_string(mjd_tdb))
}

/// The observer-table reference for `command` seen from `observer` at `mjd_tdb`. The table was
/// requested at the TT instant of the TDB epoch, which is `engine.mjd_tt_of_tdb(mjd_tdb)`.
pub fn read_observer(
    engine: &dyn Engine,
    dir: &Path,
    command: &str,
    observer: &str,
    mjd_tdb: f64,
) -> Result<ObserverRef, RefError> {
    let key = ephemeris_key_of_snapshot(command, observer, mjd_tdb);
    let (file, entry) = open_entry(dir, &key)?;
    let mjd_tt = engine.mjd_tt_of_tdb(mjd_tdb).map_err(|e| {
        refuse(
            &file,
            &key,
            "TT instant",
            "the engine's TT of the TDB epoch",
            e,
        )
    })?;
    parse_observer(&file, &key, &entry, mjd_tdb, mjd_tt)
}

/// The observer key as the mint writes it: `<command>|<observer>|<JD TDB, 10 decimals>`. (The
/// harness's own [`ephemeris_key`] names the request for a re-mint; this is the stored key.)
fn ephemeris_key_of_snapshot(command: &str, observer: &str, mjd_tdb: f64) -> String {
    format!("{command}|{observer}|{}", jd_key_string(mjd_tdb))
}

/// Read and unwrap the entry file for `key`: `(file name, response result text)`.
fn open_entry(dir: &Path, key: &str) -> Result<(String, String), RefError> {
    let name = cache_file_name(key);
    let path = dir.join(&name);
    let text = std::fs::read_to_string(&path).map_err(|e| RefError::Missing {
        file: path.clone(),
        key: key.to_string(),
        dir: dir.to_path_buf(),
        cause: format!("cannot read the snapshot file: {e}"),
    })?;
    let doc: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
        refuse(
            &name,
            key,
            "file",
            "a JSON entry {key, response: {result, signature}}",
            format!("not JSON: {e}"),
        )
    })?;
    let stored = doc.get("key").and_then(|k| k.as_str());
    if stored != Some(key) {
        return Err(refuse(
            &name,
            key,
            "key",
            format!("`{key}`"),
            match stored {
                Some(s) => format!("`{s}`"),
                None => "no string `key`".to_string(),
            },
        ));
    }
    let result = doc
        .get("response")
        .and_then(|r| r.get("result"))
        .and_then(|r| r.as_str())
        .ok_or_else(|| {
            refuse(
                &name,
                key,
                "response.result",
                "a string",
                "no `response.result` string",
            )
        })?;
    Ok((name, result.to_string()))
}

// ── text parsing ───────────────────────────────────────────────────────────────────────────

/// The response text before `$$SOE`, and the table lines between `$$SOE` and `$$EOE`.
fn split_table<'a>(
    file: &str,
    key: &str,
    result: &'a str,
) -> Result<(&'a str, Vec<&'a str>), RefError> {
    let Some((head, rest)) = result.split_once("$$SOE") else {
        return Err(refuse(
            file,
            key,
            "table",
            "a `$$SOE` ... `$$EOE` table",
            format!("no `$$SOE`: {}", excerpt(result)),
        ));
    };
    let Some((body, _)) = rest.split_once("$$EOE") else {
        return Err(refuse(
            file,
            key,
            "table",
            "a `$$SOE` ... `$$EOE` table",
            "no `$$EOE`",
        ));
    };
    let lines = body
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    Ok((head, lines))
}

fn excerpt(s: &str) -> String {
    let flat: String = s
        .chars()
        .take(160)
        .map(|c| if c == '\n' { ' ' } else { c })
        .collect();
    format!("{flat:?}")
}

/// The value of a header line `<label> : <value>` (or `<label>: <value>`), trimmed, for the first
/// line whose text before the colon, trimmed, is `label`.
fn header_value<'a>(head: &'a str, label: &str) -> Option<&'a str> {
    head.lines().find_map(|l| {
        let (name, value) = l.split_once(':')?;
        (name.trim() == label).then(|| value.trim())
    })
}

fn need_value(
    file: &str,
    key: &str,
    head: &str,
    label: &'static str,
    accepts: impl Fn(&str) -> bool,
    expected: &str,
) -> Result<(), RefError> {
    match header_value(head, label) {
        Some(v) if accepts(v) => Ok(()),
        Some(v) => Err(refuse(file, key, label, expected, format!("`{v}`"))),
        None => Err(refuse(file, key, label, expected, "no such header line")),
    }
}

/// A Julian date printed as `<int>.<frac>` in units of 1e-10 day, exact. `None` unless it is a
/// plain decimal with at most ten decimals.
fn jd_units(s: &str) -> Option<i128> {
    let (int, frac) = s.split_once('.')?;
    if int.is_empty() || frac.is_empty() || frac.len() > 10 {
        return None;
    }
    if !int.bytes().all(|b| b.is_ascii_digit()) || !frac.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let int: i128 = int.parse().ok()?;
    let frac: i128 = format!("{frac:0<10}").parse().ok()?;
    Some(int * 10_000_000_000 + frac)
}

/// Parse a vector table's text into a reference at `sent_jd` (the exact Julian date string of the
/// key's TDB epoch). Public for the tests that feed it recorded responses.
pub fn parse_vectors(
    file: &str,
    key: &str,
    result: &str,
    sent_jd: &str,
) -> Result<VectorRef, RefError> {
    let (head, lines) = split_table(file, key, result)?;
    need_value(
        file,
        key,
        head,
        "Reference frame",
        |v| v == "ICRF",
        "`ICRF`",
    )?;
    need_value(
        file,
        key,
        head,
        "Center body name",
        |v| v.starts_with("Solar System Barycenter"),
        "`Solar System Barycenter`",
    )?;
    need_value(
        file,
        key,
        head,
        "Output units",
        |v| v == "AU-D",
        "`AU-D` (au and au/day)",
    )?;
    need_value(
        file,
        key,
        head,
        "Output format",
        |v| v.starts_with('2'),
        "`2 (position and velocity)`",
    )?;
    if !head.lines().any(|l| l.trim() == "JDTDB") {
        return Err(refuse(
            file,
            key,
            "time scale",
            "a `JDTDB` column label",
            "no `JDTDB` line",
        ));
    }
    if lines.len() != 3 {
        return Err(refuse(
            file,
            key,
            "table rows",
            "one epoch line and two state lines (3 lines)",
            format!("{} lines", lines.len()),
        ));
    }
    // The epoch line: `<JD> = A.D. <calendar> TDB`.
    let printed = lines[0].split_whitespace().next().unwrap_or("");
    check_epoch_tdb(file, key, printed, sent_jd)?;
    if !lines[0].trim_end().ends_with("TDB") {
        return Err(refuse(
            file,
            key,
            "time scale",
            "an epoch line labelled TDB",
            format!("`{}`", lines[0]),
        ));
    }
    let pos = labelled3(file, key, lines[1], ["X", "Y", "Z"])?;
    let vel = labelled3(file, key, lines[2], ["VX", "VY", "VZ"])?;
    Ok(VectorRef {
        pos_au: pos,
        vel_au_d: vel,
    })
}

/// `X = 1.0 Y = 2.0 Z = 3.0` (any spacing around `=`) as the three values, by label.
fn labelled3(file: &str, key: &str, line: &str, labels: [&str; 3]) -> Result<[f64; 3], RefError> {
    let spaced = line.replace('=', " = ");
    let toks: Vec<&str> = spaced.split_whitespace().collect();
    let mut out = [0.0; 3];
    for (i, label) in labels.iter().enumerate() {
        let found = toks
            .windows(3)
            .find(|w| w[0] == *label && w[1] == "=")
            .and_then(|w| w[2].parse::<f64>().ok())
            .filter(|v| v.is_finite());
        out[i] = found.ok_or_else(|| {
            refuse(
                file,
                key,
                "state",
                format!("`{label} = <number>` in `{line}`"),
                "no such finite value",
            )
        })?;
    }
    Ok(out)
}

fn check_epoch_tdb(file: &str, key: &str, printed: &str, sent_jd: &str) -> Result<(), RefError> {
    let want = jd_units(sent_jd).expect("the key's own Julian date string parses");
    let Some(got) = jd_units(printed) else {
        return Err(refuse(
            file,
            key,
            "epoch",
            format!("a JDTDB printed to at most ten decimals near {sent_jd}"),
            format!("`{printed}`"),
        ));
    };
    let off = (got - want) as f64;
    if off.abs() > HALF_PRINTED_STEP_UNITS {
        return Err(refuse(
            file,
            key,
            "epoch",
            format!("JDTDB {sent_jd} within half the printed step (43.2 us)"),
            format!("JDTDB {printed} ({:+.1} us)", off * UNIT_DAYS * 86_400.0e6),
        ));
    }
    Ok(())
}

/// Parse an observer table's text into a reference at the TT instant `mjd_tt` of the TDB epoch
/// `mjd_tdb`. Public for the tests that feed it recorded responses.
pub fn parse_observer(
    file: &str,
    key: &str,
    result: &str,
    mjd_tdb: f64,
    mjd_tt: f64,
) -> Result<ObserverRef, RefError> {
    let (head, lines) = split_table(file, key, result)?;
    need_value(file, key, head, "Time format", |v| v == "JD", "`JD`")?;
    need_value(file, key, head, "RA format", |v| v == "DEG", "`DEG`")?;
    need_value(
        file,
        key,
        head,
        "Table format",
        |v| v.starts_with("Comma Separated"),
        "`Comma Separated Values`",
    )?;
    need_value(
        file,
        key,
        head,
        "Center body name",
        |v| v.starts_with("Earth (399)"),
        "`Earth (399)`",
    )?;

    // The column header line: the one that carries the time-scale label.
    let header = head
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with("Date_") && l.contains(','))
        .ok_or_else(|| {
            refuse(
                file,
                key,
                "columns",
                "a column header line starting `Date_...JDTT`",
                "no such line",
            )
        })?;
    let cols: Vec<&str> = header.split(',').map(str::trim).collect();
    if !cols[0].ends_with("JDTT") {
        return Err(refuse(
            file,
            key,
            "time scale",
            "a `JDTT` first column (Julian date, TT)",
            format!("`{}`", cols[0]),
        ));
    }
    let col = |name: &'static str, why: &str| -> Result<usize, RefError> {
        cols.iter().position(|c| *c == name).ok_or_else(|| {
            refuse(
                file,
                key,
                "columns",
                format!("a `{name}` column ({why})"),
                format!("columns {cols:?}"),
            )
        })
    };
    let c_ra = col("R.A.___(ICRF)", "astrometric RA, extra precision")?;
    let c_dec = col("DEC____(ICRF)", "astrometric Dec, extra precision")?;
    let c_delta = col("delta", "range, au")?;
    let c_lt = col("1-way_down_LT", "light time, minutes")?;

    if lines.len() != 1 {
        return Err(refuse(
            file,
            key,
            "table rows",
            "exactly one epoch row",
            format!("{} rows", lines.len()),
        ));
    }
    let fields: Vec<&str> = lines[0].split(',').map(str::trim).collect();
    if fields.len() != cols.len() {
        return Err(refuse(
            file,
            key,
            "table rows",
            format!("{} comma-separated fields, as the header has", cols.len()),
            format!("{} fields in `{}`", fields.len(), lines[0]),
        ));
    }

    // Epoch: JDTT within half the printed step of the TT instant of the TDB epoch.
    let printed = fields[0];
    let got = jd_units(printed).ok_or_else(|| {
        refuse(
            file,
            key,
            "epoch",
            "a JDTT printed to at most ten decimals",
            format!("`{printed}`"),
        )
    })?;
    let got_mjd_units = (got - MJD_OFFSET_UNITS) as f64;
    let tt_units = mjd_tt / UNIT_DAYS;
    let tdb_units = mjd_tdb / UNIT_DAYS;
    let tol = HALF_PRINTED_STEP_UNITS + SENT_ROUNDING_UNITS;
    let off_tt = got_mjd_units - tt_units;
    if off_tt.abs() > tol {
        let off_tdb = got_mjd_units - tdb_units;
        let found = if off_tdb.abs() <= tol {
            format!(
                "JDTT {printed}: epoch scale mismatch: printed JDTT equals the TDB value \
                 (JD {}), not the TT instant of the TDB epoch ({:+.1} us from it); the table \
                 was minted with a TDB value labelled TT",
                jd_key_string(mjd_tdb),
                off_tt * UNIT_DAYS * 86_400.0e6
            )
        } else {
            format!(
                "JDTT {printed} ({:+.1} us from it)",
                off_tt * UNIT_DAYS * 86_400.0e6
            )
        };
        return Err(refuse(
            file,
            key,
            "epoch",
            format!(
                "JDTT {:.10} (the TT instant of the TDB epoch) within half the printed step \
                 (43.2 us)",
                mjd_tt + MJD_TO_JD
            ),
            found,
        ));
    }

    let num = |idx: usize, field: &'static str| -> Result<f64, RefError> {
        fields[idx]
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| {
                refuse(
                    file,
                    key,
                    field,
                    "a finite number",
                    format!("`{}`", fields[idx]),
                )
            })
    };
    // Extra precision: the wide column names are not enough, the printed digits must be there.
    for (idx, field) in [(c_ra, "R.A.___(ICRF)"), (c_dec, "DEC____(ICRF)")] {
        let decimals = fields[idx].split_once('.').map_or(0, |(_, f)| f.len());
        if decimals < 8 {
            return Err(refuse(
                file,
                key,
                field,
                "extra precision (at least 8 decimals of a degree)",
                format!("`{}` ({decimals} decimals)", fields[idx]),
            ));
        }
    }
    let ra_deg = num(c_ra, "R.A.___(ICRF)")?;
    let dec_deg = num(c_dec, "DEC____(ICRF)")?;
    let rho_au = num(c_delta, "delta")?;
    let lt_min = num(c_lt, "1-way_down_LT")?;
    if !(0.0..360.0).contains(&ra_deg) || !(-90.0..=90.0).contains(&dec_deg) || rho_au <= 0.0 {
        return Err(refuse(
            file,
            key,
            "position",
            "RA in [0, 360), Dec in [-90, 90], delta > 0",
            format!("RA {ra_deg}, Dec {dec_deg}, delta {rho_au}"),
        ));
    }
    let lt_from_range_min = rho_au * AU_KM / C_KM_S / 60.0;
    if (lt_min - lt_from_range_min).abs() > LIGHT_TIME_RELATIVE_TOLERANCE * lt_from_range_min {
        return Err(refuse(
            file,
            key,
            "1-way_down_LT",
            format!("light time in minutes, delta / c = {lt_from_range_min:.8}"),
            format!("{lt_min}"),
        ));
    }
    Ok(ObserverRef {
        ra_deg,
        dec_deg,
        rho_au,
        light_time_days: lt_min / 1440.0,
        epoch_offset_us: off_tt * UNIT_DAYS * 86_400.0e6,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::{Engine, NoEngine};
    use crate::catalog::filter_by_name;
    use crate::jpl_fit::{FitFrame, FitOrigin};

    const KNOWN: &str = "fixtures/known-answers/horizons";
    const OLD: &str = "fixtures/known-answers/horizons-old-engine";

    fn dir(rel: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
    }

    fn command_of(name: &str) -> &'static str {
        filter_by_name(&[name])[0].horizons_command
    }

    /// The `result` text of a snapshot file, by its file name.
    fn result_text(rel: &str, file: &str) -> (String, String) {
        let text =
            std::fs::read_to_string(dir(rel).join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
        (
            doc["key"].as_str().unwrap().to_string(),
            doc["response"]["result"].as_str().unwrap().to_string(),
        )
    }

    /// TDB - TT in seconds, fixed: stands in for the engine in the tests that need no kernel set.
    /// The values below are the SOFA series at each fixture epoch (June 2010: -81 us). The
    /// `kernel-tests` leg runs the same reads with the registered engine.
    struct FixedOffset(f64);
    impl Engine for FixedOffset {
        fn move_state(
            &self,
            _: f64,
            _: [f64; 6],
            _: (FitFrame, FitOrigin),
            _: (FitFrame, FitOrigin),
        ) -> Result<[f64; 6], String> {
            Err("no state moves here".into())
        }
        fn mjd_utc_of_tdb(&self, _: f64) -> Result<f64, String> {
            Err("no UTC here".into())
        }
        fn mjd_tdb_of_utc(&self, _: f64) -> Result<f64, String> {
            Err("no UTC here".into())
        }
        fn tdb_minus_tt_seconds(&self, _: f64) -> Result<f64, String> {
            Ok(self.0)
        }
    }

    #[test]
    fn a_julian_date_is_exact_in_tenths_of_a_nanoday() {
        assert_eq!(jd_units("2460310.500000001"), Some(24_603_105_000_000_010));
        assert_eq!(jd_units("2460310.5"), Some(24_603_105_000_000_000));
        assert_eq!(jd_units("2460310"), None);
        assert_eq!(jd_units("24603x0.5"), None);
        assert_eq!(jd_units("2460310.50000000001"), None);
    }

    /// The reader's barycentric states of two objects, minus the Sun's, are the heliocentric
    /// ICRF state the same Horizons response prints in its own header, to 1e-15 au: the parse is
    /// right to the digit, and the check does not use the reader's own output to judge itself.
    #[test]
    fn real_vectors_equal_the_state_in_their_own_header() {
        let d = dir(KNOWN);
        for (name, mjd) in [("Apophis", 59215.0), ("2P/Encke", 60735.0)] {
            let cmd = command_of(name);
            let obj = read_vectors(&d, cmd, mjd).unwrap();
            let sun = read_vectors(&d, "10", mjd).unwrap();
            let (_, result) = result_text(KNOWN, &cache_file_name(&vectors_key(cmd, mjd)));
            let after = result
                .split_once("Equivalent ICRF heliocentric cartesian")
                .unwrap()
                .1;
            let toks: Vec<String> = after
                .lines()
                .skip(1)
                .take(2)
                .flat_map(|l| {
                    l.replace('=', " ")
                        .split_whitespace()
                        .map(String::from)
                        .collect::<Vec<_>>()
                })
                .collect();
            let header: Vec<f64> = toks.iter().filter_map(|t| t.parse::<f64>().ok()).collect();
            assert_eq!(header.len(), 6, "{name}: {toks:?}");
            for i in 0..3 {
                let dp = (obj.pos_au[i] - sun.pos_au[i]) - header[i];
                let dv = (obj.vel_au_d[i] - sun.vel_au_d[i]) - header[3 + i];
                assert!(
                    dp.abs() < 1e-15 && dv.abs() < 1e-17,
                    "{name}[{i}]: {dp:e} {dv:e}"
                );
            }
        }
    }

    /// Mutations of a real response: each header and table check names its field.
    #[test]
    fn a_vector_response_that_is_not_the_reference_asked_for_is_refused_by_name() {
        let file = "99942__59215.00000000.json";
        let (key, result) = result_text(KNOWN, file);
        assert_eq!(key, "99942;|59215.00000000");
        let sent = jd_key_string(59215.0);
        assert!(parse_vectors(file, &key, &result, &sent).is_ok());
        for (from, to, field) in [
            (
                "Reference frame : ICRF",
                "Reference frame : Ecliptic of J2000.0",
                "Reference frame",
            ),
            (
                "Solar System Barycenter (0)",
                "Sun (10)",
                "Center body name",
            ),
            (
                "Output units    : AU-D",
                "Output units    : KM-S",
                "Output units",
            ),
            ("JDTDB\n", "JDCT\n", "time scale"),
            ("2459215.500000000 =", "2459215.500000400 =", "epoch"),
            (
                "A.D. 2021-Jan-01 00:00:00.0000 TDB\n X",
                "A.D. 2021-Jan-01 00:00:00.0000 TT\n X",
                "time scale",
            ),
            (" X =", " Q =", "state"),
        ] {
            assert!(result.contains(from), "the fixture lacks `{from}`");
            let mutated = result.replacen(from, to, 1);
            let e = parse_vectors(file, &key, &mutated, &sent)
                .unwrap_err()
                .to_string();
            assert!(e.contains(&format!("field `{field}`")), "{field}: {e}");
            assert!(
                e.contains(file) && e.contains(&key),
                "names file and key: {e}"
            );
        }
        let e = parse_vectors(file, &key, "Target body name: x", &sent)
            .unwrap_err()
            .to_string();
        assert!(e.contains("field `table`"), "{e}");
        // The right file asked at another instant is refused as an epoch mismatch.
        let e = parse_vectors(file, &key, &result, &jd_key_string(59216.0)).unwrap_err();
        assert!(e.to_string().contains("field `epoch`"), "{e}");
    }

    /// The three objects' observer tables parse: RA, Dec, range, light time. The values are
    /// those printed in the files (checked by eye against the response rows), and the epoch is
    /// within half a printed step of the TT instant the mint asked for.
    #[test]
    fn real_observer_tables_parse_to_the_printed_values() {
        let d = dir(KNOWN);
        // (object, station, mjd tdb, TDB - TT in s from the SOFA series, ra, dec, delta, LT min)
        for (name, obs, mjd, tdb_tt, ra, dec, delta, lt_min) in [
            (
                "Apophis",
                "W84",
                59215.0,
                -7.2e-5,
                175.057464796,
                -13.993154920,
                0.23869286197246,
                1.98514800,
            ),
            (
                "Bennu",
                "W84",
                55562.0,
                -8.1e-5,
                227.078632415,
                -18.379201826,
                1.57738982771404,
                13.11875117,
            ),
            (
                "2P/Encke",
                "500",
                60735.0,
                1.4e-3,
                338.574929469,
                -8.626960663,
                4.99839519643487,
                41.57038524,
            ),
        ] {
            let r = read_observer(&FixedOffset(tdb_tt), &d, command_of(name), obs, mjd)
                .unwrap_or_else(|e| panic!("{name} {obs}: {e}"));
            assert_eq!(
                (r.ra_deg, r.dec_deg, r.rho_au),
                (ra, dec, delta),
                "{name} {obs}"
            );
            assert!(
                (r.light_time_days - lt_min / 1440.0).abs() < 1e-15,
                "{name} {obs}"
            );
            assert!(
                r.epoch_offset_us.abs() < 47.3,
                "{name}: {} us",
                r.epoch_offset_us
            );
        }
    }

    /// A table is refused when the instant it carries is not the TT instant of the TDB epoch:
    /// the same real file read with a TDB - TT of the wrong size.
    #[test]
    fn a_real_observer_table_at_another_instant_is_refused() {
        let e = read_observer(
            &FixedOffset(5.0e-3),
            &dir(KNOWN),
            command_of("2P/Encke"),
            "500",
            60735.0,
        )
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("field `epoch`") && e.contains("us from it"),
            "{e}"
        );
        assert!(!e.contains("equals the TDB value"), "{e}");
    }

    /// Mutations of a real observer response: each check names its field.
    #[test]
    fn an_observer_response_that_is_not_the_reference_asked_for_is_refused_by_name() {
        let file = "101955__W84_2455562.5000000000.json";
        let (key, result) = result_text(KNOWN, file);
        let (tdb, tt) = (55562.0, 55562.0 + 8.1e-5 / 86_400.0);
        assert!(parse_observer(file, &key, &result, tdb, tt).is_ok());
        for (from, to, field) in [
            ("JDTT", "JDTDB", "time scale"),
            ("R.A.___(ICRF)", "R.A._(ICRF)", "columns"),
            ("R.A.___(ICRF)", "R.A.__(a-app)", "columns"),
            ("DEC____(ICRF)", "DEC_(ICRF)", "columns"),
            ("1-way_down_LT", "1-way_LT", "columns"),
            (
                "Time format     : JD",
                "Time format     : CAL",
                "Time format",
            ),
            (
                "RA format       : DEG",
                "RA format       : HMS",
                "RA format",
            ),
            (
                "Table format    : Comma Separated Values (spreadsheet)",
                "Table format    : Fixed",
                "Table format",
            ),
            (
                "Center body name: Earth (399)",
                "Center body name: Mars (499)",
                "Center body name",
            ),
            ("227.078632415", "227.07863", "R.A.___(ICRF)"),
            ("227.078632415", "n.a.", "R.A.___(ICRF)"),
            ("1.57738982771404", "1.9", "1-way_down_LT"),
            ("  13.11875117", "  13.11875117, 9.9", "table rows"),
        ] {
            assert!(result.contains(from), "the fixture lacks `{from}`");
            let mutated = result.replacen(from, to, 1);
            let e = parse_observer(file, &key, &mutated, tdb, tt)
                .unwrap_err()
                .to_string();
            assert!(
                e.contains(&format!("field `{field}`")),
                "{from} -> {to}: {e}"
            );
            assert!(
                e.contains(file) && e.contains(&key),
                "names file and key: {e}"
            );
        }
        let e = parse_observer(file, &key, "no table here", tdb, tt)
            .unwrap_err()
            .to_string();
        assert!(e.contains("field `table`"), "{e}");
    }

    /// The old engine-minted snapshot's observer tables (a TDB value labelled TT, bead
    /// empyrean-uod9g) are refused by name, never read: the same object, instant and station as a
    /// table the reader accepts.
    #[test]
    fn the_old_engine_minted_observer_tables_are_refused_as_an_epoch_scale_mismatch() {
        let engine = FixedOffset(-8.1e-5);
        for obs in ["500", "W84"] {
            let new = read_observer(&engine, &dir(KNOWN), command_of("Bennu"), obs, 55562.0);
            assert!(new.is_ok(), "the new table at {obs} reads: {new:?}");
            let e =
                read_observer(&engine, &dir(OLD), command_of("Bennu"), obs, 55562.0).unwrap_err();
            let msg = e.to_string();
            assert!(
                msg.contains("epoch scale mismatch: printed JDTT equals the TDB value"),
                "{obs}: {msg}"
            );
            assert!(
                msg.contains(&format!(
                    "101955__{}",
                    if obs == "500" {
                        "500_2455562.5000000000.json"
                    } else {
                        "W84_2455562.5000000000.json"
                    }
                )),
                "{msg}"
            );
            assert!(
                msg.contains("field `epoch`")
                    && msg.contains(&format!("101955;|{obs}|2455562.5000000000")),
                "{msg}"
            );
        }
        // The old snapshot's vectors are TDB all along and read.
        assert!(read_vectors(&dir(OLD), command_of("Bennu"), 55562.0).is_ok());
    }

    #[test]
    fn a_missing_file_is_a_gap_in_the_pinned_inputs_and_a_refusal_is_not() {
        let e = read_vectors(&dir(KNOWN), "99942;", 1.0).unwrap_err();
        assert!(matches!(e, RefError::Missing { .. }), "{e}");
        let msg = e.for_object("Apophis", InputProduct::HorizonsVectors);
        assert!(msg.contains("not in the pinned inputs snapshot"), "{msg}");
        let e = read_observer(
            &FixedOffset(-8.1e-5),
            &dir(OLD),
            command_of("Bennu"),
            "500",
            55562.0,
        )
        .unwrap_err();
        let msg = e.for_object("Bennu", InputProduct::HorizonsEphemeris);
        assert!(
            msg.starts_with("Bennu: Horizons reference refused"),
            "{msg}"
        );
    }

    #[test]
    fn a_file_whose_key_is_not_the_one_asked_for_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let name = cache_file_name(&vectors_key("99942;", 53740.0));
        std::fs::write(
            tmp.path().join(&name),
            r#"{"key":"99942;|53741.00000000","response":{"result":"x","signature":null}}"#,
        )
        .unwrap();
        let e = read_vectors(tmp.path(), "99942;", 53740.0)
            .unwrap_err()
            .to_string();
        assert!(e.contains("field `key`") && e.contains(&name), "{e}");
        std::fs::write(tmp.path().join(&name), "not json").unwrap();
        let e = read_vectors(tmp.path(), "99942;", 53740.0)
            .unwrap_err()
            .to_string();
        assert!(e.contains("field `file`"), "{e}");
    }

    /// `NoEngine` has no time conversion: the reader names the failure, it does not fall back.
    #[test]
    fn an_engine_without_time_conversion_fails_the_observer_read_by_name() {
        let e =
            read_observer(&NoEngine, &dir(KNOWN), command_of("Bennu"), "500", 55562.0).unwrap_err();
        assert!(e.to_string().contains("field `TT instant`"), "{e}");
    }

    /// Independence: no empyrean call in the reader's own code.
    #[test]
    fn the_reader_calls_no_empyrean_query_or_parse_function() {
        let src = include_str!("horizons_ref.rs");
        let body = src.split("#[cfg(test)]").next().unwrap();
        for line in body.lines().filter(|l| !l.trim_start().starts_with("//")) {
            assert!(
                !line.contains("empyrean::"),
                "empyrean call in the reader: {line}"
            );
        }
    }

    // Everything below builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    mod with_engine {
        use super::*;
        use crate::adapter::ContextEngine;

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

        /// With the registered engine's TDB - TT, every observer table of the three objects lies
        /// within half a printed step (and the allowance for the mint's ten-decimal request) of
        /// the TT instant of its TDB epoch. The largest offset is printed for the report.
        #[test]
        fn observer_epochs_match_the_requested_tt_instants_with_the_engines_conversion() {
            let ctx = ctx();
            let engine = ContextEngine(&ctx);
            let mut worst = 0.0f64;
            for (name, obs, mjd) in [
                ("Apophis", "W84", 59215.0),
                ("Apophis", "500", 59215.0),
                ("Apophis", "W84", 53740.0),
                ("Bennu", "W84", 55562.0),
                ("Bennu", "500", 55562.0),
                ("2P/Encke", "W84", 60735.0),
                ("2P/Encke", "500", 60735.0),
            ] {
                let r = read_observer(&engine, &dir(KNOWN), command_of(name), obs, mjd)
                    .unwrap_or_else(|e| panic!("{name} {obs} {mjd}: {e}"));
                worst = worst.max(r.epoch_offset_us.abs());
            }
            eprintln!("largest printed-JDTT minus engine TT instant: {worst:.2} us (limit 47.3)");
            assert!(worst < 47.3, "{worst} us");
        }

        /// The old engine-minted tables are refused with the registered engine too.
        #[test]
        fn the_old_snapshot_is_refused_with_the_registered_engine() {
            let ctx = ctx();
            let engine = ContextEngine(&ctx);
            for obs in ["500", "W84"] {
                let e = read_observer(&engine, &dir(OLD), command_of("Bennu"), obs, 55562.0)
                    .unwrap_err()
                    .to_string();
                assert!(
                    e.contains("epoch scale mismatch: printed JDTT equals the TDB value"),
                    "{e}"
                );
            }
        }

        /// The rehearsal's vectors at each object's catalog epoch agree with the catalog state
        /// (SBDB's state converted by the engine) within the suite's 10 m bound.
        #[test]
        fn rehearsal_vectors_at_the_catalog_epoch_agree_with_the_catalog_state_within_10_m() {
            let ctx = ctx();
            let sbdb = dir("fixtures/known-answers/horizons-sbdb");
            for name in ["Apophis", "Bennu", "2P/Encke"] {
                let obj = filter_by_name(&[name])[0];
                let seed = crate::seed::load(obj.sbdb_query, &sbdb)
                    .unwrap()
                    .expect("a covariance");
                let mut row = crate::schema::ValidationResult::empty();
                row.object = name.into();
                row.test_type = "propagation".into();
                row.epoch_mjd_tdb = seed.epoch_mjd_tdb;
                row.ic_pos_au = Some([9.0; 3]);
                row.ic_vel_au_d = Some([9.0; 3]);
                let mut plan = vec![row];
                let done = crate::jpl_fit::apply_catalog_state(&ctx, &mut plan, &sbdb).unwrap();
                assert_eq!(done.rows_set, 1, "{name}");
                let h = read_vectors(&dir(KNOWN), obj.horizons_command, seed.epoch_mjd_tdb)
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let ic = plan[0].ic_pos_au.unwrap();
                let km = ((ic[0] - h.pos_au[0]).powi(2)
                    + (ic[1] - h.pos_au[1]).powi(2)
                    + (ic[2] - h.pos_au[2]).powi(2))
                .sqrt()
                    * crate::compare::AU_KM;
                eprintln!(
                    "{name}: catalog state vs Horizons at the epoch: {:.3} m",
                    km * 1e3
                );
                assert!(km < 0.01, "{name}: {km} km");
            }
        }
    }
}
