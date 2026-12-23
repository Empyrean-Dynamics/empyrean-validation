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
//! * **Epochs**: the printed epoch equals the instant requested, within [`epoch_bound_days`]: half
//!   the print step (the printed Julian date has nine decimals) plus half the binary64 spacing of
//!   that Julian date (Horizons computes at, and prints, a double) plus the rounding of the sent
//!   string and of the requested instant. A vector's instant is the key's TDB epoch; an observer
//!   table's is its TT instant. A printed JDTT that equals the TDB value instead is the old
//!   convention and is refused as an epoch scale mismatch. The mint sends every epoch as an MJD
//!   (`TLIST_TYPE=MJD`); the earlier mints (rehearsal 1) sent Julian dates, which Horizons
//!   quantizes to the binary64 grid, and they satisfy the same bound.
//!
//! * **A span refusal**: Horizons declines an ephemeris before the start of an object's span, in
//!   exactly one form, `No ephemeris for target "(2020 CD3)" prior to A.D. 2014-DEC-31
//!   23:59:07.1839 TDB` (observer tables: `... 23:59:07.1840 TT`). The mint seals it as the entry.
//!   The reader returns [`RefError::OutsideSpan`] when the scale label equals the table's scale
//!   (TDB for vectors, TT for observer tables), the target is the object the key names
//!   (`DES=<designation>;`), and the instant requested lies before the boundary, compared as exact
//!   integers (picodays against ten-thousandths of a second) in the boundary's own scale. A refusal
//!   failing any of the three is [`RefError::Refused`], by name, as is every other wording ("after
//!   A.D." included): no real example of those has been seen.
//!
//! Anything else is refused by name: file, key, field, what was expected and what was found. A file
//! that is absent is [`RefError::Missing`], which the callers report as a gap in the pinned inputs.

use std::path::{Path, PathBuf};

use crate::adapter::Engine;
use crate::inputs::{InputProduct, cache_file_name, jd_key_string, missing_input, vectors_key};

/// Julian date minus modified Julian date.
const MJD_TO_JD: f64 = 2_400_000.5;
/// Picodays (1e-12 day, 86 ns): the exact integer unit of an epoch comparison.
const PICODAY_DAYS: f64 = 1.0e-12;
/// Picodays per 1e-10-day unit.
const PICO_PER_UNIT: i128 = 100;
/// The JD-MJD offset in picodays.
const MJD_OFFSET_PICO: i128 = 2_400_000_500_000_000_000;
/// Horizons prints a Julian date to nine decimals: a print step of 1e-9 day (86.4 us).
const PRINT_STEP_DAYS: f64 = 1.0e-9;
/// The mint sends an MJD to twelve decimals (1e-12 day, 86 ns): the sent string's own rounding is
/// half of that.
const SENT_STRING_STEP_DAYS: f64 = 1.0e-12;

/// The spacing of binary64 numbers at `x` (the distance to the next double up), exactly.
fn ulp(x: f64) -> f64 {
    let x = x.abs();
    f64::from_bits(x.to_bits() + 1) - x
}

/// The largest distance, in days, a printed epoch (a Julian date, `printed_jd`) may lie from the
/// instant requested (a modified Julian date, `requested_mjd`). Derived, for vector tables and
/// observer tables alike:
///
/// * half the print step: Horizons prints the Julian date to nine decimals (1e-9 d = 86.4 us), so
///   the printed value is up to half of it, 43.2 us, from the double it computed at;
/// * half the binary64 spacing of the Julian date: Horizons computes at the double nearest the
///   instant sent, and a Julian date between 2^21 and 2^22 days has doubles 2^-31 d = 40.23 us
///   apart, so the instant computed is up to 20.1 us from the one sent;
/// * half a step of the sent string (1e-12 d at twelve decimals, 43 ns) and half the spacing of the
///   binary64 MJD the instant requested arrives as (0.3 us at MJD 6e4): the requested instant here
///   is an `f64`, the mint's was an exact decimal.
///
/// Total 63.7 us at JD 2.46e6. The spacings are computed from the numbers (`ulp`), never a hand
/// constant. Evidence: rehearsal 2 (run 49902876909) refused JD 2460652.500000008 for a JD sent as
/// 2460652.5000000086 (-51.8 us), which is 18.8 us of quantization plus 33 us of print rounding; a
/// live probe (2026-12-16) held the model on 10 of 10 rows in both input modes. The mint client's `epoch_bound_days` is the same derivation in Python.
pub fn epoch_bound_days(printed_jd: f64, requested_mjd: f64) -> f64 {
    0.5 * PRINT_STEP_DAYS
        + 0.5 * ulp(printed_jd)
        + 0.5 * SENT_STRING_STEP_DAYS
        + 0.5 * ulp(requested_mjd)
}

/// An MJD in picodays, exact: the decimal expansion of the double, rounded to twelve decimals.
fn mjd_picodays(mjd: f64) -> i128 {
    let text = format!("{mjd:.12}");
    let (int, frac) = text
        .split_once('.')
        .expect("twelve decimals were requested");
    let neg = int.starts_with('-');
    let int: i128 = int
        .trim_start_matches('-')
        .parse()
        .expect("an integer part");
    let frac: i128 = frac.parse().expect("a fraction part");
    let v = int * 1_000_000_000_000 + frac;
    if neg { -v } else { v }
}

/// The printed Julian date as picodays of MJD (exact), or `None` as [`jd_units`].
fn printed_jd_as_mjd_picodays(printed: &str) -> Option<i128> {
    Some(jd_units(printed)? * PICO_PER_UNIT - MJD_OFFSET_PICO)
}

/// The offset of a printed Julian date from a requested MJD, in days (exact in picodays).
fn printed_offset_days(printed: &str, requested_mjd: f64) -> Option<f64> {
    let off = printed_jd_as_mjd_picodays(printed)? - mjd_picodays(requested_mjd);
    Some(off as f64 * PICODAY_DAYS)
}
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
    /// Horizons declined, and the sealed entry says so: it has no ephemeris for the target before
    /// the boundary, and the instant asked for lies before it (the three checks of the module
    /// docs held). Not a gap in the snapshot and not a refusal: the object has no JPL reference
    /// there, and the plan drops the row by name.
    OutsideSpan {
        file: String,
        key: String,
        /// The designation Horizons names, `2020 CD3`.
        target: String,
        /// Horizons' boundary as printed, `2014-DEC-31 23:59:07.1839`.
        boundary: String,
        /// The boundary's time scale, `TDB` (vectors) or `TT` (observer tables).
        scale: &'static str,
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
            RefError::OutsideSpan { key, .. } => {
                write!(
                    f,
                    "key `{key}`: {}",
                    self.no_reference_reason().unwrap_or_default()
                )
            }
        }
    }
}

impl std::error::Error for RefError {}

impl RefError {
    /// The error a plan or run raises for an object: a missing file is a gap in the pinned inputs
    /// ([`missing_input`]), a refused one carries its own full account. An [`RefError::OutsideSpan`]
    /// is an error only where a reference is indispensable (an initial state at the catalog epoch):
    /// the rows of a horizon without one are dropped by name instead ([`Self::no_reference_reason`]).
    pub fn for_object(self, object: &str, product: InputProduct) -> String {
        match self {
            RefError::Missing {
                key, dir, cause, ..
            } => missing_input(object, product, &key, &dir, &cause),
            refused @ RefError::Refused { .. } => format!("{object}: {refused}"),
            span @ RefError::OutsideSpan { .. } => format!(
                "{object}: {}; an initial reference cannot be dropped",
                span.no_reference_reason().unwrap_or_default()
            ),
        }
    }

    /// For an [`RefError::OutsideSpan`], the reason the rows it affects are dropped, naming
    /// Horizons' boundary: `no JPL reference: Horizons has no ephemeris for 2020 CD3 before
    /// 2014-12-31 23:59:07 TDB` (whole seconds; the sealed entry holds the exact boundary).
    pub fn no_reference_reason(&self) -> Option<String> {
        match self {
            RefError::OutsideSpan {
                target,
                boundary,
                scale,
                ..
            } => Some(crate::schema::no_jpl_reference(target, boundary, scale)),
            _ => None,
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

/// The text a span refusal starts with. A response beginning with it is held to the one accepted
/// form; any other response without a table is refused as before.
const NO_EPHEMERIS_PREFIX: &str = "No ephemeris for target";

/// A parsed span refusal: the target, the boundary as printed, its scale, and the boundary in
/// ten-thousandths of a second since MJD 0 (exact).
struct SpanRefusal {
    target: String,
    boundary: String,
    scale: &'static str,
    units: i128,
}

/// Days from 1858-11-17 (MJD 0) to a Gregorian calendar date, exactly (the civil-days algorithm).
fn mjd_of_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    // Days since 1970-01-01, then 1970-01-01 is MJD 40587.
    (era * 146_097 + doe - 719_468) + 40_587
}

const MONTHS: [&str; 12] = [
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
];

/// `text` as a run of exactly `n` ASCII digits, as a number.
fn digits(text: &str, n: usize) -> Option<i64> {
    (text.len() == n && text.bytes().all(|b| b.is_ascii_digit())).then(|| text.parse().ok())?
}

/// The one accepted form, whole, and nothing else: `No ephemeris for target "(<target>)" prior to
/// A.D. <YYYY-MON-DD> <HH:MM:SS.ffff> <TT|TDB>`. `None` for anything that is not exactly that, or
/// whose boundary is not a calendar instant.
fn parse_span_refusal(result: &str) -> Option<SpanRefusal> {
    let rest = result
        .trim()
        .strip_prefix(NO_EPHEMERIS_PREFIX)?
        .strip_prefix(" \"(")?;
    let (target, rest) = rest.split_once(")\" prior to A.D. ")?;
    if target.is_empty() || target.contains(['"', '(', ')', '\n']) {
        return None;
    }
    let parts: Vec<&str> = rest.split(' ').collect();
    let [date, time, scale] = parts[..] else {
        return None;
    };
    let scale: &'static str = match scale {
        "TDB" => "TDB",
        "TT" => "TT",
        _ => return None,
    };
    let d: Vec<&str> = date.split('-').collect();
    let [year, mon, day] = d[..] else {
        return None;
    };
    let t: Vec<&str> = time.split([':', '.']).collect();
    let [hh, mm, ss, ffff] = t[..] else {
        return None;
    };
    let (year, day) = (digits(year, 4)?, digits(day, 2)?);
    let month = MONTHS.iter().position(|m| *m == mon)? as i64 + 1;
    let (h, mi, sec, frac) = (
        digits(hh, 2)?,
        digits(mm, 2)?,
        digits(ss, 2)?,
        digits(ffff, 4)?,
    );
    if h > 23 || mi > 59 || sec > 59 {
        return None;
    }
    // A real calendar date: the day must exist in that month (leap years included).
    let days = mjd_of_civil(year, month, day);
    let next = if month == 12 {
        mjd_of_civil(year + 1, 1, 1)
    } else {
        mjd_of_civil(year, month + 1, 1)
    };
    if day < 1 || days >= next || days < mjd_of_civil(year, month, 1) {
        return None;
    }
    let units =
        days as i128 * 864_000_000 + ((h * 3600 + mi * 60 + sec) as i128) * 10_000 + frac as i128;
    Some(SpanRefusal {
        target: target.to_string(),
        boundary: format!("{year:04}-{mon}-{day:02} {hh}:{mm}:{ss}.{ffff}"),
        scale,
        units,
    })
}

/// The designation a key's command names: the key is `<command>|...` and the command
/// `DES=<designation>;`. `None` for any other command form.
fn designation_of_key(key: &str) -> Option<&str> {
    let command = key.split_once('|')?.0;
    command
        .strip_prefix("DES=")?
        .strip_suffix(';')
        .filter(|d| !d.is_empty())
}

/// What a response that begins `No ephemeris for target` is: [`RefError::OutsideSpan`] when the
/// whole text is the accepted form and its three checks hold, otherwise [`RefError::Refused`] naming
/// the check. `table_scale` is the scale of the table the key asks for (`TDB` for vectors, `TT` for
/// observer tables) and `sent_pico` the instant requested in that scale, in picodays of MJD.
fn span_outcome(
    file: &str,
    key: &str,
    result: &str,
    table_scale: &'static str,
    sent_pico: i128,
) -> RefError {
    let Some(r) = parse_span_refusal(result) else {
        return refuse(
            file,
            key,
            "table",
            "a `$$SOE` ... `$$EOE` table, or the one accepted span refusal \
             (`No ephemeris for target \"(<target>)\" prior to A.D. <YYYY-MON-DD HH:MM:SS.ffff> <TT|TDB>`)",
            format!("no `$$SOE`: {}", excerpt(result)),
        );
    };
    if r.scale != table_scale {
        return refuse(
            file,
            key,
            "span refusal scale",
            format!("a boundary labelled {table_scale}, the scale of this table"),
            format!("{} (boundary {} {})", r.scale, r.boundary, r.scale),
        );
    }
    match designation_of_key(key) {
        None => {
            return refuse(
                file,
                key,
                "span refusal target",
                "a key whose command is `DES=<designation>;`, to check the target against",
                format!(
                    "the key's command `{}`",
                    key.split('|').next().unwrap_or("")
                ),
            );
        }
        Some(des) if des != r.target => {
            return refuse(
                file,
                key,
                "span refusal target",
                format!("target ({des}), the object the key names"),
                format!("target ({})", r.target),
            );
        }
        Some(_) => {}
    }
    // sent < boundary, exactly: sent_pico / 1e12 days < units / 864e6 days.
    if sent_pico * 864_000_000 >= r.units * 1_000_000_000_000 {
        return refuse(
            file,
            key,
            "span refusal instant",
            format!(
                "an instant requested before the boundary {} {}",
                r.boundary, r.scale
            ),
            format!(
                "MJD {:.12} {} (not before it)",
                sent_pico as f64 * PICODAY_DAYS,
                r.scale
            ),
        );
    }
    RefError::OutsideSpan {
        file: file.to_string(),
        key: key.to_string(),
        target: r.target,
        boundary: r.boundary,
        scale: r.scale,
    }
}

/// The vector reference for `command` at `mjd_tdb` from the snapshot's `horizons/` directory.
pub fn read_vectors(dir: &Path, command: &str, mjd_tdb: f64) -> Result<VectorRef, RefError> {
    let key = vectors_key(command, mjd_tdb);
    let (file, entry) = open_entry(dir, &key)?;
    parse_vectors(&file, &key, &entry, mjd_tdb)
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

/// Whether Horizons' printed `Target body name` is the body the command asked for (review E14: a
/// response for another body, or a command that resolved to a different one, passed every other
/// header check). A numbered body prints its number first (`99942 Apophis (2004 MN4)`), the Sun
/// prints `Sun (10)`, and a `DES=<designation>;` command prints the designation inside the name
/// (`103P/Hartley 2` for `DES=103P;CAP;NOFRAG`). The two interstellar comets are the exceptions
/// Horizons prints under their comet names, named here and nowhere else.
pub fn target_name_matches(command: &str, name: &str) -> bool {
    // The header line is `<name>   {source: <kernel>}`: the body is what precedes the brace.
    let name = name.split('{').next().unwrap_or("").trim();
    let c = command.trim().trim_matches('\'');
    // A major body or barycentre code prints as `<name> (<code>)`: `Sun (10)`, `Earth (399)`.
    if !c.is_empty() && c.bytes().all(|b| b.is_ascii_digit()) {
        return name.ends_with(&format!("({c})"));
    }
    if let Some(n) = c.strip_suffix(';')
        && !n.is_empty()
        && n.bytes().all(|b| b.is_ascii_digit())
    {
        return name
            .strip_prefix(n)
            .is_some_and(|rest| rest.starts_with(' '));
    }
    if let Some(rest) = c.strip_prefix("DES=")
        && let Some(des) = rest.split(';').next()
        && !des.is_empty()
    {
        return match des {
            "2I" => name.starts_with("Borisov"),
            "3I" => name.starts_with("ATLAS"),
            d => name.contains(d),
        };
    }
    false
}

/// The header's `Target body name` must be the body the snapshot key's command asked for.
fn need_target(file: &str, key: &str, head: &str) -> Result<(), RefError> {
    let command = key.split('|').next().unwrap_or("");
    need_value(
        file,
        key,
        head,
        "Target body name",
        |v| target_name_matches(command, v),
        &format!("the body `{command}` asked for"),
    )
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

/// Parse a vector table's text into a reference at the TDB epoch `mjd_tdb` (the instant the mint
/// sent). Public for the tests that feed it recorded responses.
pub fn parse_vectors(
    file: &str,
    key: &str,
    result: &str,
    mjd_tdb: f64,
) -> Result<VectorRef, RefError> {
    if result.trim_start().starts_with(NO_EPHEMERIS_PREFIX) && !result.contains("$$SOE") {
        return Err(span_outcome(
            file,
            key,
            result,
            "TDB",
            mjd_picodays(mjd_tdb),
        ));
    }
    let (head, lines) = split_table(file, key, result)?;
    need_value(
        file,
        key,
        head,
        "Reference frame",
        |v| v == "ICRF",
        "`ICRF`",
    )?;
    need_target(file, key, head)?;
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
    check_epoch_tdb(file, key, printed, mjd_tdb)?;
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

fn check_epoch_tdb(file: &str, key: &str, printed: &str, mjd_tdb: f64) -> Result<(), RefError> {
    let sent = jd_key_string(mjd_tdb);
    let Some(off) = printed_offset_days(printed, mjd_tdb) else {
        return Err(refuse(
            file,
            key,
            "epoch",
            format!("a JDTDB printed to at most ten decimals near {sent}"),
            format!("`{printed}`"),
        ));
    };
    let jd: f64 = printed.parse().unwrap_or(f64::NAN);
    let bound = epoch_bound_days(jd, mjd_tdb);
    if off.abs() > bound {
        return Err(refuse(
            file,
            key,
            "epoch",
            format!(
                "JDTDB {sent} within {:.1} us (half the printed step plus half the binary64 \
                 spacing of a Julian date)",
                bound * 86_400.0e6
            ),
            format!("JDTDB {printed} ({:+.1} us)", off * 86_400.0e6),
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
    if result.trim_start().starts_with(NO_EPHEMERIS_PREFIX) && !result.contains("$$SOE") {
        return Err(span_outcome(file, key, result, "TT", mjd_picodays(mjd_tt)));
    }
    let (head, lines) = split_table(file, key, result)?;
    need_value(file, key, head, "Time format", |v| v == "JD", "`JD`")?;
    need_target(file, key, head)?;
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

    // Epoch: JDTT within `epoch_bound_days` of the TT instant of the TDB epoch.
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
    let off_tt =
        (got * PICO_PER_UNIT - MJD_OFFSET_PICO - mjd_picodays(mjd_tt)) as f64 * PICODAY_DAYS;
    let bound = epoch_bound_days(printed.parse().unwrap_or(f64::NAN), mjd_tt);
    if off_tt.abs() > bound {
        let off_tdb =
            (got * PICO_PER_UNIT - MJD_OFFSET_PICO - mjd_picodays(mjd_tdb)) as f64 * PICODAY_DAYS;
        let found = if off_tdb.abs() <= bound {
            format!(
                "JDTT {printed}: epoch scale mismatch: printed JDTT equals the TDB value \
                 (JD {}), not the TT instant of the TDB epoch ({:+.1} us from it); the table \
                 was minted with a TDB value labelled TT",
                jd_key_string(mjd_tdb),
                off_tt * 86_400.0e6
            )
        } else {
            format!("JDTT {printed} ({:+.1} us from it)", off_tt * 86_400.0e6)
        };
        return Err(refuse(
            file,
            key,
            "epoch",
            format!(
                "JDTT {:.10} (the TT instant of the TDB epoch) within {:.1} us (half the printed \
                 step plus half the binary64 spacing of a Julian date)",
                mjd_tt + MJD_TO_JD,
                bound * 86_400.0e6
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
        epoch_offset_us: off_tt * 86_400.0e6,
    })
}

/// Short Horizons responses for the tests here and in `plan.rs`: the header lines the reader checks
/// and hardcoded table rows. No response file is kept in the repository.
#[cfg(test)]
pub(crate) mod test_tables {
    use super::*;

    pub(crate) const APOPHIS: &str = "99942 Apophis (2004 MN4)";
    pub(crate) const BENNU: &str = "101955 Bennu (1999 RQ36) (2101955)";
    pub(crate) const CD3: &str = "DES=2020 CD3;";
    /// Horizons' two refusals of 2020 CD3 before the start of its span, in full.
    pub(crate) const VECTORS_REFUSED: &str =
        "\nNo ephemeris for target \"(2020 CD3)\" prior to A.D. 2014-DEC-31 23:59:07.1839 TDB\n";
    pub(crate) const OBSERVER_REFUSED: &str =
        "\nNo ephemeris for target \"(2020 CD3)\" prior to A.D. 2014-DEC-31 23:59:07.1840 TT\n";

    /// A vector response: `rows` is the epoch line and the two state lines.
    pub(crate) fn vectors(target: &str, rows: &str) -> String {
        format!(
            "Target body name: {target} {{source: x}}
Center body name: Solar System Barycenter (0)     {{source: DE441}}
Output units    : AU-D
Output format   : 2 (position and velocity)
Reference frame : ICRF
JDTDB
   X     Y     Z
   VX    VY    VZ
$$SOE
{rows}
$$EOE
"
        )
    }

    /// An observer response with the mint's columns (quantities 1,3,9,19,20,21,23,24): one row.
    pub(crate) fn observer(target: &str, row: &str) -> String {
        format!(
            "Target body name: {target} {{source: x}}
Center body name: Earth (399)                     {{source: DE441}}
RA format       : DEG
Time format     : JD  
Table format    : Comma Separated Values (spreadsheet)
Date_________JDTT, , , R.A.___(ICRF), DEC____(ICRF),  dRA*cosD, d(DEC)/dt,    APmag,  S-brt,                r,       rdot,             delta,     deldot,  1-way_down_LT,     S-O-T,/r,     S-T-O,
$$SOE
{row}
$$EOE
"
        )
    }

    pub(crate) fn apophis_vectors() -> String {
        vectors(
            APOPHIS,
            "2459215.500000000 = A.D. 2021-Jan-01 00:00:00.0000 TDB
 X =-4.165050169281967E-01 Y = 9.124859996925246E-01 Z = 3.292770802687382E-01
 VX=-1.508236398588084E-02 VY=-3.718932686925958E-03 VZ=-1.763962053488466E-03",
        )
    }

    pub(crate) fn bennu_vectors() -> String {
        vectors(
            BENNU,
            "2455562.500000000 = A.D. 2011-Jan-01 00:00:00.0000 TDB
 X =-1.195135849744062E+00 Y =-2.072616974022383E-01 Z =-1.120167136703053E-01
 VX= 8.881468276052700E-05 VY=-1.305628762521305E-02 VZ=-7.377625524271536E-03",
        )
    }

    pub(crate) fn bennu_observer_500() -> String {
        observer(
            BENNU,
            "2455562.500000001, , , 227.079068407, -18.380339388,  107.1034,  -39.1142,   23.567,  6.650,   1.214152290407,  4.9014068,  1.57736326829336, -3.6889692,    13.11853028,   50.3147,/L,   38.5585,",
        )
    }

    pub(crate) fn bennu_observer_w84() -> String {
        observer(
            BENNU,
            "2455562.500000001,C, , 227.078632414, -18.379201826,  108.3061,  -38.9898,   23.567,  6.650,   1.214152289973,  4.9014068,  1.57738982771444, -3.5713095,    13.11875117,   50.3135,/L,   38.5577,",
        )
    }

    /// Writes one response as the snapshot holds it, under the file name of its key.
    pub(crate) fn write(dir: &Path, key: &str, result: &str) {
        let doc =
            serde_json::json!({"key": key, "response": {"result": result, "signature": null}});
        std::fs::write(dir.join(cache_file_name(key)), doc.to_string()).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::test_tables as tt;
    use super::*;
    use crate::adapter::{Engine, NoEngine};
    use crate::catalog::filter_by_name;
    use crate::jpl_fit::{FitFrame, FitOrigin};

    /// The tables the reader accepts, written as the snapshot holds them.
    fn known() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        let w = |key: &str, text: &str| tt::write(d.path(), key, text);
        w("99942;|59215.00000000", &tt::apophis_vectors());
        w(
            "99942;|W84|2459215.5000000000",
            &tt::observer(
                tt::APOPHIS,
                "2459215.500000001,C, , 175.057464796, -13.993154920,  28.38833,  -37.2330,   18.278,  4.074,   1.047593149632,  3.6936113,  0.23869286197216, -3.6694437,     1.98514800,   99.0224,/L,   67.9726,",
            ),
        );
        w("101955;|55562.00000000", &tt::bennu_vectors());
        w("101955;|500|2455562.5000000000", &tt::bennu_observer_500());
        w("101955;|W84|2455562.5000000000", &tt::bennu_observer_w84());
        w(
            "DES=2P;CAP;NOFRAG|500|2460742.5000000000",
            &tt::observer(
                "2P/Encke",
                "2460742.499999983, , , 340.101122623,  -7.962753268,  32.11877,  14.25217,   22.214,   n.a.,   4.020707575093,  2.6398644,  4.99904871824157, -1.2486463,    41.57582042,    8.6956,/L,    2.1343,",
            ),
        );
        d
    }

    /// The same Bennu entries as a client that labels a TDB value TT gets them: the printed JDTT is
    /// the TDB instant.
    fn mislabelled() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        for (key, text) in [
            ("101955;|500|2455562.5000000000", tt::bennu_observer_500()),
            ("101955;|W84|2455562.5000000000", tt::bennu_observer_w84()),
        ] {
            let old = text.replacen("2455562.500000001,", "2455562.500000000,", 1);
            assert_ne!(old, text);
            tt::write(d.path(), key, &old);
        }
        tt::write(d.path(), "101955;|55562.00000000", &tt::bennu_vectors());
        d
    }

    fn dir(rel: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
    }

    fn command_of(name: &str) -> &'static str {
        filter_by_name(&[name])[0].horizons_command
    }

    /// The epoch of an object's catalog state in the pinned snapshot.
    fn catalog_epoch(name: &str) -> f64 {
        crate::seed::load(filter_by_name(&[name])[0].sbdb_query, &dir("fixtures/sbdb"))
            .unwrap()
            .expect("a covariance")
            .epoch_mjd_tdb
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

    /// The derived bound: half the print step, half the binary64 spacing of the Julian date, the
    /// sent string's rounding and the requested double's. Computed, not a constant.
    #[test]
    fn the_epoch_bound_is_derived_from_the_print_step_and_the_binary64_spacing() {
        // A Julian date in [2^21, 2^22) has doubles 2^-31 d (40.23 us) apart; an MJD in [2^15, 2^16),
        // 2^-37 d (0.63 us).
        assert_eq!(ulp(2_460_652.5), 2.0f64.powi(-31));
        assert_eq!(ulp(60_652.0), 2.0f64.powi(-37));
        assert_eq!(
            ulp(1_500_000.5),
            2.0f64.powi(-32),
            "the spacing follows the number"
        );
        let us = epoch_bound_days(2_460_652.5, 60_652.0) * 86_400.0e6;
        // 43.2 + 20.1165 + 0.0432 + 0.3145
        assert!((us - 63.674).abs() < 0.01, "{us}");
        assert!(epoch_bound_days(1_500_000.5, 0.0) < epoch_bound_days(2_460_652.5, 0.0));
    }

    /// An MJD is compared with a printed Julian date exactly, in picodays.
    #[test]
    fn a_requested_mjd_is_compared_with_a_printed_julian_date_exactly() {
        assert_eq!(mjd_picodays(60_652.0), 60_652_000_000_000_000);
        // The double nearest 60652.000000008 is within half a spacing (3.6e-12 d) of it.
        assert!((mjd_picodays(60_652.000000008) - 60_652_000_000_008_000).abs() <= 4_000);
        let off = printed_offset_days("2460652.500000008", 60_652.0).unwrap();
        assert!((off * 86_400.0e6 - 691.2).abs() < 1e-6, "{off}");
        assert_eq!(printed_offset_days("2460652", 60_652.0), None);
    }

    /// Rehearsal 2 (run 49902876909) refused this: Horizons printed JD 2460652.500000008 for a Julian
    /// date sent as 2460652.5000000086, 51.8 us off (18.8 us of quantization, 33 us of print
    /// rounding). It is inside the derived bound; a table a print step and a half off is not.
    #[test]
    fn the_rehearsal_2_refusal_is_inside_the_bound_and_a_real_miss_is_not() {
        let mjd = 60_652.000000008_6;
        assert!(check_epoch_tdb("f", "k", "2460652.500000008", mjd).is_ok());
        assert!(check_epoch_tdb("f", "k", "2460652.500000009", mjd).is_ok());
        let e = check_epoch_tdb("f", "k", "2460652.500000010", mjd).unwrap_err();
        let msg = e.to_string();
        assert!(
            msg.contains("file f,") && msg.contains("key `k`"),
            "names file and key: {msg}"
        );
        assert!(
            msg.contains("field `epoch`") && msg.contains("2460652.500000010"),
            "{msg}"
        );
        assert!(check_epoch_tdb("f", "k", "2460652.500001000", mjd).is_err());
    }

    #[test]
    fn a_julian_date_is_exact_in_tenths_of_a_nanoday() {
        assert_eq!(jd_units("2460310.500000001"), Some(24_603_105_000_000_010));
        assert_eq!(jd_units("2460310.5"), Some(24_603_105_000_000_000));
        assert_eq!(jd_units("2460310"), None);
        assert_eq!(jd_units("24603x0.5"), None);
        assert_eq!(jd_units("2460310.50000000001"), None);
    }

    /// Review E14: the printed `Target body name` is checked against the command. The rule, then
    /// every recorded response of the pinned snapshot's header against its own key's command (the
    /// real forms of all 51 commands), then a response for another body refused by name.
    #[test]
    fn the_target_body_name_is_the_body_the_command_asked_for() {
        for (cmd, name) in [
            ("99942;", "99942 Apophis (2004 MN4)"),
            ("'99942;'", "99942 Apophis (2004 MN4)"),
            ("10", "Sun (10)"),
            ("399", "Earth (399)"),
            ("DES=2024 YR4;", "(2024 YR4)"),
            ("DES=103P;CAP;NOFRAG", "103P/Hartley 2"),
            ("DES=C/2023 A3;CAP;NOFRAG", "C/2023 A3 (Tsuchinshan-ATLAS)"),
            ("DES=2I;", "Borisov (C/2019 Q4)"),
            ("DES=3I;", "ATLAS (C/2025 N1)"),
        ] {
            assert!(target_name_matches(cmd, name), "{cmd} -> {name}");
        }
        for (cmd, name) in [
            ("99942;", "101955 Bennu (1999 RQ36)"),
            ("99942;", "999420 Other"), // a longer number is another body
            ("99942;", "Apophis"),
            ("10", "Mercury (199)"),
            ("399", "Moon (301)"),
            ("DES=2024 YR4;", "(2024 YR5)"),
            ("DES=2I;", "ATLAS (C/2025 N1)"),
            ("499;", ""),
            ("not a command", "anything"),
        ] {
            assert!(!target_name_matches(cmd, name), "{cmd} -> {name}");
        }
        // Every recorded response of the snapshot names the body its own key's command asks for.
        let dirp = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/horizons");
        let mut checked = 0;
        for e in std::fs::read_dir(&dirp).unwrap() {
            let path = e.unwrap().path();
            let v: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            let (key, result) = (
                v["key"].as_str().unwrap().to_string(),
                v["response"]["result"].as_str().unwrap_or("").to_string(),
            );
            let Some(head) = result
                .split("$$SOE")
                .next()
                .filter(|_| result.contains("$$SOE"))
            else {
                continue; // a sealed no-ephemeris refusal has no header
            };
            let cmd = key.split('|').next().unwrap();
            let name = header_value(head, "Target body name")
                .unwrap_or_else(|| panic!("{}: no Target body name header", path.display()));
            assert!(
                target_name_matches(cmd, name),
                "{}: {cmd} -> {name}",
                path.display()
            );
            checked += 1;
        }
        assert!(checked > 5000, "{checked}");
    }

    /// A response for another body is refused as a `Target body name` mismatch naming file and key.
    #[test]
    fn a_response_for_another_body_is_refused_by_name() {
        let mjd = 59215.0;
        let key = vectors_key(command_of("Apophis"), mjd);
        let file = cache_file_name(&key);
        let result = tt::apophis_vectors();
        assert!(result.contains("99942 Apophis (2004 MN4)"));
        let wrong = result.replacen("99942 Apophis (2004 MN4)", "101955 Bennu (1999 RQ36)", 1);
        let e = parse_vectors(&file, &key, &wrong, mjd)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("field `Target body name`") && e.contains(&key),
            "{e}"
        );
        assert!(parse_vectors(&file, &key, &result, mjd).is_ok());
    }

    /// The reader's barycentric states of two objects at their catalog epochs, minus the Sun's, are
    /// the heliocentric ICRF state the same Horizons response prints in its own header, to 1e-15 au:
    /// the parse is right to the digit, and the check does not use the reader's own output to judge
    /// itself. Read from the pinned snapshot, so it holds for whatever is minted.
    #[test]
    fn real_vectors_equal_the_state_in_their_own_header() {
        let d = dir("fixtures/horizons");
        for name in ["Apophis", "2P/Encke"] {
            let (cmd, mjd) = (command_of(name), catalog_epoch(name));
            let obj = read_vectors(&d, cmd, mjd).unwrap();
            let sun = read_vectors(&d, "10", mjd).unwrap();
            let (_, result) = open_entry(&d, &vectors_key(cmd, mjd)).unwrap();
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

    /// Mutations of an accepted response: each header and table check names its field.
    #[test]
    fn a_vector_response_that_is_not_the_reference_asked_for_is_refused_by_name() {
        let file = "99942__59215.00000000.json";
        let (key, result) = ("99942;|59215.00000000".to_string(), tt::apophis_vectors());
        let sent = 59215.0;
        assert!(parse_vectors(file, &key, &result, sent).is_ok());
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
            let e = parse_vectors(file, &key, &mutated, sent)
                .unwrap_err()
                .to_string();
            assert!(e.contains(&format!("field `{field}`")), "{field}: {e}");
            assert!(
                e.contains(file) && e.contains(&key),
                "names file and key: {e}"
            );
        }
        let e = parse_vectors(file, &key, "Target body name: x", sent)
            .unwrap_err()
            .to_string();
        assert!(e.contains("field `table`"), "{e}");
        // The right file asked at another instant is refused as an epoch mismatch.
        let e = parse_vectors(file, &key, &result, 59216.0).unwrap_err();
        assert!(e.to_string().contains("field `epoch`"), "{e}");
    }

    /// The three objects' observer tables parse to the printed RA, Dec, range and light time, and
    /// the epoch is within the derived bound of the TT instant the mint asked for.
    #[test]
    fn observer_tables_parse_to_the_printed_values() {
        let d = known();
        // (object, station, mjd tdb, TDB - TT in s from the SOFA series, ra, dec, delta, LT min)
        for (name, obs, mjd, tdb_tt, ra, dec, delta, lt_min) in [
            (
                "Apophis",
                "W84",
                59215.0,
                -7.2e-5,
                175.057464796,
                -13.993154920,
                0.23869286197216,
                1.98514800,
            ),
            (
                "Bennu",
                "W84",
                55562.0,
                -8.1e-5,
                227.078632414,
                -18.379201826,
                1.57738982771444,
                13.11875117,
            ),
            (
                "2P/Encke",
                "500",
                60742.0,
                1.482e-3,
                340.101122623,
                -7.962753268,
                4.99904871824157,
                41.57582042,
            ),
        ] {
            let r = read_observer(&FixedOffset(tdb_tt), d.path(), command_of(name), obs, mjd)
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
                r.epoch_offset_us.abs() < epoch_bound_days(mjd + 2_400_000.5, mjd) * 86_400.0e6,
                "{name}: {} us",
                r.epoch_offset_us
            );
        }
    }

    /// A table is refused when the instant it carries is not the TT instant of the TDB epoch:
    /// the same table read with a TDB - TT of the wrong size.
    #[test]
    fn an_observer_table_at_another_instant_is_refused() {
        let e = read_observer(
            &FixedOffset(5.0e-3),
            known().path(),
            command_of("2P/Encke"),
            "500",
            60742.0,
        )
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("field `epoch`") && e.contains("us from it"),
            "{e}"
        );
        assert!(!e.contains("equals the TDB value"), "{e}");
    }

    /// Mutations of an accepted observer response: each check names its field.
    #[test]
    fn an_observer_response_that_is_not_the_reference_asked_for_is_refused_by_name() {
        let file = "101955__W84_2455562.5000000000.json";
        let key = "101955;|W84|2455562.5000000000".to_string();
        let result = tt::bennu_observer_w84();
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
            ("227.078632414", "227.07863", "R.A.___(ICRF)"),
            ("227.078632414", "n.a.", "R.A.___(ICRF)"),
            ("1.57738982771444", "1.9", "1-way_down_LT"),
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

    /// Observer tables minted with a TDB value labelled TT (as the engine's own client did) are
    /// refused by name, never read: the same object, instant and station as a table the reader
    /// accepts.
    #[test]
    fn observer_tables_minted_with_a_tdb_value_labelled_tt_are_refused() {
        let engine = FixedOffset(-8.1e-5);
        let (good, bad) = (known(), mislabelled());
        for obs in ["500", "W84"] {
            let new = read_observer(&engine, good.path(), command_of("Bennu"), obs, 55562.0);
            assert!(new.is_ok(), "the new table at {obs} reads: {new:?}");
            let e =
                read_observer(&engine, bad.path(), command_of("Bennu"), obs, 55562.0).unwrap_err();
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
        // Vectors are TDB all along and read.
        assert!(read_vectors(bad.path(), command_of("Bennu"), 55562.0).is_ok());
    }

    #[test]
    fn a_missing_file_is_a_gap_in_the_pinned_inputs_and_a_refusal_is_not() {
        let e = read_vectors(known().path(), "99942;", 1.0).unwrap_err();
        assert!(matches!(e, RefError::Missing { .. }), "{e}");
        let msg = e.for_object("Apophis", InputProduct::HorizonsVectors);
        assert!(msg.contains("not in the pinned inputs snapshot"), "{msg}");
        let e = read_observer(
            &FixedOffset(-8.1e-5),
            mislabelled().path(),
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

    // ── Horizons declining an ephemeris before the start of an object's span ───────────────

    use tt::{CD3, OBSERVER_REFUSED, VECTORS_REFUSED};
    const KEY_V: &str = "DES=2020 CD3;|53439.00000000";
    const KEY_E: &str = "DES=2020 CD3;|W84|2453439.5000000000";

    /// 2020 CD3 around the start of its span: refused before it, tables after it (2015, 2099).
    fn span() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        let w = |key: &str, text: &str| tt::write(d.path(), key, text);
        w(KEY_V, VECTORS_REFUSED);
        w(KEY_E, OBSERVER_REFUSED);
        w("DES=2020 CD3;|500|2455264.5000000000", OBSERVER_REFUSED);
        w(
            "DES=2020 CD3;|57089.00000000",
            &tt::vectors(
                "(2020 CD3)",
                "2457089.500000000 = A.D. 2015-Mar-08 00:00:00.0000 TDB
 X =-7.020415691765686E-01 Y = 6.045647048829761E-01 Z = 2.456051108885881E-01
 VX=-1.203205068811139E-02 VY=-1.199558799207478E-02 VZ=-4.969260211051642E-03",
            ),
        );
        w(
            "DES=2020 CD3;|88000.00000000",
            &tt::vectors(
                "(2020 CD3)",
                "2488000.500000000 = A.D. 2099-Oct-24 00:00:00.0000 TDB
 X = 9.549748933945279E-01 Y =-2.463087486954575E-01 Z =-9.329140175271035E-02
 VX= 4.087213788662641E-03 VY= 1.532910014557455E-02 VZ= 6.665725902402282E-03",
            ),
        );
        d
    }

    /// The reader's TT offset for these reads: TT - TDB in days is -1.75e-8 near 2004 (the sent
    /// instant of the real request was MJD 53438.999999982496).
    fn tt_engine() -> FixedOffset {
        FixedOffset(1.5e-3)
    }

    fn outside(e: RefError) -> (String, String, &'static str) {
        match e {
            RefError::OutsideSpan {
                target,
                boundary,
                scale,
                ..
            } => (target, boundary, scale),
            other => panic!("expected OutsideSpan, got {other}"),
        }
    }

    fn refused_field(e: RefError) -> &'static str {
        match e {
            RefError::Refused { field, .. } => field,
            other => panic!("expected Refused, got {other:?}"),
        }
    }

    #[test]
    fn the_span_refusals_are_outside_span_and_the_tables_parse() {
        let tmp = span();
        let d = tmp.path();
        let v = read_vectors(d, CD3, 53439.0).unwrap_err();
        assert_eq!(
            outside(v.clone()),
            ("2020 CD3".into(), "2014-DEC-31 23:59:07.1839".into(), "TDB")
        );
        assert_eq!(
            v.no_reference_reason().unwrap(),
            "no JPL reference: Horizons has no ephemeris for 2020 CD3 before 2014-12-31 23:59:07 TDB"
        );
        for (obs, mjd) in [("W84", 53439.0), ("500", 55264.0)] {
            let e = read_observer(&tt_engine(), d, CD3, obs, mjd).unwrap_err();
            let (t, b, s) = outside(e);
            assert_eq!(
                (t.as_str(), b.as_str(), s),
                ("2020 CD3", "2014-DEC-31 23:59:07.1840", "TT"),
                "{obs}"
            );
        }
        // A distinct error from a missing file and from a refusal, and never a table's values.
        assert!(!matches!(
            v,
            RefError::Missing { .. } | RefError::Refused { .. }
        ));
        // The tables on the other side of the boundary parse as before (2015 and 2099).
        for mjd in [57089.0, 88000.0] {
            let r = read_vectors(d, CD3, mjd).unwrap();
            assert!(r.pos_au.iter().all(|x| x.is_finite()), "{mjd}");
        }
        // The plan's error for an initial state that is outside the span names the boundary.
        let msg = v.for_object("2020 CD3", InputProduct::HorizonsVectors);
        assert!(
            msg.contains("2020 CD3: ")
                && msg.contains("before 2014-12-31 23:59:07 TDB")
                && msg.contains("cannot be dropped"),
            "{msg}"
        );
    }

    /// Each check on its own, by mutating the refusal: the scale label, the instant, the
    /// target, and a message in another form. Each must be refused by name, and the unmutated
    /// refusal is accepted (so the checks can fail).
    #[test]
    fn a_span_refusal_failing_any_check_is_refused_by_name() {
        let (key_v, vec_text) = (KEY_V.to_string(), VECTORS_REFUSED.to_string());
        let (key_e, eph_text) = (KEY_E.to_string(), OBSERVER_REFUSED.to_string());
        let tt = 53439.0 - 1.75e-8;
        // The unmutated pair is accepted.
        assert!(matches!(
            parse_vectors("f", &key_v, &vec_text, 53439.0),
            Err(RefError::OutsideSpan { .. })
        ));
        assert!(matches!(
            parse_observer("f", &key_e, &eph_text, 53439.0, tt),
            Err(RefError::OutsideSpan { .. })
        ));
        // The scale label is not the table's.
        let e = parse_vectors("f", &key_v, &eph_text, 53439.0).unwrap_err();
        assert_eq!(refused_field(e), "span refusal scale");
        let e = parse_observer("f", &key_e, &vec_text, 53439.0, tt).unwrap_err();
        assert_eq!(refused_field(e), "span refusal scale");
        // The instant lies after the boundary (a 2015 epoch asked of a 2014 boundary).
        let e = parse_vectors("f", &key_v, &vec_text, 57089.0).unwrap_err();
        assert_eq!(refused_field(e), "span refusal instant");
        let e = parse_observer("f", &key_e, &eph_text, 57089.0, 57089.0).unwrap_err();
        assert_eq!(refused_field(e), "span refusal instant");
        // The target is another object.
        let other = key_v.replace("2020 CD3", "2020 XX1");
        let e = parse_vectors("f", &other, &vec_text, 53439.0).unwrap_err();
        assert_eq!(refused_field(e), "span refusal target");
        // A key that is not a `DES=...;` command has no target to check against.
        let e = parse_vectors("f", "101955;|53439.00000000", &vec_text, 53439.0).unwrap_err();
        assert_eq!(refused_field(e), "span refusal target");
        // Any other message, or the accepted one with a change, is a refusal of the table.
        for bad in [
            vec_text.replace("prior to", "after"),
            vec_text.replace("23:59:07.1839", "23:59:07.18"),
            vec_text.replace("TDB", "UTC"),
            vec_text.replace("DEC", "XXX"),
            vec_text.replace("DEC-31", "DEC-32"),
            format!("{} and more", vec_text.trim()),
            "No such object".to_string(),
        ] {
            let e = parse_vectors("f", &key_v, &bad, 53439.0).unwrap_err();
            assert_eq!(refused_field(e), "table", "{bad:?}");
        }
        // A response with a table is held to the table checks whatever else it says.
        let sneaky = format!("{}\n$$SOE\n$$EOE", vec_text.trim());
        assert_eq!(
            refused_field(parse_vectors("f", &key_v, &sneaky, 53439.0).unwrap_err()),
            "Reference frame",
            "a table is held to the table checks"
        );
    }

    /// The boundary is exact integers: the picoday just below the 2014-12-31 23:59:07.1839 TDB
    /// boundary is inside the span refusal, the instant at the boundary and one picoday after are
    /// not, and the calendar-to-MJD step is right at the epochs that matter.
    #[test]
    fn the_boundary_is_compared_as_exact_integers_in_its_own_scale() {
        assert_eq!(mjd_of_civil(1858, 11, 17), 0);
        assert_eq!(mjd_of_civil(2000, 1, 1), 51_544);
        assert_eq!(mjd_of_civil(2014, 12, 31), 57_022);
        assert_eq!(mjd_of_civil(2024, 2, 29), 60_369);
        let r = parse_span_refusal(
            "No ephemeris for target \"(2020 CD3)\" prior to A.D. 2014-DEC-31 23:59:07.1839 TDB",
        )
        .unwrap();
        assert_eq!(r.units, 57_022 * 864_000_000 + 863_471_839);
        let key = "DES=2020 CD3;|x";
        let text =
            "No ephemeris for target \"(2020 CD3)\" prior to A.D. 2014-DEC-31 23:59:07.1839 TDB";
        // The boundary in picodays is units * 1e12 / 864e6, which is not an integer: the last
        // picoday strictly below it is floor(units * 1e12 / 864e6) (the remainder is nonzero).
        let exact = r.units * 1_000_000_000_000;
        assert_ne!(
            exact % 864_000_000,
            0,
            "the boundary is not on the picoday grid"
        );
        let below = exact / 864_000_000;
        assert!(matches!(
            span_outcome("f", key, text, "TDB", below),
            RefError::OutsideSpan { .. }
        ));
        assert!(matches!(
            span_outcome("f", key, text, "TDB", below + 1),
            RefError::Refused {
                field: "span refusal instant",
                ..
            }
        ));
    }

    /// `NoEngine` has no time conversion: the reader names the failure, it does not fall back.
    #[test]
    fn an_engine_without_time_conversion_fails_the_observer_read_by_name() {
        let e = read_observer(
            &NoEngine,
            known().path(),
            command_of("Bennu"),
            "500",
            55562.0,
        )
        .unwrap_err();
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
        /// within the derived epoch bound of the TT instant of its TDB epoch. The largest offset is printed for the report.
        #[test]
        fn observer_epochs_match_the_requested_tt_instants_with_the_engines_conversion() {
            let ctx = ctx();
            let engine = ContextEngine(&ctx);
            let mut worst = 0.0f64;
            let encke = catalog_epoch("2P/Encke");
            for (name, obs, mjd) in [
                ("Apophis", "W84", 59215.0),
                ("Apophis", "500", 59215.0),
                ("Apophis", "W84", 53740.0),
                ("Bennu", "W84", 55562.0),
                ("Bennu", "500", 55562.0),
                ("2P/Encke", "W84", encke),
                ("2P/Encke", "500", encke),
            ] {
                let r = read_observer(
                    &engine,
                    &dir("fixtures/horizons"),
                    command_of(name),
                    obs,
                    mjd,
                )
                .unwrap_or_else(|e| panic!("{name} {obs} {mjd}: {e}"));
                worst = worst.max(r.epoch_offset_us.abs());
            }
            let limit = epoch_bound_days(2_460_000.0, 60_000.0) * 86_400.0e6;
            eprintln!(
                "largest printed-JDTT minus engine TT instant: {worst:.2} us (limit {limit:.1})"
            );
            assert!(worst < limit, "{worst} us");
        }

        /// The mislabelled tables are refused with the registered engine too.
        #[test]
        fn mislabelled_tables_are_refused_with_the_registered_engine() {
            let ctx = ctx();
            let engine = ContextEngine(&ctx);
            for obs in ["500", "W84"] {
                let bad = mislabelled();
                let e = read_observer(&engine, bad.path(), command_of("Bennu"), obs, 55562.0)
                    .unwrap_err()
                    .to_string();
                assert!(
                    e.contains("epoch scale mismatch: printed JDTT equals the TDB value"),
                    "{e}"
                );
            }
        }

        /// Review E14: a plan row carries no start of its own (`build_plan` never seeds one from
        /// Horizons); `apply_catalog_state` sets it from the catalog, and refuses by name an object
        /// whose SBDB record publishes no covariance, so no row can run from anything else.
        #[test]
        fn a_row_with_no_start_gets_the_catalog_state_and_an_object_without_one_is_refused_by_name()
        {
            let ctx = ctx();
            let sbdb = dir("fixtures/sbdb");
            let obj = filter_by_name(&["Apophis"])[0];
            let seed = crate::seed::load(obj.sbdb_query, &sbdb)
                .unwrap()
                .expect("a covariance");
            let mut row = crate::schema::ValidationResult::empty();
            row.object = "Apophis".into();
            row.test_type = "propagation".into();
            row.epoch_mjd_tdb = seed.epoch_mjd_tdb;
            assert!(row.ic_pos_au.is_none());
            let mut plan = vec![row];
            let done = crate::jpl_fit::apply_catalog_state(&ctx, &mut plan, &sbdb).unwrap();
            assert_eq!(done.rows_set, 1);
            assert!(plan[0].ic_pos_au.is_some() && plan[0].ic_vel_au_d.is_some());
            // An object the SBDB record gives no covariance (so no catalog state) cannot start a row.
            let bare = crate::catalog::all_objects()
                .into_iter()
                .find(|o| matches!(crate::seed::load(o.sbdb_query, &sbdb), Ok(None)));
            if let Some(o) = bare {
                let mut row = crate::schema::ValidationResult::empty();
                row.object = o.name.into();
                row.test_type = "ephemeris".into();
                let e = crate::jpl_fit::apply_catalog_state(&ctx, &mut [row], &sbdb).unwrap_err();
                assert!(e.contains(o.name) && e.contains("refused by name"), "{e}");
            }
        }

        /// The snapshot's vectors at each object's catalog epoch agree with the catalog state
        /// (SBDB's state converted by the engine) within the suite's 10 m bound. Both come from one
        /// mint, so they are a pair whatever is pinned.
        #[test]
        fn snapshot_vectors_at_the_catalog_epoch_agree_with_the_catalog_state_within_10_m() {
            let ctx = ctx();
            let sbdb = dir("fixtures/sbdb");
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
                let h = read_vectors(
                    &dir("fixtures/horizons"),
                    obj.horizons_command,
                    seed.epoch_mjd_tdb,
                )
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
