//! The like-for-like comparison cards of the summary layer.
//!
//! Propagation, ephemeris and their timing, orbit-determination timing and the
//! orbit-determination card compare each tool with empyrean on the cells (object by
//! horizon; orbit determination: objects) BOTH ran, and say how many of the
//! run's objects each ran. empyrean's own row is over every cell it ran.
//!
//! empyrean's numbers come from its no-uncertainty rows
//! ([`EMP_ACCURACY_ARM`](super::EMP_ACCURACY_ARM)), which start where every other
//! tool starts, from the same state at the plan's epoch. They never read the
//! first-order arm: that arm is seeded from JPL's own solution and covariance
//! and belongs to the Uncertainty card.
//!
//! Every statistic here is computed by [`stats`] on the report's percentile
//! convention, and rendered by one function, so the card, the disclosure on the
//! card and the Details table it links to print the same text.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use super::summary::{GAIA_FLOOR_MAS, axis_text};
use super::*;
use crate::schema::{NoReferenceRow, RefusedRow};

/// The cards' style: the dot-and-band lanes, the coverage column, the disclosure
/// rows and the 3 by 2 grid.
pub const CARDS_CSS: &str = include_str!("cards.css");

/// What a card measures, and so how its numbers read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    /// Position offset from JPL, km.
    Km,
    /// Sky offset from JPL, milliarcseconds.
    Mas,
    /// Wall time, milliseconds.
    Ms,
    /// Post-fit residual RMS, arcsec.
    Arcsec,
    /// Combined sigma-equivalent distance, a pure number of sigmas.
    Sigma,
}

/// Round to `d` decimal places; a negative `d` rounds to tens, hundreds, and so on.
fn round_to(x: f64, d: i32) -> f64 {
    if d >= 0 {
        let p = 10f64.powi(d);
        (x * p).round() / p
    } else {
        let p = 10f64.powi(-d);
        (x / p).round() * p
    }
}

/// Three significant figures, with a narrow no-break space between thousands from
/// five digits up (`595 000`).
pub fn sig3(x: f64) -> String {
    if x == 0.0 || !x.is_finite() {
        return if x == 0.0 {
            "0".to_string()
        } else {
            format!("{x}")
        };
    }
    let mut e = x.abs().log10().floor() as i32;
    let mut r = round_to(x, 2 - e);
    if r.abs() >= 10f64.powi(e + 1) {
        e += 1;
        r = round_to(x, 2 - e);
    }
    if e >= 2 {
        let n = r.round() as i64;
        let digits = n.abs().to_string();
        let body = if digits.len() > 4 {
            let mut out = String::new();
            for (i, c) in digits.chars().enumerate() {
                if i > 0 && (digits.len() - i).is_multiple_of(3) {
                    out.push('\u{202f}');
                }
                out.push(c);
            }
            out
        } else {
            digits
        };
        if n < 0 { format!("-{body}") } else { body }
    } else {
        format!("{:.*}", (2 - e).max(0) as usize, r)
    }
}

impl Unit {
    /// A number with its unit, three significant figures: metres below a
    /// kilometre, micro-arcseconds below a milliarcsecond and arcseconds from a
    /// thousand, milliseconds below a second.
    pub fn fmt(self, v: f64) -> String {
        match self {
            Unit::Km if v < 1.0 => format!("{} m", sig3(v * 1000.0)),
            Unit::Km => format!("{} km", sig3(v)),
            Unit::Mas if v < 1.0 => format!("{} {MICRO}as", sig3(v * 1000.0)),
            Unit::Mas if v < 1000.0 => format!("{} mas", sig3(v)),
            Unit::Mas => format!("{}\u{2033}", sig3(v / 1000.0)),
            Unit::Ms if v < 1000.0 => format!("{} ms", sig3(v)),
            Unit::Ms => format!("{} s", sig3(v / 1000.0)),
            Unit::Arcsec => format!("{}\u{2033}", sig3(v)),
            Unit::Sigma => format!("{}\u{3c3}", sig3(v)),
        }
    }

    /// The label of `10^decade` on this unit's axis.
    fn tick(self, decade: i32) -> String {
        match self {
            Unit::Km => axis_text(GridAxis::PropKm, decade),
            Unit::Mas => axis_text(GridAxis::EphMas, decade),
            Unit::Ms => axis_text(GridAxis::TimingMs, decade),
            Unit::Arcsec => axis_text(GridAxis::SepArcsec, decade),
            Unit::Sigma => {
                let v = 10f64.powi(decade);
                if decade < 0 {
                    format!("{v}σ")
                } else {
                    format!("{}σ", 10u64.pow(decade as u32))
                }
            }
        }
    }
}

/// A median and an upper percentile, with their text.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Stat {
    pub median: f64,
    pub p90: f64,
    pub median_text: String,
    pub p90_text: String,
}

/// The median and p90 of `vals` (finite values only) on the report's percentile
/// convention; `None` when there are none.
pub fn stats(vals: &[f64], unit: Unit) -> Option<Stat> {
    let mut v: Vec<f64> = vals.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    let (median, p90) = (percentile(&mut v, 0.5), percentile(&mut v, 0.9));
    Some(Stat {
        median,
        p90,
        median_text: unit.fmt(median),
        p90_text: unit.fmt(p90),
    })
}

/// A median as a Details cell: the p90 and the fits behind it on hover.
fn median_fact(st: &Stat, fits: &str) -> Fact {
    Fact {
        text: st.median_text.clone(),
        hover: format!("p90 {}, {fits}", st.p90_text),
    }
}

/// Objects of one population a tool did not run.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct NotRun {
    pub population: String,
    pub objects: Vec<String>,
}

/// One row of a card: a tool, or empyrean's own.
#[derive(Debug, Clone, Serialize)]
pub struct LflRow {
    pub slug: String,
    pub label: String,
    /// A word shown beside the name (`integrate only`).
    pub qualifier: Option<String>,
    /// The tool's median and p90 over the cells both ran; on empyrean's own row,
    /// over every cell empyrean ran.
    pub stat: Option<Stat>,
    /// empyrean's median and p90 over the same cells (equal to `stat` on its own row).
    pub emp_same: Option<Stat>,
    /// Objects the row has at least one cell for: the coverage count, defined once.
    pub objects: usize,
    /// Cells (object by horizon; orbit determination: objects) behind `stat`.
    pub cells: usize,
    /// Cells on which empyrean is closer to JPL by more than the tie margin
    /// ([`TIE_FRACTION`]); accuracy cards only.
    pub closer_cells: Option<usize>,
    /// Cells on which the two values differ by less than the tie margin: neither is closer.
    pub tie_cells: Option<usize>,
    /// Cells on which empyrean is farther from JPL by more than the tie margin.
    pub farther_cells: Option<usize>,
    pub not_run: Vec<NotRun>,
    /// Why each object the row did not run was not run, grouped by reason (the
    /// `population` field holds the reason); where present, the disclosure lists
    /// these instead of the populations.
    pub not_run_why: Vec<NotRun>,
    /// A named difference in what the row measures.
    pub note: Option<String>,
    /// Orbit determination: how many of the scored fits lie within JPL's 99.73% bound, the
    /// chi-square quantile for the fit's degrees of freedom (sigma_eq at most 1.83 for k = 6,
    /// 2.17 for k = 3; never sigma_eq at most 3), (within, of), shown on the card face beside
    /// the row's km numbers.
    pub within_bound: Option<(usize, usize)>,
    /// The row's facts in words (the combined metric, what a score could not use). The run
    /// summary (`summary.json`) carries them; the page never prints them.
    pub lines: Vec<String>,
    /// Orbit determination: the row's facts, one per column of the Details table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub od: Option<OdFacts>,
    /// Orbit determination: the tool cannot start a fit from observations alone and was started
    /// from an IOD-sized offset of JPL's orbit ([`crate::od_start`]). Its marks are drawn in
    /// another tone with hatching, labelled "needed help to start", and the card carries the
    /// legend.
    #[serde(default)]
    pub needed_help: bool,
}

/// A value the page prints, and what its hover says.
#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct Fact {
    pub text: String,
    pub hover: String,
}

/// What the orbit-determination Details print of one row, a column each.
#[derive(Debug, Clone, Default, Serialize)]
pub struct OdFacts {
    /// Where the fits start; the hover gives the reason and the range of the offsets.
    pub start: Option<Fact>,
    /// The non-gravitational model; the hover gives the treatments the fits were carried under.
    pub model: Option<Fact>,
    /// Median distance from JPL in JPL's own sigma.
    pub sigma_jpl: Option<Fact>,
    /// Fits within JPL's 99.73% bound.
    pub within: Option<Fact>,
    /// Median distance under the tool's covariance and JPL's together.
    pub combined: Option<Fact>,
    /// Median offset on the objects JPL fits with gravity alone, and on those with more terms.
    pub gravity_only: Option<Fact>,
    pub nongrav: Option<Fact>,
}

/// A shared log axis.
#[derive(Debug, Clone, Serialize)]
pub struct Axis {
    pub lo_decade: i32,
    pub hi_decade: i32,
    /// (decade, label) of each tick.
    pub ticks: Vec<(i32, String)>,
    /// A reference floor, where the axis has one: (value, label).
    pub floor: Option<(f64, String)>,
}

/// One like-for-like card.
#[derive(Debug, Clone, Serialize)]
pub struct LflCard {
    pub anchor: String,
    pub title: String,
    pub subtitle: String,
    pub unit: Unit,
    /// The run's objects the coverage column counts against.
    pub total: usize,
    /// What a cell is, for the disclosure and the Details table.
    pub cell_label: String,
    /// Facts about empyrean's own rows, behind the disclosure.
    pub empyrean_notes: Vec<String>,
    pub axis: Option<Axis>,
    pub empyrean: LflRow,
    pub tools: Vec<LflRow>,
    /// Tools that ran but are left out of this card's comparison (label, why). The card does not
    /// print them: the Known exceptions strip names each once.
    pub not_compared: Vec<(String, String)>,
}

/// The rows with no JPL reference over the run, every test type, by object in object order:
/// (object, rows, the boundary dates their reasons name). Empty when the run dropped none.
pub fn no_reference_by_object(rows: &[NoReferenceRow]) -> Vec<(String, usize, Vec<String>)> {
    let mut by_object: BTreeMap<&str, (usize, BTreeSet<String>)> = BTreeMap::new();
    for r in rows {
        let e = by_object.entry(r.object.as_str()).or_default();
        e.0 += 1;
        // The boundary's date, from the reason (`... before 2014-12-31 23:59:07 TDB`).
        let date = r
            .reason
            .split_once(" before ")
            .and_then(|(_, t)| t.split_whitespace().next())
            .unwrap_or("its span's start");
        e.1.insert(date.to_string());
    }
    by_object
        .into_iter()
        .map(|(object, (n, dates))| (object.to_string(), n, dates.into_iter().collect()))
        .collect()
}

/// The rows the reference engine refused over the run, every test type and method, by object in
/// object order: (object, rows by test type in the test type's order).
pub fn engine_refused_by_object(rows: &[RefusedRow]) -> Vec<(String, Vec<(String, usize)>)> {
    let mut by_object: BTreeMap<&str, BTreeMap<&str, usize>> = BTreeMap::new();
    for r in rows {
        *by_object
            .entry(r.object.as_str())
            .or_default()
            .entry(r.test_type.as_str())
            .or_default() += 1;
    }
    by_object
        .into_iter()
        .map(|(o, m)| {
            (
                o.to_string(),
                m.into_iter().map(|(t, n)| (t.to_string(), n)).collect(),
            )
        })
        .collect()
}

/// A message with every run of digits masked: two messages that differ only in their numbers
/// share it. It builds the grouping key only; nothing printed is masked.
fn mask_digits(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len());
    let mut in_run = false;
    for c in msg.chars() {
        if c.is_ascii_digit() {
            if !in_run {
                out.push('#');
            }
            in_run = true;
        } else {
            in_run = false;
            out.push(c);
        }
    }
    out
}

/// One object's distinct engine messages, grouped by template: (the first message of the group
/// in sort order, verbatim; how many more differ only in their numbers).
pub fn refused_message_groups(rows: &[RefusedRow]) -> Vec<(String, Vec<(String, usize)>)> {
    let mut by_object: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for r in rows {
        by_object
            .entry(r.object.as_str())
            .or_default()
            .insert(r.reason.as_str());
    }
    by_object
        .into_iter()
        .map(|(object, reasons)| {
            let mut groups: BTreeMap<String, Vec<&str>> = BTreeMap::new();
            for m in reasons {
                groups.entry(mask_digits(m)).or_default().push(m);
            }
            let mut out: Vec<(String, usize)> = groups
                .into_values()
                .map(|v| (v[0].to_string(), v.len() - 1))
                .collect();
            out.sort();
            (object.to_string(), out)
        })
        .collect()
}

/// The anchor of the one Details block that holds the engine's messages.
pub const REFUSED_ANCHOR: &str = "refused-messages";

/// The Details line of the engine's refusals: each object with its row count, the engine's distinct
/// messages verbatim on hover, those that differ only in their numbers under one example. Empty
/// when the engine refused nothing.
pub fn refused_messages_html(rows: &[RefusedRow]) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for r in rows {
        *counts.entry(r.object.as_str()).or_default() += 1;
    }
    let items: Vec<String> = refused_message_groups(rows)
        .into_iter()
        .map(|(object, groups)| {
            let said: Vec<String> = groups
                .into_iter()
                .map(|(msg, more)| match more {
                    0 => msg,
                    n => format!("{msg} (and {n} more that differ only in their numbers)"),
                })
                .collect();
            let n = counts.get(object.as_str()).copied().unwrap_or(0);
            format!(
                "<tr class=\"gsub\"><td class=\"gtool\">{}</td><td class=\"r1c\">{}</td></tr>",
                esc(&object),
                hover_html(&n.to_string(), &said.join("\n"))
            )
        })
        .collect();
    format!(
        "<div class=\"grid-scroll\" id=\"{REFUSED_ANCHOR}\"><table class=\"agrid r1grid lfl\" data-lfl=\"refused\"><thead><tr><th class=\"gobj\">object</th><th>rows refused</th></tr></thead><tbody>{}</tbody></table></div>",
        items.join("")
    )
}

/// Text whose reason is on hover: the one way the page carries a reason beside a name.
fn hover_html(text: &str, hover: &str) -> String {
    if hover.is_empty() {
        return esc(text);
    }
    format!("<span title=\"{}\">{}</span>", esc(hover), esc(text))
}

/// The hover of a coverage count: each object the row did not run, with its reason.
fn not_run_hover(r: &LflRow) -> String {
    let groups = if r.not_run_why.is_empty() {
        &r.not_run
    } else {
        &r.not_run_why
    };
    let lines: Vec<String> = groups
        .iter()
        .map(|g| format!("{}: {}", g.objects.join(", "), g.population))
        .collect();
    lines.join("\n")
}

/// The names a disclosure prints before it folds the rest into a count.
const NAMES_SHOWN: usize = 6;

/// The objects a row did not run, each once, its reasons on hover; past [`NAMES_SHOWN`] the rest
/// are a count with the names on its hover. Empty when it ran them all.
fn not_run_html(r: &LflRow) -> String {
    let groups = if r.not_run_why.is_empty() {
        &r.not_run
    } else {
        &r.not_run_why
    };
    let mut objects: Vec<(&str, Vec<&str>)> = Vec::new();
    for g in groups {
        for o in &g.objects {
            match objects.iter_mut().find(|(name, _)| name == o) {
                Some((_, why)) => why.push(&g.population),
                None => objects.push((o, vec![&g.population])),
            }
        }
    }
    let shown = if objects.len() > NAMES_SHOWN + 1 {
        NAMES_SHOWN
    } else {
        objects.len()
    };
    let mut parts: Vec<String> = objects[..shown]
        .iter()
        .map(|(o, why)| hover_html(o, &why.join("; ")))
        .collect();
    if shown < objects.len() {
        let rest: Vec<&str> = objects[shown..].iter().map(|(o, _)| *o).collect();
        parts.push(hover_html(
            &format!("{} more", rest.len()),
            &rest.join(", "),
        ));
    }
    parts.join(", ")
}

/// Tools that propagate their own orbit fit instead of JPL's catalog state. find_orb's
/// non-interactive `fo` has no supported way to start from a given state without fitting,
/// so on the accuracy cards its rows are named and left out of the same-objects comparison.
const OWN_FIT_TOOLS: [&str; 1] = ["findorb"];
const OWN_FIT_WHY: &str = "propagates its own orbit fit, not JPL's state";

/// Why a tool every one of whose rows is excluded is left out: the one reason when a single one
/// covers every object it ran, else the reasons' leading kinds (the text before the first `: `),
/// each once, joined by `, `.
fn excluded_why<'a>(reasons: impl Iterator<Item = &'a String>) -> String {
    let reasons: Vec<&String> = reasons.collect();
    if let [one] = reasons.as_slice() {
        return (*one).clone();
    }
    let mut kinds: Vec<&str> = Vec::new();
    for r in reasons {
        let kind = r.split(": ").next().unwrap_or(r);
        if !kinds.contains(&kind) {
            kinds.push(kind);
        }
    }
    kinds.join(", ")
}

/// How the cells of one object and horizon are reduced over observers.
#[derive(Debug, Clone, Copy)]
pub enum Reduce {
    Mean,
    Median,
}

fn reduce(mut v: Vec<f64>, how: Reduce) -> f64 {
    match how {
        Reduce::Mean => v.iter().sum::<f64>() / v.len() as f64,
        // The report's own median: the percentile function every statistic here uses.
        Reduce::Median => percentile(&mut v, 0.5),
    }
}

/// (object, horizon in whole days, observer; empty when the row has none).
pub type CellKey = (String, i64, String);
type CellVals = BTreeMap<CellKey, f64>;

fn cell_key(r: &ValidationResult) -> CellKey {
    (
        r.object.clone(),
        r.dt_days as i64,
        r.observer.clone().unwrap_or_default(),
    )
}

/// The line every object-by-horizon card carries about how a cell is read.
const CELL_AGGREGATION_NOTE: &str = "a cell is one object at one horizon; where it has several rows (observing sites, replicas) its value is the mean of them, for empyrean and for every tool alike";

/// One value per cell from the rows that fall in it: the MEAN of the rows' finite values. The one
/// aggregation both empyrean's cells ([`emp_cells`]) and every tool's ([`tool_cells_of`]) use, so a
/// cell reads the same way for both (empyrean's was a mean over rows and a tool's the first row,
/// review E14); the cards' disclosure says which.
fn mean_cells(acc: BTreeMap<CellKey, Vec<f64>>) -> CellVals {
    acc.into_iter()
        .map(|(k, v)| (k, v.iter().sum::<f64>() / v.len() as f64))
        .collect()
}

/// The objects some row of `test_type` marks unsupported for empyrean (a term in JPL's model the
/// engine cannot hold): read off the rows, never a list of names.
fn objects_excluded_for_empyrean<'a>(
    results: &'a [ValidationResult],
    test_type: &str,
) -> BTreeSet<&'a str> {
    results
        .iter()
        .filter(|r| r.test_type == test_type && r.unsupported_by("empyrean").is_some())
        .map(|r| r.object.as_str())
        .collect()
}

/// empyrean's cells: the rust channel's rows of `test_type` on `arm`
/// (`None` = the untagged row), a cell with several rows meaned ([`mean_cells`]).
fn emp_cells(
    results: &[ValidationResult],
    test_type: &str,
    arm: Option<&str>,
    f: &dyn Fn(&ValidationResult) -> Option<f64>,
) -> CellVals {
    // The run marks the objects empyrean cannot hold JPL's model of on the merged rows (the
    // reference channel's), not on the rust channel's own: an object any row of this test type
    // marks leaves empyrean's cells on every arm, whichever row carries the mark.
    let excluded = objects_excluded_for_empyrean(results, test_type);
    let mut acc: BTreeMap<CellKey, Vec<f64>> = BTreeMap::new();
    for r in results {
        if r.channel == "rust"
            && r.test_type == test_type
            && r.propagation_uncertainty.as_deref() == arm
            && r.unsupported_by("empyrean").is_none()
            && !excluded.contains(r.object.as_str())
            && let Some(v) = f(r).filter(|v| v.is_finite())
        {
            acc.entry(cell_key(r)).or_default().push(v);
        }
    }
    mean_cells(acc)
}

/// A tool's cells: the reference channel's rows of `test_type` on the same arm
/// as empyrean's, where the merge folded the tool's value; a cell with several rows is their mean
/// ([`mean_cells`], the aggregation empyrean's cells use too; the merge copies a tool's value onto
/// every row of its object, so rows of one cell agree unless a merge wrote them differently).
/// The like-for-like cards read every tool's value off the reference channel's (`core`) rows.
/// Without them the cards would render with no tools and no word about it: that is a failure by
/// name, not an empty report.
pub fn require_reference_channel(results: &[ValidationResult]) -> Result<(), String> {
    if results.iter().any(|r| r.channel == REFERENCE_CHANNEL) {
        Ok(())
    } else {
        Err(format!(
            "the reference channel `{REFERENCE_CHANNEL}` is absent from the results: the \
             like-for-like cards read every tool's value from its rows and would render with no \
             tools; refusing to render"
        ))
    }
}

/// Refuse a run that timed empyrean's no-uncertainty propagation with detection on and never
/// on the detection-off arm the timing card reads ([`EMP_TIMING_ARM`]): the card would show no
/// empyrean time at all, or (read off the production arm) a time that includes work no other tool
/// does. A failure by name, not an empty card.
pub fn require_timing_arm(results: &[ValidationResult]) -> Result<(), String> {
    let has = |arm: &str| {
        results.iter().any(|r| {
            r.channel == "rust"
                && r.test_type == "propagation"
                && r.propagation_uncertainty.as_deref() == Some(arm)
        })
    };
    if has(EMP_ACCURACY_ARM) && !has(EMP_TIMING_ARM) {
        Err(format!(
            "the rust channel carries `{EMP_ACCURACY_ARM}` propagation rows but none on \
             `{EMP_TIMING_ARM}`: the propagation timing card compares empyrean's detection-off arm \
             with every tool and would render no empyrean time; refusing to render"
        ))
    } else {
        Ok(())
    }
}

/// The channel whose rows carry the tools' merged values.
const REFERENCE_CHANNEL: &str = "core";

fn tool_cells(
    results: &[ValidationResult],
    test_type: &str,
    arm: Option<&str>,
    f: &dyn Fn(&ValidationResult) -> Option<f64>,
) -> CellVals {
    tool_cells_of(results, test_type, arm, None, f)
}

/// A tool's cells, leaving out every row the tool is named unsupported on (`excluded_for`): a
/// row excluded for its force model or its sky convention is no cell, whatever number a runner
/// wrote on it. The leaving-out is reported by [`excluded_rows`], never silent.
fn tool_cells_of(
    results: &[ValidationResult],
    test_type: &str,
    arm: Option<&str>,
    excluded_for: Option<&str>,
    f: &dyn Fn(&ValidationResult) -> Option<f64>,
) -> CellVals {
    let mut acc: BTreeMap<CellKey, Vec<f64>> = BTreeMap::new();
    for r in results {
        if r.channel == REFERENCE_CHANNEL
            && r.test_type == test_type
            && r.propagation_uncertainty.as_deref() == arm
            && excluded_for.is_none_or(|t| r.unsupported_by(t).is_none())
            && let Some(v) = f(r).filter(|v| v.is_finite())
        {
            acc.entry(cell_key(r)).or_default().push(v);
        }
    }
    mean_cells(acc)
}

/// The objects a tool is named unsupported on, on the rows of one card, grouped by the tool's
/// reason (the first line of it): `reason -> objects`.
fn excluded_rows(
    results: &[ValidationResult],
    test_type: &str,
    arm: Option<&str>,
    tool: &str,
) -> BTreeMap<String, BTreeSet<String>> {
    let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for r in results {
        if r.channel == REFERENCE_CHANNEL
            && r.test_type == test_type
            && r.propagation_uncertainty.as_deref() == arm
            && let Some(why) = r.unsupported_by(tool)
        {
            out.entry(why.lines().next().unwrap_or("").to_string())
                .or_default()
                .insert(r.object.clone());
        }
    }
    out
}

/// Two values closer than this fraction of the larger are a tie: neither is closer to JPL.
pub const TIE_FRACTION: f64 = 0.05;

/// How empyrean's value compares with a tool's on one cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CellVerdict {
    Closer,
    Tie,
    Farther,
}

/// The verdict on one cell: a tie when the values differ by under [`TIE_FRACTION`] of the
/// larger, else the smaller is closer to JPL.
fn cell_verdict(tool: f64, emp: f64) -> CellVerdict {
    let larger = tool.abs().max(emp.abs());
    if (tool - emp).abs() < TIE_FRACTION * larger || larger == 0.0 {
        CellVerdict::Tie
    } else if emp < tool {
        CellVerdict::Closer
    } else {
        CellVerdict::Farther
    }
}

fn count_cells(pairs: &[PairedCell], v: CellVerdict) -> usize {
    pairs
        .iter()
        .filter(|(_, t, e)| cell_verdict(*t, *e) == v)
        .count()
}

/// One (object, horizon) cell with the tool's and empyrean's value, each reduced
/// over the observers BOTH ran.
type PairedCell = ((String, i64), f64, f64);

/// The cells both ran. Keys that carry an observer are matched per observer
/// first, so a tool that ran one site is compared with empyrean on that site.
fn paired(tool: &CellVals, emp: &CellVals, how: Reduce) -> Vec<PairedCell> {
    let mut acc: BTreeMap<(String, i64), (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    for (k, tv) in tool {
        if let Some(ev) = emp.get(k) {
            let e = acc.entry((k.0.clone(), k.1)).or_default();
            e.0.push(*tv);
            e.1.push(*ev);
        }
    }
    acc.into_iter()
        .map(|(k, (t, e))| (k, reduce(t, how), reduce(e, how)))
        .collect()
}

/// empyrean's cells, each reduced over every observer it ran.
fn emp_reduced(emp: &CellVals, how: Reduce) -> Vec<((String, i64), f64)> {
    let mut acc: BTreeMap<(String, i64), Vec<f64>> = BTreeMap::new();
    for (k, v) in emp {
        acc.entry((k.0.clone(), k.1)).or_default().push(*v);
    }
    acc.into_iter().map(|(k, v)| (k, reduce(v, how))).collect()
}

/// The population of every object in the run.
fn populations(results: &[ValidationResult]) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for r in results {
        m.entry(r.object.clone())
            .or_insert_with(|| r.population.clone());
    }
    m
}

/// `objects`, grouped by population in the report's population order.
fn group_not_run(objects: &BTreeSet<String>, pops: &BTreeMap<String, String>) -> Vec<NotRun> {
    let mut by: BTreeMap<(usize, String), Vec<String>> = BTreeMap::new();
    for o in objects {
        let pop = pops.get(o).cloned().unwrap_or_default();
        by.entry((population_rank(&pop), pop))
            .or_default()
            .push(o.clone());
    }
    by.into_iter()
        .map(|((_, population), objects)| NotRun {
            population,
            objects,
        })
        .collect()
}

/// A tool's qualifier and note on a card.
type ToolNote = (Option<&'static str>, Option<&'static str>);

/// What a tool contributes to a card: its slug and label, a qualifier and note,
/// and its cells.
struct ToolCells {
    slug: &'static str,
    label: String,
    qualifier: Option<&'static str>,
    note: Option<&'static str>,
    cells: CellVals,
    /// empyrean's cells for THIS row where they are not the card's own (a
    /// position-only row compared at the plan epoch).
    emp_cells: Option<CellVals>,
    /// The objects the tool is named unsupported on (force model, sky convention, a
    /// self-perturber), by reason: they are no cell, and the card says why.
    excluded: BTreeMap<String, BTreeSet<String>>,
}

/// The registry externals a card shows, in registry order (the registry holds one
/// adam-core, the Rust API).
fn registry_tools() -> impl Iterator<Item = &'static crate::tool_registry::ToolSpec> {
    crate::tool_registry::externals()
}

/// Everything a card is built from.
struct CardSpec<'a> {
    anchor: &'a str,
    title: &'a str,
    subtitle: &'a str,
    unit: Unit,
    cell_label: &'a str,
    empyrean_notes: Vec<String>,
    floor: Option<(f64, &'a str)>,
    closer: bool,
    how: Reduce,
    /// The objects the coverage counts against where that is more than the objects
    /// empyrean has a cell for (an object empyrean's own fit was refused on is still
    /// one of the run's objects).
    total: Option<usize>,
    /// The objects empyrean's own cells leave out because JPL's model of them has a term the
    /// engine cannot hold, by reason (the object leaves the card for every tool).
    empyrean_excluded: BTreeMap<String, BTreeSet<String>>,
}

/// The reason on an object a tool has no number for and gave none for.
const NO_NUMBER: &str = "no number in this run";

/// Build one card from empyrean's cells and each tool's cells.
fn build_card(
    spec: CardSpec<'_>,
    emp: &CellVals,
    tools: Vec<ToolCells>,
    pops: &BTreeMap<String, String>,
) -> LflCard {
    let emp_cells_all = emp_reduced(emp, spec.how);
    let emp_objects: BTreeSet<String> = emp_cells_all.iter().map(|(k, _)| k.0.clone()).collect();
    // The denominator is the run's objects, so an object empyrean has no cell for shows as its miss.
    let total = spec
        .total
        .unwrap_or_else(|| pops.len().max(emp_objects.len()));
    let emp_vals: Vec<f64> = emp_cells_all.iter().map(|(_, v)| *v).collect();
    let own = stats(&emp_vals, spec.unit);
    let empyrean = LflRow {
        slug: "empyrean".into(),
        label: "empyrean".into(),
        qualifier: None,
        stat: own.clone(),
        emp_same: own,
        objects: emp_objects.len(),
        cells: emp_cells_all.len(),
        closer_cells: None,
        tie_cells: None,
        farther_cells: None,
        not_run: Vec::new(),
        not_run_why: spec
            .empyrean_excluded
            .iter()
            .map(|(why, objects)| NotRun {
                population: why.clone(),
                objects: objects.iter().cloned().collect(),
            })
            .collect(),
        note: None,
        within_bound: None,
        lines: Vec::new(),
        od: None,
        needed_help: false,
    };
    let mut rows = Vec::new();
    let mut not_compared = Vec::new();
    for t in tools {
        if spec.closer && OWN_FIT_TOOLS.contains(&t.slug) {
            not_compared.push((t.label, OWN_FIT_WHY.to_string()));
            continue;
        }
        let emp_for = t.emp_cells.as_ref().unwrap_or(emp);
        let pairs = paired(&t.cells, emp_for, spec.how);
        if pairs.is_empty() {
            // A tool every one of whose rows is excluded is named with the reasons.
            if t.cells.is_empty() && !t.excluded.is_empty() {
                not_compared.push((t.label, excluded_why(t.excluded.keys())));
                continue;
            }
            // A tool with cells but none shared with empyrean is named, never dropped.
            if !t.cells.is_empty() {
                not_compared.push((t.label, "no objects shared with empyrean".to_string()));
            }
            continue;
        }
        let objs: BTreeSet<String> = pairs.iter().map(|(k, _, _)| k.0.clone()).collect();
        let tv: Vec<f64> = pairs.iter().map(|(_, t, _)| *t).collect();
        let ev: Vec<f64> = pairs.iter().map(|(_, _, e)| *e).collect();
        let not_run: BTreeSet<String> = emp_objects.difference(&objs).cloned().collect();
        // Every object behind the coverage count's gap, by reason: an object with a cell ran,
        // whatever other rows of it the tool was named unsupported on; one with neither a cell nor
        // a reason is named too, so the names always add up to the count.
        let mut why: BTreeMap<String, BTreeSet<String>> = t
            .excluded
            .into_iter()
            .chain(
                spec.empyrean_excluded
                    .iter()
                    .map(|(w, objects)| (format!("not run by empyrean: {w}"), objects.clone())),
            )
            .map(|(w, objects)| (w, objects.difference(&objs).cloned().collect()))
            .collect();
        let named: BTreeSet<String> = why.values().flatten().cloned().collect();
        why.insert(
            NO_NUMBER.to_string(),
            not_run.difference(&named).cloned().collect(),
        );
        why.retain(|_, objects| !objects.is_empty());
        rows.push(LflRow {
            slug: t.slug.to_string(),
            label: t.label,
            qualifier: t.qualifier.map(str::to_string),
            stat: stats(&tv, spec.unit),
            emp_same: stats(&ev, spec.unit),
            objects: objs.len(),
            cells: pairs.len(),
            closer_cells: spec
                .closer
                .then(|| count_cells(&pairs, CellVerdict::Closer)),
            tie_cells: spec.closer.then(|| count_cells(&pairs, CellVerdict::Tie)),
            farther_cells: spec
                .closer
                .then(|| count_cells(&pairs, CellVerdict::Farther)),
            not_run: group_not_run(&not_run, pops),
            // The objects the tool was named unsupported on, by the reason: the disclosure lists
            // these instead of the populations.
            not_run_why: why
                .into_iter()
                .map(|(why, objects)| NotRun {
                    population: why,
                    objects: objects.into_iter().collect(),
                })
                .collect(),
            note: t.note.map(str::to_string),
            within_bound: None,
            lines: Vec::new(),
            od: None,
            needed_help: false,
        });
    }
    let axis = axis_of(spec.unit, &empyrean, &rows, spec.floor);
    // Say how a cell is read, once, for the cards whose cells are object-by-horizon values.
    let mut empyrean_notes = spec.empyrean_notes;
    if spec.cell_label.starts_with("cells") {
        empyrean_notes.push(CELL_AGGREGATION_NOTE.to_string());
    }
    LflCard {
        anchor: spec.anchor.into(),
        title: spec.title.into(),
        subtitle: spec.subtitle.into(),
        unit: spec.unit,
        total,
        cell_label: spec.cell_label.into(),
        empyrean_notes,
        axis,
        empyrean,
        tools: rows,
        not_compared,
    }
}

/// The shared log axis of a card: the decades that hold every mark, at most
/// five ticks, ending on a tick.
fn axis_of(unit: Unit, emp: &LflRow, tools: &[LflRow], floor: Option<(f64, &str)>) -> Option<Axis> {
    let mut vals: Vec<f64> = Vec::new();
    for r in std::iter::once(emp).chain(tools) {
        for s in [&r.stat, &r.emp_same].into_iter().flatten() {
            vals.extend([s.median, s.p90]);
        }
    }
    vals.extend(floor.map(|f| f.0));
    let vals: Vec<f64> = vals
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    let lo = vals.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    let lo_d = lo.log10().floor() as i32;
    let mut hi_d = hi.log10().ceil() as i32;
    if hi_d <= lo_d {
        hi_d = lo_d + 1;
    }
    let span = hi_d - lo_d;
    let step = ((span + 3) / 4).max(1);
    let hi_d = lo_d + step * ((span + step - 1) / step);
    let ticks = (0..=((hi_d - lo_d) / step))
        .map(|i| {
            let d = lo_d + i * step;
            (d, unit.tick(d))
        })
        .collect();
    Some(Axis {
        lo_decade: lo_d,
        hi_decade: hi_d,
        ticks,
        floor: floor.map(|(v, l)| (v, l.to_string())),
    })
}

// ───────────────────────── the five tool cards ─────────────────────────

fn tools_of(
    results: &[ValidationResult],
    test_type: &str,
    arm: Option<&str>,
    pick: &dyn Fn(&crate::tool_registry::ToolSpec) -> Option<Field>,
    scale: f64,
    per_tool_note: &dyn Fn(&str) -> ToolNote,
) -> Vec<ToolCells> {
    registry_tools()
        .filter_map(|spec| {
            let f = pick(spec)?;
            let cells = tool_cells_of(results, test_type, arm, Some(spec.slug), &|r| {
                (f.get)(r).map(|v| v * scale)
            });
            let excluded = excluded_rows(results, test_type, arm, spec.slug);
            // A tool with no cell and no named exclusion has nothing to say here; one whose
            // every row is excluded is named, never dropped.
            if cells.is_empty() && excluded.is_empty() {
                return None;
            }
            let (qualifier, note) = per_tool_note(spec.slug);
            Some(ToolCells {
                slug: spec.slug,
                label: spec.label.to_string(),
                qualifier,
                note,
                cells,
                emp_cells: None,
                excluded,
            })
        })
        .collect()
}

const NO_UNCERTAINTY_NOTE: &str = "no-uncertainty rows: the same starting state as every tool";

/// The propagation accuracy card.
pub fn propagation_card(results: &[ValidationResult], pops: &BTreeMap<String, String>) -> LflCard {
    let arm = Some(EMP_ACCURACY_ARM);
    let emp = emp_cells(results, "propagation", arm, &|r| r.emp_vs_horizons_km);
    let tools = tools_of(
        results,
        "propagation",
        arm,
        &|s| s.prop_vs_jpl,
        1.0,
        &|_| (None, None),
    );
    build_card(
        CardSpec {
            anchor: "s02",
            title: "Propagation vs JPL",
            subtitle: "position offset vs JPL Horizons",
            unit: Unit::Km,
            cell_label: "cells, object by horizon",
            empyrean_notes: vec![NO_UNCERTAINTY_NOTE.to_string()],
            floor: None,
            closer: true,
            how: Reduce::Mean,
            total: None,
            empyrean_excluded: excluded_rows(results, "propagation", arm, "empyrean"),
        },
        &emp,
        tools,
        pops,
    )
}

/// The ephemeris accuracy card; the cell is an object and horizon, meaned over the
/// observers both ran.
pub fn ephemeris_card(results: &[ValidationResult], pops: &BTreeMap<String, String>) -> LflCard {
    let arm = Some(EMP_ACCURACY_ARM);
    let emp = emp_cells(results, "ephemeris", arm, &|r| {
        r.separation_arcsec.map(|v| v * 1e3)
    });
    let tools = tools_of(results, "ephemeris", arm, &|s| s.eph_sep, 1e3, &|_| {
        (None, None)
    });
    build_card(
        CardSpec {
            anchor: "s06",
            title: "Ephemeris vs JPL",
            subtitle: "sky offset vs JPL Horizons",
            unit: Unit::Mas,
            cell_label: "cells, object by horizon",
            empyrean_notes: vec![
                NO_UNCERTAINTY_NOTE.to_string(),
                "mean over the observers both ran".to_string(),
            ],
            floor: Some((GAIA_FLOOR_MAS, "Gaia single-frame floor")),
            closer: true,
            how: Reduce::Mean,
            total: None,
            empyrean_excluded: excluded_rows(results, "ephemeris", arm, "empyrean"),
        },
        &emp,
        tools,
        pops,
    )
}

fn timing_notes(slug: &str) -> ToolNote {
    match slug {
        "assist" => (
            Some("integrate only"),
            Some("integrate only: the integration call, no construction or detection"),
        ),
        _ => (None, None),
    }
}

/// The arm empyrean's propagation timing reads: the plain flight, per-step
/// close-approach detection off, the whole call. No tool detects events, so the
/// production `detection_on` arm (the accuracy cards' arm) times work no tool
/// does.
pub const EMP_TIMING_ARM: &str = crate::schema::uncertainty_modes::NONE_DETECTION_OFF;

/// The propagation timing card. Every tool's value is the one on the accuracy arm's reference
/// row; empyrean's is its detection-off arm ([`EMP_TIMING_ARM`]).
pub fn propagation_timing_card(
    results: &[ValidationResult],
    pops: &BTreeMap<String, String>,
) -> LflCard {
    let arm = Some(EMP_ACCURACY_ARM);
    let emp = emp_cells(results, "propagation", Some(EMP_TIMING_ARM), &|r| {
        r.emp_time_ms
    });
    let tools = tools_of(results, "propagation", arm, &|s| s.time, 1.0, &timing_notes);
    build_card(
        CardSpec {
            anchor: "s-prop-c",
            title: "Propagation timing",
            subtitle: "wall time per call",
            unit: Unit::Ms,
            cell_label: "cells, object by horizon",
            empyrean_notes: vec![NO_UNCERTAINTY_NOTE.to_string()],
            floor: None,
            closer: false,
            how: Reduce::Median,
            total: None,
            empyrean_excluded: excluded_rows(results, "propagation", arm, "empyrean"),
        },
        &emp,
        tools,
        pops,
    )
}

/// The ephemeris timing card; the cell is an object and horizon, the median over
/// the observers both ran.
pub fn ephemeris_timing_card(
    results: &[ValidationResult],
    pops: &BTreeMap<String, String>,
) -> LflCard {
    let arm = Some(EMP_ACCURACY_ARM);
    let emp = emp_cells(results, "ephemeris", arm, &|r| r.emp_time_ms);
    let tools = tools_of(results, "ephemeris", arm, &|s| s.time, 1.0, &|_| {
        (None, None)
    });
    build_card(
        CardSpec {
            anchor: "s-eph-c",
            title: "Ephemeris timing",
            subtitle: "wall time per call",
            unit: Unit::Ms,
            cell_label: "cells, object by horizon",
            empyrean_notes: vec![
                NO_UNCERTAINTY_NOTE.to_string(),
                "median over the observers both ran".to_string(),
            ],
            floor: None,
            closer: false,
            how: Reduce::Median,
            total: None,
            empyrean_excluded: excluded_rows(results, "ephemeris", arm, "empyrean"),
        },
        &emp,
        tools,
        pops,
    )
}

/// The orbit-determination rows both timing and RMS read: every tool's plain fit.
/// empyrean's is the untagged OD row (no uncertainty method), the OD test before
/// the method axis; its wall time is the fit's, the same on every method row.
fn od_emp_cells(
    results: &[ValidationResult],
    f: &dyn Fn(&ValidationResult) -> Option<f64>,
) -> CellVals {
    emp_cells(results, "orbit_determination", None, f)
}

/// The reference channel's plain orbit-determination row of each object (no uncertainty method),
/// which carries every tool's merged fit.
fn plain_od_rows(results: &[ValidationResult]) -> BTreeMap<&str, &ValidationResult> {
    results
        .iter()
        .filter(|r| {
            r.channel == REFERENCE_CHANNEL
                && r.test_type == "orbit_determination"
                && r.propagation_uncertainty.is_none()
        })
        .map(|r| (r.object.as_str(), r))
        .collect()
}

/// A tool's plain-fit values by object, from the reference channel's untagged
/// OD rows, where the merge folded the tool's per-object fit.
fn od_tool_cells(
    results: &[ValidationResult],
    f: &dyn Fn(&ValidationResult) -> Option<f64>,
) -> CellVals {
    tool_cells(results, "orbit_determination", None, f)
}

/// The orbit-determination timing card: one fit per object.
pub fn od_timing_card(results: &[ValidationResult], pops: &BTreeMap<String, String>) -> LflCard {
    let emp = od_emp_cells(results, &|r| r.emp_time_ms);
    let tools: Vec<ToolCells> = registry_tools()
        .filter_map(|spec| {
            let f = spec.time?;
            let cells = od_tool_cells(results, &|r| (f.get)(r));
            (!cells.is_empty()).then(|| ToolCells {
                slug: spec.slug,
                label: spec.label.to_string(),
                qualifier: None,
                note: None,
                cells,
                emp_cells: None,
                excluded: BTreeMap::new(),
            })
        })
        .collect();
    let mut card = build_card(
        CardSpec {
            anchor: "s-od-c",
            title: "Orbit determination timing",
            subtitle: "wall time per attempt",
            unit: Unit::Ms,
            cell_label: "attempts, one per object",
            empyrean_notes: vec![
                "plain fit: the orbit-determination row with no uncertainty method, the same fit and time on every method row"
                    .to_string(),
                "every attempt is timed, a fit that did not converge included: it cost time too"
                    .to_string(),
            ],
            floor: None,
            closer: false,
            how: Reduce::Median,
            total: None,
            empyrean_excluded: BTreeMap::new(),
        },
        &emp,
        tools,
        pops,
    );
    mark_needed_help(&mut card);
    card
}

/// The post-fit RMS rows of the orbit-determination card: fit quality, not accuracy.
pub fn od_rms_card(results: &[ValidationResult], pops: &BTreeMap<String, String>) -> LflCard {
    let emp = od_emp_cells(results, &|r| r.od_rms_combined_arcsec);
    let plain = plain_od_rows(results);
    let tools: Vec<ToolCells> = registry_tools()
        .filter_map(|spec| {
            let f = spec.od_rms?;
            // GRSS and kete write a post-fit RMS for a fit that ended without converging too: the
            // table counts only the fits the tool itself reports as converged, and lists the
            // others under the reason the orbit-determination card gives. find_orb writes an RMS
            // for its placeholder orbit when it is under its coverage floor, which is not a fit;
            // OrbFit writes an RMS only for a fit that produced a result, and is read as it is.
            let converged: Option<fn(&ValidationResult) -> bool> = match spec.slug {
                "grss" => Some(|r| r.grss_is_a_fit()),
                "kete" => Some(|r| r.kete_is_a_fit()),
                "findorb" => Some(|r| r.findorb_is_a_fit()),
                _ => None,
            };
            // A tool that wrote no RMS at all was not run on this data and has no row.
            if od_tool_cells(results, &|r| (f.get)(r)).is_empty() {
                return None;
            }
            let cells = od_tool_cells(results, &|r| {
                if converged.is_none_or(|ok| ok(r)) {
                    (f.get)(r)
                } else {
                    None
                }
            });
            let mut excluded: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
            if converged.is_some() {
                let ran: BTreeSet<&str> = cells.keys().map(|k| k.0.as_str()).collect();
                for (obj, r) in &plain {
                    if !ran.contains(obj) {
                        excluded
                            .entry(not_run_reason(spec.slug, obj, Some(r)))
                            .or_default()
                            .insert(obj.to_string());
                    }
                }
            }
            Some(ToolCells {
                slug: spec.slug,
                label: spec.label.to_string(),
                qualifier: None,
                note: None,
                cells,
                emp_cells: None,
                excluded,
            })
        })
        .collect();
    let mut card = build_card(
        CardSpec {
            anchor: "s08b",
            title: "Orbit determination",
            subtitle: "post-fit RMS",
            unit: Unit::Arcsec,
            cell_label: "fits, one per object",
            empyrean_notes: vec![
                "plain fit: the orbit-determination row with no uncertainty method".to_string(),
            ],
            floor: None,
            closer: false,
            how: Reduce::Median,
            total: None,
            empyrean_excluded: BTreeMap::new(),
        },
        &emp,
        tools,
        pops,
    );
    mark_needed_help(&mut card);
    card
}

// ───────────────────────── the orbit-determination card ─────────────────────────

/// One tool's arcs: fit, ran without converging, never attempted.
#[derive(Debug, Clone, Serialize)]
pub struct FitRow {
    pub slug: String,
    pub label: String,
    pub fit: usize,
    pub not_converged: usize,
    pub not_attempted: usize,
    pub total: usize,
    /// The tool cannot start from observations alone (see [`LflRow::needed_help`]): its bar is
    /// drawn in the other tone with hatching.
    #[serde(default)]
    pub needed_help: bool,
}

/// The orbit-determination card: every tool's fitted orbit against JPL's solution at
/// one common epoch, JPL's covariance epoch (see [`crate::jpl_fit`]), as a band card
/// of the position offset in km; the sigma scores, the arcs-fit counts and the
/// post-fit RMS ride behind a click.
#[derive(Debug, Clone, Serialize)]
pub struct OdCard {
    pub anchor: String,
    pub subtitle: String,
    /// The objects the run fits (one optical arc each); the coverage counts of the
    /// score and of the RMS rows are against this.
    pub total_objects: usize,
    /// Arcs: every object's optical arc and each radar object's radar arc.
    pub total_arcs: usize,
    pub radar_arcs: usize,
    /// The position offset from JPL per tool: grey is the tool's median and p90
    /// over its compared fits, the blue band is empyrean on the same objects.
    pub accuracy: LflCard,
    pub fits: Vec<FitRow>,
    pub rms: LflCard,
    /// The run's tools that report a reduced chi-square and no post-fit RMS, so are not on the
    /// RMS axis (labels): read off the registry's fields, never listed by name.
    pub chi2_only: Vec<String>,
}

const TOOL_KEYS: [(&str, &str); 7] = [
    ("empyrean", "empyrean"),
    ("findorb", "findorb"),
    ("orbfit", "orbfit"),
    ("grss", "grss"),
    ("adam-core-rust", "adam-core-rust"),
    ("layup", "layup"),
    ("kete", "kete"),
];

/// Why a tool has no scored fit for an object, in the run's own words, read off
/// the object's plain orbit-determination row of the reference channel.
fn not_run_reason(tool: &str, object: &str, row: Option<&ValidationResult>) -> String {
    let Some(r) = row else {
        return "no orbit-determination row".to_string();
    };
    // layup's error is its reason, named by its exception: read before the comparison's note,
    // which `category` would cut to the run's name.
    if tool == "layup"
        && r.layup_error.is_some()
        && let Some(why) = layup_category(r)
    {
        return why;
    }
    // A fit that was written and not compared says why on its own row.
    if let Some(f) = r.fit_vs_jpl.as_ref().and_then(|m| m.get(tool))
        && f.offset_km.is_none()
        && let Some(n) = &f.note
    {
        return category(n);
    }
    // The 0.11.0 suite runner looked for OrbFit's fixture under the object's name
    // with its slash kept, and wrote that as the row's error: a runner defect, not
    // OrbFit's refusal. Keyed on that evidence, not on the slash alone.
    if tool == "orbfit"
        && object.contains('/')
        && r.orbfit_error
            .as_deref()
            .is_some_and(|e| e.starts_with("no observation fixture at"))
    {
        return "suite runner defect (fixture path), fixed for the next run".to_string();
    }
    // GRSS's failure is named by the kind its runner wrote (`no start`,
    // `crashed: ...`, `timed out: ...`, `fit failed: <ExceptionType>: ...`, `did not converge`);
    // an error with no kind shows its own first line, never `did not converge`.
    if tool == "grss"
        && let Some(e) = &r.grss_error
    {
        return crate::jpl_fit::grss_failure(r.grss_error_kind.as_deref(), e).category;
    }
    // kete's exception keeps its message (`fit failed: ValueError: ...`), as GRSS's does.
    if tool == "kete"
        && let Some(e) = &r.kete_od_error
    {
        return crate::jpl_fit::kete_failure_category(e);
    }
    // layup's own reason: the error it wrote, else its flag by name and meaning, the same text
    // the convergence grid gives. The meaning is the reason, so it is kept whole.
    if tool == "layup"
        && let Some(why) = layup_category(r)
    {
        return why;
    }
    let own = match tool {
        "findorb" => r.findorb_no_fit_reason(),
        "orbfit" => r.orbfit_error.clone(),
        // A fit that ran and ended without converging says so on the row's flag.
        "grss" => (r.grss_converged == Some(false)).then(|| "did not converge".to_string()),
        "kete" => (r.kete_od_converged == Some(false)).then(|| "did not converge".to_string()),
        _ => None,
    };
    if let Some(e) = own.or_else(|| r.unsupported_by(tool).map(str::to_string)) {
        return category(&e);
    }
    "no converged fit written".to_string()
}

/// layup's reason for an arc with no scored fit, as a category: its error (the exception line
/// of a failed orbitfit run, with the run's name) or its flag, name and meaning. `None` when the
/// row records neither, or its flag says a fit of the whole arc.
fn layup_category(r: &ValidationResult) -> Option<String> {
    // The same exception text the grid's hover gives, so the two never differ.
    if let Some(shown) = r.layup_error_shown() {
        return Some(crate::jpl_fit::shorten_at_word(&shown, 160));
    }
    if r.layup_flag.is_some() && !r.layup_chi2_is_a_fit() {
        return Some(crate::jpl_fit::shorten_at_word(
            &super::layup_flag_text(r),
            160,
        ));
    }
    None
}

/// The category of a reason: up to the first colon or bracket, so reasons that
/// differ only in their numbers group together; shortened only at a word boundary.
fn category(reason: &str) -> String {
    let line = reason.lines().next().unwrap_or("");
    let cut = line.find([':', '(']).unwrap_or(line.len());
    crate::jpl_fit::shorten_at_word(line[..cut].trim(), 70)
}

pub(super) fn od_card(
    results: &[ValidationResult],
    panels: &OdPanelSet<'_>,
    pops: &BTreeMap<String, String>,
) -> OdCard {
    let rms = od_rms_card(results, pops);
    let total_arcs = panels.panels.first().map(|p| p.counts.total()).unwrap_or(0);
    // The plain OD row of the reference channel carries every tool's score.
    let plain = plain_od_rows(results);
    let cells_of =
        |tool: &str, pick: &dyn Fn(&crate::schema::FitVsJpl) -> Option<f64>| -> CellVals {
            let mut out = CellVals::new();
            for (obj, r) in &plain {
                if let Some(v) = r
                    .fit_vs_jpl
                    .as_ref()
                    .and_then(|m| m.get(tool))
                    .and_then(pick)
                    .filter(|v| v.is_finite())
                {
                    out.insert((obj.to_string(), 0, String::new()), v);
                }
            }
            out
        };
    let offset = |f: &crate::schema::FitVsJpl| f.offset_km;
    let sigma = |f: &crate::schema::FitVsJpl| f.sigma_jpl;
    let combined = |f: &crate::schema::FitVsJpl| f.sigma_combined;
    let emp = cells_of("empyrean", &offset);
    let mut tools: Vec<ToolCells> = Vec::new();
    for spec in registry_tools() {
        let Some((_, key)) = TOOL_KEYS.iter().find(|(s, _)| *s == spec.slug) else {
            continue;
        };
        let cells = cells_of(key, &offset);
        if cells.is_empty() {
            continue;
        }
        // A tool whose fits are position-only checks at the plan epoch is compared
        // with empyrean at that same epoch, and says so.
        let fits_of = |pred: &dyn Fn(&crate::schema::FitVsJpl) -> bool| -> bool {
            plain
                .values()
                .filter_map(|r| r.fit_vs_jpl.as_ref()?.get(*key))
                .filter(|f| f.offset_km.is_some())
                .any(pred)
        };
        let position_only = fits_of(&|f| f.position_only);
        let emp_cells = position_only.then(|| {
            let mut m = CellVals::new();
            for (obj, r) in &plain {
                if let Some(f) = r.fit_vs_jpl.as_ref().and_then(|m| m.get(*key))
                    && f.position_only
                    && f.offset_km.is_some()
                    && let Some(v) = f.empyrean_offset_km.filter(|v| v.is_finite())
                {
                    m.insert((obj.to_string(), 0, String::new()), v);
                }
            }
            m
        });
        tools.push(ToolCells {
            slug: spec.slug,
            label: spec.label.to_string(),
            qualifier: position_only.then_some("position only"),
            note: None,
            cells,
            emp_cells,
            excluded: BTreeMap::new(),
        });
    }
    let mut accuracy = build_card(
        CardSpec {
            anchor: "s08b",
            title: "Orbit determination",
            subtitle: "fitted orbit vs JPL, position offset",
            unit: Unit::Km,
            cell_label: "fits, one per object",
            empyrean_notes: vec![
                "the distance between the tool's position and JPL's at JPL's covariance epoch, the same epoch for every tool; each fit is carried there from its own fit epoch, first order, under its own non-gravitational model"
                    .to_string(),
            ],
            floor: None,
            closer: false,
            how: Reduce::Median,
            total: Some(plain.len()),
            empyrean_excluded: BTreeMap::new(),
        },
        &emp,
        tools,
        pops,
    );
    mark_needed_help(&mut accuracy);
    // Each row's disclosure: the non-gravitational treatment, JPL's sigma and the
    // combined metric, the split by what JPL fits, what the score could not use, and
    // why each object was not run.
    let all_objects: BTreeSet<String> = plain.keys().map(|o| o.to_string()).collect();
    let nongrav_objects: BTreeSet<String> = plain
        .iter()
        .filter(|(_, r)| {
            r.fit_vs_jpl
                .as_ref()
                .is_some_and(|m| m.values().any(|f| f.jpl_nongrav))
        })
        .map(|(o, _)| o.to_string())
        .collect();
    for row in std::iter::once(&mut accuracy.empyrean).chain(accuracy.tools.iter_mut()) {
        let key = TOOL_KEYS
            .iter()
            .find(|(s, _)| *s == row.slug)
            .map(|(_, k)| *k)
            .unwrap_or("");
        // The headline's object set for this row: the objects the tool was scored on
        // AND empyrean was scored on (for a position-only tool, at the plan epoch).
        let headline_objs: BTreeSet<String> = if row.slug == "empyrean" {
            cells_of(key, &offset).keys().map(|k| k.0.clone()).collect()
        } else {
            plain
                .iter()
                .filter(|(_, r)| {
                    r.fit_vs_jpl
                        .as_ref()
                        .and_then(|m| m.get(key))
                        .is_some_and(|f| {
                            f.offset_km.is_some()
                                && if f.position_only {
                                    f.empyrean_offset_km.is_some_and(f64::is_finite)
                                } else {
                                    emp.contains_key(&(r.object.clone(), 0, String::new()))
                                }
                        })
                })
                .map(|(o, _)| o.to_string())
                .collect()
        };
        // "N fits", and where the line's own set is not the headline's, how many of
        // them are shared with empyrean.
        let fits_of_set = |objs: &BTreeSet<String>| -> String {
            let shared = objs.intersection(&headline_objs).count();
            if row.slug == "empyrean" || shared == objs.len() {
                format!("{} fits", objs.len())
            } else {
                format!("{} fits; {shared} shared with empyrean", objs.len())
            }
        };
        // How the tool's fits are set up: where they start and how they model non-grav, from the
        // tool's declared contract (nothing is excused: every fit is scored on every object).
        let id = if row.slug == "empyrean" {
            "rust"
        } else {
            row.slug.as_str()
        };
        let mut facts = OdFacts::default();
        if let Some(setup) = crate::adapter::adapter(id).and_then(|a| a.contract.od_setup) {
            let model = setup.model_label();
            let (word, why) = model.split_once(" (").unwrap_or((&model, ""));
            facts.model = Some(Fact {
                text: word.to_string(),
                hover: why.trim_end_matches(')').to_string(),
            });
            facts.start = Some(if setup.needed_help_to_start() {
                Fact {
                    text: "JPL + offset".to_string(),
                    hover: setup.start_label().to_string(),
                }
            } else {
                Fact {
                    text: setup.start_label().to_string(),
                    hover: String::new(),
                }
            });
            row.lines.push(format!(
                "start: {}; model: {}",
                setup.start_label(),
                setup.model_label()
            ));
        }
        // The treatments the tool's fits were carried under, with their counts.
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for f in plain
            .values()
            .filter_map(|r| r.fit_vs_jpl.as_ref()?.get(key))
            .filter(|f| f.offset_km.is_some())
        {
            *counts.entry(f.treatment.clone()).or_default() += 1;
        }
        if !counts.is_empty() {
            let parts: Vec<String> = counts.iter().map(|(t, n)| format!("{t} ({n})")).collect();
            if let Some(m) = facts.model.as_mut() {
                let carried = format!("fits carried as: {}", parts.join(", "));
                m.hover = if m.hover.is_empty() {
                    carried
                } else {
                    format!("{}; {carried}", m.hover)
                };
            }
            let scored: BTreeSet<String> = plain
                .iter()
                .filter(|(_, r)| {
                    r.fit_vs_jpl
                        .as_ref()
                        .and_then(|m| m.get(key))
                        .is_some_and(|f| f.offset_km.is_some())
                })
                .map(|(o, _)| o.to_string())
                .collect();
            row.lines.push(format!(
                "non-gravitational treatment: {} ({})",
                parts.join(", "),
                fits_of_set(&scored)
            ));
        }
        let k = plain
            .values()
            .filter_map(|r| r.fit_vs_jpl.as_ref()?.get(key))
            .filter(|f| f.offset_km.is_some())
            .map(|f| f.k)
            .next();
        let sig_cells = cells_of(key, &sigma);
        let sig_objs: BTreeSet<String> = sig_cells.keys().map(|k| k.0.clone()).collect();
        let sig: Vec<f64> = sig_cells.values().copied().collect();
        if let (Some(st), Some(k)) = (stats(&sig, Unit::Sigma), k) {
            facts.sigma_jpl = Some(median_fact(&st, &fits_of_set(&sig_objs)));
            row.lines.push(format!(
                "in JPL's own sigma (k = {k}): median {} \u{b7} p90 {} over {}",
                st.median_text,
                st.p90_text,
                fits_of_set(&sig_objs)
            ));
        }
        // How many of the scored fits lie within JPL's 3 sigma (Cartesian): a distance
        // d^2 = delta' S^-1 delta of k degrees of freedom is within 3 sigma when it is at or
        // below the chi-square quantile at 99.73 %, that is sigma_eq = sqrt(d^2/k) at or below
        // sqrt(quantile / k) (1.83 for k = 6, 2.17 for k = 3), never sigma_eq <= 3.
        if !sig.is_empty() {
            let mut within = 0;
            let mut ks: BTreeSet<u32> = BTreeSet::new();
            for ((obj, _, _), v) in &sig_cells {
                let Some(fk) = plain
                    .get(obj.as_str())
                    .and_then(|r| r.fit_vs_jpl.as_ref()?.get(key))
                    .map(|f| u32::from(f.k))
                else {
                    continue;
                };
                ks.insert(fk);
                if *v <= crate::chi2::bound_sigma_eq(fk) {
                    within += 1;
                }
            }
            row.within_bound = Some((within, sig.len()));
            facts.within = Some(Fact {
                text: format!("{within}/{}", sig.len()),
                hover: fits_of_set(&sig_objs),
            });
            let model = ks
                .iter()
                .map(|k| {
                    format!(
                        "k = {k}: sigma_eq at most {:.2} (d\u{b2} at most {:.2}), median {:.2} expected",
                        crate::chi2::bound_sigma_eq(*k),
                        crate::chi2::bound_d2(*k),
                        crate::chi2::median_sigma_eq(*k)
                    )
                })
                .collect::<Vec<_>>()
                .join("; ");
            row.lines.push(format!(
                "within JPL's 99.73% bound: {within} of {} ({}); the bound is the chi-square 99.73% quantile ({model})",
                sig.len(),
                fits_of_set(&sig_objs)
            ));
        }
        let comb_cells = cells_of(key, &combined);
        let comb_objs: BTreeSet<String> = comb_cells.keys().map(|k| k.0.clone()).collect();
        let comb: Vec<f64> = comb_cells.values().copied().collect();
        if let Some(st) = stats(&comb, Unit::Sigma) {
            facts.combined = Some(median_fact(&st, &fits_of_set(&comb_objs)));
            row.lines.push(format!(
                "combined metric (the tool's covariance and JPL's): median {} \u{b7} p90 {} over {}",
                st.median_text,
                st.p90_text,
                fits_of_set(&comb_objs)
            ));
        }
        // The split by what JPL fits for the object.
        let by_obj = cells_of(key, &offset);
        for (name, with_ng) in [
            ("gravity-only objects", false),
            ("objects with JPL non-grav terms", true),
        ] {
            let part: Vec<(&CellKey, &f64)> = by_obj
                .iter()
                .filter(|(k, _)| nongrav_objects.contains(&k.0) == with_ng)
                .collect();
            let objs: BTreeSet<String> = part.iter().map(|(k, _)| k.0.clone()).collect();
            let v: Vec<f64> = part.iter().map(|(_, v)| **v).collect();
            if let Some(st) = stats(&v, Unit::Km) {
                let fact = Some(median_fact(&st, &fits_of_set(&objs)));
                if with_ng {
                    facts.nongrav = fact;
                } else {
                    facts.gravity_only = fact;
                }
                row.lines.push(format!(
                    "{name}: median {} \u{b7} p90 {} over {}",
                    st.median_text,
                    st.p90_text,
                    fits_of_set(&objs)
                ));
            }
        }
        if plain
            .values()
            .filter_map(|r| r.fit_vs_jpl.as_ref()?.get(key))
            .any(|f| f.position_only && f.offset_km.is_some())
        {
            row.lines.push(
                "position only: compared at the plan epoch with JPL propagated there (and empyrean at that same epoch), not at the common epoch"
                    .to_string(),
            );
        }
        // What the score could not use: the first note any of the tool's fits carries.
        let note = plain
            .values()
            .filter_map(|r| r.fit_vs_jpl.as_ref()?.get(key))
            .filter(|f| f.offset_km.is_some())
            .filter_map(|f| f.note.clone())
            .next();
        if let Some(n) = note {
            row.lines.push(n);
        }
        // The start each fit was given, per fit: a tool that cannot start from observations alone
        // is started from an IOD-sized random offset of JPL's orbit; the seed, the draw and the
        // achieved offset are shown, and an object that had no start is named by the not-run reason.
        if tool_needed_help(&row.slug) {
            let items: Vec<String> = plain
                .iter()
                .filter_map(|(obj, r)| {
                    let s = match key {
                        "grss" => r.grss_od_start.as_ref(),
                        "orbfit" => r.orbfit_od_start.as_ref(),
                        _ => None,
                    }?;
                    Some(format!(
                        "{obj}: seed {}, draw {}, offset {} km",
                        s.seed,
                        s.draw_index,
                        sig3(s.position_offset_km)
                    ))
                })
                .collect();
            if let Some(s) = facts.start.as_mut()
                && !items.is_empty()
            {
                s.hover = format!(
                    "{}; the seed and offset of each fit are in the dataset",
                    s.hover
                );
            }
            if !items.is_empty() {
                row.lines.push(format!(
                    "start of each fit ({}): {}",
                    crate::od_start::START_LABEL,
                    items.join("; ")
                ));
            }
        }
        {
            let ran: BTreeSet<String> =
                cells_of(key, &offset).keys().map(|k| k.0.clone()).collect();
            let mut why: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for o in all_objects.difference(&ran) {
                why.entry(not_run_reason(key, o, plain.get(o.as_str()).copied()))
                    .or_default()
                    .push(o.clone());
            }
            row.not_run_why = why
                .into_iter()
                .map(|(population, objects)| NotRun {
                    population,
                    objects,
                })
                .collect();
        }
        row.od = Some(facts);
    }
    OdCard {
        anchor: "s08b".into(),
        subtitle: format!("fitted orbit vs JPL, {} arcs", total_arcs),
        total_objects: accuracy.total,
        total_arcs,
        radar_arcs: panels.radar_objs.len(),
        accuracy,
        fits: panels
            .panels
            .iter()
            .map(|p| FitRow {
                slug: p.tool_slug.to_string(),
                label: p.tool_label.to_string(),
                fit: p.counts.fit,
                not_converged: p.counts.not_converged,
                not_attempted: p.counts.not_attempted,
                total: p.counts.total(),
                needed_help: tool_needed_help(p.tool_slug),
            })
            .collect(),
        rms,
        chi2_only: panels
            .panels
            .iter()
            .filter(|p| {
                crate::tool_registry::tool(p.tool_slug)
                    .is_some_and(|t| t.od_chi2.is_some() && t.od_rms.is_none())
            })
            .map(|p| p.tool_label.to_string())
            .collect(),
    }
}

/// The five tool cards and the orbit-determination card.
#[derive(Debug, Clone, Serialize)]
pub struct LflCards {
    pub propagation: LflCard,
    pub ephemeris: LflCard,
    pub orbit_determination: OdCard,
    pub propagation_timing: LflCard,
    pub ephemeris_timing: LflCard,
    pub orbit_determination_timing: LflCard,
}

pub(super) fn build_cards(results: &[ValidationResult], od: &OdPanelSet<'_>) -> LflCards {
    let pops = populations(results);
    LflCards {
        propagation: propagation_card(results, &pops),
        ephemeris: ephemeris_card(results, &pops),
        orbit_determination: od_card(results, od, &pops),
        propagation_timing: propagation_timing_card(results, &pops),
        ephemeris_timing: ephemeris_timing_card(results, &pops),
        orbit_determination_timing: od_timing_card(results, &pops),
    }
}

// ───────────────────────── rendering ─────────────────────────

fn esc(s: &str) -> String {
    attr_escape(s)
}

/// Position of `v` on the axis, in percent.
fn pos(axis: &Axis, v: f64) -> f64 {
    let span = f64::from(axis.hi_decade - axis.lo_decade);
    ((v.log10() - f64::from(axis.lo_decade)) / span * 100.0).clamp(0.0, 100.0)
}

fn coverage_bar(n: usize, total: usize, me: bool) -> String {
    let w = if total == 0 {
        0.0
    } else {
        n as f64 / total as f64 * 100.0
    };
    let na = if n < total {
        format!("<i class=\"na\" style=\"width:{:.2}%\"></i>", 100.0 - w)
    } else {
        String::new()
    };
    format!(
        "<span class=\"vr-bar{}\" role=\"img\" aria-label=\"{n} of {total} objects run\"><i class=\"fit\" style=\"width:{w:.2}%\"></i>{na}</span>",
        if me { " me" } else { "" }
    )
}

/// The lane: empyrean's median-to-p90 band with a filled dot at its low edge (empyrean's median
/// on this row's objects), and the tool's ring and tick over it.
fn lane(
    axis: &Axis,
    tool: Option<&Stat>,
    emp: &Stat,
    label: &str,
    title: &str,
    needed_help: bool,
) -> String {
    let (ea, eb) = (pos(axis, emp.median), pos(axis, emp.p90));
    let mark = tool
        .map(|s| {
            let (a, b) = (pos(axis, s.median), pos(axis, s.p90));
            format!(
                "<i class=\"rng\" style=\"left:{a:.2}%;width:{:.2}%\"></i><i class=\"dot\" style=\"left:{a:.2}%\"></i><i class=\"tick\" style=\"left:{b:.2}%\"></i>",
                b - a
            )
        })
        .unwrap_or_default();
    format!(
        "<span class=\"vq-lane{}\" role=\"img\" aria-label=\"{}\" title=\"{}\"><span class=\"vq-plot\"><i class=\"eb\" style=\"left:{ea:.2}%;width:{:.2}%\"></i><i class=\"ed\" style=\"left:{ea:.2}%\"></i>{mark}</span></span>",
        if needed_help { " help" } else { "" },
        esc(label),
        esc(title),
        eb - ea
    )
}

fn axis_html(axis: &Axis) -> String {
    let span = f64::from(axis.hi_decade - axis.lo_decade);
    let mut spans = String::new();
    for (d, label) in &axis.ticks {
        let p = f64::from(*d - axis.lo_decade) / span * 100.0;
        let lo = if *d == axis.lo_decade {
            " class=\"lo\""
        } else {
            ""
        };
        spans.push_str(&format!(
            "<span{lo} style=\"left:{p:.2}%\">{}</span>",
            esc(label)
        ));
    }
    format!("<span class=\"vq-axis\"><span class=\"ax\">{spans}</span><span></span></span>")
}

/// The one key above the cards: the marks every card's rows are drawn in, named once.
pub fn shared_key_html() -> String {
    format!(
        "<div class=\"vr-sharedkey\" role=\"group\" aria-label=\"Key to the cards\">\
<span class=\"sk\"><span class=\"skg\" aria-hidden=\"true\"><i class=\"rng\" style=\"left:8%;width:84%\"></i><i class=\"dot\" style=\"left:8%\"></i><i class=\"tick\" style=\"left:92%\"></i></span><b>tool</b> median to p90</span>\
<span class=\"sk\"><span class=\"skg\" aria-hidden=\"true\"><i class=\"eb\" style=\"left:8%;width:84%\"></i><i class=\"ed\" style=\"left:8%\"></i></span><b class=\"em\">empyrean</b> on the same objects</span>\
<span class=\"sk\"><span class=\"skg help\" aria-hidden=\"true\"><i class=\"rng\" style=\"left:8%;width:84%\"></i><i class=\"dot\" style=\"left:8%\"></i><i class=\"tick\" style=\"left:92%\"></i></span>{NEEDED_HELP_LABEL}</span>\
<span class=\"sk\"><span class=\"vr-bar skbar\" aria-hidden=\"true\"><i class=\"fit\" style=\"width:62%\"></i><i class=\"na\" style=\"width:38%\"></i></span>objects run</span>\
</div>"
    )
}

/// The disclosure of a row: the p90 behind the tick, the cells empyrean is closer on, and the
/// names of the objects not run. Numbers and names only (owner, 2026-12-24): a reason is on the
/// name's hover.
fn row_more(r: &LflRow, me: bool) -> String {
    let mut h = String::new();
    if let (Some(s), Some(e)) = (&r.stat, &r.emp_same) {
        h.push_str(&format!(
            "<div>p90 <span class=\"mono\">{}</span>",
            esc(&s.p90_text)
        ));
        if !me {
            h.push_str(&format!(
                ", empyrean <span class=\"mono\">{}</span>",
                esc(&e.p90_text)
            ));
        }
        h.push_str("</div>");
    }
    if let (false, Some(c), Some(t), Some(f)) = (me, r.closer_cells, r.tie_cells, r.farther_cells) {
        h.push_str(&format!(
            "<div title=\"of {} shared cells; a tie is under {:.0}% apart\">empyrean closer <b>{c}</b> · tie <b>{t}</b> · farther <b>{f}</b></div>",
            r.cells,
            TIE_FRACTION * 100.0
        ));
    }
    let not_run = not_run_html(r);
    if !not_run.is_empty() {
        h.push_str(&format!("<div>not run: {not_run}</div>"));
    }
    h
}

fn row_html(card: &LflCard, r: &LflRow, me: bool, solo_axis: Option<String>) -> String {
    let Some(axis) = &card.axis else {
        return String::new();
    };
    let (Some(stat), Some(emp)) = (&r.stat, &r.emp_same) else {
        return String::new();
    };
    let more = row_more(r, me);
    let (title, label) = if me {
        (
            format!(
                "empyrean, all {} objects: {} · {}",
                r.objects, stat.median_text, stat.p90_text
            ),
            format!(
                "empyrean, all {} objects: median {}, p90 {}",
                r.objects, stat.median_text, stat.p90_text
            ),
        )
    } else {
        let title = format!(
            "empyrean on the same {} objects: {} · {}",
            r.objects, emp.median_text, emp.p90_text
        );
        let help = if r.needed_help {
            format!(" ({NEEDED_HELP_LABEL}: {})", crate::od_start::START_LABEL)
        } else {
            String::new()
        };
        (
            title.clone(),
            format!(
                "{}{help}: median {}, p90 {}. {title}",
                r.label, stat.median_text, stat.p90_text
            ),
        )
    };
    // Two right-aligned columns: the tool's median, then empyrean's on the same objects (its own
    // row: no tool, and its median over all its objects).
    let (tool_col, emp_col) = if me {
        (String::new(), esc(&stat.median_text))
    } else {
        (esc(&stat.median_text), esc(&emp.median_text))
    };
    let body = format!(
        "<span class=\"vq-g\"><span class=\"vq-l1\"><span class=\"vq-t\">{}<i class=\"pm\"></i></span><span class=\"vq-n tl\">{tool_col}</span><span class=\"vq-n em\">{emp_col}</span></span><span class=\"vq-c\"><b>{}</b>/{}</span>{}{}</span>",
        esc(&r.label),
        r.objects,
        card.total,
        lane(
            axis,
            if me { None } else { Some(stat) },
            emp,
            &label,
            &title,
            r.needed_help
        ),
        coverage_bar(r.objects, card.total, me),
    );
    let cls = match (me, solo_axis.is_some(), r.needed_help) {
        (true, true, _) => "vq me solo",
        (true, false, _) => "vq me",
        (_, _, true) => "vq help",
        _ => "vq",
    };
    format!(
        "<details class=\"{cls}\"><summary>{body}{}</summary><div class=\"vq-more\">{more}</div></details>",
        solo_axis.unwrap_or_default()
    )
}

/// Whether the tool with this slug needed help to start its orbit-determination fit: its contract
/// declares a start that is not its own initial orbit determination (it cannot start from
/// observations alone).
pub(crate) fn tool_needed_help(slug: &str) -> bool {
    crate::adapter::adapter(slug)
        .and_then(|a| a.contract.od_setup)
        .is_some_and(|s| s.needed_help_to_start())
}

/// Mark the rows of an orbit-determination card whose tool needed help to start.
fn mark_needed_help(card: &mut LflCard) {
    for r in card.tools.iter_mut() {
        r.needed_help = tool_needed_help(&r.slug);
    }
}

/// The text label beside a marked row: never the colour alone.
pub(crate) const NEEDED_HELP_LABEL: &str = "needed help to start";

/// One like-for-like card: its title, its rows and axis, and the Details link. Nothing else.
pub fn lfl_card_html(card: &LflCard) -> String {
    let dec = card
        .axis
        .as_ref()
        .map(|a| a.hi_decade - a.lo_decade)
        .unwrap_or(1);
    let mut h = format!(
        "<article class=\"vr-card vq-card\" data-card=\"{}\" style=\"--dec:{dec}\"><header><h3>{}</h3></header><div class=\"vq-list\">",
        esc(&card.anchor),
        esc(&card.title),
    );
    match &card.axis {
        Some(axis) => {
            h.push_str(&row_html(card, &card.empyrean, true, None));
            for t in &card.tools {
                h.push_str(&row_html(card, t, false, None));
            }
            h.push_str(&axis_html(axis));
        }
        None => h.push_str("<p class=\"vq-null\">no rows in this run</p>"),
    }
    h.push_str(&format!(
        "</div><footer><a href=\"#{}\">Details</a></footer></article>",
        esc(&card.anchor)
    ));
    h
}

/// The orbit-determination card's title.
pub const OD_CARD_TITLE: &str = "Orbit determination vs JPL";

/// The orbit-determination card: a band card of the fitted orbits' distance from JPL's solution.
/// The arcs-fit counts and the post-fit RMS are in its Details section (s08b).
pub fn od_card_html(c: &OdCard) -> String {
    let acc = &c.accuracy;
    let dec = acc
        .axis
        .as_ref()
        .map(|a| a.hi_decade - a.lo_decade)
        .unwrap_or(1);
    let mut h = format!(
        "<article class=\"vr-card vq-card\" data-card=\"{}\" style=\"--dec:{dec}\"><header><h3>{OD_CARD_TITLE}</h3></header><div class=\"vq-list\">",
        esc(&c.anchor),
    );
    match &acc.axis {
        Some(axis) => {
            h.push_str(&row_html(acc, &acc.empyrean, true, None));
            for t in &acc.tools {
                h.push_str(&row_html(acc, t, false, None));
            }
            h.push_str(&axis_html(axis));
        }
        None => h.push_str("<p class=\"vq-null\">no fitted orbit scored in this run</p>"),
    }
    h.push_str(&format!(
        "</div><footer><a href=\"#{}\">Details</a></footer></article>",
        esc(&c.anchor)
    ));
    h
}

/// The word a Details table heads its value columns with.
fn quantity_word(unit: Unit) -> &'static str {
    match unit {
        Unit::Km => "offset",
        Unit::Mas => "sky offset",
        Unit::Arcsec => "RMS",
        _ => "time",
    }
}

/// The Details table of a card: every number the card prints, as text, in the section the card
/// links to. A table and nothing else (owner, 2026-12-25): a tool the card leaves out is a row of
/// dashes with its reason on hover, the objects a row did not run are on its count's hover, and
/// `cells_hover` (rows JPL has no reference for) is on empyrean's cell count.
pub fn details_table_html(card: &LflCard, cells_hover: &str) -> String {
    let word = quantity_word(card.unit);
    let mut h = format!(
        "<div class=\"grid-scroll\"><table class=\"agrid r1grid lfl\" data-lfl=\"{}\"><thead><tr><th class=\"gobj\">tool</th><th title=\"{}\">{word}, median</th><th>p90</th><th title=\"empyrean over the cells both ran\">empyrean, median</th><th>p90</th><th>objects</th><th>{}</th></tr></thead><tbody>",
        esc(&card.anchor),
        esc(&card.subtitle),
        esc(card.cell_label.split(',').next().unwrap_or("cells"))
    );
    for (i, r) in std::iter::once(&card.empyrean)
        .chain(card.tools.iter())
        .enumerate()
    {
        let (Some(s), Some(e)) = (&r.stat, &r.emp_same) else {
            continue;
        };
        // What a tool's number measures differently is on the number's hover.
        let differs = match (&r.qualifier, &r.note) {
            (Some(q), Some(n)) => format!("{q}: {n}"),
            (Some(q), None) => q.clone(),
            (None, Some(n)) => n.clone(),
            (None, None) => String::new(),
        };
        let (ec, ep, ch) = if i == 0 {
            ("", "", cells_hover)
        } else {
            (e.median_text.as_str(), e.p90_text.as_str(), "")
        };
        h.push_str(&format!(
            "<tr class=\"gsub\"><td class=\"gtool\">{}</td><td class=\"r1c\">{}</td><td class=\"r1c\">{}</td><td class=\"r1c\">{}</td><td class=\"r1c\">{}</td><td class=\"r1c\">{}</td><td class=\"r1c\">{}</td></tr>",
            esc(&r.label),
            hover_html(&s.median_text, &differs),
            esc(&s.p90_text),
            esc(ec),
            esc(ep),
            hover_html(
                &format!("{}/{}", r.objects, card.total),
                &not_run_hover(r)
            ),
            hover_html(&r.cells.to_string(), ch)
        ));
    }
    for (tool, why) in &card.not_compared {
        h.push_str(&dash_row(tool, why, 6));
    }
    h.push_str("</tbody></table></div>");
    h
}

/// A tool with no number in a table: a dash per column, the reason on each one's hover.
fn dash_row(tool: &str, why: &str, columns: usize) -> String {
    let cell = format!(
        "<td class=\"r1c\"><span title=\"{}\">&mdash;</span></td>",
        esc(why)
    );
    format!(
        "<tr class=\"gsub\" data-none=\"1\"><td class=\"gtool\">{}</td>{}</tr>",
        esc(tool),
        cell.repeat(columns)
    )
}

/// The rows of `test_type` JPL Horizons has no ephemeris for, as the hover of the count that does
/// not hold them: run by no tool, so on no card and no tool's count.
pub fn no_reference_hover(rows: &[NoReferenceRow], test_type: &str) -> String {
    let rows: Vec<NoReferenceRow> = rows
        .iter()
        .filter(|r| r.test_type == test_type)
        .cloned()
        .collect();
    let parts: Vec<String> = no_reference_by_object(&rows)
        .iter()
        .map(|(o, n, dates)| {
            format!(
                "{o} {n} {} before {}",
                if *n == 1 { "row" } else { "rows" },
                dates.join(", ")
            )
        })
        .collect();
    if parts.is_empty() {
        return String::new();
    }
    format!("no JPL reference, run by no tool: {}", parts.join("; "))
}

/// Each tool's gravity model, against the reference's. Declared here, in the report's own
/// contract, because a tool's adapter declares its non-gravitational terms and not its
/// perturbers; `every_tool_declares_a_gravity_model` holds the table to the tool registry.
pub const JPL_GRAVITY: &str = "DE441 + SB441-N16";
pub const GRAVITY_MODELS: [(&str, &str); 11] = [
    ("empyrean", "DE440 + SB441-N16"),
    ("assist", "DE440 + SB441-N16"),
    ("adam-core-rust", "DE440 + SB441-N16"),
    ("layup", "DE440 + SB441-N16"),
    ("jorbit", "DE440 + SB441-N16"),
    ("grss", "DE440 + SB441-N16"),
    ("kete", "DE440s + SB441-N16"),
    ("oorb", "DE440 + BC430 (300)"),
    ("findorb", "DE440 + BC-405 (300)"),
    ("orbfit", "planets + AST17"),
    ("jpl", JPL_GRAVITY),
];

/// The gravity model a tool declares, for the external-tools table.
pub fn gravity_model(slug: &str) -> &'static str {
    GRAVITY_MODELS
        .iter()
        .find(|(s, _)| *s == slug)
        .map_or("not declared", |(_, m)| *m)
}

/// The orbit-determination facts of every row, one column each: a median per cell, its fit count
/// and its reason on hover, a dash where the row has none.
fn od_facts_html(card: &LflCard) -> String {
    let mut h = format!(
        "<div class=\"grid-scroll\"><table class=\"agrid r1grid lfl\" data-lfl=\"s08b-facts\"><thead><tr><th class=\"gobj\">tool</th><th>start</th><th>non-grav model</th><th title=\"median distance from JPL in JPL's own sigma\">{}</th><th title=\"fits within JPL's 99.73% bound, the chi-square quantile\">in 99.73%</th><th title=\"median distance under the tool's covariance and JPL's together\">{}</th><th title=\"median offset, objects JPL fits with gravity alone\">gravity only</th><th title=\"median offset, objects JPL fits with non-gravitational terms\">non-grav</th></tr></thead><tbody>",
        super::uhdr("JPL σ"),
        super::uhdr("combined σ"),
    );
    let dash = || "&mdash;".to_string();
    for r in std::iter::once(&card.empyrean).chain(&card.tools) {
        let Some(f) = &r.od else { continue };
        h.push_str(&format!(
            "<tr class=\"gsub\"><td class=\"gtool\">{}</td>",
            esc(&r.label)
        ));
        for cell in [
            &f.start,
            &f.model,
            &f.sigma_jpl,
            &f.within,
            &f.combined,
            &f.gravity_only,
            &f.nongrav,
        ] {
            h.push_str(&format!(
                "<td class=\"r1c\">{}</td>",
                cell.as_ref()
                    .map_or_else(dash, |c| hover_html(&c.text, &c.hover))
            ));
        }
        h.push_str("</tr>");
    }
    h.push_str("</tbody></table></div>");
    h
}

/// The Details tables of the orbit-determination card: the score against JPL, the
/// arcs-fit counts and the post-fit RMS.
pub fn od_details_html(c: &OdCard, od_arcs: &[crate::jpl_arc::ArcRow]) -> String {
    let mut h = details_table_html(&c.accuracy, "");
    h.push_str(&od_facts_html(&c.accuracy));
    let mut rms = c.rms.clone();
    rms.anchor = "s08b-rms".to_string();
    // The tools that report a reduced chi-square and no RMS are rows of dashes.
    for tool in &c.chi2_only {
        if !rms.not_compared.iter().any(|(t, _)| t == tool) {
            rms.not_compared.push((
                tool.clone(),
                "reports a reduced chi-square, no RMS".to_string(),
            ));
        }
    }
    h.push_str(&details_table_html(&rms, ""));
    h.push_str(&format!(
        "<div class=\"grid-scroll\"><table class=\"agrid r1grid lfl\" data-lfl=\"s08b-arcs\"><thead><tr><th class=\"gobj\">tool</th><th title=\"of {} arcs: {} optical, {} with radar{}\">arcs fit</th><th>no fit</th><th>not attempted</th></tr></thead><tbody>",
        c.total_arcs,
        c.total_arcs - c.radar_arcs,
        c.radar_arcs,
        // Named whether or not it cut an object (the column of what it cut is below).
        obs_floor_line(od_arcs)
            .map(|l| esc(&format!("; {l}")))
            .unwrap_or_default()
    ));
    for t in &c.fits {
        h.push_str(&format!(
            "<tr class=\"gsub\"><td class=\"gtool\">{}</td><td class=\"r1c\">{}</td><td class=\"r1c\">{}</td><td class=\"r1c\">{}</td></tr>",
            esc(&t.label),
            t.fit,
            t.not_converged,
            t.not_attempted
        ));
    }
    h.push_str("</tbody></table></div>");
    h.push_str(&arc_coverage_html(od_arcs));
    h
}

/// The objects whose pinned observations do not reach JPL's arc, each named once with the two date
/// ranges: the span the fit had and the span JPL's solution used (CONTRACT rule 5, never silent).
/// Read off the arc ledger of the run (`results/od-arcs.json`); an object whose optical and radar
/// files both fall short is one line, as its optical table is the same in both. Empty when every
/// pinned file covers JPL's arc.
pub fn short_arcs(od_arcs: &[crate::jpl_arc::ArcRow]) -> Vec<&crate::jpl_arc::ArcRow> {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    od_arcs
        .iter()
        .filter(|r| !r.covers_jpl_arc && seen.insert(r.object.as_str()))
        .collect()
}

/// The observation floor, on the hover of the arcs-fit count and of the column of what it cut: the first day the
/// registered Earth-orientation file covers, the same for every tool (CONTRACT rule 5, never
/// silent). Read off the arc ledger (`results/od-arcs.json`); empty without one.
pub fn obs_floor_line(od_arcs: &[crate::jpl_arc::ArcRow]) -> Option<String> {
    let floor = od_arcs.first()?.floor.as_str();
    Some(format!(
        "observation floor {floor}: observations dated before it are not fitted, by any tool \
         (the first day the registered Earth-orientation file covers); the snapshot keeps the \
         full history"
    ))
}

fn arc_coverage_html(od_arcs: &[crate::jpl_arc::ArcRow]) -> String {
    let rows = short_arcs(od_arcs);
    if rows.is_empty() {
        return String::new();
    }
    let floor = od_arcs.first().map_or("", |r| r.floor.as_str());
    let mut h = format!(
        "<div class=\"grid-scroll\"><table class=\"agrid r1grid lfl\" data-lfl=\"s08b-arc-coverage\"><thead><tr><th class=\"gobj\">object</th><th title=\"the pinned observations, or the observation floor, stop short of JPL's arc; every tool fits the same shorter arc\">observations</th><th>JPL's arc</th><th title=\"{}\">before {}</th></tr></thead><tbody>",
        esc(&obs_floor_line(od_arcs).unwrap_or_default()),
        esc(floor),
    );
    for r in rows {
        h.push_str(&format!(
            "<tr class=\"gsub\"><td class=\"gtool\">{}</td><td class=\"r1c\">{} to {}</td><td class=\"r1c\">{} to {}</td><td class=\"r1c\">{}</td></tr>",
            esc(&r.object),
            esc(r.pinned_first.as_deref().unwrap_or("none")),
            esc(r.pinned_last.as_deref().unwrap_or("none")),
            esc(&r.jpl_first),
            esc(&r.jpl_last),
            r.n_floored
        ));
    }
    h.push_str("</tbody></table></div>");
    h
}

/// Every object a tool did not run on `card`, for the known-exceptions chips.
pub fn objects_not_run(card: &LflCard, slug: &str) -> BTreeSet<String> {
    card.tools
        .iter()
        .find(|t| t.slug == slug)
        .map(|t| {
            t.not_run
                .iter()
                .flat_map(|g| g.objects.iter().cloned())
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(
        ch: &str,
        tt: &str,
        obj: &str,
        pop: &str,
        dt: f64,
        arm: Option<&str>,
    ) -> ValidationResult {
        let mut r = ValidationResult::empty();
        r.object = obj.to_string();
        r.population = pop.to_string();
        r.channel = ch.to_string();
        r.test_type = tt.to_string();
        r.dt_days = dt;
        r.propagation_uncertainty = arm.map(str::to_string);
        r
    }

    /// Three objects (two NEOs and a comet), two horizons each; empyrean's
    /// no-uncertainty offsets are 1..=6 km and its first-order arm, a decoy, is
    /// 100 times larger. GRSS runs every cell at 10 times empyrean; kete runs the
    /// two NEOs only, at 2 times empyrean.
    fn lfl_rows() -> Vec<ValidationResult> {
        let objs = [("A", "NEO"), ("B", "NEO"), ("C", "Comet")];
        let mut rows = Vec::new();
        let mut k = 0.0;
        for (obj, pop) in objs {
            for dt in [0.0, 30.0] {
                k += 1.0;
                let mut e = row("rust", "propagation", obj, pop, dt, Some(EMP_ACCURACY_ARM));
                e.emp_vs_horizons_km = Some(k);
                e.emp_time_ms = Some(10.0 * k);
                let mut decoy = row("rust", "propagation", obj, pop, dt, Some(EMP_SECTION1_ARM));
                decoy.emp_vs_horizons_km = Some(100.0 * k);
                decoy.emp_time_ms = Some(1000.0 * k);
                let mut c = row("core", "propagation", obj, pop, dt, Some(EMP_ACCURACY_ARM));
                c.grss_vs_horizons_km = Some(10.0 * k);
                c.grss_time_ms = Some(5.0 * k);
                if obj != "C" {
                    c.kete_vs_horizons_km = Some(2.0 * k);
                    c.kete_time_ms = Some(3.0 * k);
                }
                // The timing arm: the same flight with detection off, 60% of the
                // production row's wall time. Its accuracy value is a decoy, 1000
                // times larger: no accuracy card may read it.
                let mut off = row("rust", "propagation", obj, pop, dt, Some(EMP_TIMING_ARM));
                off.emp_vs_horizons_km = Some(1000.0 * k);
                off.emp_time_ms = Some(6.0 * k);
                rows.extend([e, decoy, c, off]);
            }
        }
        rows
    }

    fn pops(rows: &[ValidationResult]) -> BTreeMap<String, String> {
        populations(rows)
    }

    /// Mutation target: a timing card that read empyrean's production arm (detection on) would
    /// print 30 ms, the time of work no other tool does; it reads the detection-off arm, 21 ms.
    #[test]
    fn the_propagation_timing_card_reads_empyrean_on_the_detection_off_arm() {
        let rows = lfl_rows();
        let card = propagation_timing_card(&rows, &pops(&rows));
        assert_eq!(card.empyrean.stat.as_ref().unwrap().median, 21.0);
        // Every tool is compared with empyrean's detection-off time on its cells.
        let g = card.tools.iter().find(|t| t.slug == "grss").unwrap();
        assert_eq!(g.emp_same.as_ref().unwrap().median, 21.0);
        // The accuracy card still reads the production arm, never the timing arm's decoy.
        let acc = propagation_card(&rows, &pops(&rows));
        assert_eq!(acc.empyrean.stat.as_ref().unwrap().median, 3.5);
    }

    /// Mutation target: a timing arm that leaked into a card other than the propagation timing
    /// card would change an accuracy statistic or a coverage count. Every other card is the same
    /// with the arm's rows as without them.
    #[test]
    fn the_timing_arm_rows_change_no_other_card() {
        let with = lfl_rows();
        let without: Vec<ValidationResult> = with
            .iter()
            .filter(|r| r.propagation_uncertainty.as_deref() != Some(EMP_TIMING_ARM))
            .cloned()
            .collect();
        assert!(without.len() < with.len());
        let (pw, po) = (pops(&with), pops(&without));
        assert_eq!(pw, po);
        let json = |c: &LflCard| serde_json::to_string(c).unwrap();
        assert_eq!(
            json(&propagation_card(&with, &pw)),
            json(&propagation_card(&without, &po))
        );
        assert_eq!(
            json(&ephemeris_card(&with, &pw)),
            json(&ephemeris_card(&without, &po))
        );
        assert_eq!(
            json(&ephemeris_timing_card(&with, &pw)),
            json(&ephemeris_timing_card(&without, &po))
        );
        assert_eq!(
            json(&od_timing_card(&with, &pw)),
            json(&od_timing_card(&without, &po))
        );
        // The one card that does read it changes.
        assert_ne!(
            json(&propagation_timing_card(&with, &pw)),
            json(&propagation_timing_card(&without, &po))
        );
    }

    /// Mutation target: with production rows but no detection-off rows the render refuses by
    /// name, and passes once the arm is present.
    #[test]
    fn a_run_without_the_detection_off_arm_is_refused_by_name() {
        let rows = lfl_rows();
        assert!(require_timing_arm(&rows).is_ok());
        let without: Vec<ValidationResult> = rows
            .iter()
            .filter(|r| r.propagation_uncertainty.as_deref() != Some(EMP_TIMING_ARM))
            .cloned()
            .collect();
        let e = require_timing_arm(&without).unwrap_err();
        assert!(
            e.contains(EMP_TIMING_ARM) && e.contains("refusing to render"),
            "{e}"
        );
        // No production rows either: nothing to time, nothing to refuse.
        assert!(require_timing_arm(&[]).is_ok());
    }

    #[test]
    fn every_statistic_is_computed_from_the_rows() {
        let rows = lfl_rows();
        let c = propagation_card(&rows, &pops(&rows));
        // 1..=6: median between 3 and 4, p90 at rank 4.5, between 5 and 6.
        let e = c.empyrean.stat.as_ref().unwrap();
        assert_eq!((e.median, e.p90), (3.5, 5.5));
        assert_eq!((c.empyrean.objects, c.empyrean.cells, c.total), (3, 6, 3));
        // GRSS ran every cell: 10..=60.
        let g = c.tools.iter().find(|t| t.slug == "grss").unwrap();
        let gs = g.stat.as_ref().unwrap();
        assert_eq!((gs.median, gs.p90), (35.0, 55.0));
        assert_eq!(g.emp_same, c.empyrean.stat);
        assert_eq!(g.closer_cells, Some(6));
        assert_eq!(e.median_text, Unit::Km.fmt(3.5));
        assert_eq!(gs.p90_text, Unit::Km.fmt(55.0));
    }

    /// Mutation target: a card that read empyrean's first-order arm would print the
    /// decoy's 100 times larger numbers.
    #[test]
    fn the_cards_read_the_no_uncertainty_arm_never_the_first_order_arm() {
        let rows = lfl_rows();
        let p = pops(&rows);
        for (card, want) in [
            (propagation_card(&rows, &p), 3.5),
            (propagation_timing_card(&rows, &p), 21.0),
        ] {
            let e = card.empyrean.stat.as_ref().unwrap();
            assert_eq!(
                e.median, want,
                "{}: empyrean's median is its no-uncertainty row's",
                card.title
            );
            for t in &card.tools {
                let s = t.emp_same.as_ref().unwrap();
                assert!(
                    s.p90 <= 6.0 * want / 3.5,
                    "{} {}: {s:?}",
                    card.title,
                    t.slug
                );
            }
        }
    }

    /// Mutation target: empyrean on a tool's row is over the cells BOTH ran, not all
    /// of empyrean's.
    #[test]
    fn a_tool_is_compared_with_empyrean_on_the_cells_both_ran() {
        let rows = lfl_rows();
        let c = propagation_card(&rows, &pops(&rows));
        let kete = c.tools.iter().find(|t| t.slug == "kete").unwrap();
        // kete ran A and B: four cells, empyrean 1..=4 there, kete 2..=8 (twice).
        assert_eq!((kete.objects, kete.cells), (2, 4));
        let (ts, es) = (kete.stat.as_ref().unwrap(), kete.emp_same.as_ref().unwrap());
        assert_eq!(ts.median, 5.0);
        assert!((ts.p90 - 7.4).abs() < 1e-12, "{}", ts.p90);
        assert_eq!(es.median, 2.5);
        assert!((es.p90 - 3.7).abs() < 1e-12, "{}", es.p90);
        assert_ne!(
            Some(es),
            c.empyrean.stat.as_ref(),
            "not empyrean's all-cells numbers"
        );
        assert_eq!(kete.closer_cells, Some(4));
    }

    /// Mutation target: a tool that ran fewer objects keeps its coverage gap, named
    /// by population, on the row and in the bar.
    #[test]
    fn a_tools_coverage_gap_is_counted_named_and_drawn() {
        let rows = lfl_rows();
        let c = propagation_card(&rows, &pops(&rows));
        let kete = c.tools.iter().find(|t| t.slug == "kete").unwrap();
        assert_eq!(kete.objects, 2);
        assert_eq!(
            kete.not_run,
            [NotRun {
                population: "Comet".into(),
                objects: vec!["C".into()]
            }]
        );
        let html = lfl_card_html(&c);
        assert!(
            html.contains("<span class=\"vq-c\"><b>2</b>/3</span>"),
            "{html}"
        );
        assert!(html.contains("2 of 3 objects run"));
        assert!(html.contains("<i class=\"na\" style=\"width:33.33%\"></i>"));
        let k = c.tools.iter().find(|t| t.slug == "kete").unwrap();
        assert_eq!(k.not_run[0].objects.len(), 1);
        assert!(html.contains("<div>not run: <span title="), "{html}");
        // empyrean's own row is full.
        assert!(html.contains("<span class=\"vq-c\"><b>3</b>/3</span>"));
        // GRSS ran everything: no hatch, no list.
        let g = c.tools.iter().find(|t| t.slug == "grss").unwrap();
        assert!(g.not_run.is_empty());
    }

    /// Rows with no JPL reference are in no tool's numerator and no tool's denominator: the plan
    /// holds none of them. The page names them once, in Known exceptions; a card prints nothing
    /// of them. `no_reference_by_object` counts every row over the run, every test type.
    /// Mutation: filter by one test type again and the count of the ephemeris row is lost.
    #[test]
    fn rows_with_no_jpl_reference_are_counted_over_the_run_and_never_on_a_card() {
        let rows = lfl_rows();
        let p = pops(&rows);
        let named = vec![
            NoReferenceRow {
                object: "A".into(),
                test_type: "propagation".into(),
                dt_days: -5475.0,
                observer: None,
                reason: "no JPL reference: Horizons has no ephemeris for A before 2014-12-31 23:59:07 TDB".into(),
            },
            NoReferenceRow {
                object: "A".into(),
                test_type: "propagation".into(),
                dt_days: -3650.0,
                observer: None,
                reason: "no JPL reference: Horizons has no ephemeris for A before 2014-12-31 23:59:07 TDB".into(),
            },
            NoReferenceRow {
                object: "A".into(),
                test_type: "ephemeris".into(),
                dt_days: -5475.0,
                observer: Some("500".into()),
                reason: "no JPL reference: Horizons has no ephemeris for A before 2014-12-31 23:59:07 TT".into(),
            },
        ];
        assert_eq!(
            no_reference_by_object(&named),
            [("A".to_string(), 3, vec!["2014-12-31".to_string()])]
        );
        assert!(no_reference_by_object(&[]).is_empty());
        // The card is the same whatever the run dropped, and prints no footnote.
        let card = propagation_card(&rows, &p);
        let html = lfl_card_html(&card);
        assert!(!html.contains("no JPL reference"), "{html}");
        assert!(!html.contains("vq-null"), "{html}");
        assert!(!details_table_html(&card, "").contains("no JPL reference"));
        // What JPL has no reference for is on the hover of the count that leaves it out.
        let hover = no_reference_hover(&named, "ephemeris");
        assert_eq!(
            hover,
            "no JPL reference, run by no tool: A 1 row before 2014-12-31"
        );
        assert!(details_table_html(&card, &hover).contains(&format!("title=\"{hover}\"")));
        assert_eq!(no_reference_hover(&[], "ephemeris"), "");
    }

    /// The engine's refusals: counted by object and test type over the run, and the Details block
    /// holds each distinct message once, those that differ only in their numbers under one
    /// verbatim example. Mutation: group on the unmasked message and every number is its own group.
    #[test]
    fn the_engine_messages_are_grouped_by_template_and_quoted_verbatim() {
        let refused = |object: &str, test_type: &str, dt: f64, reason: &str| RefusedRow {
            object: object.into(),
            test_type: test_type.into(),
            propagation_uncertainty: "none".into(),
            dt_days: dt,
            observer: None,
            force_model: "default".into(),
            reason: reason.into(),
        };
        let rows = vec![
            refused(
                "103P",
                "ephemeris",
                1.0,
                "empyrean FAIL (step size 1e-3 < 2e-9 at t=12)",
            ),
            refused(
                "103P",
                "ephemeris",
                2.0,
                "empyrean FAIL (step size 5e-3 < 7e-9 at t=40)",
            ),
            refused(
                "103P",
                "ephemeris",
                3.0,
                "empyrean FAIL (step size 5e-3 < 7e-9 at t=40)",
            ),
            refused("103P", "propagation", 3.0, "empyrean FAIL (other <b>)"),
            refused(
                "1I",
                "ephemeris",
                4.0,
                "trajectory out of ephemeris coverage",
            ),
        ];
        assert_eq!(
            engine_refused_by_object(&rows),
            [
                (
                    "103P".to_string(),
                    vec![("ephemeris".to_string(), 3), ("propagation".to_string(), 1)]
                ),
                ("1I".to_string(), vec![("ephemeris".to_string(), 1)]),
            ]
        );
        let groups = refused_message_groups(&rows);
        assert_eq!(groups[0].0, "103P");
        // Three rows, two distinct step messages (one template) and one other: two groups.
        assert_eq!(groups[0].1.len(), 2, "{groups:?}");
        assert!(
            groups[0].1.contains(&(
                "empyrean FAIL (step size 1e-3 < 2e-9 at t=12)".to_string(),
                1
            )),
            "{groups:?}"
        );
        let html = refused_messages_html(&rows);
        assert!(html.contains(&format!("id=\"{REFUSED_ANCHOR}\"")));
        // One row per object with its count; the messages are on the counts' hovers, not on the page.
        assert_eq!(html.matches("<span title=").count(), 2, "{html}");
        assert!(
            html.contains(">103P</td><td class=\"r1c\"><span title="),
            "{html}"
        );
        assert!(html.contains(">4</span></td>"), "{html}");
        assert!(html.contains(">1</span></td>"), "{html}");
        assert_eq!(
            html.matches("and 1 more that differ only in their numbers")
                .count(),
            1
        );
        // The message is shown as recorded (escaped for the page), the number-only variant once.
        assert!(
            html.contains("empyrean FAIL (step size 1e-3 &lt; 2e-9 at t=12)"),
            "{html}"
        );
        assert!(
            !html.contains("5e-3"),
            "the second variant is counted, not repeated"
        );
        assert!(html.contains("trajectory out of ephemeris coverage"));
        assert!(refused_messages_html(&[]).is_empty());
    }

    /// A reason is the one reason when a single one covers every object, else the leading kinds.
    #[test]
    fn a_not_compared_reason_is_the_one_reason_or_the_leading_kinds() {
        let one = ["sky convention differs from Horizons astrometric: deflection".to_string()];
        assert_eq!(excluded_why(one.iter()), one[0]);
        let two = [
            "force model not supported: DT".to_string(),
            "force model not supported: Yarkovsky".to_string(),
            "sky convention differs: x".to_string(),
        ];
        assert_eq!(
            excluded_why(two.iter()),
            "force model not supported, sky convention differs"
        );
    }

    #[test]
    fn the_ephemeris_cell_is_compared_on_the_observers_both_ran() {
        let mut rows = Vec::new();
        for (obs, emp, tool) in [("500", 2.0, 4.0), ("F51", 8.0, 99.0)] {
            let mut e = row("rust", "ephemeris", "A", "NEO", 0.0, Some(EMP_ACCURACY_ARM));
            e.observer = Some(obs.into());
            e.separation_arcsec = Some(emp * 1e-3);
            let mut c = row("core", "ephemeris", "A", "NEO", 0.0, Some(EMP_ACCURACY_ARM));
            c.observer = Some(obs.into());
            if obs == "500" {
                // jorbit ran the geocentre only.
                c.jorbit_separation_arcsec = Some(tool * 1e-3);
            }
            rows.extend([e, c]);
        }
        let c = ephemeris_card(&rows, &pops(&rows));
        // empyrean over both observers: mean of 2 and 8 mas.
        assert_eq!(c.empyrean.stat.as_ref().unwrap().median, 5.0);
        let j = c.tools.iter().find(|t| t.slug == "jorbit").unwrap();
        assert_eq!(j.stat.as_ref().unwrap().median, 4.0);
        assert_eq!(
            j.emp_same.as_ref().unwrap().median,
            2.0,
            "empyrean on jorbit's observer only, not its mean over every site"
        );
    }

    /// find_orb propagates its own orbit fit, not JPL's state: on the accuracy cards its
    /// rows are named and left out of the same-objects comparison. Mutation: drop the OWN_FIT_TOOLS check in `build_card` and find_orb gets a row.
    #[test]
    fn find_orb_is_named_not_compared_on_the_accuracy_cards() {
        let mut e = row(
            "rust",
            "propagation",
            "A",
            "NEO",
            0.0,
            Some(EMP_ACCURACY_ARM),
        );
        e.emp_vs_horizons_km = Some(1.0);
        let mut c = row(
            "core",
            "propagation",
            "A",
            "NEO",
            0.0,
            Some(EMP_ACCURACY_ARM),
        );
        c.findorb_vs_horizons_km = Some(500.0);
        c.findorb_time_ms = Some(9.0);
        c.kete_vs_horizons_km = Some(2.0);
        let rows = vec![e, c];
        let card = propagation_card(&rows, &pops(&rows));
        assert!(card.tools.iter().all(|t| t.slug != "findorb"));
        assert!(card.tools.iter().any(|t| t.slug == "kete"));
        assert_eq!(card.not_compared.len(), 1);
        assert!(
            card.not_compared[0]
                .1
                .contains("its own orbit fit, not JPL's state")
        );
        // The card prints no footnote; the Known exceptions chip names the tool.
        let html = lfl_card_html(&card);
        assert!(!html.contains("propagates its own orbit fit"), "{html}");
        assert!(!html.contains("not compared"), "{html}");
        assert!(!html.contains("vq-null"), "{html}");
    }

    /// Review E14: empyrean's cell was a mean over its rows and a tool's was the FIRST row, so two
    /// rows of one cell read differently for the two. Both are the mean of the cell's rows now.
    /// Mutation: take the first row again in `tool_cells_of` and the tool's cell reads 2.0, not 4.0.
    #[test]
    fn a_cell_with_several_rows_is_the_mean_for_empyrean_and_for_a_tool() {
        let mk = |ch: &str, v: f64| {
            let mut r = row(ch, "propagation", "A", "NEO", 0.0, Some(EMP_ACCURACY_ARM));
            if ch == "rust" {
                r.emp_vs_horizons_km = Some(v);
            } else {
                r.kete_vs_horizons_km = Some(v);
            }
            r
        };
        let rows = vec![
            mk("rust", 2.0),
            mk("rust", 6.0),
            mk("core", 2.0),
            mk("core", 6.0),
        ];
        let emp = emp_cells(&rows, "propagation", Some(EMP_ACCURACY_ARM), &|r| {
            r.emp_vs_horizons_km
        });
        let tool = tool_cells(&rows, "propagation", Some(EMP_ACCURACY_ARM), &|r| {
            r.kete_vs_horizons_km
        });
        let key = ("A".to_string(), 0, String::new());
        assert_eq!(emp[&key], 4.0);
        assert_eq!(
            tool[&key], 4.0,
            "a tool's cell is the mean of its rows, like empyrean's"
        );
    }

    /// A row a tool is named unsupported on is no cell, whatever number a runner wrote on it; the
    /// card names the object with the reason in the tool's coverage, and a tool every one of whose
    /// rows is excluded is named in `not_compared` with the reasons, never dropped. Mutation: drop
    /// the `excluded_for` check in `tool_cells_of` and the excluded number is scored.
    #[test]
    fn a_tool_excluded_on_a_row_has_no_cell_and_the_card_names_why() {
        let mk =
            |obj: &str, ch: &str| row(ch, "propagation", obj, "NEO", 0.0, Some(EMP_ACCURACY_ARM));
        let mut rows = Vec::new();
        for o in ["A", "B"] {
            let mut e = mk(o, "rust");
            e.emp_vs_horizons_km = Some(1.0);
            rows.push(e);
            let mut c = mk(o, "core");
            c.assist_vs_horizons_km = Some(7.0);
            c.kete_vs_horizons_km = Some(2.0);
            c.grss_vs_horizons_km = Some(9.0);
            if o == "B" {
                // ASSIST ran B and its number is on the row, but B needs DT: excluded by name.
                c.tool_unsupported = Some(
                    [(
                        "assist".to_string(),
                        "force model not supported: DT".to_string(),
                    )]
                    .into_iter()
                    .collect(),
                );
            } else {
                c.tool_unsupported = Some(
                    [(
                        "grss".to_string(),
                        "force model not supported: DT".to_string(),
                    )]
                    .into_iter()
                    .collect(),
                );
            }
            rows.push(c);
        }
        let card = propagation_card(&rows, &pops(&rows));
        let assist = card.tools.iter().find(|t| t.slug == "assist").unwrap();
        assert_eq!(assist.objects, 1, "ASSIST's number on B is not a cell");
        assert_eq!(assist.cells, 1);
        assert_eq!(assist.not_run_why.len(), 1);
        assert_eq!(
            assist.not_run_why[0].population,
            "force model not supported: DT"
        );
        assert_eq!(assist.not_run_why[0].objects, vec!["B".to_string()]);
        // GRSS ran A and B; A is excluded, so its 9 km on A is no cell either.
        let grss = card.tools.iter().find(|t| t.slug == "grss").unwrap();
        assert_eq!(grss.objects, 1);
        // kete is named by no exclusion: both cells.
        let kete = card.tools.iter().find(|t| t.slug == "kete").unwrap();
        assert_eq!((kete.objects, kete.cells), (2, 2));
        assert!(kete.not_run_why.is_empty());
        // A tool all of whose rows are excluded is named with the reasons.
        for r in rows.iter_mut().filter(|r| r.channel == "core") {
            r.tool_unsupported = Some(
                [(
                    "grss".to_string(),
                    "force model not supported: DT".to_string(),
                )]
                .into_iter()
                .collect(),
            );
        }
        let card = propagation_card(&rows, &pops(&rows));
        assert!(card.tools.iter().all(|t| t.slug != "grss"));
        assert!(
            card.not_compared
                .iter()
                .any(|(l, w)| l.contains("GRSS") && w == "force model not supported: DT"),
            "{:?}",
            card.not_compared
        );
    }

    /// An object whose JPL model has a term the engine cannot hold leaves the card for empyrean
    /// too, and the coverage line names why. Mutation: drop the `unsupported_by("empyrean")`
    /// check in `emp_cells` and empyrean scores the excluded object.
    #[test]
    fn empyrean_leaves_the_card_for_an_object_whose_jpl_model_it_cannot_hold() {
        let mk =
            |obj: &str, ch: &str| row(ch, "propagation", obj, "NEO", 0.0, Some(EMP_ACCURACY_ARM));
        let mut rows = Vec::new();
        for o in ["A", "Bennu"] {
            let mut e = mk(o, "rust");
            e.emp_vs_horizons_km = Some(1.0);
            let mut c = mk(o, "core");
            c.kete_vs_horizons_km = Some(2.0);
            if o == "Bennu" {
                let why = "force model not supported: AMRAT, RHO (JPL's model includes solar radiation pressure (AMRAT) and a thermophysical Yarkovsky model (RHO))";
                for r in [&mut e, &mut c] {
                    r.tool_unsupported = Some(
                        [("empyrean".to_string(), why.to_string())]
                            .into_iter()
                            .collect(),
                    );
                }
                c.tool_unsupported
                    .as_mut()
                    .unwrap()
                    .insert("kete".into(), why.into());
            }
            rows.push(e);
            rows.push(c);
        }
        let card = propagation_card(&rows, &pops(&rows));
        assert_eq!(card.empyrean.objects, 1, "Bennu is no empyrean cell");
        assert!(
            card.empyrean
                .not_run_why
                .iter()
                .any(|g| g.population.contains("AMRAT, RHO")
                    && g.objects == vec!["Bennu".to_string()]),
            "{:?}",
            card.empyrean.not_run_why
        );
        let kete = card.tools.iter().find(|t| t.slug == "kete").unwrap();
        assert_eq!(kete.objects, 1);
    }

    /// C11: the coverage denominator is the run's objects, so an object empyrean has no cell for
    /// shows as its own miss (empyrean 2 of 3), not as a smaller denominator. Mutation: take the
    /// denominator from empyrean's objects only and `total` becomes 2.
    /// C13: without the core channel the cards fail by name. Mutation: drop the check and an
    /// empty-tools report renders.
    #[test]
    fn the_cards_fail_by_name_when_the_core_channel_is_absent() {
        let rust_only: Vec<ValidationResult> = lfl_rows()
            .into_iter()
            .filter(|r| r.channel != "core")
            .collect();
        let e = require_reference_channel(&rust_only).unwrap_err();
        assert!(e.contains("`core`") && e.contains("absent"), "{e}");
        assert!(require_reference_channel(&lfl_rows()).is_ok());
    }

    #[test]
    fn the_coverage_denominator_is_the_runs_objects_so_empyreans_misses_show() {
        let mut rows = Vec::new();
        for (obj, k) in [("A", 1.0), ("B", 2.0)] {
            let mut e = row(
                "rust",
                "propagation",
                obj,
                "NEO",
                0.0,
                Some(EMP_ACCURACY_ARM),
            );
            e.emp_vs_horizons_km = Some(k);
            rows.push(e);
        }
        // Object C: a tool ran it, empyrean has no cell.
        let mut c = row(
            "core",
            "propagation",
            "C",
            "NEO",
            0.0,
            Some(EMP_ACCURACY_ARM),
        );
        c.grss_vs_horizons_km = Some(5.0);
        rows.push(c);
        let card = propagation_card(&rows, &pops(&rows));
        assert_eq!(card.total, 3, "the run has three objects");
        assert_eq!(card.empyrean.objects, 2, "empyrean covers two of them");
    }

    /// C12: a tool with cells but none on an object empyrean ran is named "no objects shared
    /// with empyrean", never dropped silently. Mutation: drop the `not_compared`
    /// push in `build_card` and the tool vanishes without a word.
    #[test]
    fn a_tool_sharing_no_object_with_empyrean_is_named_not_dropped() {
        let mut e = row(
            "rust",
            "propagation",
            "A",
            "NEO",
            0.0,
            Some(EMP_ACCURACY_ARM),
        );
        e.emp_vs_horizons_km = Some(1.0);
        let mut c = row(
            "core",
            "propagation",
            "B",
            "NEO",
            0.0,
            Some(EMP_ACCURACY_ARM),
        );
        c.kete_vs_horizons_km = Some(2.0);
        let rows = vec![e, c];
        let card = propagation_card(&rows, &pops(&rows));
        assert!(card.tools.iter().all(|t| t.slug != "kete"));
        assert!(
            card.not_compared
                .iter()
                .any(|(_, why)| why == "no objects shared with empyrean"),
            "{:?}",
            card.not_compared
        );
    }

    #[test]
    fn orbit_determination_timing_reads_the_plain_fit_row() {
        let mut rows = Vec::new();
        for (arm, ms) in [
            (None, 10.0),
            (Some(EMP_ACCURACY_ARM), 999.0),
            (Some(EMP_SECTION1_ARM), 777.0),
        ] {
            let mut r = row("rust", "orbit_determination", "A", "NEO", 0.0, arm);
            r.emp_time_ms = Some(ms);
            rows.push(r);
        }
        let mut c = row("core", "orbit_determination", "A", "NEO", 0.0, None);
        c.findorb_time_ms = Some(40.0);
        rows.push(c);
        let card = od_timing_card(&rows, &pops(&rows));
        assert_eq!(card.empyrean.stat.as_ref().unwrap().median, 10.0);
        assert_eq!(card.tools[0].slug, "findorb");
        assert_eq!(card.tools[0].stat.as_ref().unwrap().median, 40.0);
        assert!(
            card.empyrean_notes
                .iter()
                .any(|n| n.contains("no uncertainty method")),
            "the disclosure says which rows were read"
        );
    }

    fn od_help_rows() -> Vec<ValidationResult> {
        let mut rows = Vec::new();
        for (obj, k) in [("A", 1.0), ("B", 2.0), ("C", 3.0)] {
            let mut e = row("rust", "orbit_determination", obj, "NEO", 0.0, None);
            e.emp_time_ms = Some(10.0 * k);
            let mut c = row("core", "orbit_determination", obj, "NEO", 0.0, None);
            c.findorb_time_ms = Some(40.0 * k);
            c.grss_time_ms = Some(50.0 * k);
            c.orbfit_time_ms = Some(60.0 * k);
            rows.extend([e, c]);
        }
        rows
    }

    /// The bars of the two tools that cannot start from observations alone are marked on the
    /// card: another tone and hatching (the `help` classes), the text label "needed help to
    /// start", and the legend, once; a tool that starts from observations is not marked, and a
    /// propagation card (no OD fit) carries neither. Mutations: make `tool_needed_help` false
    /// (every assert on the marks fails); mark every tool (the findorb asserts fail); draw the
    /// legend on every card (the propagation assert fails).
    #[test]
    fn the_od_cards_mark_the_bars_of_the_tools_that_needed_help_and_show_the_legend() {
        let rows = od_help_rows();
        let card = od_timing_card(&rows, &pops(&rows));
        let flag = |slug: &str| {
            card.tools
                .iter()
                .find(|t| t.slug == slug)
                .unwrap()
                .needed_help
        };
        assert!(flag("grss") && flag("orbfit"));
        assert!(!flag("findorb"));
        assert!(!card.empyrean.needed_help);
        let html = lfl_card_html(&card);
        assert_eq!(html.matches("class=\"vq-lane help\"").count(), 2, "{html}");
        assert_eq!(html.matches("class=\"vq help\"").count(), 2);
        // The card prints no label and no legend: the hatch is named once, in the shared key, and
        // defined in the orbit-determination Details.
        assert!(
            !html.contains("<small>") && !html.contains("vq-help-legend"),
            "{html}"
        );
        let key = shared_key_html();
        assert_eq!(key.matches(NEEDED_HELP_LABEL).count(), 1, "{key}");
        assert!(
            key.contains("class=\"skg help\""),
            "a hatched mark, not colour alone"
        );
        assert!(html.contains(
            "needed help to start: cannot start from observations without an initial orbit; started from an IOD-sized offset of JPL&#39;s orbit"
        ) || html.contains(
            "needed help to start: cannot start from observations without an initial orbit; started from an IOD-sized offset of JPL's orbit"
        ));
        // The findorb row is the plain grey mark.
        let find = html
            .split("<details")
            .find(|d| d.contains("find_orb") || d.contains("findorb"))
            .unwrap();
        assert!(!find.contains("help"), "{find}");
        // The disclosure says what the start was.
        assert!(html.contains("cannot start from observations without an initial orbit"));
        // A card with no fit to mark carries no mark and no legend.
        let lfl = lfl_rows();
        let prop = propagation_card(&lfl, &pops(&lfl));
        let ph = lfl_card_html(&prop);
        assert!(
            !ph.contains("vq-lane help") && !ph.contains("vq-help-legend"),
            "{ph}"
        );
    }

    /// The orbit-determination card carries no arcs-fit or RMS fold and no legend: both live in
    /// the Details section, which keeps the numbers. Mutation: put the fold back in `od_card_html`
    /// and the first assertion fails.
    #[test]
    fn the_od_card_prints_no_fold_and_its_details_keep_the_arcs_fit_and_rms_rows() {
        let rows = od_help_rows();
        let accuracy = od_timing_card(&rows, &pops(&rows));
        let rms = od_timing_card(&rows, &pops(&rows));
        let fit = |slug: &str, label: &str| FitRow {
            slug: slug.into(),
            label: label.into(),
            fit: 3,
            not_converged: 0,
            not_attempted: 0,
            total: 3,
            needed_help: tool_needed_help(slug),
        };
        let c = OdCard {
            anchor: "s08b".into(),
            subtitle: "x".into(),
            total_objects: 3,
            total_arcs: 3,
            radar_arcs: 0,
            accuracy,
            fits: vec![
                fit("empyrean", "empyrean"),
                fit("grss", "GRSS"),
                fit("orbfit", "OrbFit"),
                fit("findorb", "find_orb"),
            ],
            rms,
            chi2_only: Vec::new(),
        };
        let html = od_card_html(&c);
        for gone in [
            "vq-fold",
            "arcs fit and post-fit RMS",
            "vq-help-legend",
            "vq-helptag",
            "vq-head",
            "vq-w3",
            "vr-q",
        ] {
            assert!(!html.contains(gone), "`{gone}` on the card: {html}");
        }
        assert!(html.contains("<h3>Orbit determination vs JPL</h3>"));
        let details = od_details_html(&c, &[]);
        assert!(
            details.contains(">arcs fit</th><th>no fit</th><th>not attempted</th>"),
            "{details}"
        );
        assert!(
            details.contains("GRSS") && details.contains("OrbFit"),
            "{details}"
        );
    }

    /// The card names why a tool has no fit by how it began, not by an object's name: OrbFit's
    /// reason for Hygiea was `Hygiea: no start: Hygiea: no measured IOD scale ...`, which the
    /// first-colon cut turned into the category "Hygiea". The reasons now begin with what they
    /// are (the object is the row's, not the reason's), and the category is `no start`.
    /// Mutation: put the object back in front of the reason and the category is its name.
    #[test]
    fn a_no_start_reason_shows_its_category_not_the_objects_name() {
        let mut r = row("core", "orbit_determination", "Hygiea", "MBA", 0.0, None);
        r.orbfit_error = Some(
            "no start: no measured IOD scale in the od-start fixture, so no start is made for \
             GRSS and OrbFit (never a default)"
                .to_string(),
        );
        assert_eq!(not_run_reason("orbfit", "Hygiea", Some(&r)), "no start");
        // A start refused for another cause begins with its own words, never the name either.
        r.orbfit_error = Some("the start equals JPL's catalog state: refused".to_string());
        assert_eq!(
            not_run_reason("orbfit", "Hygiea", Some(&r)),
            "the start equals JPL's catalog state"
        );
    }

    /// GRSS's failures are named by the kind its runner wrote, each its own category; an error
    /// with no kind shows its own first line and is never relabelled `did not converge`.
    /// Mutation: map every `grss_error` to `did not converge` again and every assert below but
    /// the last fails.
    #[test]
    fn a_grss_failure_is_named_by_its_kind_on_the_od_card() {
        let reason = |kind: Option<&str>, error: &str, converged: Option<bool>| {
            let mut r = row("core", "orbit_determination", "X", "NEO", 0.0, None);
            r.grss_error = Some(error.to_string());
            r.grss_error_kind = kind.map(str::to_string);
            r.grss_converged = converged;
            not_run_reason("grss", "X", Some(&r))
        };
        assert_eq!(
            reason(
                Some("no_start"),
                "no start: no measured IOD scale in the fixture",
                None
            ),
            "no start"
        );
        assert_eq!(
            reason(
                Some("crashed"),
                "GRSS crashed: the fit process died on SIGSEGV, so no fit was produced",
                None
            ),
            "crashed: the fit process died on SIGSEGV"
        );
        assert_eq!(
            reason(
                Some("timeout"),
                "GRSS timed out: the fit process ran past 600 s",
                None
            ),
            "timed out: the fit process ran past 600 s"
        );
        assert_eq!(
            reason(Some("exception"), "LinAlgError: SVD did not converge", None),
            "fit failed: LinAlgError: SVD did not converge"
        );
        assert_eq!(
            reason(
                Some("not_converged"),
                "GRSS LSQ did not converge in 10 iteration(s)",
                Some(false)
            ),
            "did not converge"
        );
        // Older data: no kind. The error's own first line, whatever it says.
        assert_eq!(
            reason(
                None,
                "RuntimeError: LUDecompose: Matrix is degenerate",
                None
            ),
            "RuntimeError: LUDecompose: Matrix is degenerate"
        );
        // A fit that ended without converging and wrote no error says so on its flag.
        let mut flagged = row("core", "orbit_determination", "X", "NEO", 0.0, None);
        flagged.grss_converged = Some(false);
        assert_eq!(
            not_run_reason("grss", "X", Some(&flagged)),
            "did not converge"
        );
    }

    /// The post-fit RMS table counts a GRSS or kete fit only when the tool reports it converged,
    /// and lists the others under the reason the orbit-determination card gives. Run 5 counted
    /// GRSS 29 (24 converged and 5 not) and kete 45 (41 and 4). Mutation: drop the `converged`
    /// gate and the objects of the not-converged fits are cells again.
    #[test]
    fn the_rms_table_counts_only_the_fits_a_tool_reports_converged() {
        let mut rows = Vec::new();
        // (object, GRSS converged, GRSS error kind, kete converged)
        for (obj, g, gk, k) in [
            ("A", Some(true), None, Some(true)),
            ("B", Some(false), Some("not_converged"), Some(false)),
            ("C", Some(true), None, Some(true)),
            ("D", Some(false), Some("not_converged"), Some(true)),
        ] {
            let mut e = row("rust", "orbit_determination", obj, "NEO", 0.0, None);
            e.od_rms_combined_arcsec = Some(0.5);
            let mut c = row("core", "orbit_determination", obj, "NEO", 0.0, None);
            c.grss_rms_arcsec = Some(0.6);
            c.grss_converged = g;
            if let Some(k) = gk {
                c.grss_error = Some("GRSS LSQ did not converge in 10 iteration(s)".into());
                c.grss_error_kind = Some(k.to_string());
            }
            c.kete_od_rms_arcsec = Some(0.7);
            c.kete_od_converged = k;
            c.findorb_rms_residual = Some(0.8);
            c.orbfit_rms_arcsec = Some(0.9);
            rows.extend([e, c]);
        }
        let card = od_rms_card(&rows, &pops(&rows));
        let tool = |slug: &str| card.tools.iter().find(|t| t.slug == slug).unwrap();
        assert_eq!(tool("grss").objects, 2, "A and C converged");
        assert_eq!(tool("kete").objects, 3, "A, C and D converged");
        // find_orb (rows with no coverage record) and OrbFit are read as they are.
        assert_eq!(tool("findorb").objects, 4);
        assert_eq!(tool("orbfit").objects, 4);
        let why = |slug: &str| {
            tool(slug)
                .not_run_why
                .iter()
                .map(|g| (g.population.clone(), g.objects.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            why("grss"),
            vec![(
                "did not converge".to_string(),
                vec!["B".to_string(), "D".to_string()]
            )]
        );
        assert_eq!(
            why("kete"),
            vec![("did not converge".to_string(), vec!["B".to_string()])]
        );
        assert!(why("findorb").is_empty() && why("orbfit").is_empty());
    }

    /// find_orb's post-fit RMS row counts only the fits over its coverage floor and lists the
    /// placeholder-orbit results by name under one reason. Mutation: drop the `findorb`
    /// gate in `od_rms_card` and the two under-floor objects are cells again.
    #[test]
    fn the_rms_table_does_not_count_a_find_orb_placeholder_orbit_as_a_fit() {
        let mut rows = Vec::new();
        for (obj, used, rejected) in [("A", 100, 3), ("B", 2, 881), ("C", 90, 0), ("D", 10, 90)] {
            let mut e = row("rust", "orbit_determination", obj, "NEO", 0.0, None);
            e.od_rms_combined_arcsec = Some(0.5);
            let mut c = row("core", "orbit_determination", obj, "NEO", 0.0, None);
            c.findorb_rms_residual = Some(0.012);
            c.findorb_n_obs_used = Some(used);
            c.findorb_n_obs_rejected = Some(rejected);
            rows.extend([e, c]);
        }
        let card = od_rms_card(&rows, &pops(&rows));
        let fo = card.tools.iter().find(|t| t.slug == "findorb").unwrap();
        assert_eq!(fo.objects, 2, "A and C are fits; B and D are placeholders");
        assert_eq!(fo.not_run_why.len(), 1, "one reason groups both objects");
        let g = &fo.not_run_why[0];
        // The whole category, short enough that `category` never cuts it.
        assert_eq!(g.population, "placeholder orbit");
        assert_eq!(g.objects, vec!["B".to_string(), "D".to_string()]);
    }

    /// GRSS arcs with no start list as `no start: A, B, ...`, the way OrbFit's do, never as
    /// `not attempted: no start: ...` (the grid cell adds `not attempted: ` once itself).
    /// Mutation: put the prefix back into the GRSS no_start category and this fails.
    #[test]
    fn a_grss_no_start_list_line_reads_no_start_like_orbfits() {
        let mut rows = Vec::new();
        // E ran in both tools, so each tool has a row; A to D have no start.
        for obj in ["A", "B", "C", "D", "E"] {
            let mut e = row("rust", "orbit_determination", obj, "NEO", 0.0, None);
            e.od_rms_combined_arcsec = Some(0.5);
            let mut c = row("core", "orbit_determination", obj, "NEO", 0.0, None);
            if obj == "E" {
                c.grss_rms_arcsec = Some(0.6);
                c.grss_converged = Some(true);
                c.orbfit_rms_arcsec = Some(0.9);
            } else {
                c.grss_error = Some("no start: no measured IOD scale".into());
                c.grss_error_kind = Some("no_start".to_string());
                c.orbfit_error = Some("no start: no measured IOD scale".into());
                c.orbfit_error_kind = Some("no_start".to_string());
            }
            rows.extend([e, c]);
        }
        let card = od_rms_card(&rows, &pops(&rows));
        let od = OdCard {
            anchor: "s08b".into(),
            subtitle: "x".into(),
            total_objects: 5,
            total_arcs: 5,
            radar_arcs: 0,
            accuracy: card.clone(),
            fits: Vec::new(),
            rms: card,
            chi2_only: vec!["layup".into(), "adam-core (Rust)".into()],
        };
        let html = od_details_html(&od, &[]);
        // The reason is on each name's hover, in the row's disclosure.
        let row = lfl_card_html(&od.rms);
        assert!(
            row.contains("not run: <span title=\"no start\">A</span>"),
            "{row}"
        );
        assert!(!html.contains("not attempted: no start"), "{html}");
        // The tools that report a reduced chi-square only are named in Details, not on the card.
        for tool in ["layup", "adam-core (Rust)"] {
            assert!(
                html.contains(&dash_row(tool, "reports a reduced chi-square, no RMS", 6)),
                "{tool}: {html}"
            );
        }
        assert!(!od_card_html(&od).contains("reduced chi-square"));

        // The arcs the pinned observations do not reach: each object named once, with the two
        // ranges, in the details only (never on the card); a covering file adds nothing.
        let arc = |object: &str, kind: &str, covers: bool| crate::jpl_arc::ArcRow {
            object: object.into(),
            kind: kind.into(),
            jpl_first: "1864-05-27".into(),
            jpl_last: "2025-10-01".into(),
            pinned_first: Some("1972-11-17".into()),
            pinned_last: Some("2025-09-30".into()),
            n_before: 10,
            n_after: 8,
            covers_jpl_arc: covers,
            floor: "1960-01-01".into(),
            n_floored: 0,
        };
        let ledger = [
            arc("Nysa", "optical", false),
            arc("Apophis", "optical", false),
            arc("Apophis", "radar", false),
            arc("Eros", "optical", true),
        ];
        let html = od_details_html(&od, &ledger);
        assert_eq!(
            html.matches(
                "<td class=\"r1c\">1972-11-17 to 2025-09-30</td><td class=\"r1c\">1864-05-27 to 2025-10-01</td>"
            )
            .count(),
            2,
            "{html}"
        );
        assert_eq!(
            html.matches(">Apophis<").count(),
            1,
            "an object with two short files is one line"
        );
        assert!(
            html.contains(">Nysa<") && !html.contains(">Eros<"),
            "{html}"
        );
        assert!(
            html.contains(">before 1960-01-01</th>")
                && html.contains("the pinned observations, or the observation floor, stop short"),
            "{html}"
        );
        assert!(
            !od_card_html(&od).contains("1864-05-27"),
            "nothing on the card"
        );
        assert!(
            !od_details_html(&od, &[arc("Eros", "optical", true)]).contains("s08b-arc-coverage")
        );

        // The observation floor: named in the details whenever the run cut its fixtures
        // (the first day the registered Earth-orientation file covers, the same for every tool),
        // however many objects it cut or whether it cut any; an object it cut carries the count
        // only, never the day again.
        let floored = |object: &str, n: usize| {
            let mut r = arc(object, "optical", false);
            r.n_floored = n;
            r.floor = "1962-02-01".into();
            r
        };
        let html = od_details_html(&od, &[floored("Eros", 4765), floored("Nysa", 488)]);
        assert!(
            html.contains("<td class=\"r1c\">4765</td>")
                && html.contains("<td class=\"r1c\">488</td>"),
            "{html}"
        );
        assert_eq!(
            html.matches(">before 1962-02-01</th>").count(),
            1,
            "the floor day is printed once: {html}"
        );
        // A run the floor cut nothing from still names the floor once, and has no short-arc table.
        let mut covering = arc("Eros", "optical", true);
        covering.floor = "1962-02-01".into();
        let html = od_details_html(&od, &[covering]);
        assert!(
            html.contains("with radar; observation floor 1962-02-01: observations dated before it"),
            "{html}"
        );
        assert!(!html.contains("s08b-arc-coverage"), "{html}");
        // No ledger, no floor line (a run that cut nothing).
        assert!(!od_details_html(&od, &[]).contains("observation floor"));
    }

    #[test]
    fn there_is_one_adam_core_and_it_is_the_rust_api() {
        let mut rows = lfl_rows();
        for r in rows.iter_mut().filter(|r| r.channel == "core") {
            r.adam_core_vs_horizons_km = Some(7.0);
            r.adam_core_rust_vs_horizons_km = Some(8.0);
        }
        let c = propagation_card(&rows, &pops(&rows));
        let ac: Vec<&LflRow> = c
            .tools
            .iter()
            .filter(|t| t.label.contains("adam-core"))
            .collect();
        assert_eq!(ac.len(), 1, "{ac:?}");
        assert_eq!(ac[0].label, "adam-core");
        assert_eq!(ac[0].stat.as_ref().unwrap().median, 8.0);
        assert!(!lfl_card_html(&c).contains("(Rust)"));
    }

    /// The Details table prints the card's own text, row for row.
    #[test]
    fn the_details_table_prints_the_numbers_of_the_card() {
        let rows = lfl_rows();
        let c = propagation_card(&rows, &pops(&rows));
        let table = details_table_html(&c, "");
        for r in std::iter::once(&c.empyrean).chain(&c.tools) {
            let s = r.stat.as_ref().unwrap();
            assert!(
                table.contains(&format!(
                    ">{}</td><td class=\"r1c\">{}</td>",
                    s.median_text, s.p90_text
                )),
                "{}",
                r.slug
            );
            assert!(table.contains(&format!("{}/{}", r.objects, c.total)));
        }
        // The card row prints two medians: the tool's, then empyrean's on the same objects (its
        // own row: none, then its median over all its objects). The p90 is the tick, and in the
        // row's disclosure.
        let card_html = lfl_card_html(&c);
        for r in std::iter::once(&c.empyrean).chain(&c.tools) {
            let s = r.stat.as_ref().unwrap();
            let e = r.emp_same.as_ref().unwrap();
            let want = if r.slug == "empyrean" {
                format!(
                    "<span class=\"vq-n tl\"></span><span class=\"vq-n em\">{}</span>",
                    s.median_text
                )
            } else {
                format!(
                    "<span class=\"vq-n tl\">{}</span><span class=\"vq-n em\">{}</span>",
                    s.median_text, e.median_text
                )
            };
            assert!(
                card_html.contains(&want),
                "{}: `{want}` not in the row",
                r.slug
            );
            assert!(
                !card_html.contains(&format!("<b>{}</b> · {}", s.median_text, s.p90_text)),
                "the p90 is not printed in the row"
            );
            // The disclosure carries the p90 of the tool and of empyrean on the same objects.
            if r.slug != "empyrean" {
                assert!(
                    card_html.contains(&format!(
                        "<div>p90 <span class=\"mono\">{}</span>, empyrean <span class=\"mono\">{}</span></div>",
                        s.p90_text, e.p90_text
                    )),
                    "{}",
                    r.slug
                );
            }
        }
    }

    #[test]
    fn the_axis_holds_every_mark_and_ends_on_a_tick() {
        let rows = lfl_rows();
        let c = propagation_card(&rows, &pops(&rows));
        let a = c.axis.as_ref().unwrap();
        assert!(a.lo_decade <= 0 && a.hi_decade >= 2, "{a:?}");
        assert_eq!(a.ticks.last().unwrap().0, a.hi_decade);
        assert!(a.ticks.len() <= 5);
        let html = lfl_card_html(&c);
        assert!(!html.contains('\u{2014}'), "no em dash");
        assert!(!html.contains(" AU"));
    }

    #[test]
    fn no_text_on_the_cards_is_under_eleven_pixels() {
        for line in CARDS_CSS.lines() {
            let mut rest = line;
            while let Some(i) = rest.find("font-size:") {
                let v = rest[i + 10..].trim_start();
                let px: f64 = v
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || *c == '.')
                    .collect::<String>()
                    .parse()
                    .unwrap();
                assert!(px >= 11.0, "text under 11 px: `{line}`");
                rest = &rest[i + 10..];
            }
        }
    }

    #[test]
    fn numbers_are_three_significant_figures_with_a_unit_and_thin_space_thousands() {
        assert_eq!(Unit::Km.fmt(594_926.0), "595\u{202f}000 km");
        assert_eq!(Unit::Km.fmt(501.99), "502 km");
        assert_eq!(Unit::Km.fmt(0.2626), "263 m");
        assert_eq!(Unit::Km.fmt(10_172.95), "10\u{202f}200 km");
        assert_eq!(Unit::Km.fmt(2.0123), "2.01 km");
        assert_eq!(Unit::Ms.fmt(22_445.96), "22.4 s");
        assert_eq!(Unit::Ms.fmt(65_700.0), "65.7 s");
        assert_eq!(Unit::Ms.fmt(335_970.0), "336 s");
        assert_eq!(Unit::Ms.fmt(4.4046), "4.40 ms");
        assert_eq!(Unit::Mas.fmt(0.0260), "26.0 \u{b5}as");
        assert_eq!(Unit::Mas.fmt(135_310.0), "135\u{2033}");
        assert_eq!(Unit::Sigma.fmt(12.9069), "12.9\u{3c3}");
        assert_eq!(sig3(999.6), "1000");
        assert_eq!(sig3(0.0), "0");
    }

    /// layup's arc with no fit is named by its flag, name and meaning (the text the grid gives),
    /// or by the exception line of its error; the generic fallback is only for a row that records
    /// neither. Mutation: drop the `layup` branch before `own` and all three asserts see "no
    /// converged fit written".
    #[test]
    fn a_layup_arc_with_no_fit_is_named_by_its_flag_or_its_error() {
        let mut r = row("core", "orbit_determination", "X", "NEO", 0.0, None);
        assert_eq!(
            not_run_reason("layup", "X", Some(&r)),
            "no converged fit written"
        );
        r.layup_flag = Some(4);
        r.layup_flag_name = Some("FLAG_BUILDUP_FAILED".to_string());
        r.layup_flag_meaning =
            Some("primary interval converged; the incremental build-up did not".to_string());
        assert_eq!(
            not_run_reason("layup", "X", Some(&r)),
            "layup flag 4, FLAG_BUILDUP_FAILED: primary interval converged; the incremental \
             build-up did not"
        );
        r.layup_error = Some(
            "orbitfit exit 1:   File \"x.py\", line 633 | raise ValueError(\"At least\") | \
             ValueError: At least one object has more rows than the max allowed."
                .to_string(),
        );
        assert_eq!(
            not_run_reason("layup", "X", Some(&r)),
            "orbitfit exit 1: ValueError: At least one object has more rows than the max allowed."
        );
        // The merge stores the comparison's refusal on the row; the exception is still named.
        // Mutation: move the layup-error branch below the `fit_vs_jpl` note and this reads
        // "orbitfit exit 1".
        // The note `tool_fit` refuses an errored layup row with (proved in jpl_fit's tests).
        let note = r.layup_error_shown().unwrap();
        r.fit_vs_jpl = Some(
            [(
                "layup".to_string(),
                crate::schema::FitVsJpl {
                    epoch_mjd_tdb: 60_000.0,
                    fit_epoch_mjd_tdb: 60_000.0,
                    offset_km: None,
                    k: 6,
                    sigma_jpl: None,
                    sigma_combined: None,
                    position_only: false,
                    treatment: String::new(),
                    empyrean_offset_km: None,
                    jpl_nongrav: false,
                    note: Some(note),
                },
            )]
            .into_iter()
            .collect(),
        );
        assert_eq!(
            not_run_reason("layup", "X", Some(&r)),
            "orbitfit exit 1: ValueError: At least one object has more rows than the max allowed."
        );
    }

    /// kete's exception keeps its message in the card's category, and no category ends mid-word.
    /// Mutation: restore the first-colon cut and the kete category is "ValueError".
    #[test]
    fn a_kete_failure_keeps_its_message_and_no_category_ends_mid_word() {
        let mut r = row("core", "orbit_determination", "2014 AA", "NEO", 0.0, None);
        r.kete_od_error = Some(
            "ValueError: The observations do not constrain the fit parameters [\"p\", \"f\"]; \
             fix them or add observations."
                .to_string(),
        );
        let c = not_run_reason("kete", "2014 AA", Some(&r));
        assert!(
            c.starts_with("fit failed: ValueError: The observations do not constrain the"),
            "{c}"
        );
        // A long reason with no colon is cut at a word and ends with an ellipsis.
        let long = "the quick brown fox jumps over the lazy dog and keeps on running past the \
                    river bank until nightfall";
        let cat = category(long);
        assert!(cat.ends_with('\u{2026}'), "{cat}");
        let kept = cat.trim_end_matches('\u{2026}');
        assert!(
            long.starts_with(kept) && long[kept.len()..].starts_with(' '),
            "{cat}"
        );
    }

    /// The timing card counts attempts, and says so: a find_orb arc with no fit still carries its
    /// time, and the label, subtitle and the disclosure all say attempts (find_orb 49 against 45
    /// fits, layup 43 against 19 on run 7). Mutation: restore "fits, one per object" and the
    /// label assert fails.
    #[test]
    fn the_timing_card_says_attempts_and_keeps_the_time_of_a_failed_one() {
        let mut rows = Vec::new();
        for (obj, ms, failed) in [("A", 10.0, false), ("B", 30.0, true)] {
            let mut e = row("rust", "orbit_determination", obj, "NEO", 0.0, None);
            e.emp_time_ms = Some(5.0);
            let mut c = row("core", "orbit_determination", obj, "NEO", 0.0, None);
            c.findorb_time_ms = Some(ms);
            if failed {
                c.findorb_error = Some("find_orb produced no solution".to_string());
            }
            rows.extend([e, c]);
        }
        let card = od_timing_card(&rows, &pops(&rows));
        assert_eq!(card.cell_label, "attempts, one per object");
        assert_eq!(card.subtitle, "wall time per attempt");
        let fo = card.tools.iter().find(|t| t.slug == "findorb").unwrap();
        assert_eq!(fo.cells, 2, "the failed attempt's time is a cell too");
        assert!(
            card.empyrean_notes
                .iter()
                .any(|n| n.contains("fit that did not converge included")),
            "{:?}",
            card.empyrean_notes
        );
    }

    /// Bennu leaves empyrean's headline because the run marks it unsupported for empyrean on the
    /// merged (core) rows, not on empyrean's own (rust) rows; the exclusion is read off the rows,
    /// never a name. Mutation: restore the per-row `unsupported_by` check alone in `emp_cells`
    /// (drop `objects_excluded_for_empyrean`) and Bennu's cell is back in empyrean's median.
    #[test]
    fn the_run_marks_the_object_empyrean_leaves_out_on_the_merged_rows_only() {
        let mk =
            |obj: &str, ch: &str| row(ch, "propagation", obj, "NEO", 0.0, Some(EMP_ACCURACY_ARM));
        let mut rows = Vec::new();
        for (o, km) in [("A", 1.0), ("Zed", 276.0)] {
            let mut e = mk(o, "rust");
            e.emp_vs_horizons_km = Some(km);
            let mut c = mk(o, "core");
            c.kete_vs_horizons_km = Some(2.0);
            if o == "Zed" {
                // Only the core row carries the mark, as in the merged run.
                c.tool_unsupported = Some(
                    [(
                        "empyrean".to_string(),
                        "force model not supported: AMRAT".to_string(),
                    )]
                    .into_iter()
                    .collect(),
                );
            }
            rows.extend([e, c]);
        }
        let card = propagation_card(&rows, &pops(&rows));
        assert_eq!(card.empyrean.objects, 1);
        assert_eq!(card.empyrean.stat.as_ref().unwrap().median, 1.0);
        assert!(card.empyrean.not_run_why[0].objects == vec!["Zed".to_string()]);
        // Named on the hover of the Details count, and in the row's disclosure.
        let t = details_table_html(&card, "");
        assert!(
            t.contains("<span title=\"Zed: force model not supported: AMRAT\">1/2</span>"),
            "{t}"
        );
        assert!(
            lfl_card_html(&card)
                .contains("not run: <span title=\"force model not supported: AMRAT\">Zed</span>")
        );
    }

    /// A cell whose two values differ by under 5% of the larger is a tie, and the counts are
    /// closer, tie and farther apart. Mutation: set `TIE_FRACTION` to 0 and the tie count is 0.
    #[test]
    fn a_cell_under_five_percent_apart_is_a_tie_not_a_loss() {
        assert_eq!(cell_verdict(100.0, 96.0), CellVerdict::Tie);
        assert_eq!(cell_verdict(96.0, 100.0), CellVerdict::Tie);
        assert_eq!(cell_verdict(100.0, 90.0), CellVerdict::Closer);
        assert_eq!(cell_verdict(90.0, 100.0), CellVerdict::Farther);
        assert_eq!(cell_verdict(0.0, 0.0), CellVerdict::Tie);
        let mut rows = Vec::new();
        for (i, (emp, tool)) in [(10.0, 10.2), (10.0, 20.0), (20.0, 10.0)]
            .iter()
            .enumerate()
        {
            let obj = format!("O{i}");
            let mut e = row(
                "rust",
                "propagation",
                &obj,
                "NEO",
                0.0,
                Some(EMP_ACCURACY_ARM),
            );
            e.emp_vs_horizons_km = Some(*emp);
            let mut c = row(
                "core",
                "propagation",
                &obj,
                "NEO",
                0.0,
                Some(EMP_ACCURACY_ARM),
            );
            c.kete_vs_horizons_km = Some(*tool);
            rows.extend([e, c]);
        }
        let card = propagation_card(&rows, &pops(&rows));
        let k = card.tools.iter().find(|t| t.slug == "kete").unwrap();
        assert_eq!(
            (k.closer_cells, k.tie_cells, k.farther_cells),
            (Some(1), Some(1), Some(1))
        );
        let h = lfl_card_html(&card);
        assert!(
            h.contains(
                "<div title=\"of 3 shared cells; a tie is under 5% apart\">empyrean closer <b>1</b> · tie <b>1</b> · farther <b>1</b></div>"
            ),
            "{h}"
        );
    }

    /// The objects a row names as not run are exactly the gap in its coverage count: an object with
    /// one excluded row and one cell ran, and an object with no cell and no reason is still named.
    /// Mutation: take the names from the tool's exclusions alone and both counts are wrong.
    #[test]
    fn the_not_run_names_add_up_to_the_coverage_gap() {
        let mut rows = Vec::new();
        for (obj, dt, kete, excluded) in [
            ("A", 0.0, Some(1.0), false),
            ("A", 30.0, None, true),
            ("B", 0.0, None, true),
            ("C", 0.0, None, false),
        ] {
            let mut e = row(
                "rust",
                "propagation",
                obj,
                "NEO",
                dt,
                Some(EMP_ACCURACY_ARM),
            );
            e.emp_vs_horizons_km = Some(1.0);
            let mut c = row(
                "core",
                "propagation",
                obj,
                "NEO",
                dt,
                Some(EMP_ACCURACY_ARM),
            );
            c.kete_vs_horizons_km = kete;
            if excluded {
                c.tool_unsupported = Some(
                    [(
                        "kete".to_string(),
                        "force model not supported: DT".to_string(),
                    )]
                    .into_iter()
                    .collect(),
                );
            }
            rows.extend([e, c]);
        }
        let card = propagation_card(&rows, &pops(&rows));
        let k = card.tools.iter().find(|t| t.slug == "kete").unwrap();
        assert_eq!((k.objects, card.total), (1, 3));
        let named: Vec<(&str, &str)> = k
            .not_run_why
            .iter()
            .flat_map(|g| {
                g.objects
                    .iter()
                    .map(|o| (o.as_str(), g.population.as_str()))
            })
            .collect();
        assert_eq!(
            named,
            [("B", "force model not supported: DT"), ("C", NO_NUMBER)]
        );
    }

    /// A row that did not run many objects names six and counts the rest, each object once however
    /// many reasons it has. Mutation: print every name and the disclosure is a paragraph again.
    #[test]
    fn a_long_not_run_list_is_six_names_and_a_count() {
        let (rows, _) = (lfl_rows(), ());
        let card = propagation_card(&rows, &pops(&rows));
        let mut r = card.empyrean.clone();
        let names: Vec<String> = (0..20).map(|i| format!("Object {i:02}")).collect();
        r.not_run_why = vec![
            NotRun {
                population: "reason one".into(),
                objects: names.clone(),
            },
            NotRun {
                population: "reason two".into(),
                objects: vec![names[0].clone()],
            },
        ];
        let h = not_run_html(&r);
        assert_eq!(h.matches("</span>").count(), NAMES_SHOWN + 1, "{h}");
        assert!(
            h.starts_with("<span title=\"reason one; reason two\">Object 00</span>, "),
            "{h}"
        );
        assert!(h.ends_with(">14 more</span>"), "{h}");
        assert!(h.contains("Object 19"), "the rest are on the hover: {h}");
        // Seven fit without a count: "1 more" is no shorter than the name.
        r.not_run_why[0].objects.truncate(NAMES_SHOWN + 1);
        assert!(!not_run_html(&r).contains("more"), "{}", not_run_html(&r));
    }

    /// Every tool in the registry declares a gravity model, printed in the tool's section. Mutation:
    /// delete one entry of `GRAVITY_MODELS` and this fails by tool name.
    #[test]
    fn every_tool_declares_a_gravity_model() {
        for t in crate::tool_registry::externals() {
            assert_ne!(gravity_model(t.slug), "not declared", "{}", t.slug);
        }
        assert_eq!(gravity_model("kete"), "DE440s + SB441-N16");
        assert_eq!(gravity_model("nobody"), "not declared");
    }

    /// The lane carries empyrean's median as a filled dot on the band's low edge, and the shared
    /// key names every mark once. Mutation: drop the `ed` dot from `lane`.
    #[test]
    fn the_lane_has_the_empyrean_dot_and_the_key_names_each_mark_once() {
        let rows = lfl_rows();
        let c = propagation_card(&rows, &pops(&rows));
        let h = lfl_card_html(&c);
        assert_eq!(h.matches("class=\"ed\"").count(), 1 + c.tools.len());
        assert!(
            !h.contains("class=\"vq-key\"")
                && !h.contains("vq-head")
                && !h.contains("class=\"flr\"")
        );
        let k = shared_key_html();
        for w in [
            "tool</b> median to p90",
            "empyrean</b> on the same objects",
            "needed help to start",
            "objects run",
        ] {
            assert_eq!(k.matches(w).count(), 1, "{w}");
        }
        assert_eq!(h.matches("<footer>").count(), 1);
    }
}
