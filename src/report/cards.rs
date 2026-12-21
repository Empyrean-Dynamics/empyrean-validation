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
    /// Cells on which empyrean is closer to JPL; accuracy cards only.
    pub closer_cells: Option<usize>,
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
    /// Further lines for the disclosure (the combined metric, what a score could
    /// not use).
    pub lines: Vec<String>,
    /// Orbit determination: the tool cannot start a fit from observations alone and was started
    /// from an IOD-sized offset of JPL's orbit ([`crate::od_start`]). Its marks are drawn in
    /// another tone with hatching, labelled "needed help to start", and the card carries the
    /// legend.
    #[serde(default)]
    pub needed_help: bool,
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

/// The Details block of the engine's refusals: each object's distinct messages, verbatim in a
/// monospace quote, those that differ only in their numbers grouped under one example. Empty when
/// the engine refused nothing.
pub fn refused_messages_html(rows: &[RefusedRow]) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let mut h = format!(
        "<div class=\"grid-summary\" id=\"{REFUSED_ANCHOR}\">empyrean refused {} rows: the engine's messages, by object</div><div class=\"vq-refused\">",
        rows.len()
    );
    for (object, groups) in refused_message_groups(rows) {
        h.push_str(&format!("<div class=\"vq-refobj\"><b>{}</b>", esc(&object)));
        for (msg, more) in groups {
            h.push_str(&format!(
                "<blockquote class=\"vq-msg\">{}</blockquote>",
                esc(&msg)
            ));
            if more > 0 {
                h.push_str(&format!(
                    "<p class=\"vq-samenum\">and {more} more that differ only in their numbers</p>"
                ));
            }
        }
        h.push_str("</div>");
    }
    h.push_str("</div>");
    h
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

/// empyrean's cells: the rust channel's rows of `test_type` on `arm`
/// (`None` = the untagged row), a cell with several rows meaned ([`mean_cells`]).
fn emp_cells(
    results: &[ValidationResult],
    test_type: &str,
    arm: Option<&str>,
    f: &dyn Fn(&ValidationResult) -> Option<f64>,
) -> CellVals {
    let mut acc: BTreeMap<CellKey, Vec<f64>> = BTreeMap::new();
    for r in results {
        if r.channel == "rust"
            && r.test_type == test_type
            && r.propagation_uncertainty.as_deref() == arm
            && r.unsupported_by("empyrean").is_none()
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
                .then(|| pairs.iter().filter(|(_, t, e)| e < t).count()),
            not_run: group_not_run(&not_run, pops),
            // The objects the tool was named unsupported on, by the reason: the disclosure lists
            // these instead of the populations.
            not_run_why: t
                .excluded
                .into_iter()
                .map(|(why, objects)| NotRun {
                    population: why,
                    objects: objects.into_iter().collect(),
                })
                .collect(),
            note: t.note.map(str::to_string),
            within_bound: None,
            lines: Vec::new(),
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
            title: "Propagation",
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
            title: "Ephemeris",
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

/// The propagation timing card. ASSIST is timed on its integrate-only boundary.
pub fn propagation_timing_card(
    results: &[ValidationResult],
    pops: &BTreeMap<String, String>,
) -> LflCard {
    let arm = Some(EMP_ACCURACY_ARM);
    let emp = emp_cells(results, "propagation", arm, &|r| r.emp_time_ms);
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
        if let Some(setup) = crate::adapter::adapter(id).and_then(|a| a.contract.od_setup) {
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

/// The lane: empyrean's median-to-p90 band, with the tool's ring and tick over it.
fn lane(
    axis: &Axis,
    tool: Option<&Stat>,
    emp: &Stat,
    with_floor: bool,
    label: &str,
    title: &str,
    needed_help: bool,
) -> String {
    let (ea, eb) = (pos(axis, emp.median), pos(axis, emp.p90));
    let floor = axis
        .floor
        .as_ref()
        .filter(|_| with_floor)
        .map(|(v, _)| format!("<i class=\"flr\" style=\"left:{:.2}%\"></i>", pos(axis, *v)))
        .unwrap_or_default();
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
        "<span class=\"vq-lane{}\" role=\"img\" aria-label=\"{}\" title=\"{}\"><span class=\"vq-plot\"><i class=\"eb\" style=\"left:{ea:.2}%;width:{:.2}%\"></i>{floor}{mark}</span></span>",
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
    let two = axis.floor.as_ref().map(|(v, l)| {
        spans.push_str(&format!(
            "<span class=\"fl\" style=\"left:{:.2}%\" title=\"{}\">{}</span>",
            pos(axis, *v),
            esc(l),
            esc(l)
        ));
        " two"
    });
    format!(
        "<span class=\"vq-axis\"><span class=\"ax{}\">{spans}</span><span></span></span>",
        two.unwrap_or("")
    )
}

fn head_html() -> &'static str {
    "<div class=\"vq-head\"><span class=\"hn\">median · p90</span><span class=\"hc\">objects run</span></div>"
}

/// The key, once in each card's footer: the two marks drawn one above the other.
const KEY_HTML: &str = "<span class=\"vq-key\" role=\"img\" aria-label=\"Grey mark: the tool, ring at its median, tick at its p90. Blue band: empyrean on the same objects, median to p90.\"><span></span><span class=\"ends\"><span>median</span><span>p90</span></span><span></span><span>tool</span><span class=\"g\"><i class=\"rng\" style=\"left:0;width:100%\"></i><i class=\"dot\" style=\"left:0\"></i><i class=\"tick\" style=\"left:100%\"></i></span><span></span><span>empyrean</span><span class=\"g\"><i class=\"eb\" style=\"left:0;width:100%\"></i></span><span>same objects</span></span>";

/// The disclosure of a tool's row.
fn tool_more(card: &LflCard, r: &LflRow) -> String {
    let mut h = String::new();
    if let Some(e) = &r.emp_same {
        h.push_str(&format!(
            "<div><b>empyrean, same {} objects</b> <span class=\"mono\">{} · {}</span></div>",
            r.objects,
            esc(&e.median_text),
            esc(&e.p90_text)
        ));
    }
    if let Some(c) = r.closer_cells {
        h.push_str(&format!(
            "<div>empyrean closer to JPL on <b>{c}</b> of <b>{}</b> shared cells</div>",
            r.cells
        ));
    } else {
        h.push_str(&format!(
            "<div><b>{}</b> shared {}</div>",
            r.cells,
            esc(&card.cell_label)
        ));
    }
    let n_not: usize = r.not_run.iter().map(|g| g.objects.len()).sum();
    if !r.not_run_why.is_empty() {
        for g in &r.not_run_why {
            h.push_str(&format!(
                "<div><b>not run ({})</b> {}: {}</div>",
                g.objects.len(),
                esc(&g.population),
                esc(&g.objects.join(", "))
            ));
        }
    } else if n_not > 0 {
        let groups: Vec<String> = r
            .not_run
            .iter()
            .map(|g| {
                format!(
                    "<span class=\"pop\">{}</span> {}",
                    esc(&g.population),
                    esc(&g.objects.join(", "))
                )
            })
            .collect();
        h.push_str(&format!(
            "<div><b>not run ({n_not})</b> {}</div>",
            groups.join(" · ")
        ));
    }
    if r.needed_help {
        h.push_str(&format!(
            "<div><b>{NEEDED_HELP_LABEL}</b>: {}</div>",
            esc(crate::od_start::START_LABEL)
        ));
    }
    for l in &r.lines {
        h.push_str(&format!("<div>{}</div>", esc(l)));
    }
    if let Some(n) = &r.note {
        h.push_str(&format!("<div>{}</div>", esc(n)));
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
    let mut quals: Vec<&str> = r.qualifier.as_deref().into_iter().collect();
    if r.needed_help {
        quals.push(NEEDED_HELP_LABEL);
    }
    let qual = if quals.is_empty() {
        String::new()
    } else {
        format!("<small>{}</small>", esc(&quals.join(" · ")))
    };
    let more = if me {
        let mut m = format!("<div><b>{}</b> {}</div>", r.cells, esc(&card.cell_label));
        for n in &card.empyrean_notes {
            m.push_str(&format!("<div>{}</div>", esc(n)));
        }
        for l in &r.lines {
            m.push_str(&format!("<div>{}</div>", esc(l)));
        }
        m
    } else {
        tool_more(card, r)
    };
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
    let w3 = r
        .within_bound
        .map(|(n, m)| format!("<span class=\"vq-w3\">{n} of {m} within JPL 99.73%</span>"))
        .unwrap_or_default();
    let body = format!(
        "<span class=\"vq-g\"><span class=\"vq-l1\"><span class=\"vq-t\">{}{qual}<i class=\"pm\"></i></span><span class=\"vq-n\"><b>{}</b> · {}</span>{w3}</span><span class=\"vq-c\"><b>{}</b>/{}</span>{}{}</span>",
        esc(&r.label),
        esc(&stat.median_text),
        esc(&stat.p90_text),
        r.objects,
        card.total,
        lane(
            axis,
            if me { None } else { Some(stat) },
            emp,
            true,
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

/// The legend of the marked bars, once on every card that has one.
pub(crate) fn help_legend_html() -> String {
    format!(
        "<p class=\"vq-help-legend\"><span class=\"sw\" aria-hidden=\"true\"></span><span>{}</span></p>",
        esc(crate::od_start::LEGEND)
    )
}

/// One like-for-like card.
pub fn lfl_card_html(card: &LflCard) -> String {
    let dec = card
        .axis
        .as_ref()
        .map(|a| a.hi_decade - a.lo_decade)
        .unwrap_or(1);
    let mut h = format!(
        "<article class=\"vr-card vq-card\" data-card=\"{}\" style=\"--dec:{dec}\"><header><h3>{}</h3><span class=\"vr-q\">{}</span></header><div class=\"vq-list\">",
        esc(&card.anchor),
        esc(&card.title),
        esc(&card.subtitle)
    );
    match &card.axis {
        Some(axis) => {
            h.push_str(head_html());
            h.push_str(&row_html(card, &card.empyrean, true, None));
            for t in &card.tools {
                h.push_str(&row_html(card, t, false, None));
            }
            h.push_str(&axis_html(axis));
        }
        None => h.push_str("<p class=\"vq-null\">no rows in this run</p>"),
    }
    if card.tools.iter().any(|t| t.needed_help) {
        h.push_str(&help_legend_html());
    }
    h.push_str(&format!(
        "</div><footer>{KEY_HTML}<a href=\"#{}\">Details</a></footer></article>",
        esc(&card.anchor)
    ));
    h
}

/// The orbit-determination card: a band card of the fitted orbits' distance from
/// JPL's solution, with the arcs-fit counts and the post-fit RMS behind a click.
pub fn od_card_html(c: &OdCard) -> String {
    let acc = &c.accuracy;
    let dec = acc
        .axis
        .as_ref()
        .map(|a| a.hi_decade - a.lo_decade)
        .unwrap_or(1);
    let mut h = format!(
        "<article class=\"vr-card vq-card\" data-card=\"{}\" style=\"--dec:{dec}\"><header><h3>Orbit determination</h3><span class=\"vr-q\">{}</span></header><div class=\"vq-list\">",
        esc(&c.anchor),
        esc(&c.subtitle)
    );
    match &acc.axis {
        Some(axis) => {
            h.push_str(head_html());
            h.push_str(&row_html(acc, &acc.empyrean, true, None));
            for t in &acc.tools {
                h.push_str(&row_html(acc, t, false, None));
            }
            h.push_str(&axis_html(axis));
        }
        None => h.push_str("<p class=\"vq-null\">no fitted orbit scored in this run</p>"),
    }
    if acc.tools.iter().any(|t| t.needed_help) {
        h.push_str(&help_legend_html());
    }
    // The arcs-fit counts and the post-fit RMS: fit quality, behind one click.
    h.push_str(&format!(
        "<details class=\"vq-fold\" style=\"--dec:{}\"><summary>arcs fit and post-fit RMS<i class=\"pm\"></i></summary><div class=\"in\"><div class=\"vq-sec first\">arcs fit, of {} ({} optical, {} with radar)</div><div class=\"vr-strip vq-fits\">",
        c.rms.axis.as_ref().map(|a| a.hi_decade - a.lo_decade).unwrap_or(1),
        c.total_arcs,
        c.total_arcs - c.radar_arcs,
        c.radar_arcs
    ));
    for t in &c.fits {
        let me = if t.slug == "empyrean" { " me" } else { "" };
        let w = |n: usize| {
            if t.total == 0 {
                0.0
            } else {
                100.0 * n as f64 / t.total as f64
            }
        };
        let hc = if t.needed_help { " help" } else { "" };
        let label_html = if t.needed_help {
            format!(
                "{}<small class=\"vq-helptag\">{NEEDED_HELP_LABEL}</small>",
                esc(&t.label)
            )
        } else {
            esc(&t.label)
        };
        h.push_str(&format!(
            "<div class=\"vr-row\"><span class=\"vr-t{me}\">{}</span><span class=\"vr-bar{me}{hc}\" role=\"img\" aria-label=\"{} fit, {} no fit, {} not attempted\"><i class=\"fit\" style=\"width:{:.2}%\"></i><i class=\"nc\" style=\"width:{:.2}%\"></i><i class=\"na\" style=\"width:{:.2}%\"></i></span><span class=\"vr-v\"><b>{}</b> · {} · {}</span></div>",
            label_html,
            t.fit,
            t.not_converged,
            t.not_attempted,
            w(t.fit),
            w(t.not_converged),
            w(t.not_attempted),
            t.fit,
            t.not_converged,
            t.not_attempted
        ));
    }
    h.push_str("<span class=\"vr-key vq-fitkey\"><span><i class=\"kb\"></i>fit</span><span><i class=\"knc\"></i>no fit</span><span><i class=\"kh\"></i>not attempted</span></span>");
    if c.fits.iter().any(|t| t.needed_help) {
        h.push_str(&help_legend_html());
    }
    h.push_str("</div>");
    if let Some(axis) = &c.rms.axis {
        h.push_str(&format!(
            "<div class=\"vq-sec\">post-fit RMS, {} tools: fit quality, not accuracy against JPL</div>",
            c.rms.tools.len() + 1
        ));
        h.push_str(head_html());
        h.push_str(&row_html(&c.rms, &c.rms.empyrean, true, None));
        for t in &c.rms.tools {
            h.push_str(&row_html(&c.rms, t, false, None));
        }
        h.push_str(&axis_html(axis));
        if c.rms.tools.iter().any(|t| t.needed_help) {
            h.push_str(&help_legend_html());
        }
    }
    h.push_str("</div></details>");
    h.push_str(&format!(
        "</div><footer>{KEY_HTML}<a href=\"#{}\">Details</a></footer></article>",
        esc(&c.anchor)
    ));
    h
}

/// The Details table of a card: every number the card prints, as text, in the
/// section the card links to.
pub fn details_table_html(card: &LflCard) -> String {
    let mut h = format!(
        "<div class=\"grid-summary\">{} · median · p90 · tool, then empyrean on the same cells</div><div class=\"grid-scroll\"><table class=\"agrid r1grid lfl\" data-lfl=\"{}\"><thead><tr><th class=\"gobj\">tool</th><th>median</th><th>p90</th><th>empyrean, same cells: median</th><th>p90</th><th>objects run</th><th>{}</th></tr></thead><tbody>",
        esc(&card.title),
        esc(&card.anchor),
        esc(card.cell_label.split(',').next().unwrap_or("cells"))
    );
    for (i, r) in std::iter::once(&card.empyrean)
        .chain(card.tools.iter())
        .enumerate()
    {
        let (Some(s), Some(e)) = (&r.stat, &r.emp_same) else {
            continue;
        };
        let qual = r
            .qualifier
            .as_deref()
            .map(|q| format!(" <span class=\"r1ref\">({})</span>", esc(q)))
            .unwrap_or_default();
        let (me, ec, ep) = if i == 0 {
            (" <span class=\"r1ref\">(all cells)</span>", "", "")
        } else {
            ("", e.median_text.as_str(), e.p90_text.as_str())
        };
        h.push_str(&format!(
            "<tr class=\"gsub\"><td class=\"gtool\">{}{me}{qual}</td><td class=\"r1c\">{}</td><td class=\"r1c\">{}</td><td class=\"r1c\">{}</td><td class=\"r1c\">{}</td><td class=\"r1c\">{}/{}</td><td class=\"r1c\">{}</td></tr>",
            esc(&r.label),
            esc(&s.median_text),
            esc(&s.p90_text),
            esc(ec),
            esc(ep),
            r.objects,
            card.total,
            r.cells
        ));
    }
    h.push_str("</tbody></table></div>");
    h
}

/// The Details tables of the orbit-determination card: the score against JPL, the
/// arcs-fit counts and the post-fit RMS.
pub fn od_details_html(c: &OdCard) -> String {
    let mut h = details_table_html(&c.accuracy);
    h.push_str("<div class=\"grid-summary\">combined metric where the tool supplied a covariance: median · p90 · fits</div><div class=\"grid-scroll\"><table class=\"agrid r1grid lfl\" data-lfl=\"s08b-combined\"><tbody>");
    for r in std::iter::once(&c.accuracy.empyrean).chain(&c.accuracy.tools) {
        for l in r.lines.iter().filter(|l| l.starts_with("combined metric")) {
            h.push_str(&format!(
                "<tr class=\"gsub\"><td class=\"gtool\">{}</td><td class=\"r1c\">{}</td></tr>",
                esc(&r.label),
                esc(l)
            ));
        }
    }
    h.push_str("</tbody></table></div>");
    h.push_str("<div class=\"grid-summary\">what each score could not use</div><div class=\"grid-scroll\"><table class=\"agrid r1grid lfl\" data-lfl=\"s08b-notes\"><tbody>");
    for r in c.accuracy.tools.iter() {
        let mut notes: Vec<String> = Vec::new();
        notes.extend(
            r.lines
                .iter()
                .filter(|l| !l.starts_with("combined metric"))
                .cloned(),
        );
        for g in &r.not_run_why {
            notes.push(format!(
                "not run ({}), {}: {}",
                g.objects.len(),
                g.population,
                g.objects.join(", ")
            ));
        }
        if !notes.is_empty() {
            h.push_str(&format!(
                "<tr class=\"gsub\"><td class=\"gtool\">{}</td><td class=\"r1c\">{}</td></tr>",
                esc(&r.label),
                esc(&notes.join(" | "))
            ));
        }
    }
    h.push_str("</tbody></table></div>");
    let mut rms = c.rms.clone();
    rms.anchor = "s08b-rms".to_string();
    h.push_str(&details_table_html(&rms));
    if !c.chi2_only.is_empty() {
        h.push_str(&format!(
            "<div class=\"grid-summary\">not on the post-fit RMS axis, reduced chi-square only: {}</div>",
            esc(&c.chi2_only.join(", "))
        ));
    }
    h.push_str(&format!(
        "<div class=\"grid-summary\">arcs fit · no fit · not attempted, of {} arcs ({} optical, {} with radar)</div><div class=\"grid-scroll\"><table class=\"agrid r1grid lfl\" data-lfl=\"s08b-arcs\"><tbody>",
        c.total_arcs,
        c.total_arcs - c.radar_arcs,
        c.radar_arcs
    ));
    for t in &c.fits {
        h.push_str(&format!(
            "<tr class=\"gsub\"><td class=\"gtool\">{}</td><td class=\"r1c\">{} · {} · {}</td></tr>",
            esc(&t.label),
            t.fit,
            t.not_converged,
            t.not_attempted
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
                rows.extend([e, decoy, c]);
            }
        }
        rows
    }

    fn pops(rows: &[ValidationResult]) -> BTreeMap<String, String> {
        populations(rows)
    }

    #[test]
    fn every_statistic_is_computed_from_the_rows() {
        let rows = lfl_rows();
        let c = propagation_card(&rows, &pops(&rows));
        // 1..=6 on the report's percentile: index floor(5 * p).
        let e = c.empyrean.stat.as_ref().unwrap();
        assert_eq!((e.median, e.p90), (3.0, 5.0));
        assert_eq!((c.empyrean.objects, c.empyrean.cells, c.total), (3, 6, 3));
        // GRSS ran every cell: 10..=60.
        let g = c.tools.iter().find(|t| t.slug == "grss").unwrap();
        let gs = g.stat.as_ref().unwrap();
        assert_eq!((gs.median, gs.p90), (30.0, 50.0));
        assert_eq!(g.emp_same, c.empyrean.stat);
        assert_eq!(g.closer_cells, Some(6));
        assert_eq!(e.median_text, Unit::Km.fmt(3.0));
        assert_eq!(gs.p90_text, Unit::Km.fmt(50.0));
    }

    /// Mutation target: a card that read empyrean's first-order arm would print the
    /// decoy's 100 times larger numbers.
    #[test]
    fn the_cards_read_the_no_uncertainty_arm_never_the_first_order_arm() {
        let rows = lfl_rows();
        let p = pops(&rows);
        for (card, want) in [
            (propagation_card(&rows, &p), 3.0),
            (propagation_timing_card(&rows, &p), 30.0),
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
                    s.p90 <= 6.0 * want / 3.0,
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
        assert_eq!((ts.median, ts.p90), (4.0, 6.0));
        assert_eq!((es.median, es.p90), (2.0, 3.0));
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
        assert!(html.contains("<b>not run (1)</b>"));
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
        assert!(!details_table_html(&card).contains("no JPL reference"));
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
        assert!(html.contains("empyrean refused 5 rows"));
        assert_eq!(html.matches("<blockquote").count(), 3, "{html}");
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
        assert_eq!(
            html.matches("needed help to start</small>").count(),
            2,
            "a text label, not colour alone"
        );
        assert_eq!(html.matches("class=\"vq-help-legend\"").count(), 1);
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

    /// The orbit-determination card's arcs-fit bars and RMS rows carry the same marks and legend.
    #[test]
    fn the_od_card_marks_the_arcs_fit_bars_and_the_rms_rows_too() {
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
        assert_eq!(html.matches("vr-bar help").count(), 2, "{html}");
        assert_eq!(
            html.matches("class=\"vq-helptag\">needed help to start")
                .count(),
            2
        );
        assert!(
            html.matches("class=\"vq-help-legend\"").count() >= 3,
            "accuracy, arcs fit, RMS"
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
        let html = od_details_html(&od);
        assert!(html.contains("not run (4), no start: A, B, C, D"), "{html}");
        assert!(!html.contains("not attempted: no start"), "{html}");
        // The tools that report a reduced chi-square only are named in Details, not on the card.
        assert!(
            html.contains("reduced chi-square only: layup, adam-core (Rust)"),
            "{html}"
        );
        assert!(!od_card_html(&od).contains("reduced chi-square only"));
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
        let table = details_table_html(&c);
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
        let card_html = lfl_card_html(&c);
        for r in std::iter::once(&c.empyrean).chain(&c.tools) {
            let s = r.stat.as_ref().unwrap();
            assert!(card_html.contains(&format!("<b>{}</b> · {}", s.median_text, s.p90_text)));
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
}
