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
use crate::schema::NoReferenceRow;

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
    /// Orbit determination: how many of the scored fits lie within JPL's 3 sigma
    /// (within, of), shown on the card face beside the row's km numbers.
    pub within_3: Option<(usize, usize)>,
    /// Further lines for the disclosure (the combined metric, what a score could
    /// not use).
    pub lines: Vec<String>,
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
    /// Tools whose rows are shown but not compared: they do not start from JPL's state
    /// (label, why).
    pub not_compared: Vec<(String, String)>,
    /// Rows no tool was asked to run because JPL Horizons has no ephemeris there, by object
    /// (`2020 CD3: 10 rows have no JPL reference (Horizons gives no ephemeris before
    /// 2014-12-31)`). The plan holds none of them, so they are in no tool's numerator and in
    /// every tool's denominator alike; this is where the page names them.
    pub no_reference: Vec<String>,
}

/// The lines naming the rows with no JPL reference of one test type (`propagation` or
/// `ephemeris`), one per object, in object order. Empty when the run dropped none.
pub fn no_reference_lines(rows: &[NoReferenceRow], test_type: &str) -> Vec<String> {
    let mut by_object: BTreeMap<&str, (usize, BTreeSet<String>)> = BTreeMap::new();
    for r in rows.iter().filter(|r| r.test_type == test_type) {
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
        .map(|(object, (n, dates))| {
            format!(
                "{object}: {n} {} no JPL reference (Horizons gives no ephemeris before {})",
                if n == 1 { "row has" } else { "rows have" },
                dates.into_iter().collect::<Vec<_>>().join(", ")
            )
        })
        .collect()
}

/// Tools that propagate their own orbit fit instead of JPL's catalog state. find_orb's
/// non-interactive `fo` has no supported way to start from a given state without fitting,
/// so on the accuracy cards its rows are named and left out of the same-objects comparison.
const OWN_FIT_TOOLS: [&str; 1] = ["findorb"];
const OWN_FIT_WHY: &str = "propagates its own orbit fit, not JPL's state";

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

/// empyrean's cells: the rust channel's rows of `test_type` on `arm`
/// (`None` = the untagged row), a cell with several rows meaned.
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
            && let Some(v) = f(r).filter(|v| v.is_finite())
        {
            acc.entry(cell_key(r)).or_default().push(v);
        }
    }
    acc.into_iter()
        .map(|(k, v)| (k, v.iter().sum::<f64>() / v.len() as f64))
        .collect()
}

/// A tool's cells: the reference channel's rows of `test_type` on the same arm
/// as empyrean's, where the merge folded the tool's value; the first row of a
/// cell wins (the merge copies a tool's value onto every row of its object).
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
    let mut out = CellVals::new();
    for r in results {
        if r.channel == REFERENCE_CHANNEL
            && r.test_type == test_type
            && r.propagation_uncertainty.as_deref() == arm
            && let Some(v) = f(r).filter(|v| v.is_finite())
        {
            out.entry(cell_key(r)).or_insert(v);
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
        not_run_why: Vec::new(),
        note: None,
        within_3: None,
        lines: Vec::new(),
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
            // A tool with cells but none shared with empyrean is named, never dropped.
            if !t.cells.is_empty() {
                not_compared.push((
                    t.label,
                    "not compared: no objects shared with empyrean".to_string(),
                ));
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
            not_run_why: Vec::new(),
            note: t.note.map(str::to_string),
            within_3: None,
            lines: Vec::new(),
        });
    }
    let axis = axis_of(spec.unit, &empyrean, &rows, spec.floor);
    LflCard {
        anchor: spec.anchor.into(),
        title: spec.title.into(),
        subtitle: spec.subtitle.into(),
        unit: spec.unit,
        total,
        cell_label: spec.cell_label.into(),
        empyrean_notes: spec.empyrean_notes,
        axis,
        empyrean,
        tools: rows,
        not_compared,
        no_reference: Vec::new(),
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
            let cells = tool_cells(results, test_type, arm, &|r| (f.get)(r).map(|v| v * scale));
            if cells.is_empty() {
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
            })
        })
        .collect();
    build_card(
        CardSpec {
            anchor: "s-od-c",
            title: "Orbit determination timing",
            subtitle: "wall time per fit",
            unit: Unit::Ms,
            cell_label: "fits, one per object",
            empyrean_notes: vec![
                "plain fit: the orbit-determination row with no uncertainty method, the same fit and time on every method row"
                    .to_string(),
            ],
            floor: None,
            closer: false,
            how: Reduce::Median,
            total: None,
        },
        &emp,
        tools,
        pops,
    )
}

/// The post-fit RMS rows of the orbit-determination card: fit quality, not accuracy.
pub fn od_rms_card(results: &[ValidationResult], pops: &BTreeMap<String, String>) -> LflCard {
    let emp = od_emp_cells(results, &|r| r.od_rms_combined_arcsec);
    let tools: Vec<ToolCells> = registry_tools()
        .filter_map(|spec| {
            let f = spec.od_rms?;
            let cells = od_tool_cells(results, &|r| (f.get)(r));
            (!cells.is_empty()).then(|| ToolCells {
                slug: spec.slug,
                label: spec.label.to_string(),
                qualifier: None,
                note: None,
                cells,
                emp_cells: None,
            })
        })
        .collect();
    build_card(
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
        },
        &emp,
        tools,
        pops,
    )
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
    let own = match tool {
        "findorb" => r.findorb_error.clone(),
        "orbfit" => r.orbfit_error.clone(),
        "grss" => r
            .grss_error
            .as_ref()
            .map(|_| "did not converge".to_string()),
        "kete" => r.kete_od_error.clone(),
        "layup" => r.layup_error.clone(),
        _ => None,
    };
    if let Some(e) = own.or_else(|| r.unsupported_by(tool).map(str::to_string)) {
        return category(&e);
    }
    "no converged fit written".to_string()
}

/// The category of a reason: up to the first colon or bracket, so reasons that
/// differ only in their numbers group together.
fn category(reason: &str) -> String {
    let line = reason.lines().next().unwrap_or("");
    let cut = line.find([':', '(']).unwrap_or(line.len());
    line[..cut].trim().chars().take(70).collect()
}

pub(super) fn od_card(
    results: &[ValidationResult],
    panels: &OdPanelSet<'_>,
    pops: &BTreeMap<String, String>,
) -> OdCard {
    let rms = od_rms_card(results, pops);
    let total_arcs = panels.panels.first().map(|p| p.counts.total()).unwrap_or(0);
    // The plain OD row of the reference channel carries every tool's score.
    let plain: BTreeMap<&str, &ValidationResult> = results
        .iter()
        .filter(|r| {
            r.channel == "core"
                && r.test_type == "orbit_determination"
                && r.propagation_uncertainty.is_none()
        })
        .map(|r| (r.object.as_str(), r))
        .collect();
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
        },
        &emp,
        tools,
        pops,
    );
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
        // How many of the scored fits lie within JPL's 3 sigma (Cartesian).
        if !sig.is_empty() {
            let within = sig.iter().filter(|v| **v <= 3.0).count();
            row.within_3 = Some((within, sig.len()));
            row.lines.push(format!(
                "within JPL 3\u{3c3}: {within} of {} ({})",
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
            })
            .collect(),
        rms,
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

pub(super) fn build_cards(
    results: &[ValidationResult],
    od: &OdPanelSet<'_>,
    no_reference: &[NoReferenceRow],
) -> LflCards {
    let pops = populations(results);
    let named = |mut card: LflCard, test_type: &str| {
        card.no_reference = no_reference_lines(no_reference, test_type);
        card
    };
    LflCards {
        propagation: named(propagation_card(results, &pops), "propagation"),
        ephemeris: named(ephemeris_card(results, &pops), "ephemeris"),
        orbit_determination: od_card(results, od, &pops),
        propagation_timing: named(propagation_timing_card(results, &pops), "propagation"),
        ephemeris_timing: named(ephemeris_timing_card(results, &pops), "ephemeris"),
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
        "<span class=\"vq-lane\" role=\"img\" aria-label=\"{}\" title=\"{}\"><span class=\"vq-plot\"><i class=\"eb\" style=\"left:{ea:.2}%;width:{:.2}%\"></i>{floor}{mark}</span></span>",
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
    let qual = r
        .qualifier
        .as_deref()
        .map(|q| format!("<small>{}</small>", esc(q)))
        .unwrap_or_default();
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
        (
            title.clone(),
            format!(
                "{}: median {}, p90 {}. {title}",
                r.label, stat.median_text, stat.p90_text
            ),
        )
    };
    let w3 = r
        .within_3
        .map(|(n, m)| format!("<span class=\"vq-w3\">{n} of {m} within JPL 3\u{3c3}</span>"))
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
            &title
        ),
        coverage_bar(r.objects, card.total, me),
    );
    let cls = match (me, solo_axis.is_some()) {
        (true, true) => "vq me solo",
        (true, false) => "vq me",
        _ => "vq",
    };
    format!(
        "<details class=\"{cls}\"><summary>{body}{}</summary><div class=\"vq-more\">{more}</div></details>",
        solo_axis.unwrap_or_default()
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
    for (label, why) in &card.not_compared {
        h.push_str(&format!(
            "<p class=\"vq-null\">{}: {}; not compared</p>",
            esc(label),
            esc(why)
        ));
    }
    for line in &card.no_reference {
        h.push_str(&format!(
            "<p class=\"vq-null\">{}; counted against no tool</p>",
            esc(line)
        ));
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
        h.push_str(&format!(
            "<div class=\"vr-row\"><span class=\"vr-t{me}\">{}</span><span class=\"vr-bar{me}\" role=\"img\" aria-label=\"{} fit, {} did not converge, {} not attempted\"><i class=\"fit\" style=\"width:{:.2}%\"></i><i class=\"nc\" style=\"width:{:.2}%\"></i><i class=\"na\" style=\"width:{:.2}%\"></i></span><span class=\"vr-v\"><b>{}</b> · {} · {}</span></div>",
            esc(&t.label),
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
    h.push_str("<span class=\"vr-key vq-fitkey\"><span><i class=\"kb\"></i>fit</span><span><i class=\"knc\"></i>did not converge</span><span><i class=\"kh\"></i>not attempted</span></span></div>");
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
        h.push_str("<p class=\"vq-null\">tools that report a reduced chi-square only are not on this axis</p>");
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
    for line in &card.no_reference {
        h.push_str(&format!(
            "<div class=\"grid-summary\">{}; no tool was asked to run them and none counts them, so every tool's coverage is over the same rows</div>",
            esc(line)
        ));
    }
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
    h.push_str(&format!(
        "<div class=\"grid-summary\">arcs fit · did not converge · not attempted, of {} arcs ({} optical, {} with radar)</div><div class=\"grid-scroll\"><table class=\"agrid r1grid lfl\" data-lfl=\"s08b-arcs\"><tbody>",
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
    /// holds none of them, so no tool has a row there and none shows a gap, and the card's counts
    /// are the same with or without the list. The list is what names them. Mutation: count the
    /// named rows in `total` or in a tool's `not_run` and the first block goes red.
    #[test]
    fn rows_with_no_jpl_reference_count_against_no_tool_and_are_named() {
        let rows = lfl_rows();
        let p = pops(&rows);
        let none = propagation_card(&rows, &p);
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
        let mut with = propagation_card(&rows, &p);
        with.no_reference = no_reference_lines(&named, "propagation");
        // The same for every tool, and for empyrean: counts, cells, gaps.
        assert_eq!(with.total, none.total);
        for (a, b) in std::iter::once((&with.empyrean, &none.empyrean))
            .chain(with.tools.iter().zip(none.tools.iter()))
        {
            assert_eq!((a.objects, a.cells), (b.objects, b.cells), "{}", a.slug);
            assert_eq!(a.not_run, b.not_run, "{}", a.slug);
        }
        // Named, per object, for this card's test type only.
        assert_eq!(
            with.no_reference,
            ["A: 2 rows have no JPL reference (Horizons gives no ephemeris before 2014-12-31)"]
        );
        assert_eq!(
            no_reference_lines(&named, "ephemeris"),
            ["A: 1 row has no JPL reference (Horizons gives no ephemeris before 2014-12-31)"]
        );
        assert!(no_reference_lines(&[], "propagation").is_empty());
        let html = lfl_card_html(&with);
        assert!(
            html.contains("A: 2 rows have no JPL reference (Horizons gives no ephemeris before 2014-12-31); counted against no tool"),
            "{html}"
        );
        let details = details_table_html(&with);
        assert!(
            details.contains("A: 2 rows have no JPL reference"),
            "{details}"
        );
        assert!(
            !lfl_card_html(&none).contains("no JPL reference"),
            "no list, no line"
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
        assert!(lfl_card_html(&card).contains("find_orb: propagates its own orbit fit"));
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

    /// C12: a tool with cells but none on an object empyrean ran is named "not compared: no
    /// objects shared with empyrean", never dropped silently. Mutation: drop the `not_compared`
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
                .any(|(_, why)| why == "not compared: no objects shared with empyrean"),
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
}
