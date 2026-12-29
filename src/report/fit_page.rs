//! Fit, prediction and stated uncertainty on the page.
//!
//! Every tool's fitted orbit, and JPL's, is judged by how well it matches the observations: the
//! ones the fit was given and the later ones no fit saw. The numbers are made by `score-fits`
//! ([`crate::fit_score`]) into `fit_scores.json`, and this module draws from that file alone,
//! with the run's rows only for the object's population and for why a tool has no fit.
//!
//! - the two summary cards of RMS residual, and the card of how often empyrean's predictions land
//!   outside the ellipse it states (from `coverage.json`, [`crate::coverage`]);
//! - Section 1.3's table of objects by tool, and the plot of residuals over time;
//! - the sidecar `<stem>.fits.json` the plot fetches, and the small inline data beside it.
//!
//! The page carries no explanatory sentence: what a mark means is in the key, the hover of a gap
//! is one plain reason from a fixed vocabulary ([`plain_reason`]), and how the scoring works is
//! rows of empyrean's settings table at the end.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;
use serde_json::json;

use super::cards::{NEEDED_HELP_LABEL, Unit, sig3, stats, tool_needed_help};
use super::{OdPanelSet, attr_escape as esc};
use crate::coverage::Coverage;
use crate::fit_score::{EMPYREAN, JPL, MIN_NIGHTS_COMPARE, MIN_NIGHTS_RMS, SCHEMA_VERSION};
use crate::schema::ValidationResult;

/// The page's style.
pub const FIT_CSS: &str = include_str!("fit_page.css");
/// The page's script: the table's switch and keys, and the plot.
pub const FIT_JS: &str = include_str!("fit_page.js");

/// The label of JPL's own orbit on the page.
pub const JPL_LABEL: &str = "JPL's orbit";
/// The axis of the RMS cards: a decade is a third of the lane, from 0.1 arcsec to 10 arcsec.
const AXIS_LO: f64 = -1.0;
const AXIS_DECADES: f64 = 2.0;

// ───────────────────────── the file ─────────────────────────

/// `fit_scores.json`, the parts the page reads.
#[derive(Debug, Deserialize)]
pub struct FitScoresIn {
    pub schema_version: u32,
    pub objects: BTreeMap<String, ObjectIn>,
    #[serde(default)]
    pub errors: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
pub struct ObjectIn {
    pub cut: String,
    #[serde(default)]
    pub jpl_not_scored: Option<String>,
    #[serde(default)]
    pub tools_not_scored: BTreeMap<String, String>,
    pub sets: BTreeMap<String, SetIn>,
}

#[derive(Debug, Deserialize)]
pub struct SetIn {
    pub n_scored_rows: usize,
    pub left_out: LeftOutIn,
    pub nights: NightsIn,
    /// The nights of every row placed, where some were left out for range.
    #[serde(default)]
    pub observed: Option<NightsIn>,
    pub tools: BTreeMap<String, ToolIn>,
    #[serde(default)]
    pub comparisons: BTreeMap<String, CmpIn>,
}

#[derive(Debug, Deserialize)]
pub struct LeftOutIn {
    pub too_close: usize,
}

#[derive(Debug, Default, Deserialize)]
pub struct NightsIn {
    pub stn: Vec<String>,
    pub night: Vec<i32>,
}

#[derive(Debug, Deserialize)]
pub struct ToolIn {
    pub ra_mas: Vec<i32>,
    pub dec_mas: Vec<i32>,
    pub rms: Option<f64>,
}

#[derive(Debug, Deserialize)]
pub struct CmpIn {
    pub call: String,
}

/// Read `fit_scores.json`, refusing a layout this page does not know and a file that names an
/// object it could not score.
pub fn read_fit_scores(text: &str) -> Result<FitScoresIn, String> {
    let f: FitScoresIn =
        serde_json::from_str(text).map_err(|e| format!("fit_scores.json is not readable: {e}"))?;
    if f.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "fit_scores.json is layout {}, this report reads layout {SCHEMA_VERSION}",
            f.schema_version
        ));
    }
    if !f.errors.is_empty() {
        return Err(format!(
            "fit_scores.json names objects that could not be scored: {}",
            f.errors.keys().cloned().collect::<Vec<_>>().join(", ")
        ));
    }
    Ok(f)
}

/// What the report is given: the scores, and the coverage card's input where there is one.
#[derive(Debug)]
pub struct FitPageInput {
    pub scores: FitScoresIn,
    pub coverage: Option<Coverage>,
}

/// The pieces of the finished page.
#[derive(Debug)]
pub struct FitPage {
    /// Summary cards: RMS on the fit data, RMS on the unseen data.
    pub rms_cards: [String; 2],
    /// The coverage card, where there is a coverage file.
    pub coverage_card: Option<String>,
    /// Section 4.2 (or 4.3): the coverage by object, where there is a coverage file.
    pub coverage_section: Option<String>,
    /// Section 1.3, slot A: the table of objects by tool.
    pub table: String,
    /// Section 1.3, slot B: the plot of residuals over time.
    pub plot: String,
    /// The sidecar's text and its file name's descriptor go in [`FitPage::inline`].
    pub sidecar: String,
    /// The inline data: tools, gaps, the sidecar's descriptor.
    pub inline: String,
}

// ───────────────────────── what each tool did on each object ─────────────────────────

/// What a tool has for an object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Gap {
    /// It ran and ended with no fit.
    NoFit(String),
    /// It did not run, or its orbit was not scored.
    NotRun(String),
}

impl Gap {
    pub fn reason(&self) -> &str {
        match self {
            Gap::NoFit(r) | Gap::NotRun(r) => r,
        }
    }
}

/// The reason of a gap in a fixed vocabulary of short plain phrases. The run's own words for a
/// failure are log lines (a path, an exception, a flag): they stay in the rows and the details
/// below, and the hover of a gap says only what happened.
pub fn plain_reason(no_fit: bool, raw: &str) -> String {
    let t = raw.to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| t.contains(w));
    let s = if has(&["coverage floor", "under half", "placeholder"]) {
        "an orbit from under half of the observations, not a fit"
    } else if has(&["timed out", "timeout", "time limit"]) {
        "it ran out of time"
    } else if has(&["no orbit [", "no orbit (", "run_od refused"]) {
        "it found no orbit"
    } else if has(&["no start", "not given a start", "no starting"]) {
        "no starting orbit was available"
    } else if has(&[
        "force model",
        "not supported",
        "unsupported",
        "does not support",
        "cannot model",
        "cannot hold",
    ]) {
        "the tool does not model this object"
    } else if has(&["observatory code", "station list", "keyerror"]) {
        "a station is missing from its station list"
    } else if has(&["do not constrain", "singular", "not constrain"]) {
        "the observations do not constrain the fit"
    } else if has(&["impact"]) {
        "the orbit hit a planet during the fit"
    } else if has(&["perturber"]) {
        "the object is its own perturber, which the tool cannot leave out"
    } else if has(&[
        "fixture",
        "suite runner",
        "not handed",
        "no orbit-determination row",
    ]) {
        "the suite did not run it on this object"
    } else if has(&[
        "did not converge",
        "not converge",
        "no converged",
        "root_converged",
        "no root converged",
        "none converged",
    ]) {
        "the fit did not converge"
    } else if has(&[
        "crash",
        "stdout",
        "stderr",
        "ctrl-",
        "panick",
        "segfault",
        "killed",
        "exception",
        "traceback",
        "error",
    ]) {
        "the tool stopped with an error"
    } else if no_fit {
        "the fit failed"
    } else {
        "it was not run on this object"
    };
    s.to_string()
}

/// Whether a piece of a hover still carries a tool's own message: an exception, a traceback, an
/// exit status, a home path or a flag's name.
fn is_raw(seg: &str) -> bool {
    let exit = seg
        .match_indices("exit ")
        .any(|(i, w)| seg[i + w.len()..].starts_with(|c: char| c.is_ascii_digit()));
    let flag = seg
        .match_indices("flag ")
        .any(|(i, w)| seg[i + w.len()..].starts_with(|c: char| c.is_ascii_digit()));
    exit || flag
        || [
            "Error",
            "Exception",
            "Traceback",
            "/Users",
            "SVD",
            "orbitfit",
            "stdout",
            "stderr",
            "Ctrl-",
        ]
        .iter()
        .any(|m| seg.contains(m))
}

/// A flag's constant name as words: `FLAG_NO_ROOT_CONVERGED` is "no root converged".
fn flag_words(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find("FLAG_") {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 5..];
        let end = tail
            .find(|c: char| !(c.is_ascii_uppercase() || c == '_'))
            .unwrap_or(tail.len());
        out.push_str(&tail[..end].to_lowercase().replace('_', " "));
        rest = &tail[end..];
    }
    out.push_str(rest);
    out
}

/// The text of one hover with every piece that carries a tool's own message put through
/// [`plain_reason`]. A piece is a line or a `; ` part; "no fit: x" and "not compared: x" and
/// "objects: x" keep their lead and plain the reason, any other raw piece is replaced whole. The
/// one place the older tables' hovers (arcs fit, the grids, the summaries) are made plain.
fn plain_title(title: &str) -> String {
    let title = &flag_words(title);
    if !is_raw(title) {
        return title.to_string();
    }
    let mut lines = Vec::new();
    for line in title.split('\n') {
        let mut parts: Vec<String> = Vec::new();
        for seg in line.split("; ") {
            let out = if !is_raw(seg) {
                seg.to_string()
            } else {
                match seg.split_once(": ") {
                    Some((lead, rest))
                        if lead == "no fit"
                            || lead == "not compared"
                            || lead.contains(',')
                            || lead.contains('/')
                            || lead.starts_with(|c: char| c.is_ascii_digit()) =>
                    {
                        format!("{lead}: {}", plain_reason(true, rest))
                    }
                    _ => plain_reason(true, seg),
                }
            };
            if parts.last() != Some(&out) {
                parts.push(out);
            }
        }
        lines.push(parts.join("; "));
    }
    lines.join("\n")
}

/// Every `title` attribute of the finished page, with the tools' own messages made plain.
pub fn plain_titles(html: &str) -> String {
    const OPEN: &str = " title=\"";
    let mut out = String::with_capacity(html.len());
    let mut rest = html;
    while let Some(i) = rest.find(OPEN) {
        let (head, tail) = rest.split_at(i + OPEN.len());
        out.push_str(head);
        let Some(end) = tail.find('"') else {
            rest = tail;
            break;
        };
        out.push_str(&plain_title(&tail[..end]));
        rest = &tail[end..];
    }
    out.push_str(rest);
    out
}

/// JPL's orbit is not scored: its model holds a term the engine does not.
pub const JPL_MODEL_REASON: &str = "JPL's model has a term the engine does not";
/// An orbit was given and could not be carried to the observations.
pub const NOT_CARRIED_REASON: &str = "its orbit could not be carried to the observations";
/// An orbit was fitted and no set has an RMS for it: seen only closer than the range limit.
pub const TOO_CLOSE_REASON: &str = "fitted, but seen only closer than 0.05 au";
/// An orbit was fitted and the set has too few nights.
pub const FEW_NIGHTS_REASON: &str = "fitted, but seen on fewer than 3 nights";

/// What every tool has for every object: for a tool with no entry in any set of the object, the
/// reason, read off the panels of the orbit-determination rows (a fit that ran and ended without
/// converging is a `NoFit`; one never handed the arc, or never run, is a `NotRun`).
pub(super) fn gaps(
    scores: &FitScoresIn,
    results: &[ValidationResult],
    panels: &OdPanelSet<'_>,
    tools: &[String],
) -> BTreeMap<(String, String), Gap> {
    let plain = super::cards::plain_od_rows(results);
    let mut out = BTreeMap::new();
    for (name, o) in &scores.objects {
        for tool in tools {
            let scored = o.sets.values().any(|s| s.tools.contains_key(tool));
            if scored {
                continue;
            }
            let gap = if tool == JPL {
                match &o.jpl_not_scored {
                    Some(_) => Gap::NotRun(JPL_MODEL_REASON.to_string()),
                    None => Gap::NotRun(NOT_CARRIED_REASON.to_string()),
                }
            } else if o.tools_not_scored.contains_key(tool) {
                Gap::NotRun(NOT_CARRIED_REASON.to_string())
            } else {
                let panel = panels.panels.iter().find(|p| p.tool_slug == tool);
                let cell = panel.and_then(|p| p.optical.get(name.as_str()));
                let raw = |extra: Option<&str>| -> String {
                    extra
                        .map(str::to_string)
                        .or_else(|| {
                            plain
                                .get(name.as_str())
                                .map(|r| super::cards::not_run_reason(tool, name, Some(r)))
                        })
                        .unwrap_or_default()
                };
                match cell {
                    Some(c) if c.under_coverage_floor => {
                        Gap::NoFit(plain_reason(true, "coverage floor"))
                    }
                    Some(c) if c.converged == Some(false) => {
                        Gap::NoFit(plain_reason(true, &raw(c.reason.as_deref())))
                    }
                    Some(c) if c.converged == Some(true) => {
                        Gap::NotRun(NOT_CARRIED_REASON.to_string())
                    }
                    _ => {
                        let r = raw(panel
                            .and_then(|p| p.optical_absent.get(name.as_str()).map(String::as_str)));
                        Gap::NotRun(plain_reason(false, &r))
                    }
                }
            };
            out.insert((name.clone(), tool.clone()), gap);
        }
    }
    out
}

// ───────────────────────── the tools and objects ─────────────────────────

/// One column of the page.
#[derive(Debug, Clone)]
pub struct ToolCol {
    pub id: String,
    pub label: String,
}

impl ToolCol {
    fn is_jpl(&self) -> bool {
        self.id == JPL
    }
}

/// The tools of the file in the page's order: empyrean, the registry's externals in their
/// order, JPL's orbit last. A tool id the registry does not know is refused by name.
pub fn tool_columns(scores: &FitScoresIn) -> Result<Vec<ToolCol>, String> {
    let mut ids: BTreeSet<&str> = BTreeSet::new();
    for o in scores.objects.values() {
        for s in o.sets.values() {
            ids.extend(s.tools.keys().map(String::as_str));
        }
    }
    let mut cols = vec![ToolCol {
        id: EMPYREAN.to_string(),
        label: "empyrean".to_string(),
    }];
    for spec in crate::tool_registry::externals() {
        if ids.remove(spec.slug) {
            cols.push(ToolCol {
                id: spec.slug.to_string(),
                label: spec.label.to_string(),
            });
        }
    }
    let jpl = ids.remove(JPL);
    ids.remove(EMPYREAN);
    if let Some(unknown) = ids.iter().next() {
        return Err(format!(
            "fit_scores.json scores a tool the registry does not know: {unknown}"
        ));
    }
    if jpl {
        cols.push(ToolCol {
            id: JPL.to_string(),
            label: JPL_LABEL.to_string(),
        });
    }
    Ok(cols)
}

/// The run's objects with their populations, in the order the page lists them (first seen on a
/// reference-channel propagation row), and no object twice.
fn objects_in_order(results: &[ValidationResult]) -> Vec<(String, String)> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for r in results
        .iter()
        .filter(|r| r.channel == "core" && r.test_type == "propagation")
    {
        if seen.insert(r.object.as_str()) {
            out.push((r.object.clone(), r.population.clone()));
        }
    }
    out
}

/// The tool's RMS in a set, where it has one.
fn rms_of(o: &ObjectIn, set: &str, tool: &str) -> Option<f64> {
    o.sets
        .get(set)?
        .tools
        .get(tool)?
        .rms
        .filter(|v| v.is_finite())
}

/// The scored nights of a set.
fn nights_of(o: &ObjectIn, set: &str) -> usize {
    o.sets.get(set).map_or(0, |s| s.nights.night.len())
}

/// The station-nights an object was observed on in a set, the ones left out for range among them.
fn observed_nights(o: &ObjectIn, set: &str) -> usize {
    o.sets.get(set).map_or(0, |s| {
        s.observed
            .as_ref()
            .map_or(s.nights.night.len(), |n| n.night.len())
    })
}

// ───────────────────────── summary cards ─────────────────────────

fn x_pct(v: f64) -> f64 {
    (100.0 * (v.log10() - AXIS_LO) / AXIS_DECADES).clamp(0.0, 100.0)
}

fn arcsec(v: f64) -> String {
    Unit::Arcsec.fmt(v)
}

/// A segment of a bar: its share is its count, and it is always at least 4 px (the style).
fn seg(class: &str, n: usize, label: &str) -> String {
    if n == 0 {
        String::new()
    } else {
        format!(
            "<i class=\"{class}\" style=\"flex:{n}\" title=\"{} {n}\"></i>",
            esc(label)
        )
    }
}

fn names(label: &str, v: &[&str]) -> String {
    if v.is_empty() {
        String::new()
    } else {
        format!("<div>{}: {}</div>", esc(label), esc(&v.join(", ")))
    }
}

/// One row of an RMS card.
struct RowIn<'a> {
    scores: &'a FitScoresIn,
    set: &'a str,
    objects: &'a [&'a str],
    gaps: &'a BTreeMap<(String, String), Gap>,
}

fn row_html(c: &RowIn<'_>, col: Option<&ToolCol>) -> String {
    let id = col.map_or(EMPYREAN, |t| t.id.as_str());
    let label = col.map_or("empyrean", |t| t.label.as_str());
    let n = c.objects.len();
    let o = |name: &str| &c.scores.objects[name];
    let class_of = |name: &&str, f: fn(&Gap) -> bool| {
        c.gaps
            .get(&(name.to_string(), id.to_string()))
            .is_some_and(f)
    };
    let no_fit: Vec<&str> = c
        .objects
        .iter()
        .filter(|x| class_of(x, |g| matches!(g, Gap::NoFit(_))))
        .copied()
        .collect();
    let not_run: Vec<&str> = c
        .objects
        .iter()
        .filter(|x| class_of(x, |g| matches!(g, Gap::NotRun(_))))
        .copied()
        .collect();
    let fits = n - no_fit.len() - not_run.len();
    let emp_all: Vec<f64> = c
        .objects
        .iter()
        .filter_map(|x| rms_of(o(x), c.set, EMPYREAN))
        .collect();
    // The objects both ran and scored: the like-for-like set of the row.
    let shared: Vec<&str> = c
        .objects
        .iter()
        .filter(|x| rms_of(o(x), c.set, EMPYREAN).is_some() && rms_of(o(x), c.set, id).is_some())
        .copied()
        .collect();
    let emp_same: Vec<f64> = shared
        .iter()
        .filter_map(|x| rms_of(o(x), c.set, EMPYREAN))
        .collect();
    let tool_same: Vec<f64> = shared
        .iter()
        .filter_map(|x| rms_of(o(x), c.set, id))
        .collect();
    let help = col.is_some_and(|t| tool_needed_help(&t.id));
    let is_ref = col.is_some_and(ToolCol::is_jpl);
    let em = if col.is_none() {
        stats(&emp_all, Unit::Arcsec)
    } else {
        stats(&emp_same, Unit::Arcsec)
    };
    let tl = col.and_then(|_| stats(&tool_same, Unit::Arcsec));
    let (em_median, em_p90) = em
        .as_ref()
        .map_or(("n/a".to_string(), "n/a".to_string()), |s| {
            (s.median_text.clone(), s.p90_text.clone())
        });
    let marks_emp = em
        .as_ref()
        .map(|s| {
            format!(
                "<i class=\"eb\" style=\"left:{:.2}%;width:{:.2}%\"></i><i class=\"ed\" style=\"left:{:.2}%\"></i>",
                x_pct(s.median),
                x_pct(s.p90) - x_pct(s.median),
                x_pct(s.median)
            )
        })
        .unwrap_or_default();
    let marks_tool = tl
        .as_ref()
        .map(|s| {
            format!(
                "<i class=\"rng\" style=\"left:{:.2}%;width:{:.2}%\"></i><i class=\"dot\" style=\"left:{:.2}%\"></i><i class=\"tick\" style=\"left:{:.2}%\"></i>",
                x_pct(s.median),
                x_pct(s.p90) - x_pct(s.median),
                x_pct(s.median),
                x_pct(s.p90)
            )
        })
        .unwrap_or_default();
    let (bar, more) = match col {
        None => (
            seg("e", fits, "fit")
                + &seg("u", not_run.len(), "not run")
                + &seg("n", no_fit.len(), "no fit"),
            format!(
                "<div>scored {}</div><div>p90 <span class=\"mono\">{}</span></div>",
                emp_all.len(),
                esc(&em_p90)
            ),
        ),
        Some(t) => {
            let call = |x: &&str| {
                c.scores.objects[*x].sets[c.set]
                    .comparisons
                    .get(&t.id)
                    .map(|m| m.call.as_str())
            };
            let pick = |want: &str| -> Vec<&str> {
                shared
                    .iter()
                    .filter(|x| call(x) == Some(want))
                    .copied()
                    .collect()
            };
            let (lower, higher, none) = (pick("lower"), pick("higher"), pick("none"));
            let judged = lower.len() + higher.len() + none.len();
            let bar = seg("b", lower.len(), "empyrean lower")
                + &seg("s", none.len(), "no clear difference")
                + &seg("w", higher.len(), &format!("{} lower", t.label))
                + &seg("u", n - judged - no_fit.len(), "not judged")
                + &seg("n", no_fit.len(), "no fit");
            let p90 = tl
                .as_ref()
                .map_or("n/a".to_string(), |s| s.p90_text.clone());
            let more = format!(
                "<div>scored {}</div><div>p90 <span class=\"mono\">{}</span>, empyrean <span class=\"mono\">{}</span></div>{}{}{}",
                shared.len(),
                esc(&p90),
                esc(&em_p90),
                names("empyrean lower", &lower),
                names(&format!("{} lower", t.label), &higher),
                names("no fit", &no_fit),
            );
            (bar, more)
        }
    };
    let scored = if col.is_none() {
        emp_all.len()
    } else {
        shared.len()
    };
    let tool_col = tl.as_ref().map_or(String::new(), |s| s.median_text.clone());
    let aria = format!(
        "{label}: {fits} of {n} objects fitted, median {}",
        esc(&em_median)
    );
    let title = if help {
        format!(
            " title=\"{} {}\"",
            esc(NEEDED_HELP_LABEL),
            esc(crate::od_start::START_LABEL)
        )
    } else {
        String::new()
    };
    let cls = format!(
        "vq{}{}{}",
        if col.is_none() { " me" } else { "" },
        if help { " help" } else { "" },
        if is_ref { " ref" } else { "" }
    );
    format!(
        "<details class=\"{cls}\"><summary{title}><span class=\"vq-g\"><span class=\"vq-l1\"><span class=\"vq-t\">{}<i class=\"pm\"></i></span><span class=\"vq-n tl\">{}</span><span class=\"vq-n em\">{}</span></span><span class=\"vq-c\" title=\"{}\"><b>{fits}</b>/{n}</span><span class=\"vq-lane{}\" role=\"img\" aria-label=\"{aria}\"><span class=\"vq-plot\">{marks_emp}{marks_tool}</span></span><span class=\"tb\">{bar}</span></span></summary><div class=\"vq-more\">{more}</div></details>",
        esc(label),
        esc(&tool_col),
        esc(&em_median),
        esc(&format!(
            "fitted {fits} of {n}; the medians cover the {scored} scored on both"
        )),
        if help { " help" } else { "" },
    )
}

/// One RMS card, for the `fit` or the `unseen` set.
fn rms_card_html(
    scores: &FitScoresIn,
    cols: &[ToolCol],
    gaps: &BTreeMap<(String, String), Gap>,
    set: &str,
    title: &str,
    href: &str,
) -> String {
    let objects: Vec<&str> = scores
        .objects
        .iter()
        .filter(|(_, o)| o.sets.contains_key(set))
        .map(|(n, _)| n.as_str())
        .collect();
    let c = RowIn {
        scores,
        set,
        objects: &objects,
        gaps,
    };
    let mut rows = String::from(
        "<div class=\"hd\"><span></span><span>tool</span><span class=\"em\">empyrean</span><span>fits</span></div>",
    );
    rows.push_str(&row_html(&c, None));
    for t in cols.iter().filter(|t| t.id != EMPYREAN) {
        rows.push_str(&row_html(&c, Some(t)));
    }
    format!(
        "<article class=\"vr-card vq-card\" data-card=\"fit-rms-{set}\" style=\"--dec:2\"><header><h3>{}</h3></header><div class=\"vq-list\">{rows}<span class=\"vq-axis\"><span class=\"ax\"><span class=\"lo\" style=\"left:0%\">0.1\u{2033}</span><span style=\"left:50%\">1\u{2033}</span><span style=\"left:100%\">10\u{2033}</span></span><span></span></span></div><footer><a href=\"{}\">Details</a></footer></article>",
        esc(title),
        esc(href),
    )
}

fn pct_text(v: f64) -> String {
    if v >= 0.095 {
        format!("{:.0}%", 100.0 * v)
    } else {
        format!("{:.1}%", 100.0 * v)
    }
}

/// The coverage card: the share of predictions outside 1, 2 and 3 sigma on a log axis from 0.1%.
pub fn coverage_card_html(cov: &Coverage, details: Option<&str>) -> String {
    let x = |v: f64| 100.0 * ((v * 100.0).max(0.1) / 0.1).log10() / 3.0;
    let mut rows = String::new();
    for g in &cov.groups {
        rows.push_str(&format!(
            "<div class=\"cv-h\">{} <span>{} objects \u{b7} {} predictions</span></div>",
            esc(&g.group),
            g.objects,
            g.predictions
                .to_string()
                .as_bytes()
                .rchunks(3)
                .rev()
                .map(|c| String::from_utf8_lossy(c).into_owned())
                .collect::<Vec<_>>()
                .join("\u{202f}")
        ));
        for l in &g.levels {
            rows.push_str(&format!(
                "<div class=\"cv-r\"><span>outside {}\u{3c3}</span><span class=\"cv-l\" title=\"{} outside, 95% interval {} to {}; expected {}\"><i class=\"wh\" style=\"left:{:.1}%;width:{:.1}%\"></i><i class=\"ob\" style=\"left:{:.1}%\"></i><u style=\"left:{:.1}%\"></u></span><span class=\"mono\"><b>{}</b></span><span class=\"mono\">{}</span></div>",
                l.sigma,
                pct_text(l.observed),
                pct_text(l.lo),
                pct_text(l.hi),
                pct_text(l.expected),
                x(l.lo),
                x(l.hi) - x(l.lo),
                x(l.observed),
                x(l.expected),
                pct_text(l.observed),
                pct_text(l.expected),
            ));
        }
    }
    let link = details
        .map(|h| format!("<a href=\"{}\">Details</a>", esc(h)))
        .unwrap_or_default();
    format!(
        "<article class=\"vr-card vq-card\" data-card=\"coverage\"><header><h3>Partial-arc predictions outside empyrean's stated ellipse</h3></header><div class=\"cv\"><div class=\"cv-r hd2\"><span></span><span></span><span class=\"em\">observed</span><span>expected</span></div>{rows}<div class=\"cv-r\"><span></span><span class=\"cv-x\"><span style=\"left:0\">0.1%</span><span style=\"left:33.3%\">1%</span><span style=\"left:66.7%\">10%</span><span style=\"left:100%\">100%</span></span></div></div><footer class=\"cv-f\"><span><i class=\"k1\"></i> observed, 95% interval</span><span><i class=\"k2\"></i> expected</span>{link}</footer></article>"
    )
}

/// The thousands of a count, with a thin space.
fn grouped(n: usize) -> String {
    n.to_string()
        .as_bytes()
        .rchunks(3)
        .rev()
        .map(|c| String::from_utf8_lossy(c).into_owned())
        .collect::<Vec<_>>()
        .join("\u{202f}")
}

/// The engine the predictions came from must be the engine the report is about: the first line of
/// the recorded version block is `empyrean-core <version>`. Anything else is refused by name.
pub fn check_engine(cov: &Coverage, report_core: &str) -> Result<(), String> {
    let first = cov.engine_version.lines().next().unwrap_or("").trim();
    let found = first.strip_prefix("empyrean-core ").map(str::trim);
    if found == Some(report_core) {
        Ok(())
    } else {
        Err(format!(
            "coverage.json: its predictions came from {first:?}, and this report is about empyrean-core {report_core}; \
             run `coverage` again on walk files of this engine"
        ))
    }
}

/// Section 4.2 (or 4.3): every object with its predictions and the share outside 1, 2 and 3
/// sigma, the shares a right statement gives in the header, the worst at 3 sigma first.
pub fn coverage_section_html(cov: &Coverage, num: &str) -> String {
    let mut rows: Vec<&crate::coverage::ObjectRow> = cov.objects.iter().collect();
    rows.sort_by(|a, b| {
        b.outside[2]
            .total_cmp(&a.outside[2])
            .then(b.predictions.cmp(&a.predictions))
            .then(a.object.cmp(&b.object))
    });
    let expected: Vec<f64> = crate::coverage::SIGMAS
        .iter()
        .map(|&k| (-f64::from(k * k) / 2.0).exp())
        .collect();
    let mut head = String::from(
        "<tr><th class=\"o\" scope=\"col\">object</th><th class=\"o\" scope=\"col\">group</th><th scope=\"col\">predictions</th>",
    );
    for k in crate::coverage::SIGMAS {
        head.push_str(&format!("<th scope=\"col\">outside {k}\u{3c3}</th>"));
    }
    head.push_str(
        "</tr><tr class=\"ex\"><th class=\"o\" scope=\"col\">expected</th><th></th><th></th>",
    );
    for e in &expected {
        head.push_str(&format!("<th scope=\"col\">{}</th>", pct_text(*e)));
    }
    head.push_str("</tr>");
    let mut body = String::new();
    for r in rows {
        body.push_str(&format!(
            "<tr><th class=\"o\" scope=\"row\">{}</th><td class=\"g\">{}</td><td>{}</td>",
            esc(&r.object),
            esc(&r.group),
            grouped(r.predictions)
        ));
        for (v, e) in r.outside.iter().zip(&expected) {
            body.push_str(&format!(
                "<td class=\"{}\">{}</td>",
                if *v > 2.0 * e { "hi" } else { "" },
                pct_text(*v)
            ));
        }
        body.push_str("</tr>");
    }
    format!(
        "<div class=\"section\" id=\"s-cov\" data-page=\"both\">\n  <div class=\"section-num\">{num}</div>\n  <div class=\"section-title\">Predictions outside the stated ellipse, by object</div>\n  <div class=\"fp\"><table class=\"cvt\"><thead>{head}</thead><tbody>{body}</tbody></table></div>\n</div>"
    )
}

/// The rows of empyrean's settings table that say how the fits are scored: the one place the page
/// states it. They are the constants of [`crate::fit_score`]. With the coverage file, the engine
/// version its predictions came from.
pub fn scoring_rows_html(cov: Option<&Coverage>) -> String {
    use crate::fit_score::{CLIP_ARCSEC, MIN_RANGE_AU, NIGHT_SIGMA_ARCSEC, RATIO_BAND};
    format!(
        "\n<tr><td>scored orbits</td><td>propagated by empyrean</td></tr>\n<tr><td>scoring debiasing</td><td>EFCC2020, the same for every tool</td></tr>\n<tr><td>scoring weights</td><td>stated errors, else VFCC17 by station, with {NIGHT_SIGMA_ARCSEC}\u{2033} added per night</td></tr>\n<tr><td>scoring residuals</td><td>capped at {CLIP_ARCSEC}\u{2033}</td></tr>\n<tr><td>scoring range</td><td>nothing closer than {MIN_RANGE_AU} au</td></tr>\n<tr><td>a call</td><td>{MIN_NIGHTS_COMPARE} station-nights, {:.0}% and the corrected test</td></tr>{}",
        RATIO_BAND * 100.0,
        cov.map_or(String::new(), |c| format!(
            "\n<tr><td>prediction engine</td><td>{}</td></tr>",
            esc(&c
                .engine_version
                .lines()
                .map(str::trim)
                .collect::<Vec<_>>()
                .join(", "))
        )),
    )
}

/// The bar of the shared key: what each segment of a card's bar is.
pub fn key_bar_html() -> String {
    "<span class=\"sk\"><span class=\"tb kb\" aria-hidden=\"true\"><i class=\"b\" style=\"flex:1\"></i><i class=\"s\" style=\"flex:1\"></i><i class=\"w\" style=\"flex:1\"></i><i class=\"u\" style=\"flex:1\"></i><i class=\"n\" style=\"flex:1\"></i></span>empyrean lower \u{b7} no clear difference \u{b7} tool lower \u{b7} not judged \u{b7} no fit</span>".to_string()
}

// ───────────────────────── section 1.3 A: the table ─────────────────────────

fn shade(v: f64, lowest: f64, few: bool) -> &'static str {
    if few {
        return "f";
    }
    let r = v / lowest;
    if r < 1.05 {
        "0"
    } else if r < 1.2 {
        "1"
    } else if r < 2.0 {
        "2"
    } else {
        "3"
    }
}

/// The span of a set in years, from its first to its last night.
fn span_years(o: &ObjectIn, set: &str) -> Option<f64> {
    let n = &o.sets.get(set)?.nights.night;
    let (a, b) = (n.iter().min()?, n.iter().max()?);
    Some((day_number(*b) - day_number(*a)) as f64 / 365.25)
}

/// Days since 2000-01-01 of a `YYYYMMDD` night (the proleptic Gregorian calendar).
pub fn day_number(yyyymmdd: i32) -> i64 {
    let (y, m, d) = (
        i64::from(yyyymmdd / 10000),
        i64::from(yyyymmdd / 100 % 100),
        i64::from(yyyymmdd % 100),
    );
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    // 10957 days from 1970-01-01 to 2000-01-01.
    era * 146_097 + doe - 719_468 - 10_957
}

fn matrix_html(
    scores: &FitScoresIn,
    cols: &[ToolCol],
    gaps: &BTreeMap<(String, String), Gap>,
    order: &[(String, String)],
    set: &str,
) -> String {
    let unseen = set == "unseen";
    let mut head =
        String::from("<tr><th class=\"o\" scope=\"col\">object</th><th scope=\"col\">nights</th>");
    if unseen {
        head.push_str("<th scope=\"col\">span, y</th>");
    }
    for c in cols {
        head.push_str(&format!("<th scope=\"col\">{}</th>", esc(&c.label)));
    }
    head.push_str("</tr>");
    let width = 2 + usize::from(unseen) + cols.len();
    let mut pops: Vec<&str> = Vec::new();
    for (_, p) in order {
        if !pops.contains(&p.as_str()) {
            pops.push(p);
        }
    }
    let mut body = String::new();
    for pop in pops {
        let all: Vec<&str> = order
            .iter()
            .filter(|(_, p)| p == pop)
            .map(|(n, _)| n.as_str())
            .collect();
        let shown: Vec<&str> = all
            .iter()
            .copied()
            .filter(|n| scores.objects[*n].sets.contains_key(set))
            .collect();
        body.push_str(&format!(
            "<tbody><tr class=\"p\"><th class=\"o\" scope=\"rowgroup\" colspan=\"{width}\">{} <span>{}</span></th></tr>",
            esc(pop),
            all.len()
        ));
        for name in &shown {
            let o = &scores.objects[*name];
            let nights = nights_of(o, set);
            let few = nights < MIN_NIGHTS_COMPARE;
            let vals: Vec<Option<f64>> = cols.iter().map(|c| rms_of(o, set, &c.id)).collect();
            let lowest = vals.iter().flatten().copied().fold(f64::INFINITY, f64::min);
            body.push_str(&format!(
                "<tr data-o=\"{0}\" tabindex=\"-1\"><th class=\"o\" scope=\"row\">{0}</th><td class=\"x\">{1}</td>",
                esc(name),
                {
                    let seen = observed_nights(o, set);
                    if seen > 0 { seen.to_string() } else { String::new() }
                }
            ));
            if unseen {
                body.push_str(&format!(
                    "<td class=\"x\">{}</td>",
                    span_years(o, set).map_or(String::new(), |y| format!("{y:.1}"))
                ));
            }
            for (c, v) in cols.iter().zip(&vals) {
                let lab = format!("{name}, {}: ", c.label);
                match v {
                    Some(v) => body.push_str(&format!(
                        "<td class=\"c{}\" title=\"{}{}{}\">{}</td>",
                        shade(*v, lowest, few),
                        esc(&lab),
                        esc(&arcsec(*v)),
                        if few {
                            esc(&format!(", fewer than {MIN_NIGHTS_COMPARE} station-nights"))
                        } else {
                            String::new()
                        },
                        esc(&sig3(*v))
                    )),
                    None => match gaps.get(&(name.to_string(), c.id.clone())) {
                        Some(Gap::NoFit(r)) => body.push_str(&format!(
                            "<td class=\"na\" title=\"{}\"></td>",
                            esc(&format!("{lab}{r}"))
                        )),
                        Some(Gap::NotRun(r)) => body.push_str(&format!(
                            "<td class=\"un\" title=\"{}\"></td>",
                            esc(&format!("{lab}{r}"))
                        )),
                        None => {
                            let s = &o.sets[set];
                            let why = if s.n_scored_rows == 0 && s.left_out.too_close > 0 {
                                TOO_CLOSE_REASON
                            } else {
                                FEW_NIGHTS_REASON
                            };
                            body.push_str(&format!(
                                "<td class=\"un\" title=\"{}\"></td>",
                                esc(&format!("{lab}{why}"))
                            ));
                        }
                    },
                }
            }
            body.push_str("</tr>");
        }
        let without = all.len() - shown.len();
        if without > 0 {
            body.push_str(&format!(
                "<tr><th class=\"o q\" scope=\"row\" colspan=\"{width}\">{without} with no unseen data</th></tr>"
            ));
        }
        body.push_str("</tbody>");
    }
    format!(
        "<table class=\"mx\" tabindex=\"0\" aria-label=\"RMS residual by object, {} data\"><thead>{head}</thead>{body}</table>",
        if unseen { "unseen" } else { "fit" }
    )
}

/// Slot A of section 1.3: the switch, the key and the two tables.
fn table_html(
    scores: &FitScoresIn,
    cols: &[ToolCol],
    gaps: &BTreeMap<(String, String), Gap>,
    order: &[(String, String)],
) -> String {
    let key = "<span class=\"lg\"><i class=\"c0\"></i><span>within 5% of lowest</span><i class=\"c1\"></i><span>to 1.2\u{d7}</span><i class=\"c2\"></i><span>to 2\u{d7}</span><i class=\"c3\"></i><span>over 2\u{d7}</span><i class=\"cf\"></i><span>under 15 nights</span><i class=\"na\"></i><span>no fit</span><i class=\"un\"></i><span>not scored</span></span>";
    format!(
        "<div class=\"fp\" id=\"fit-table\"><div class=\"ctl\"><span class=\"seg\" role=\"group\" aria-label=\"Observations\"><button type=\"button\" data-k=\"fit\" aria-pressed=\"true\">fit data</button><button type=\"button\" data-k=\"unseen\" aria-pressed=\"false\">unseen data</button></span>{key}</div><div id=\"fit-mx-fit\">{}</div><div id=\"fit-mx-unseen\" hidden>{}</div></div>",
        matrix_html(scores, cols, gaps, order, "fit"),
        matrix_html(scores, cols, gaps, order, "unseen"),
    )
}

// ───────────────────────── section 1.3 B: the plot, and its sidecar ─────────────────────────

fn plot_html() -> String {
    "<div class=\"fp\" id=\"fit-plot\"><div class=\"ctl\"><label>object <select id=\"fit-obj\" aria-label=\"object\"></select></label><span class=\"lg\"><i class=\"ln t\"></i><span>tool</span><i class=\"ln e\"></i><span>empyrean</span><b class=\"tri\">\u{25b2}</b><span>beyond scale</span></span></div><svg id=\"fit-strips\" role=\"img\" aria-label=\"Residual of each tool by station and night\"></svg><div id=\"fit-tip\"></div></div>".to_string()
}

/// The sidecar: per object, the nights (day since 2000-01-01, set, station) as columns, and per
/// tool its residuals in milliarcseconds on the same nights, `null` for a night of a set the tool
/// has no orbit in. The fit set's nights come first, then the unseen set's, each by day.
fn sidecar_json(scores: &FitScoresIn, cols: &[ToolCol]) -> Result<String, String> {
    let mut objects = serde_json::Map::new();
    for (name, o) in &scores.objects {
        let mut stations: Vec<&str> = Vec::new();
        let (mut day, mut zs, mut st): (Vec<i64>, Vec<u8>, Vec<usize>) = (vec![], vec![], vec![]);
        let mut ra: BTreeMap<&str, Vec<Option<i32>>> = BTreeMap::new();
        let mut dec: BTreeMap<&str, Vec<Option<i32>>> = BTreeMap::new();
        for (z, set) in [(0u8, "fit"), (1u8, "unseen")] {
            let Some(s) = o.sets.get(set) else { continue };
            let n = s.nights.night.len();
            if s.nights.stn.len() != n {
                return Err(format!(
                    "fit_scores.json: {name}, {set}: {n} nights, {} stations",
                    s.nights.stn.len()
                ));
            }
            for c in cols {
                if let Some(t) = s.tools.get(&c.id)
                    && (t.ra_mas.len() != n || t.dec_mas.len() != n)
                {
                    return Err(format!(
                        "fit_scores.json: {name}, {set}, {}: {} residuals for {n} nights",
                        c.id,
                        t.ra_mas.len()
                    ));
                }
            }
            let mut by_day: Vec<usize> = (0..n).collect();
            by_day.sort_by_key(|&i| s.nights.night[i]);
            for &i in &by_day {
                let stn = &s.nights.stn[i];
                let at = match stations.iter().position(|x| x == stn) {
                    Some(p) => p,
                    None => {
                        stations.push(stn);
                        stations.len() - 1
                    }
                };
                day.push(day_number(s.nights.night[i]));
                zs.push(z);
                st.push(at);
            }
            for c in cols {
                let t = s.tools.get(&c.id);
                let (r, d) = (
                    ra.entry(c.id.as_str()).or_default(),
                    dec.entry(c.id.as_str()).or_default(),
                );
                for &i in &by_day {
                    r.push(t.map(|t| t.ra_mas[i]));
                    d.push(t.map(|t| t.dec_mas[i]));
                }
            }
        }
        // The axis runs over the dates the object was observed on, the nights left out for range
        // among them. An object with no date at all is offered with no axis.
        let seen: Vec<i64> = o
            .sets
            .values()
            .filter_map(|s| s.observed.as_ref())
            .flat_map(|n| n.night.iter().map(|&d| day_number(d)))
            .chain(day.iter().copied())
            .collect();
        let (lo, hi) = (seen.iter().min().copied(), seen.iter().max().copied());
        let mut t = serde_json::Map::new();
        for c in cols {
            let id = c.id.as_str();
            let has = o.sets.values().any(|s| s.tools.contains_key(id));
            if has {
                t.insert(id.to_string(), json!({ "ra": ra[id], "dec": dec[id] }));
            }
        }
        let cut = o
            .sets
            .contains_key("unseen")
            .then(|| iso_day_number(&o.cut))
            .transpose()?;
        objects.insert(
            name.clone(),
            json!({ "cut": cut, "lo": lo, "hi": hi, "st": stations, "d": day, "z": zs, "s": st, "t": t }),
        );
    }
    serde_json::to_string(&json!({ "schema": 2, "unit": "mas", "objects": objects }))
        .map_err(|e| format!("fits sidecar: {e}"))
}

/// Days since 2000-01-01 of a `YYYY-MM-DD` date.
fn iso_day_number(s: &str) -> Result<i64, String> {
    s.replace('-', "")
        .parse::<i32>()
        .ok()
        .filter(|_| s.len() >= 10)
        .map(day_number)
        .ok_or_else(|| format!("fit_scores.json: the cut date {s:?} is not YYYY-MM-DD"))
}

// ───────────────────────── the whole page ─────────────────────────

/// For each object and tool with no residual to draw, how its row of the plot reads: `n` for a
/// fit that ran and failed (hatched), `u` for a tool with no scored orbit (outlined), and the one
/// plain reason of either.
fn band_reasons(
    scores: &FitScoresIn,
    cols: &[ToolCol],
    gaps: &BTreeMap<(String, String), Gap>,
) -> BTreeMap<String, BTreeMap<String, [String; 2]>> {
    let mut m: BTreeMap<String, BTreeMap<String, [String; 2]>> = BTreeMap::new();
    for (name, o) in &scores.objects {
        for c in cols {
            let entry = match gaps.get(&(name.clone(), c.id.clone())) {
                Some(Gap::NoFit(r)) => Some(["n".to_string(), r.clone()]),
                Some(Gap::NotRun(r)) => Some(["u".to_string(), r.clone()]),
                None => {
                    let scored_nights: usize = o
                        .sets
                        .values()
                        .filter(|s| s.tools.contains_key(&c.id))
                        .map(|s| s.nights.night.len())
                        .sum();
                    let too_close = o.sets.values().any(|s| s.left_out.too_close > 0);
                    (scored_nights == 0).then(|| {
                        [
                            "u".to_string(),
                            (if too_close {
                                TOO_CLOSE_REASON
                            } else {
                                FEW_NIGHTS_REASON
                            })
                            .to_string(),
                        ]
                    })
                }
            };
            if let Some(e) = entry {
                m.entry(name.clone()).or_default().insert(c.id.clone(), e);
            }
        }
    }
    m
}

/// Build every piece of the page. `sidecar_name` is the file name the sidecar is written under,
/// and `has_predictive` says whether the report has the section the coverage card links to.
pub(super) fn build(
    input: &FitPageInput,
    results: &[ValidationResult],
    panels: &OdPanelSet<'_>,
    sidecar_name: &str,
    report_core: &str,
    coverage_section_num: &str,
) -> Result<FitPage, String> {
    let scores = &input.scores;
    let cols = tool_columns(scores)?;
    let order = objects_in_order(results);
    let in_run: BTreeSet<&str> = order.iter().map(|(n, _)| n.as_str()).collect();
    let od_objects: BTreeSet<&str> = results
        .iter()
        .filter(|r| r.test_type == "orbit_determination")
        .map(|r| r.object.as_str())
        .collect();
    let extra: Vec<&str> = scores
        .objects
        .keys()
        .map(String::as_str)
        .filter(|n| !in_run.contains(n))
        .collect();
    if !extra.is_empty() {
        return Err(format!(
            "fit_scores.json scores objects the run does not have: {}",
            extra.join(", ")
        ));
    }
    let missing: Vec<&str> = od_objects
        .iter()
        .copied()
        .filter(|n| !scores.objects.contains_key(*n))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "fit_scores.json has no scores for objects the run fitted: {}",
            missing.join(", ")
        ));
    }
    let order: Vec<(String, String)> = order
        .into_iter()
        .filter(|(n, _)| scores.objects.contains_key(n))
        .collect();
    let ids: Vec<String> = cols.iter().map(|c| c.id.clone()).collect();
    let gaps = gaps(scores, results, panels, &ids);
    let rms_cards = [
        rms_card_html(
            scores,
            &cols,
            &gaps,
            "fit",
            "RMS residual, fit data",
            "#s08b-a",
        ),
        rms_card_html(
            scores,
            &cols,
            &gaps,
            "unseen",
            "RMS residual, unseen data",
            "#s08b-a",
        ),
    ];
    if let Some(c) = &input.coverage {
        check_engine(c, report_core)?;
    }
    let coverage_card = input
        .coverage
        .as_ref()
        .map(|c| coverage_card_html(c, Some("#s-cov")));
    let coverage_section = input
        .coverage
        .as_ref()
        .map(|c| coverage_section_html(c, coverage_section_num));
    let sidecar = sidecar_json(scores, &cols)?;
    let why = band_reasons(scores, &cols, &gaps);
    let inline = serde_json::to_string(&json!({
        "sidecar": {
            "file": sidecar_name,
            "bytes": sidecar.len(),
            "hash": super::fnv1a32_hex(sidecar.as_bytes()),
        },
        "tools": cols.iter().map(|c| json!({"id": c.id, "label": c.label})).collect::<Vec<_>>(),
        "objects": order.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
        "why": why,
        "min_rms_nights": MIN_NIGHTS_RMS,
        "empty": TOO_CLOSE_REASON,
    }))
    .map_err(|e| format!("fit page data: {e}"))?;
    Ok(FitPage {
        rms_cards,
        coverage_card,
        coverage_section,
        table: table_html(scores, &cols, &gaps, &order),
        plot: plot_html(),
        sidecar,
        inline: inline.replace("</", "<\\/"),
    })
}

#[cfg(test)]
mod tests;
