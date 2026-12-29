//! The summary layer of the validation report: the masthead, the six comparison
//! cards, the known-exceptions strip and the cite block, which sit above the page
//! body.
//!
//! Every number the layer shows lives in one [`SummaryData`], computed from the
//! run's rows by the same functions that compute the panels the cards link to
//! ([`grid_stat`], [`od_panel_set`], [`fidelity_agg`], [`cov_stats`] and the
//! Part 2 timing readers), and serialized once into the page as JSON. The cards are
//! rendered from that struct, so a card and the panel it summarises cannot
//! disagree. The struct is the seed of the data contract later stages extend: its
//! field names are the contract.
//!
//! No card ranks, orders or labels tools by merit: tools appear in registry order,
//! empyrean first, each with its own numbers.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use super::cards::{LflCard, OdCard, Unit};
use super::*;

/// The data contract's version. Bump it when a field changes meaning.
pub const SUMMARY_SCHEMA: u32 = 1;

/// Where a published run's archive lives; the run's timestamp follows.
pub const ARCHIVE_URL_PREFIX: &str = "https://storage.googleapis.com/empyrean-validation/archive/";

/// The archive link of a run published under `timestamp`.
pub fn archive_url(timestamp: &str) -> String {
    format!("{ARCHIVE_URL_PREFIX}{timestamp}/validation_report.html")
}

/// The Gaia single-frame astrometric floor, in milliarcseconds, drawn on the
/// ephemeris card (owner, 2026-11-22). There is no JPL floor on propagation.
pub(super) const GAIA_FLOOR_MAS: f64 = 1.0;

/// The whole summary layer's data.
#[derive(Debug, Clone, Serialize)]
pub struct SummaryData {
    /// [`SUMMARY_SCHEMA`].
    pub schema: u32,
    pub run: RunInfo,
    pub cards: Cards,
    pub exceptions: Vec<ExceptionChip>,
    pub cite: CiteBlock,
}

/// What this run is.
#[derive(Debug, Clone, Serialize)]
pub struct RunInfo {
    /// The date this run's report was corrected after publication, if it was.
    pub correction_date: Option<String>,
    /// The owner's errata text of a superseding page, shown with the correction line.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub errata: Option<String>,
    pub product: String,
    pub empyrean_version: String,
    /// The archive timestamp the publish step minted, `None` for a render that is
    /// not published (a PR run, act, local).
    pub run_id: Option<String>,
    pub run_date: String,
    pub epoch_mjd_tdb: f64,
    pub n_objects: usize,
    pub n_populations: usize,
    pub n_horizons: usize,
    /// The first and last horizon, in years from the epoch.
    pub horizon_min_years: f64,
    pub horizon_max_years: f64,
    /// Each object's catalog epoch and the zero-propagation check: at dt = 0 the
    /// catalog state against Horizons at the same epoch. Empty when the rows carry
    /// no catalog state (an older run).
    pub catalog: Vec<CatalogCheck>,
}

/// One object's catalog epoch and the zero-propagation check.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CatalogCheck {
    pub object: String,
    /// The epoch at which SBDB publishes the state with its covariance, MJD TDB.
    pub epoch_mjd_tdb: f64,
    /// Distance between the catalog state and Horizons at that epoch, km.
    pub offset_km: f64,
    /// The same as time along the orbit: the offset over the orbital speed, seconds.
    pub offset_seconds: f64,
}

/// The catalog epoch and the zero-propagation offset of every object whose dt = 0
/// propagation row carries both the catalog state (`ic_*`) and Horizons' (`ref_*`),
/// in object order.
pub fn catalog_checks(results: &[ValidationResult]) -> Vec<CatalogCheck> {
    let mut by: BTreeMap<&str, CatalogCheck> = BTreeMap::new();
    for r in results
        .iter()
        .filter(|r| r.channel == "core" && r.test_type == "propagation" && r.dt_days == 0.0)
    {
        let (Some(ic), Some(rf), Some(v)) = (r.ic_pos_au, r.ref_pos_au, r.ref_vel_au_d) else {
            continue;
        };
        let km = ((ic[0] - rf[0]).powi(2) + (ic[1] - rf[1]).powi(2) + (ic[2] - rf[2]).powi(2))
            .sqrt()
            * crate::compare::AU_KM;
        let speed =
            (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() * crate::compare::AU_KM / 86_400.0;
        if !(km.is_finite() && speed > 0.0) {
            continue;
        }
        by.entry(r.object.as_str()).or_insert(CatalogCheck {
            object: r.object.clone(),
            epoch_mjd_tdb: r.epoch_mjd_tdb,
            offset_km: km,
            offset_seconds: km / speed,
        });
    }
    by.into_values().collect()
}

/// The cards, in the order the page shows them: the six tool cards in a 3 by 2
/// grid (accuracy over timing, one column per product), then channel fidelity and
/// uncertainty.
#[derive(Debug, Clone, Serialize)]
pub struct Cards {
    pub propagation: LflCard,
    pub ephemeris: LflCard,
    pub orbit_determination: OdCard,
    pub propagation_timing: LflCard,
    pub ephemeris_timing: LflCard,
    pub orbit_determination_timing: LflCard,
    pub channel_fidelity: FidelityCard,
    pub uncertainty: UncertaintyCard,
}

/// The channel-fidelity card: the 4 x 3 matrix the section-3.1 summary shows.
#[derive(Debug, Clone, Serialize)]
pub struct FidelityCard {
    pub anchor: String,
    pub subtitle: String,
    /// The axes, left to right.
    pub axes: Vec<String>,
    pub channels: Vec<FidelityRow>,
    /// The widest difference on any cell, as the matrix prints it.
    pub max_text: Option<String>,
}

/// One channel's row of the matrix.
#[derive(Debug, Clone, Serialize)]
pub struct FidelityRow {
    pub channel: String,
    /// Whether the run carries any row of this channel.
    pub present: bool,
    pub cells: Vec<Option<FidelityCell>>,
}

/// One channel-by-axis cell.
#[derive(Debug, Clone, Serialize)]
pub struct FidelityCell {
    /// `EXACT`, `ULP`, `TOL` or `DIFF`.
    pub state: String,
    pub n_compared: usize,
    pub n_within_ulp: usize,
    pub max_text: String,
}

/// The uncertainty card: empyrean's σ_eq against JPL at the epoch, with the
/// expected values the covariance-realism table gives.
#[derive(Debug, Clone, Serialize)]
pub struct UncertaintyCard {
    pub anchor: String,
    pub subtitle: String,
    pub n_objects: usize,
    pub n_radar_excluded: usize,
    pub within_1: FractionStat,
    /// Fits within the chi-square 99.73% bound (σ_eq at most 1.83 for k = 6): what "within 3σ"
    /// means for a 6-dimensional distance, never σ_eq at most 3.
    pub within_bound: FractionStat,
    pub median: MedianStat,
}

/// An observed fraction against its expected value.
#[derive(Debug, Clone, Serialize)]
pub struct FractionStat {
    pub count: usize,
    pub of: usize,
    /// Percent, `None` when `of` is 0.
    pub percent: Option<f64>,
    pub percent_text: String,
    pub expected_text: String,
    /// The expected value as a percent for drawing its tick.
    pub expected_percent: f64,
}

/// The observed median σ_eq against its expected value.
#[derive(Debug, Clone, Serialize)]
pub struct MedianStat {
    pub observed: Option<f64>,
    pub observed_text: String,
    pub expected_text: String,
}

/// What kind of exception a chip names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExceptionKind {
    /// A fit `ci-check` excuses by name ([`FLOOR_EXCEPTIONS`]), excused.
    FloorExcused,
    /// A floor exception that went unused: the fit converged.
    FloorUnused,
    /// A floor exception keyed to another engine than the row ran on.
    FloorWrongEngine,
    /// Reference radar rows the reference declined.
    ReferenceDeclined,
    /// A comparator that did not attempt some objects on an axis.
    NotAttempted,
    /// find_orb arcs under its observation-coverage floor.
    FindorbCoverageFloor,
    /// layup fits that did not converge, named by its flag.
    LayupNotConverged,
    /// Fits that used fewer than [`MIN_OBS_FOR_A_REPEATABLE_FIT`] observations: they do not
    /// determine the orbit, so they vary run to run.
    FewObservationFit,
    /// An external tool's radar fit that did not converge.
    ExternalRadarNotConverged,
    /// A tool that ran but is left out of a card's comparison.
    NotCompared,
    /// Rows the reference engine (empyrean) refused: its own coverage only.
    EmpyreanRefused,
    /// Rows JPL Horizons has no ephemeris for: run by no tool.
    NoJplReference,
}

/// One known exception.
#[derive(Debug, Clone, Serialize)]
pub struct ExceptionChip {
    pub kind: ExceptionKind,
    pub tool: Option<String>,
    pub object: Option<String>,
    pub count: Option<usize>,
    pub text: String,
    /// Revealed in place when the chip is opened: one short line per item (empty
    /// for a chip that is only a link).
    pub detail: Vec<String>,
    /// The section anchor that shows it.
    pub anchor: String,
}

/// The cite block.
#[derive(Debug, Clone, Serialize)]
pub struct CiteBlock {
    /// The permanent archive link, `None` for an unpublished render.
    pub archive_url: Option<String>,
    pub engine: Vec<VersionLine>,
    pub tools: Vec<VersionLine>,
    /// The text the copy button copies.
    pub text: String,
}

/// A component and its version.
#[derive(Debug, Clone, Serialize)]
pub struct VersionLine {
    pub name: String,
    pub version: String,
}

/// What the cards need that is not a statistic of the rows' panels: the facts of
/// the run the page states once.
pub struct RunFacts<'a> {
    pub n_objects: usize,
    pub n_populations: usize,
    pub dt_values: &'a [i64],
    pub epoch_mjd_tdb: f64,
    pub run_date: &'a str,
    /// The date of a correction to the published report, `None` for a first render.
    pub correction_date: Option<&'a str>,
    /// The errata text a superseding page carries, `None` for any other render.
    pub errata: Option<&'a str>,
    /// Rows no tool ran because JPL Horizons has no ephemeris there (named in Known exceptions).
    pub no_reference: &'a [crate::schema::NoReferenceRow],
    /// Rows the reference engine refused: empyrean's own failures, named in Known exceptions and
    /// counted against empyrean's coverage only.
    pub engine_refused: &'a [crate::schema::RefusedRow],
}

/// The registry tools the run carries (JPL excluded): every tool with a row, or
/// handed arcs, in this run.
pub(super) fn tools_in_run(results: &[ValidationResult]) -> BTreeSet<&'static str> {
    let mut present: BTreeSet<&'static str> = BTreeSet::new();
    present.insert("empyrean");
    for spec in crate::tool_registry::externals() {
        if results.iter().any(|r| spec.has_any(r)) || od_tool_present(spec.slug, results) {
            present.insert(spec.slug);
        }
    }
    present
}

/// A power of ten as a labelled value on a card's axis: whole numbers with their
/// unit, never a bare exponent.
fn pow10_text(decade: i32) -> String {
    const SUP: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
    if (0..=4).contains(&decade) {
        return 10u64.pow(decade as u32).to_string();
    }
    let digits: String = decade
        .unsigned_abs()
        .to_string()
        .chars()
        .filter_map(|c| c.to_digit(10).map(|d| SUP[d as usize]))
        .collect();
    format!("10{}{digits}", if decade < 0 { "⁻" } else { "" })
}

/// The axis end label for `10^decade` of a card's unit: position offsets in
/// metres and kilometres, sky offsets in µas, mas and arcseconds, wall time in
/// µs, ms and seconds.
pub(super) fn axis_text(axis: GridAxis, decade: i32) -> String {
    match axis {
        GridAxis::PropKm if decade < 0 => format!("{} m", pow10_text(decade + 3)),
        GridAxis::PropKm => format!("{} km", pow10_text(decade)),
        GridAxis::EphMas if decade < 0 => format!("{} {MICRO}as", pow10_text(decade + 3)),
        GridAxis::EphMas if decade < 3 => format!("{} mas", pow10_text(decade)),
        GridAxis::EphMas => format!("{}\u{2033}", pow10_text(decade - 3)),
        GridAxis::TimingMs if decade < 0 => format!("{} {MICRO}s", pow10_text(decade + 3)),
        GridAxis::TimingMs if decade < 3 => format!("{} ms", pow10_text(decade)),
        GridAxis::TimingMs => format!("{} s", pow10_text(decade - 3)),
        GridAxis::SepArcsec => format!("{}\u{2033}", pow10_text(decade)),
    }
}

/// The channel-fidelity card, from the aggregate the 3.1 matrix prints.
fn fidelity_card(results: &[ValidationResult]) -> FidelityCard {
    let agg = fidelity_agg(results);
    let mut widest: Option<(f64, String)> = None;
    let channels: Vec<FidelityRow> = FID_CHANNELS
        .iter()
        .map(|&ch| {
            let present = agg.present.contains(ch);
            let cells = FID_TEST_TYPES
                .iter()
                .map(|&(tt, _, _, _, _)| {
                    if !present {
                        return None;
                    }
                    agg.cell
                        .get(&(ch, tt))
                        .map(|(st, _objs, ncmp, nbit, maxv)| {
                            let text = fid_amount_text(tt, *maxv);
                            if widest.as_ref().is_none_or(|(w, _)| maxv > w) {
                                widest = Some((*maxv, text.clone()));
                            }
                            FidelityCell {
                                state: st.label().to_string(),
                                n_compared: *ncmp,
                                n_within_ulp: *nbit,
                                max_text: text,
                            }
                        })
                })
                .collect();
            FidelityRow {
                channel: ch.to_string(),
                present,
                cells,
            }
        })
        .collect();
    FidelityCard {
        anchor: "s10".to_string(),
        subtitle: "bindings vs core".to_string(),
        axes: FID_TEST_TYPES
            .iter()
            .map(|&(_, disp, _, _, _)| disp.to_string())
            .collect(),
        channels,
        max_text: widest.map(|(_, t)| t),
    }
}

/// The uncertainty card, from the statistics the 4.1 table prints.
fn uncertainty_card(
    results: &[ValidationResult],
    orbit_comparisons: &[crate::schema::OrbitComparison],
) -> UncertaintyCard {
    let recs = sbdb_records(orbit_comparisons);
    let radar_counts = jpl_radar_obs_counts(results);
    let c = cov_stats(&recs, &radar_counts);
    let frac = |count: usize, expected_text: &str, expected_percent: f64| {
        let percent = (c.n_finite > 0).then(|| 100.0 * count as f64 / c.n_finite as f64);
        FractionStat {
            count,
            of: c.n_finite,
            percent,
            percent_text: percent
                .map(|p| format!("{p:.0}%"))
                .unwrap_or_else(|| "n/a".to_string()),
            expected_text: expected_text.to_string(),
            expected_percent,
        }
    };
    let observed = c.med.is_finite().then_some(c.med);
    UncertaintyCard {
        anchor: "s12".to_string(),
        subtitle: format!("σ_eq vs JPL at epoch, {} optical-only objects", c.n_finite),
        n_objects: c.n_finite,
        n_radar_excluded: c.n_radar_excl_objs,
        within_1: frac(
            c.le1,
            &cov_expected_le1(),
            100.0 * crate::chi2::expected_fraction_within(1.0, 6),
        ),
        within_bound: frac(
            c.within_bound,
            &cov_expected_within_bound(),
            100.0 * crate::chi2::THREE_SIGMA_PROBABILITY,
        ),
        median: MedianStat {
            observed,
            observed_text: format!("{:.2}", c.med),
            expected_text: cov_expected_median(),
        },
    }
}

/// The objects whose optical arc a panel's tool was never handed: the objects the
/// orbit-determination card's post-fit RMS and timing rows count against. An
/// object's radar arc is a second arc of the same object and is counted in the
/// card's arcs-fit rows, never as another object.
fn optical_objects_not_attempted(set: &OdPanelSet<'_>, panel: &OdPanel<'_>) -> BTreeSet<String> {
    let mut not_attempted = BTreeSet::new();
    for (_, objs) in &set.block_order {
        for &o in objs {
            if panel.optical.get(o).and_then(|c| c.converged).is_none() {
                not_attempted.insert(o.to_string());
            }
        }
    }
    not_attempted
}

fn plural(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// The phrase naming the arc a floor exception covers.
fn exception_fit_phrase(test_type: &str) -> String {
    if test_type == crate::schema::test_types::ORBIT_DETERMINATION_RADAR {
        "optical+radar arc".to_string()
    } else {
        format!("{} arc", test_type.replace('_', " "))
    }
}

/// The known exceptions of this run, derived from the rows by the code `ci-check`
/// uses ([`floor_exception_verdicts`] and [`reference_declined_rows`]) and by the
/// functions the OD panels and the convergence matrix use. No log text is read.
fn known_exceptions(
    results: &[ValidationResult],
    od: &OdPanelSet<'_>,
    cards: &Cards,
    facts: &RunFacts<'_>,
) -> Vec<ExceptionChip> {
    let n_objects = facts.n_objects;
    let mut chips: Vec<ExceptionChip> = Vec::new();

    // The fits ci-check excuses by name, and what it decided on each.
    for (e, verdict) in floor_exception_verdicts(results) {
        let what = format!("{} {}", e.object, exception_fit_phrase(e.test_type));
        let (kind, text) = match verdict {
            FloorExceptionVerdict::Excused => {
                (ExceptionKind::FloorExcused, format!("{what} not fit"))
            }
            FloorExceptionVerdict::Unused => (
                ExceptionKind::FloorUnused,
                format!("{what} fit, so its floor exception went unused"),
            ),
            FloorExceptionVerdict::WrongEngine { .. } => (
                ExceptionKind::FloorWrongEngine,
                format!("{what} ran on another engine than its floor exception is keyed to"),
            ),
        };
        chips.push(ExceptionChip {
            kind,
            tool: Some("empyrean".to_string()),
            object: Some(e.object.to_string()),
            count: None,
            text,
            detail: Vec::new(),
            anchor: "s08b".to_string(),
        });
    }

    // The reference radar rows the reference declined, as the summary names them.
    let declined = reference_declined_rows(results).len();
    if declined > 0 {
        chips.push(ExceptionChip {
            kind: ExceptionKind::ReferenceDeclined,
            tool: Some("core".to_string()),
            object: None,
            count: Some(declined),
            text: format!(
                "{} declined",
                plural(
                    declined,
                    "core radar reference row",
                    "core radar reference rows"
                )
            ),
            detail: Vec::new(),
            anchor: "s08b".to_string(),
        });
    }

    // Comparators that did not attempt some objects: on the fit axis (every arc,
    // radar included) and where a tool named objects unsupported on propagation or
    // ephemeris. One chip per distinct breakdown; tools with the same breakdown
    // share it.
    type Axes = Vec<(&'static str, &'static str, BTreeSet<String>)>;
    let mut by_tool: Vec<(&'static str, &'static str, Axes)> = Vec::new();
    let od_axis = "orbit determination";
    for spec in crate::tool_registry::externals() {
        let mut axes: Axes = Vec::new();
        // Objects counted the way the cards count them: an object a tool did not
        // run is one it has no cell for on the card, and, on orbit determination,
        // one whose optical arc it was never handed (the objects the card's
        // post-fit RMS and timing rows count against).
        if let Some(panel) = od.panels.iter().find(|p| p.tool_slug == spec.slug) {
            let objs = optical_objects_not_attempted(od, panel);
            if !objs.is_empty() {
                axes.push((od_axis, "s08b", objs));
            }
        }
        for (axis_name, anchor, card) in [
            ("propagation", "s02", &cards.propagation),
            ("ephemeris", "s06", &cards.ephemeris),
        ] {
            let objs = super::cards::objects_not_run(card, spec.slug);
            if !objs.is_empty() {
                axes.push((axis_name, anchor, objs));
            }
        }
        if !axes.is_empty() {
            by_tool.push((spec.slug, spec.label, axes));
        }
    }
    let mut groups: Vec<(String, Vec<&str>, usize, &str)> = Vec::new();
    for (_slug, label, axes) in &by_tool {
        let union: BTreeSet<&str> = axes
            .iter()
            .flat_map(|(_, _, o)| o.iter().map(String::as_str))
            .collect();
        let breakdown = if axes.len() == 1 {
            format!(
                "{} of {n_objects} objects not attempted in {}",
                union.len(),
                axes[0].0
            )
        } else {
            let parts: Vec<String> = axes
                .iter()
                .map(|(name, _, o)| format!("{name} {}", o.len()))
                .collect();
            format!(
                "{} of {n_objects} objects not attempted ({})",
                union.len(),
                parts.join(", ")
            )
        };
        // The section that shows the most of them.
        let anchor = axes
            .iter()
            .max_by_key(|(_, _, o)| o.len())
            .map(|(_, a, _)| *a)
            .unwrap_or("s08b");
        match groups.iter_mut().find(|(b, _, _, _)| *b == breakdown) {
            Some((_, labels, _, _)) => labels.push(label),
            None => groups.push((breakdown, vec![label], union.len(), anchor)),
        }
    }
    if !groups.is_empty() {
        let n_tools: usize = groups.iter().map(|(_, labels, _, _)| labels.len()).sum();
        let anchor = groups[0].3;
        let detail: Vec<String> = groups
            .iter()
            .map(|(breakdown, labels, _, _)| format!("{}: {breakdown}", labels.join(", ")))
            .collect();
        chips.push(ExceptionChip {
            kind: ExceptionKind::NotAttempted,
            tool: None,
            object: None,
            count: Some(n_tools),
            text: format!("Not every tool ran every object ({n_tools} tools)"),
            detail,
            anchor: anchor.to_string(),
        });
    }

    // find_orb arcs under its observation-coverage floor.
    for panel in od.panels.iter().filter(|p| p.tool_slug == "findorb") {
        let n = panel
            .optical
            .values()
            .chain(panel.radar.values())
            .filter(|c| c.under_coverage_floor)
            .count();
        if n > 0 {
            chips.push(ExceptionChip {
                kind: ExceptionKind::FindorbCoverageFloor,
                tool: Some(panel.tool_label.to_string()),
                object: None,
                count: Some(n),
                text: format!(
                    "{}: {} under coverage floor",
                    panel.tool_label,
                    plural(n, "arc", "arcs")
                ),
                detail: Vec::new(),
                anchor: "s08b".to_string(),
            });
        }
    }

    // Fits that used fewer than three observations determine no orbit: the answer depends on
    // the run. Read off the observations each fit recorded, for every tool, never off a name.
    {
        let mut by_object: BTreeMap<&str, BTreeMap<u32, BTreeSet<&str>>> = BTreeMap::new();
        for panel in od.panels.iter() {
            for (obj, c) in panel.optical.iter().chain(panel.radar.iter()) {
                if let Some(n) = c.n_obs.filter(|n| *n < MIN_OBS_FOR_A_REPEATABLE_FIT)
                    && c.has_fit_row()
                {
                    by_object
                        .entry(obj)
                        .or_default()
                        .entry(n)
                        .or_default()
                        .insert(panel.tool_label);
                }
            }
        }
        if !by_object.is_empty() {
            let counts: BTreeSet<u32> =
                by_object.values().flat_map(|m| m.keys().copied()).collect();
            let what = match counts.iter().collect::<Vec<_>>().as_slice() {
                [n] => format!("{n}-observation fits"),
                _ => format!("fits of fewer than {MIN_OBS_FOR_A_REPEATABLE_FIT} observations"),
            };
            let objects: Vec<&str> = by_object.keys().copied().collect();
            chips.push(ExceptionChip {
                kind: ExceptionKind::FewObservationFit,
                tool: None,
                object: None,
                count: Some(objects.len()),
                text: format!("{what} vary run to run ({})", objects.join(", ")),
                detail: by_object
                    .iter()
                    .map(|(o, m)| {
                        let tools: Vec<&str> = m.values().flatten().copied().collect();
                        format!("{o}: {}", tools.join(", "))
                    })
                    .collect(),
                anchor: "s08b".to_string(),
            });
        }
    }

    // layup fits that did not converge, named by layup's own flag.
    for panel in od.panels.iter().filter(|p| p.tool_slug == "layup") {
        let failed: Vec<&OdArcCell> = panel
            .optical
            .values()
            .chain(panel.radar.values())
            .filter(|c| c.converged == Some(false))
            .collect();
        if failed.is_empty() {
            continue;
        }
        // Named by layup's own flag; an arc with no flag is named by the reason layup gave
        // (its error), whole.
        let mut by_flag: BTreeMap<&str, usize> = BTreeMap::new();
        for c in &failed {
            *by_flag
                .entry(
                    c.flag
                        .as_deref()
                        .or(c.reason.as_deref())
                        .unwrap_or("no flag or error recorded"),
                )
                .or_default() += 1;
        }
        chips.push(ExceptionChip {
            kind: ExceptionKind::LayupNotConverged,
            tool: Some(panel.tool_label.to_string()),
            object: None,
            count: Some(failed.len()),
            text: format!(
                "{}: {} did not converge",
                panel.tool_label,
                plural(failed.len(), "arc", "arcs")
            ),
            // layup's own flags, one line each, revealed in place.
            detail: by_flag.iter().map(|(f, n)| format!("{f} {n}")).collect(),
            anchor: "s08b".to_string(),
        });
    }

    // An external tool's radar fit that did not converge, by object.
    for panel in od.panels.iter().filter(|p| p.tool_slug != "empyrean") {
        let mut objs: Vec<&str> = panel
            .radar
            .iter()
            .filter(|(_, c)| c.converged == Some(false))
            .map(|(o, _)| *o)
            .collect();
        objs.sort_unstable();
        for o in objs {
            chips.push(ExceptionChip {
                kind: ExceptionKind::ExternalRadarNotConverged,
                tool: Some(panel.tool_label.to_string()),
                object: Some(o.to_string()),
                count: None,
                // "no fit", not "did not converge": the arc may have crashed or raised; the
                // OD card's reason list names which (owner, 2026-12-20).
                text: format!("{}: {o} optical+radar arc, no fit", panel.tool_label),
                detail: Vec::new(),
                anchor: "s08b".to_string(),
            });
        }
    }
    chips.extend(not_compared_chip(cards));
    chips.extend(no_reference_chip(facts.no_reference));
    chips.extend(engine_refused_chip(facts.engine_refused));
    chips
}

/// Tools that ran but are left out of a card's comparison, one line per tool and reason, the
/// cards it covers named on the line. The cards themselves print nothing of it.
fn not_compared_chip(cards: &Cards) -> Option<ExceptionChip> {
    let list: [(&str, &super::cards::LflCard); 6] = [
        ("propagation", &cards.propagation),
        ("ephemeris", &cards.ephemeris),
        ("orbit determination", &cards.orbit_determination.accuracy),
        ("propagation timing", &cards.propagation_timing),
        ("ephemeris timing", &cards.ephemeris_timing),
        (
            "orbit determination timing",
            &cards.orbit_determination_timing,
        ),
    ];
    // (tool, why) -> the cards, in card order; the anchor of the first.
    let mut lines: Vec<(String, String, Vec<&str>)> = Vec::new();
    let mut tools: BTreeSet<&str> = BTreeSet::new();
    let mut anchor: Option<&str> = None;
    for (name, card) in list {
        for (tool, why) in &card.not_compared {
            tools.insert(tool);
            anchor.get_or_insert(card.anchor.as_str());
            match lines.iter_mut().find(|(t, w, _)| t == tool && w == why) {
                Some((_, _, names)) => names.push(name),
                None => lines.push((tool.clone(), why.clone(), vec![name])),
            }
        }
    }
    let anchor = anchor?;
    Some(ExceptionChip {
        kind: ExceptionKind::NotCompared,
        tool: None,
        object: None,
        count: Some(tools.len()),
        text: format!(
            "{} not compared on a card",
            plural(tools.len(), "tool", "tools")
        ),
        detail: lines
            .iter()
            .map(|(tool, why, names)| {
                let (last, rest) = names.split_last().expect("a line names a card");
                let cards = if rest.is_empty() {
                    (*last).to_string()
                } else {
                    format!("{} and {last}", rest.join(", "))
                };
                format!("{tool}, {cards}: {why}")
            })
            .collect(),
        anchor: anchor.to_string(),
    })
}

/// The rows JPL Horizons has no ephemeris for, counted once over the run: run by no tool.
fn no_reference_chip(rows: &[crate::schema::NoReferenceRow]) -> Option<ExceptionChip> {
    let by_object = super::cards::no_reference_by_object(rows);
    if by_object.is_empty() {
        return None;
    }
    let n: usize = by_object.iter().map(|(_, n, _)| n).sum();
    let line = |object: &str, n: usize, dates: &[String]| {
        format!(
            "{object}: {} no JPL reference (before {})",
            if n == 1 {
                "1 row has".to_string()
            } else {
                format!("{n} rows have")
            },
            dates.join(", ")
        )
    };
    let (text, detail) = match by_object.as_slice() {
        [(o, n, dates)] => (
            format!("{}, run by no tool", line(o, *n, dates)),
            Vec::new(),
        ),
        _ => (
            format!(
                "{n} rows on {} have no JPL reference, run by no tool",
                plural(by_object.len(), "object", "objects")
            ),
            by_object
                .iter()
                .map(|(o, n, dates)| line(o, *n, dates))
                .collect(),
        ),
    };
    Some(ExceptionChip {
        kind: ExceptionKind::NoJplReference,
        tool: None,
        object: None,
        count: Some(n),
        text,
        detail,
        anchor: "s06".to_string(),
    })
}

/// The rows empyrean's engine refused, over the run, every test type and method. One line per
/// object; the chip links to the one Details block of the engine's own messages.
fn engine_refused_chip(rows: &[crate::schema::RefusedRow]) -> Option<ExceptionChip> {
    if rows.is_empty() {
        return None;
    }
    Some(ExceptionChip {
        kind: ExceptionKind::EmpyreanRefused,
        tool: Some("empyrean".to_string()),
        object: None,
        count: Some(rows.len()),
        text: {
            // "1210 ephemeris rows refused" when every refused row is an ephemeris row.
            let kind = rows
                .iter()
                .map(|r| r.test_type.as_str())
                .collect::<BTreeSet<_>>();
            let what = match kind.iter().collect::<Vec<_>>().as_slice() {
                [t] => format!("{} ", t.replace('_', " ")),
                _ => String::new(),
            };
            format!(
                "{} {what}{} refused",
                rows.len(),
                if rows.len() == 1 { "row" } else { "rows" }
            )
        },
        detail: super::cards::engine_refused_by_object(rows)
            .into_iter()
            .map(|(object, by_type)| {
                let parts: Vec<String> = by_type
                    .iter()
                    .map(|(t, n)| {
                        format!(
                            "{n} {} {}",
                            t.replace('_', " "),
                            if *n == 1 { "row" } else { "rows" }
                        )
                    })
                    .collect();
                format!("{object}: {}", parts.join(", "))
            })
            .collect(),
        anchor: super::cards::REFUSED_ANCHOR.to_string(),
    })
}

/// A fit that used fewer observations than this does not determine the orbit (six elements
/// from fewer than three observations): the answer is not repeatable from run to run.
pub const MIN_OBS_FOR_A_REPEATABLE_FIT: u32 = 3;

/// A tool's recorded version, as the cite block states it: the version string a
/// runner recorded, less the tool's own name where the runner prefixed it
/// (`find_orb 1de55cc`) and less a trailing parenthetical (`4.5.7 (DE440+...)`),
/// which the tool's section keeps on hover.
fn cite_version(spec: &crate::tool_registry::ToolSpec, recorded: &str) -> String {
    let mut v = recorded.trim();
    if let Some(i) = v.find(" (") {
        v = v[..i].trim_end();
    }
    for name in [spec.slug, spec.label] {
        if let Some(rest) = v.strip_prefix(name)
            && rest.starts_with(char::is_whitespace)
        {
            v = rest.trim_start();
        }
    }
    v.to_string()
}

/// The cite block: the archive link (when the run is published), the engine
/// versions the run summary states and every tool version the run recorded.
fn cite_block(results: &[ValidationResult], archive_timestamp: Option<&str>) -> CiteBlock {
    let engine = vec![
        VersionLine {
            name: "empyrean".to_string(),
            version: EMPYREAN_VERSION.to_string(),
        },
        VersionLine {
            name: "empyrean-core".to_string(),
            version: VERSION_EMPYREAN_CORE.to_string(),
        },
        VersionLine {
            name: "hyperjet".to_string(),
            version: VERSION_HYPERJET.to_string(),
        },
    ];
    let mut tools: Vec<VersionLine> = Vec::new();
    for spec in crate::tool_registry::externals() {
        let version = if spec.slug == "assist" {
            assist_version(results)
        } else {
            recorded_tool_version(results, spec.slug)
        };
        if let Some(version) = version {
            tools.push(VersionLine {
                name: spec.label.to_string(),
                version: cite_version(spec, &version),
            });
        }
    }
    let url = archive_timestamp.map(archive_url);
    let mut text = match (&url, archive_timestamp) {
        (Some(u), Some(ts)) => format!("empyrean validation report, run {ts}. {u}"),
        _ => "empyrean validation report, an unpublished render (no archive link).".to_string(),
    };
    let join = |v: &[VersionLine]| {
        v.iter()
            .map(|l| format!("{} {}", l.name, l.version))
            .collect::<Vec<_>>()
            .join(", ")
    };
    text.push_str(&format!("\nEngine: {}.", join(&engine)));
    if !tools.is_empty() {
        text.push_str(&format!(
            "\nTools: {}. Reference: JPL Horizons and SBDB.",
            join(&tools)
        ));
    } else {
        text.push_str("\nReference: JPL Horizons and SBDB.");
    }
    CiteBlock {
        archive_url: url,
        engine,
        tools,
        text,
    }
}

/// Compute the whole summary layer's data from the run's rows.
pub fn build_summary(
    results: &[ValidationResult],
    orbit_comparisons: &[crate::schema::OrbitComparison],
    archive_timestamp: Option<&str>,
    facts: &RunFacts<'_>,
) -> SummaryData {
    let od = od_panel_set(results, orbit_comparisons);
    let tool_cards = super::cards::build_cards(results, &od);
    let cards = Cards {
        propagation: tool_cards.propagation,
        ephemeris: tool_cards.ephemeris,
        orbit_determination: tool_cards.orbit_determination,
        propagation_timing: tool_cards.propagation_timing,
        ephemeris_timing: tool_cards.ephemeris_timing,
        orbit_determination_timing: tool_cards.orbit_determination_timing,
        channel_fidelity: fidelity_card(results),
        uncertainty: uncertainty_card(results, orbit_comparisons),
    };
    let (dt_min, dt_max) = facts
        .dt_values
        .iter()
        .fold((i64::MAX, i64::MIN), |(lo, hi), &d| (lo.min(d), hi.max(d)));
    let (dt_min, dt_max) = if facts.dt_values.is_empty() {
        (0, 0)
    } else {
        (dt_min, dt_max)
    };
    let exceptions = known_exceptions(results, &od, &cards, facts);
    SummaryData {
        schema: SUMMARY_SCHEMA,
        run: RunInfo {
            correction_date: facts.correction_date.map(str::to_string),
            errata: facts.errata.map(str::to_string),
            product: "empyrean validation report".to_string(),
            empyrean_version: EMPYREAN_VERSION.to_string(),
            run_id: archive_timestamp.map(str::to_string),
            run_date: facts.run_date.to_string(),
            epoch_mjd_tdb: facts.epoch_mjd_tdb,
            n_objects: facts.n_objects,
            n_populations: facts.n_populations,
            n_horizons: facts.dt_values.len(),
            horizon_min_years: dt_min as f64 / 365.25,
            horizon_max_years: dt_max as f64 / 365.25,
            catalog: catalog_checks(results),
        },
        cards,
        exceptions,
        cite: cite_block(results, archive_timestamp),
    }
}

// ───────────────────────── rendering ─────────────────────────

/// The summary layer's style. It reads the page's own tokens, so both themes
/// follow the theme toggle; no text is under 11 px; numbers are JetBrains Mono,
/// labels DM Sans, titles Syne.
pub const SUMMARY_CSS: &str = r#"
  /* ═══════ Summary layer (masthead, cards, exceptions, cite) ═══════ */
  .vr-wrap { max-width: 1240px; margin: 0 auto; padding: 0 32px; }
  .vr-mast { display: flex; align-items: center; gap: 20px; min-height: 56px; border-bottom: 1px solid var(--ed-border); }
  .vr-mast h1 { font-family: var(--ed-font-display); font-weight: 700; font-size: 18px; line-height: 1; letter-spacing: -0.01em; margin: 0; }
  .vr-mast h1 span { color: var(--ed-text-muted); font-weight: 600; }
  .vr-mast .vr-ver { font-family: var(--ed-font-mono); font-size: 12px; color: var(--ed-text-muted); }
  .vr-mast nav { margin-left: auto; display: flex; gap: 18px; align-items: center; font-family: var(--ed-font-body); font-size: 13px; font-weight: 400; }
  .vr-mast a, .vr-card a, .vr-exc a, .vr-cite a { color: var(--ed-accent); text-decoration: none; }
  .vr-mast a:hover, .vr-card a:hover, .vr-exc a:hover { text-decoration: underline; }
  .vr-btn { border: 1px solid var(--ed-input-border); background: transparent; color: var(--ed-text-secondary); border-radius: 6px; padding: 5px 10px; font-family: var(--ed-font-body); font-size: 12px; cursor: pointer; }
  .vr-btn:hover { border-color: var(--ed-accent); color: var(--ed-accent); }
  .vr-lede { display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap; margin: 20px 0 14px; }
  .vr-lede h2 { font-family: var(--ed-font-display); font-weight: 700; font-size: 26px; line-height: 1.1; letter-spacing: -0.015em; margin: 0; }
  .vr-scope { font-family: var(--ed-font-mono); font-size: 12px; color: var(--ed-text-muted); }
  .vr-scope b { color: var(--ed-text-secondary); font-weight: 500; }
  .vr-cards { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
  .vr-card { background: var(--ed-surface); border: 1px solid var(--ed-border-subtle); border-radius: 8px; padding: 16px; display: flex; flex-direction: column; min-width: 0; }
  .vr-card header { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 10px; }
  .vr-card h3 { font-family: var(--ed-font-display); font-weight: 600; font-size: 15px; line-height: 1.2; margin: 0; }
  .vr-card .vr-q { font-family: var(--ed-font-body); font-size: 12px; color: var(--ed-text-muted); text-align: right; }
  .vr-strip { font-family: var(--ed-font-body); font-size: 12px; }
  .vr-row { display: grid; grid-template-columns: 100px minmax(0, 1fr) 150px; grid-template-areas: "t k v"; align-items: center; column-gap: 10px; margin-bottom: 5px; }
  .vr-row .vr-t { grid-area: t; }
  .vr-row .vr-v { grid-area: v; }
  .vr-row .vr-track, .vr-row .vr-bar, .vr-row .vr-barwrap { grid-area: k; }
  .vr-strip .vr-t { color: var(--ed-text-secondary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .vr-strip .vr-t.me { color: var(--ed-text-primary); font-weight: 600; }
  .vr-strip .vr-v { font-family: var(--ed-font-mono); font-variant-numeric: tabular-nums; font-size: 12px; text-align: right; white-space: nowrap; color: var(--ed-text-secondary); }
  .vr-strip .vr-v b { color: var(--ed-text-primary); font-weight: 600; }
  .vr-strip .vr-v.na { color: var(--ed-text-muted); font-family: var(--ed-font-body); }
  .vr-track { position: relative; height: 14px; }
  .vr-track::before { content: ""; position: absolute; left: 0; right: 0; top: 50%; border-top: 1px solid var(--ed-chart-grid); }
  .vr-track .rng { position: absolute; top: 6px; height: 2px; background: var(--ed-text-muted); border-radius: 1px; }
  .vr-track .dot { position: absolute; top: 3px; width: 8px; height: 8px; border-radius: 50%; margin-left: -4px; background: var(--ed-text-muted); box-shadow: 0 0 0 2px var(--ed-surface); }
  .vr-track .tick { position: absolute; top: 2px; height: 10px; width: 2px; margin-left: -1px; background: var(--ed-text-muted); }
  .vr-track .flr { position: absolute; top: 0; bottom: 0; border-left: 1px dashed var(--ed-text-secondary); }
  .vr-track.me .rng, .vr-track.me .dot, .vr-track.me .tick { background: var(--ed-accent); }
  .vr-axis { display: block; margin: 0 160px 0 110px; position: relative; height: 14px; font-family: var(--ed-font-mono); font-size: 11px; color: var(--ed-text-muted); }
  .vr-axis span { position: absolute; top: 1px; white-space: nowrap; }
  .vr-axis span.lo { left: 0; }
  .vr-axis span.hi { right: 0; }
  .vr-axis.fl2 { height: 28px; }
  .vr-scale { display: none; font-family: var(--ed-font-mono); font-size: 11px; color: var(--ed-text-muted); }
  .vr-axis span.fl { top: 15px; transform: translateX(-50%); }
  .vr-card footer { margin-top: auto; padding-top: 10px; display: flex; justify-content: space-between; align-items: baseline; gap: 8px; font-family: var(--ed-font-body); font-size: 12px; color: var(--ed-text-muted); }
  .vr-key { display: inline-flex; gap: 10px; align-items: center; flex-wrap: wrap; font-size: 12px; color: var(--ed-text-muted); }
  .vr-key i { display: inline-block; vertical-align: middle; margin-right: 4px; }
  .vr-key .kd { width: 8px; height: 8px; border-radius: 50%; background: var(--ed-text-muted); }
  .vr-key .kt { width: 2px; height: 10px; background: var(--ed-text-muted); }
  .vr-key .kb { width: 14px; height: 6px; border-radius: 2px; background: var(--ed-text-muted); }
  .vr-key .kn { width: 14px; height: 6px; border-radius: 2px; background: var(--ed-border); }
  .vr-key .kh { width: 14px; height: 6px; border-radius: 2px; background: var(--ed-hatch); border: 1px solid var(--ed-border); }
  .vr-key .ke { width: 2px; height: 12px; background: var(--ed-text-primary); }
  .vr-key .kf { width: 0; height: 10px; border-left: 1px dashed var(--ed-text-secondary); }
  .vr-bar { position: relative; height: 10px; background: var(--ed-surface-raised); border-radius: 3px; overflow: hidden; display: flex; }
  .vr-bar i { display: block; height: 100%; }
  .vr-bar i.fit { background: var(--ed-text-muted); }
  .vr-bar i.nc { background: var(--ed-text-secondary); opacity: 0.55; }
  .vr-bar i.na { background: var(--ed-hatch); }
  .vr-bar.me i.fit { background: var(--ed-accent); }
  .vr-exp { position: absolute; top: -3px; bottom: -3px; width: 2px; background: var(--ed-text-primary); }
  .vr-barwrap { position: relative; }
  .vr-fid { width: 100%; border-collapse: separate; border-spacing: 2px; font-size: 12px; }
  .vr-fid th { font-family: var(--ed-font-body); font-weight: 500; font-size: 11px; color: var(--ed-text-muted); text-align: center; padding: 0 0 2px; text-transform: none; letter-spacing: 0; }
  .vr-fid th:first-child, .vr-fid td:first-child { text-align: left; width: 60px; }
  .vr-fid td.n { font-family: var(--ed-font-body); font-size: 12px; color: var(--ed-text-secondary); padding: 3px 0; }
  .vr-fid td.c { font-family: var(--ed-font-mono); font-size: 12px; text-align: center; padding: 3px 4px; border-radius: 3px; background: var(--ed-surface-raised); color: var(--ed-text-secondary); }
  .vr-fid td.c.nr { background: var(--ed-hatch); }
  .vr-exc { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 12px 0 0; font-family: var(--ed-font-body); font-size: 12px; }
  .vr-exc .lab { font-size: 11px; font-weight: 500; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ed-text-muted); margin-right: 4px; }
  .vr-chip { border: 1px solid var(--ed-border); border-radius: 999px; padding: 2px 9px; line-height: 1.35; color: var(--ed-text-secondary); background: transparent; }
  .vr-chip:hover { border-color: var(--ed-accent); }
  .vr-chip a { color: inherit; }
  .vr-fold { padding: 0; }
  .vr-fold summary { cursor: pointer; padding: 2px 9px; list-style: none; }
  .vr-fold summary::-webkit-details-marker { display: none; }
  .vr-fold summary::after { content: " +"; color: var(--ed-text-muted); }
  .vr-fold[open] { flex-basis: 100%; border-radius: 8px; }
  .vr-fold[open] summary::after { content: " \2212"; }
  .vr-fold .vr-detail { display: flex; flex-direction: column; gap: 2px; padding: 2px 9px 8px; }
  .vr-fold .vr-line { color: var(--ed-text-secondary); }
  .vr-chip .nm { font-weight: 600; color: var(--ed-text-primary); }
  .vr-foot { padding: 0 60px 24px; }
  .vr-cite a, .vr-cite pre { overflow-wrap: anywhere; word-break: break-word; }
  .vr-cite { margin: 22px 0 8px; padding: 14px 16px; border: 1px solid var(--ed-border-subtle); border-radius: 8px; background: var(--ed-surface); }
  .vr-cite h3 { font-family: var(--ed-font-display); font-weight: 600; font-size: 15px; margin: 0 0 8px; }
  .vr-cite pre { margin: 0 0 10px; white-space: pre-wrap; word-break: break-word; font-family: var(--ed-font-mono); font-size: 12px; line-height: 1.5; color: var(--ed-text-secondary); }
  .vr-layer { padding-bottom: 8px; }
  @media (max-width: 1100px) { .vr-cards { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 700px) {
    .vr-wrap { padding: 0 16px; }
    .vr-foot { padding: 0 16px 24px; }
    .vr-mast { gap: 10px; min-height: 48px; flex-wrap: wrap; padding-top: 8px; padding-bottom: 8px; }
    .vr-mast h1 { font-size: 15px; }
    .vr-mast .vr-ver { display: block; width: 100%; }
    .vr-mast nav { gap: 12px; flex-wrap: wrap; margin-left: 0; width: 100%; }
    .vr-lede h2 { font-size: 21px; }
    .vr-cards { grid-template-columns: minmax(0, 1fr); }
    /* One tool per two lines: the name and its numbers, then its strip across the card. */
    .vr-row { grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: "t v" "k k"; row-gap: 2px; margin-bottom: 7px; }
    .vr-axis { display: none; }
    .vr-scale { display: block; }
  }
"#;

/// A value in the plain text of a tool name: escaped for an HTML text node.
fn esc(s: &str) -> String {
    attr_escape(s)
}

/// The channel-fidelity card's HTML.
fn fidelity_card_html(card: &FidelityCard) -> String {
    let mut h = format!(
        "<article class=\"vr-card\" data-card=\"{}\"><header><h3>Channel fidelity</h3></header><table class=\"vr-fid\"><thead><tr><th></th>",
        esc(&card.anchor),
    );
    for a in &card.axes {
        h.push_str(&format!("<th>{}</th>", esc(a)));
    }
    h.push_str("</tr></thead><tbody>");
    for ch in &card.channels {
        h.push_str(&format!("<tr><td class=\"n\">{}</td>", esc(&ch.channel)));
        for cell in &ch.cells {
            match cell {
                None if !ch.present => {
                    h.push_str("<td class=\"c nr\" title=\"channel absent from this run\"></td>")
                }
                None => h.push_str("<td class=\"c\" title=\"no compared rows\">n/a</td>"),
                Some(c) => {
                    let (class, text) = match c.state.as_str() {
                        "EXACT" => ("st-exact", "exact".to_string()),
                        "ULP" => ("st-ulp", "≤ ULP".to_string()),
                        "TOL" => ("st-tol", c.max_text.clone()),
                        _ => ("st-diff", c.max_text.clone()),
                    };
                    h.push_str(&format!(
                        "<td class=\"c {class}\" title=\"{} of {} rows ≤ ULP, max {}\">{}</td>",
                        c.n_within_ulp,
                        c.n_compared,
                        esc(&c.max_text),
                        esc(&text)
                    ));
                }
            }
        }
        h.push_str("</tr>");
    }
    h.push_str("</tbody></table>");
    h.push_str(&format!(
        "<footer><a href=\"#{}\">Details</a></footer></article>",
        esc(&card.anchor)
    ));
    h
}

/// The uncertainty card's HTML.
fn uncertainty_card_html(card: &UncertaintyCard) -> String {
    let mut h = format!(
        "<article class=\"vr-card\" data-card=\"{}\"><header><h3>Uncertainty</h3></header><div class=\"vr-strip\">",
        esc(&card.anchor),
    );
    if card.n_objects == 0 {
        // No catalog-epoch comparison was computed: say so, never print 0% bars.
        h.push_str("<p class=\"vq-null\">not run</p></div><footer><a href=\"#");
        h.push_str(&esc(&card.anchor));
        h.push_str("\">Details</a></footer></article>");
        return h;
    }
    for (label, f) in [
        ("within 1σ", &card.within_1),
        ("within 99.73%", &card.within_bound),
    ] {
        let obs = f.percent.unwrap_or(0.0);
        h.push_str(&format!(
            "<div class=\"vr-row\"><span class=\"vr-t me\">{label}</span><span class=\"vr-barwrap\"><span class=\"vr-bar me\"><i class=\"fit\" style=\"width:{obs:.2}%\"></i></span><span class=\"vr-exp\" style=\"left:{:.2}%\"></span></span><span class=\"vr-v\"><b>{}</b> · {}</span></div>",
            f.expected_percent,
            esc(&f.percent_text),
            esc(&f.expected_text)
        ));
    }
    h.push_str(&format!(
        "<div class=\"vr-row\"><span class=\"vr-t me\">median σ_eq</span><span class=\"vr-track me\"></span><span class=\"vr-v\"><b>{}</b> · {}</span></div>",
        esc(&card.median.observed_text),
        esc(&card.median.expected_text)
    ));
    h.push_str(&format!(
        "</div><footer><span class=\"vr-key\"><span><i class=\"kb\"></i>observed</span><span><i class=\"ke\"></i>expected</span><span>n = {}</span></span><a href=\"#{}\">Details</a></footer></article>",
        card.n_objects,
        esc(&card.anchor)
    ));
    h
}

/// A calendar-free label for a horizon in years: `−15 y`, `+15 y`.
fn years_label(y: f64) -> String {
    let r = y.round() as i64;
    if r < 0 {
        format!("\u{2212}{} y", -r)
    } else {
        format!("+{r} y")
    }
}

/// The masthead: one row with the product name, the version, the run id and the
/// links.
pub fn masthead_html(data: &SummaryData, dataset_href: &str) -> String {
    let run = match &data.run.run_id {
        Some(id) => format!("run {}", esc(id)),
        None => "unpublished render".to_string(),
    };
    format!(
        "<div class=\"masthead\"><div class=\"vr-wrap vr-mast\">\
<h1>empyrean <span>validation report</span></h1>\
<span class=\"vr-ver\">{} · {run}</span>\
<nav><a href=\"#vr-cite\">Cite this run</a><a href=\"{}\" download>Dataset</a><a href=\"#appendix\">Runners</a>\
<button id=\"theme-toggle\" class=\"vr-btn\" title=\"Toggle light or dark theme\" aria-label=\"Toggle light or dark theme\">Theme</button></nav>\
</div></div>",
        esc(&data.run.empyrean_version),
        esc(dataset_href)
    )
}

/// What a correction changed, a phrase each, behind the correction's disclosure.
const CORRECTION_CHANGES: [&str; 6] = [
    "one starting state and force model per object for every tool",
    "every comparison on the objects and horizons both tools ran",
    "kete's and jorbit's accuracy added",
    "fitted orbits compared at JPL's covariance epoch",
    "one adam-core, the Rust API",
    "three significant figures, with units",
];

/// The correction line of a corrected report, in the report's voice, with what
/// changed behind one disclosure.
fn correction_html(date: &str, errata: Option<&str>) -> String {
    let items: String = CORRECTION_CHANGES
        .iter()
        .map(|c| format!("<li>{}</li>", esc(c)))
        .collect();
    // The owner's errata, as typed: one paragraph per line, escaped.
    let errata_html: String = errata
        .map(|t| {
            let paras: String = t
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| format!("<p>{}</p>", esc(l)))
                .collect();
            format!("<div class=\"vr-errata\"><b>Errata</b>{paras}</div>")
        })
        .unwrap_or_default();
    format!(
        "{errata_html}<details class=\"vr-correction\"><summary>Corrected {}<i class=\"pm\"></i></summary><ul>{items}</ul></details>",
        esc(date)
    )
}

/// The per-object catalog epoch and zero-propagation check, behind one disclosure in empyrean's
/// section at the end of the report.
pub fn catalog_html(catalog: &[CatalogCheck]) -> String {
    if catalog.is_empty() {
        return String::new();
    }
    let rows: String = catalog
        .iter()
        .map(|c| {
            format!(
                "<tr><td>{}</td><td>{:.1}</td><td>{}</td><td>{}</td></tr>",
                esc(&c.object),
                c.epoch_mjd_tdb,
                Unit::Km.fmt(c.offset_km),
                Unit::Ms.fmt(c.offset_seconds * 1000.0)
            )
        })
        .collect();
    format!(
        "<details class=\"vr-catalog\"><summary>epoch per object<i class=\"pm\"></i></summary><table class=\"agrid list\" data-grid=\"list\"><thead><tr><th>object</th><th>epoch (MJD TDB)</th><th title=\"catalog state against Horizons at the epoch\">offset from Horizons</th><th title=\"the offset as time along the orbit\">as time</th></tr></thead><tbody>{rows}</tbody></table></details>"
    )
}

/// The exception kinds the summary names: empyrean's own gaps, which no card mark shows. A fit
/// that ran although it was excused is no gap: `ci-check` and the summary's data name it.
const STRIP_KINDS: [ExceptionKind; 3] = [
    ExceptionKind::FloorExcused,
    ExceptionKind::FloorWrongEngine,
    ExceptionKind::EmpyreanRefused,
];

/// The summary layer's body: the lede, the six cards, the exceptions strip and the
/// cite block, then the data the cards were rendered from.
pub fn layer_html(data: &SummaryData, fit: Option<&super::fit_page::FitPage>) -> String {
    let run = &data.run;
    let mut h = String::new();
    h.push_str("<section class=\"vr-layer\" id=\"vr-summary\"><div class=\"vr-wrap\">");
    if let Some(date) = &run.correction_date {
        h.push_str(&correction_html(date, run.errata.as_deref()));
    }
    h.push_str(&format!(
        "<div class=\"vr-lede\"><h2>How empyrean compares</h2><span class=\"vr-scope\"><b>{}</b> objects · <b>{}</b> populations · <b>{}</b> horizons, {} to {}</span></div>",
        run.n_objects,
        run.n_populations,
        run.n_horizons,
        years_label(run.horizon_min_years),
        years_label(run.horizon_max_years)
    ));
    let c = &data.cards;
    match fit {
        // Three rows of three: propagation, ephemeris, channel fidelity; the RMS residual on the
        // fit data and on the unseen data, and the stated uncertainty; the three timings. The
        // orbit-determination card is not here: its tables are in section 1.3.
        Some(fp) => {
            h.push_str(&super::cards::shared_key_html_with(
                &super::fit_page::key_bar_html(),
            ));
            h.push_str("<div class=\"vr-cards g9\">");
            h.push_str(&super::cards::lfl_card_html(&c.propagation));
            h.push_str(&super::cards::lfl_card_html(&c.ephemeris));
            h.push_str(&fidelity_card_html(&c.channel_fidelity));
            h.push_str(&fp.rms_cards[0]);
            h.push_str(&fp.rms_cards[1]);
            match &fp.coverage_card {
                Some(card) => h.push_str(card),
                None => h.push_str(&uncertainty_card_html(&c.uncertainty)),
            }
            h.push_str(&super::cards::lfl_card_html(&c.propagation_timing));
            h.push_str(&super::cards::lfl_card_html(&c.ephemeris_timing));
            h.push_str(&super::cards::lfl_card_html(&c.orbit_determination_timing));
            h.push_str("</div>");
        }
        None => {
            h.push_str(&super::cards::shared_key_html());
            h.push_str("<div class=\"vr-cards g6\">");
            h.push_str(&super::cards::lfl_card_html(&c.propagation));
            h.push_str(&super::cards::lfl_card_html(&c.ephemeris));
            h.push_str(&super::cards::od_card_html(&c.orbit_determination));
            h.push_str(&super::cards::lfl_card_html(&c.propagation_timing));
            h.push_str(&super::cards::lfl_card_html(&c.ephemeris_timing));
            h.push_str(&super::cards::lfl_card_html(&c.orbit_determination_timing));
            h.push_str("</div><div class=\"vr-cards g2\">");
            h.push_str(&fidelity_card_html(&c.channel_fidelity).replacen(
                "<article class=\"vr-card\"",
                "<article class=\"vr-card w2\"",
                1,
            ));
            h.push_str(&uncertainty_card_html(&c.uncertainty));
            h.push_str("</div>");
        }
    }

    // The strip names only empyrean's own gaps no card mark shows; every other chip's fact is
    // on a card row or in the section below (CONTRACT.md rule 5), and stays in the data.
    let strip: Vec<&ExceptionChip> = data
        .exceptions
        .iter()
        .filter(|c| STRIP_KINDS.contains(&c.kind))
        .collect();
    if !strip.is_empty() {
        h.push_str("<div class=\"vr-exc\" id=\"vr-exceptions\"><span class=\"lab\">Known exceptions</span><span class=\"vr-xl\"><b>empyrean</b></span>");
        for c in strip {
            let kind = serde_json::to_value(c.kind)
                .ok()
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_default();
            h.push_str(&format!(
                "<span class=\"vr-xl\" data-kind=\"{kind}\"><a href=\"#{}\">{}</a></span>",
                esc(&c.anchor),
                esc(&c.text)
            ));
        }
        h.push_str("</div>");
    }

    h.push_str("</div></section>");

    // The data the cards were rendered from, once. A `</` inside a string cannot
    // end the script element.
    let json = serde_json::to_string(data).unwrap_or_else(|_| "null".to_string());
    h.push_str(&format!(
        "<script id=\"summary-data\" type=\"application/json\">{}</script>",
        json.replace("</", "<\\/")
    ));
    h
}

/// The cite block, at the foot of the page (the masthead's "Cite this run" link
/// jumps to it): the citation text, the permanent archive link when the run is
/// published and a copy button.
pub fn cite_html(data: &SummaryData) -> String {
    let mut h = String::new();
    h.push_str("<div class=\"vr-foot\">");
    h.push_str("<div class=\"vr-cite\" id=\"vr-cite\"><h3>Cite this run</h3>");
    match &data.cite.archive_url {
        Some(u) => h.push_str(&format!(
            "<pre id=\"vr-cite-text\">{}</pre><p class=\"vr-q\" style=\"text-align:left;margin:0 0 10px\"><a href=\"{}\">{}</a></p>",
            esc(&data.cite.text),
            esc(u),
            esc(u)
        )),
        None => h.push_str(&format!(
            "<pre id=\"vr-cite-text\">{}</pre>",
            esc(&data.cite.text)
        )),
    }
    h.push_str(
        "<button class=\"vr-btn\" id=\"vr-cite-copy\" type=\"button\">Copy citation</button></div></div>",
    );
    h.push_str(COPY_SCRIPT);
    h
}

/// The cite block's copy button: its own small script, so it works whatever the
/// page's main script does.
const COPY_SCRIPT: &str = r#"<script>
(function () {
  var b = document.getElementById('vr-cite-copy');
  var t = document.getElementById('vr-cite-text');
  if (!b || !t) return;
  b.addEventListener('click', function () {
    var text = t.textContent || '';
    var done = function () { b.textContent = 'Copied'; setTimeout(function () { b.textContent = 'Copy citation'; }, 1600); };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done, function () { b.textContent = 'Copy failed'; });
    } else {
      var ta = document.createElement('textarea'); ta.value = text; document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); done(); } catch (e) { b.textContent = 'Copy failed'; }
      document.body.removeChild(ta);
    }
  });
})();
</script>"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{OrbitComparison, ValidationResult};

    const OBJECTS: [(&str, &str); 4] = [
        ("Apophis", "NEO"),
        ("Bennu", "NEO"),
        ("Eros", "NEO"),
        ("Vesta", "MainBelt"),
    ];
    const DTS: [f64; 4] = [-365.0, 0.0, 365.0, 3650.0];

    fn base(obj: &str, pop: &str, ch: &str, tt: &str, dt: f64) -> ValidationResult {
        let mut r = ValidationResult::empty();
        r.object = obj.to_string();
        r.population = pop.to_string();
        r.channel = ch.to_string();
        r.test_type = tt.to_string();
        r.dt_days = dt;
        r.epoch_mjd_tdb = 61200.0;
        r.t_mjd_tdb = 61200.0 + dt;
        r.force_model = "standard".to_string();
        r.timestamp = "2026-11-21T00:00:00Z".to_string();
        r
    }

    /// A deterministic, distinct value for each (object, dt) cell.
    fn cell(oi: usize, di: usize, scale: f64) -> f64 {
        scale * (1.0 + oi as f64 * 0.7 + di as f64 * 1.9)
    }

    /// The engine string the Apophis floor exception is keyed to.
    fn rc1_engine() -> &'static str {
        FLOOR_EXCEPTIONS[0].engine
    }

    /// A small run that carries every axis of the summary layer: propagation and
    /// ephemeris (empyrean, ASSIST, find_orb, GRSS, kete), orbit determination
    /// over optical and radar arcs (empyrean, find_orb, layup, GRSS), the four
    /// channels, a declined reference radar row and the Apophis floor exception.
    fn fixture() -> (Vec<ValidationResult>, Vec<OrbitComparison>) {
        let mut rows: Vec<ValidationResult> = Vec::new();
        for (oi, (obj, pop)) in OBJECTS.iter().enumerate() {
            for (di, &dt) in DTS.iter().enumerate() {
                // Propagation: the rust rows the section reads, the core rows the
                // externals fold onto, the ASSIST arm rows, a TOL python row.
                let mut rust = base(obj, pop, "rust", "propagation", dt);
                rust.propagation_uncertainty = Some(EMP_ACCURACY_ARM.to_string());
                rust.emp_pos_au = Some([1.0, 0.0, 0.0]);
                rust.emp_vs_horizons_km = Some(cell(oi, di, 0.004));
                rust.emp_time_ms = Some(cell(oi, di, 1.5));
                // The timing arm of the same flight: detection off, what the timing card reads
                // for empyrean. 2/3 of the production row's wall time; no accuracy of its own.
                let mut off = rust.clone();
                off.propagation_uncertainty = Some(super::cards::EMP_TIMING_ARM.to_string());
                off.emp_vs_horizons_km = None;
                off.emp_time_ms = Some(cell(oi, di, 1.0));
                rows.push(rust);
                rows.push(off);
                let mut core = base(obj, pop, "core", "propagation", dt);
                core.propagation_uncertainty = Some(EMP_ACCURACY_ARM.to_string());
                core.emp_pos_au = Some([1.0, 0.0, 0.0]);
                core.emp_vs_horizons_km = Some(cell(oi, di, 0.004));
                core.assist_vs_horizons_km = Some(cell(oi, di, 0.003));
                core.findorb_vs_horizons_km = Some(cell(oi, di, 0.9));
                core.grss_vs_horizons_km = Some(cell(oi, di, 0.02));
                core.kete_time_ms = Some(cell(oi, di, 0.4));
                core.grss_time_ms = Some(cell(oi, di, 3.0));
                core.assist_time_ms = Some(cell(oi, di, 0.2));
                // kete runs every object but Vesta (a self-perturber its model
                // cannot leave out), so its coverage is 3 of 4.
                if *obj != "Vesta" {
                    core.kete_vs_horizons_km = Some(cell(oi, di, 0.05));
                }
                rows.push(core);
                let mut py = base(obj, pop, "python", "propagation", dt);
                py.propagation_uncertainty = Some(EMP_ACCURACY_ARM.to_string());
                py.emp_pos_au = Some([1.0 + 1e-9, 0.0, 0.0]);
                rows.push(py);
                let mut assist = base(obj, pop, "assist", "propagation", dt);
                assist.propagation_uncertainty = Some("assist_default_variational_on".to_string());
                assist.assist_time_ms = Some(cell(oi, di, 0.2));
                rows.push(assist);

                // Ephemeris: one observer.
                let mut er = base(obj, pop, "rust", "ephemeris", dt);
                er.propagation_uncertainty = Some(EMP_ACCURACY_ARM.to_string());
                er.observer = Some("F51".to_string());
                er.separation_arcsec = Some(cell(oi, di, 2e-5));
                er.d_ra_arcsec = Some(cell(oi, di, 1e-5));
                er.d_dec_arcsec = Some(cell(oi, di, 1e-5));
                er.emp_time_ms = Some(cell(oi, di, 1.0));
                rows.push(er);
                let mut ec = base(obj, pop, "core", "ephemeris", dt);
                ec.propagation_uncertainty = Some(EMP_ACCURACY_ARM.to_string());
                ec.observer = Some("F51".to_string());
                ec.d_ra_arcsec = Some(cell(oi, di, 1e-5));
                ec.d_dec_arcsec = Some(cell(oi, di, 1e-5));
                ec.grss_separation_arcsec = Some(cell(oi, di, 7e-4));
                ec.grss_time_ms = Some(cell(oi, di, 2.0));
                ec.kete_time_ms = Some(cell(oi, di, 0.5));
                if *obj != "Vesta" {
                    ec.kete_separation_arcsec = Some(cell(oi, di, 4e-4));
                    ec.kete_d_ra_arcsec = Some(cell(oi, di, 2e-4));
                    ec.kete_d_dec_arcsec = Some(cell(oi, di, 2e-4));
                }
                ec.findorb_separation_arcsec = Some(cell(oi, di, 3e-2));
                rows.push(ec);
                let mut ep = base(obj, pop, "python", "ephemeris", dt);
                ep.propagation_uncertainty = Some(EMP_ACCURACY_ARM.to_string());
                ep.observer = Some("F51".to_string());
                ep.d_ra_arcsec = Some(cell(oi, di, 1e-5));
                ep.d_dec_arcsec = Some(cell(oi, di, 1e-5));
                rows.push(ep);
            }
            // Orbit determination, optical: empyrean fits all but Vesta.
            let mut od = base(obj, pop, "rust", "orbit_determination", 0.0);
            od.od_converged = Some(*obj != "Vesta");
            od.n_obs_used = Some(100);
            od.od_reduced_chi2 = Some(0.8);
            od.emp_pos_au = Some([1.0, 0.0, 0.0]);
            od.emp_time_ms = Some(cell(oi, 0, 1000.0));
            od.od_rms_combined_arcsec = Some(cell(oi, 0, 0.2));
            rows.push(od);
            let mut oc = base(obj, pop, "core", "orbit_determination", 0.0);
            oc.od_converged = Some(true);
            oc.n_obs_used = Some(100);
            oc.od_reduced_chi2 = Some(0.8);
            oc.emp_pos_au = Some([1.0, 0.0, 0.0]);
            // find_orb: a fit, a fit under its coverage floor, a fit, no row.
            match *obj {
                "Apophis" | "Eros" => {
                    oc.findorb_rms_residual = Some(0.4);
                    oc.findorb_n_obs_used = Some(100);
                    oc.findorb_n_obs_rejected = Some(2);
                    oc.findorb_time_ms = Some(cell(oi, 0, 3000.0));
                }
                "Bennu" => {
                    oc.findorb_rms_residual = Some(0.4);
                    oc.findorb_n_obs_used = Some(10);
                    oc.findorb_n_obs_rejected = Some(90);
                }
                _ => {}
            }
            // layup: a fit, two failures under two flags, no record.
            match *obj {
                "Apophis" => {
                    oc.layup_converged = Some(true);
                    oc.layup_reduced_chi2 = Some(0.9);
                }
                "Bennu" => {
                    oc.layup_converged = Some(false);
                    oc.layup_flag = Some(3);
                    oc.layup_flag_name = Some("FLAG_NO_ROOT_CONVERGED".to_string());
                }
                "Eros" => {
                    oc.layup_converged = Some(false);
                    oc.layup_flag = Some(4);
                    oc.layup_flag_name = Some("FLAG_BUILDUP_FAILED".to_string());
                }
                _ => {}
            }
            oc.ref_od_data_arc_days = Some(9000);
            // Every tool's fitted orbit scored against JPL: empyrean on every
            // object, find_orb on the three it fit, kete (position only) on all but
            // Vesta.
            let fv = |sigma: f64, combined: Option<f64>, k: u8| crate::schema::FitVsJpl {
                epoch_mjd_tdb: 60000.0,
                fit_epoch_mjd_tdb: 59000.0,
                offset_km: Some(sigma * 1000.0),
                treatment: "gravity only".to_string(),
                jpl_nongrav: false,
                empyrean_offset_km: (k == 3).then_some(sigma * 900.0),
                k,
                sigma_jpl: Some(sigma),
                sigma_combined: combined,
                position_only: k == 3,
                note: None,
            };
            let mut scores = std::collections::BTreeMap::new();
            scores.insert(
                "empyrean".to_string(),
                fv(1.0 + 0.5 * oi as f64, Some(1.0), 6),
            );
            if matches!(*obj, "Apophis" | "Eros" | "Bennu") {
                scores.insert("findorb".to_string(), fv(5.0 + oi as f64, Some(2.0), 6));
            }
            if *obj != "Vesta" {
                scores.insert("kete".to_string(), fv(3.0 + oi as f64, None, 3));
            }
            oc.fit_vs_jpl = Some(scores);
            if *obj == "Apophis" {
                oc.ref_od_n_del_obs_used = Some(10);
            }
            rows.push(oc);
        }
        // Radar arcs: Apophis (the excused fit) and Bennu. The reference declines
        // both rows; GRSS fits Apophis and does not converge on Bennu.
        for obj in ["Apophis", "Bennu"] {
            let mut rr = base(obj, "NEO", "rust", "orbit_determination_radar", 0.0);
            rr.od_converged = Some(obj != "Apophis");
            rr.n_obs_used = Some(200);
            rr.od_reduced_chi2 = Some(1.1);
            rr.emp_pos_au = Some([1.0, 0.0, 0.0]);
            rr.source_version = Some(rc1_engine().replace(' ', "\n"));
            rows.push(rr);
            let mut rc = base(obj, "NEO", "core", "orbit_determination_radar", 0.0);
            rc.grss_converged = Some(obj == "Apophis");
            rc.grss_rms_arcsec = Some(0.5);
            rows.push(rc);
        }
        // The distribution channels' OD rows, exact against core.
        for (obj, pop) in OBJECTS {
            for ch in ["python", "cli", "c"] {
                let mut r = base(obj, pop, ch, "orbit_determination", 0.0);
                r.od_converged = Some(true);
                r.emp_pos_au = Some([1.0, 0.0, 0.0]);
                rows.push(r);
            }
        }
        let cmps = [0.5, 1.5, 2.5, 4.0]
            .iter()
            .zip(OBJECTS)
            .map(|(&sigma, (obj, _))| OrbitComparison {
                object: obj.to_string(),
                reference: "sbdb".to_string(),
                common_epoch_mjd_tdb: 61200.0,
                common_epoch_source: "sbdb".to_string(),
                repr: "keplerian".to_string(),
                state_fit: [0.0; 6],
                state_ref: [0.0; 6],
                delta: [0.0; 6],
                sigma_fit: [f64::NAN; 6],
                sigma_ref: [f64::NAN; 6],
                mahalanobis_d2_fit_metric: f64::NAN,
                mahalanobis_d2_ref_metric: f64::NAN,
                mahalanobis_d2_combined_metric: f64::NAN,
                mahalanobis_d2_marginal: f64::NAN,
                sigma_equiv_combined: sigma,
                eigenvalues_fit: [f64::NAN; 6],
                eigenvalues_ref: [f64::NAN; 6],
                principal_axis_rotation_deg: f64::NAN,
                cov_volume_ratio: f64::NAN,
                notes: vec![],
            })
            .collect();
        (rows, cmps)
    }

    fn render(
        rows: &[ValidationResult],
        cmps: &[OrbitComparison],
        archive_timestamp: Option<&str>,
    ) -> String {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("report.html");
        generate_report(rows, cmps, &out, None, None, &[], &[], archive_timestamp).unwrap();
        std::fs::read_to_string(&out).unwrap()
    }

    const FAKE_TS: &str = "20990102_030405";

    fn facts_for(rows: &[ValidationResult]) -> RunFacts<'static> {
        let mut dts: Vec<i64> = rows
            .iter()
            .filter(|r| r.test_type == "propagation" && r.channel == "core")
            .map(|r| r.dt_days as i64)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        dts.sort();
        let dts: &'static [i64] = Box::leak(dts.into_boxed_slice());
        RunFacts {
            n_objects: OBJECTS.len(),
            n_populations: 2,
            dt_values: dts,
            epoch_mjd_tdb: 61200.0,
            run_date: "2026-11-21",
            correction_date: None,
            errata: None,
            no_reference: &[],
            engine_refused: &[],
        }
    }

    /// The text between `open` and the next `close`, after the first `open`.
    fn between<'a>(html: &'a str, open: &str, close: &str) -> &'a str {
        let a = html
            .find(open)
            .unwrap_or_else(|| panic!("`{open}` not in the page"))
            + open.len();
        let b = a + html[a..]
            .find(close)
            .unwrap_or_else(|| panic!("`{close}` not found"));
        &html[a..b]
    }

    // ───────── every card number equals the panel statistic it summarises ─────

    /// The propagation and ephemeris cards' median, p90 and cell count equal the
    /// "p90 X · median Y · N cells" statistic of the panel for the same pair, for every
    /// row on the card. A tool's panel is over the tool's own cells, which are the
    /// cells it shares with empyrean because empyrean ran every cell.
    #[test]
    fn propagation_and_ephemeris_cards_equal_the_panel_stat_lines() {
        let (rows, cmps) = fixture();
        let html = render(&rows, &cmps, None);
        let d = summary_of_plain(&html);
        for (card, panel) in [
            (&d.cards.propagation, "h1-prop"),
            (&d.cards.ephemeris, "h2-eph"),
        ] {
            assert!(card.tools.len() >= 2, "{panel}: too few tools on the card");
            for t in std::iter::once(&card.empyrean).chain(&card.tools) {
                let group = &html[html.find(&format!("data-section=\"{panel}\"")).unwrap()..];
                let open = format!("data-tool=\"{}\" data-ref=\"jpl\"", t.slug);
                let panel_html = &group[group.find(&open).unwrap()..];
                let line = between(panel_html, "<data class=\"stat\" value=\"", "\"");
                let s = t.stat.as_ref().unwrap();
                let want = format!(
                    "p90 {} · median {} · {} cells",
                    s.p90_text, s.median_text, t.cells
                );
                assert!(
                    line == want,
                    "{panel} {}: the card says `{want}`, the panel says `{line}`",
                    t.slug
                );
            }
        }
    }

    /// Parse the embedded JSON only (no recomputation).
    fn summary_of_plain(html: &str) -> SummaryData {
        let (rows, cmps) = fixture();
        let facts = facts_for(&rows);
        let ts = html.contains(FAKE_TS).then_some(FAKE_TS);
        let cmps = unify_sigma_eq(&rows, &cmps);
        let fresh = build_summary(&rows, &cmps, ts, &facts);
        let open = "<script id=\"summary-data\" type=\"application/json\">";
        let raw = between(html, open, "</script>").replace("<\\/", "</");
        assert_eq!(
            serde_json::to_string(&fresh).unwrap(),
            raw,
            "the embedded summary is the summary computed from the rows"
        );
        fresh
    }

    /// The orbit-determination card's fit, did-not-converge and not-attempted
    /// counts equal each panel's headline.
    #[test]
    fn od_card_counts_equal_the_panel_headlines() {
        let (rows, cmps) = fixture();
        let html = render(&rows, &cmps, None);
        let d = summary_of_plain(&html);
        let group = between(&html, "data-section=\"h3-od\"", "pair-notcompared generic");
        assert!(d.cards.orbit_determination.fits.len() >= 4);
        for t in &d.cards.orbit_determination.fits {
            let marker = format!("<div class=\"pair-panel\" data-tool=\"{}\"", t.slug);
            let panel = &group[group.find(&marker).unwrap_or_else(|| panic!("{marker}"))..];
            let head = between(panel, "<div class=\"grid-summary\"", "</div>");
            // The counts in words are the line's hover; the line itself is the short form.
            let shown = &head[head.find('>').unwrap() + 1..];
            assert!(
                shown.starts_with(&format!("{}/{} fit", t.fit, t.total)),
                "{shown}"
            );
            let head = between(head, "title=\"", "\"");
            // The headline may name the no-fit arcs in parentheses (a flag tally, an excused fit).
            let head = match (head.find(" ("), head.find(')')) {
                (Some(a), Some(b)) if a < b => format!("{}{}", &head[..a], &head[b + 1..]),
                _ => head.to_string(),
            };
            let head = head.as_str();
            let mut want = format!("{} of {} arcs fit", t.fit, t.total);
            if t.not_converged > 0 {
                want.push_str(&format!(" · {} no fit", t.not_converged));
            }
            if t.not_attempted > 0 {
                want.push_str(&format!(" · {} not attempted", t.not_attempted));
            }
            assert!(
                head.starts_with(&want),
                "{}: the card says `{want}`, the panel says `{head}`",
                t.slug
            );
            assert_eq!(t.fit + t.not_converged + t.not_attempted, t.total);
        }
        // Every tool the OD panels carry is on the card, in panel order.
        let panel_slugs: Vec<&str> = group
            .match_indices("<div class=\"pair-panel\" data-tool=\"")
            .map(|(i, m)| {
                let s = &group[i + m.len()..];
                &s[..s.find('"').unwrap()]
            })
            .collect();
        let card_slugs: Vec<&str> = d
            .cards
            .orbit_determination
            .fits
            .iter()
            .map(|t| t.slug.as_str())
            .collect();
        assert_eq!(card_slugs, panel_slugs);
    }

    /// The propagation timing card's median, p90 and cell count equal the Part 2
    /// timing matrix row of the same tool (p5 · p50 · p90 · n), for the tools whose
    /// matrix row is over the same cells.
    #[test]
    fn timing_card_equals_the_part2_matrix_rows() {
        let (rows, cmps) = fixture();
        let html = render(&rows, &cmps, None);
        let d = summary_of_plain(&html);
        for (id, card) in [
            ("t2-prop-time", &d.cards.propagation_timing),
            ("t2-eph-time", &d.cards.ephemeris_timing),
            ("t2-od-time", &d.cards.orbit_determination_timing),
            ("p2-prop-pop", &d.cards.propagation),
            ("p2-eph-pop", &d.cards.ephemeris),
            ("p2-od-pop", &d.cards.orbit_determination.accuracy),
        ] {
            let table = between(&html, &format!("id=\"{id}\""), "</table>");
            // Every tool of the card has a column, empyrean first, and no other tool has.
            let labels: Vec<&str> = table
                .split("<th>")
                .skip(1)
                .map(|t| &t[..t.find("</th>").unwrap()])
                .collect();
            let want: Vec<&str> = std::iter::once(&card.empyrean)
                .chain(&card.tools)
                .map(|t| t.label.as_str())
                .chain(card.not_compared.iter().map(|(l, _)| l.as_str()))
                .collect();
            assert_eq!(labels, want, "{id}");
            // The first row is each tool's median and object count on the card.
            let all = between(table, "<td class=\"gtool\">all</td>", "</tr>");
            let cells: Vec<&str> = all.split("<td").skip(1).collect();
            for (t, cell) in std::iter::once(&card.empyrean)
                .chain(&card.tools)
                .zip(&cells)
            {
                let title = between(cell, "title=\"", "\"");
                let (number, unit) = title.split_once(' ').unwrap();
                let scale = match unit {
                    "s" => 1e3,
                    "m" | "µas" => 1e-3,
                    _ => 1.0,
                };
                let shown = number.replace(',', "").parse::<f64>().unwrap() * scale;
                let median = t.stat.as_ref().unwrap().median;
                assert!(
                    (shown - median).abs() <= 0.006 * median.abs(),
                    "{id} {}: {title} against {median}",
                    t.slug
                );
                assert!(
                    cell.contains(&format!(">n {}<", t.objects)),
                    "{id} {}: {cell}",
                    t.slug
                );
            }
        }
    }

    /// The channel-fidelity card's 4 x 3 cells equal the matrix's cells.
    #[test]
    fn fidelity_card_equals_the_channel_matrix() {
        let (rows, cmps) = fixture();
        let html = render(&rows, &cmps, None);
        let d = summary_of_plain(&html);
        let table = between(
            &html,
            "<table class=\"agrid fidgrid\" data-grid=\"fidelity\"><thead><tr><th class=\"gobj\">channel</th>",
            "</table>",
        );
        let card = &d.cards.channel_fidelity;
        assert_eq!(card.channels.len(), 4);
        assert_eq!(card.axes.len(), 3);
        for ch in &card.channels {
            let open = format!("<td class=\"gtool\">{}</td>", ch.channel);
            let i = table.find(&open).unwrap();
            let tr = &table[i..i + table[i..].find("</tr>").unwrap()];
            let cells: Vec<&str> = tr.split("<td class=\"fc").skip(1).collect();
            assert_eq!(cells.len(), 3, "{}: three axis cells", ch.channel);
            for (cell, html_cell) in ch.cells.iter().zip(cells) {
                match cell {
                    None => assert!(html_cell.contains("hatch")),
                    Some(c) => {
                        let want = format!(
                            "title=\"{} of {} rows ≤ ULP · max {}\"",
                            c.n_within_ulp, c.n_compared, c.max_text
                        );
                        assert!(
                            html_cell.contains(&want),
                            "{}: `{want}` not in `{html_cell}`",
                            ch.channel
                        );
                        assert!(
                            html_cell.contains(&format!(">{}", c.state)),
                            "{}: state {}",
                            ch.channel,
                            c.state
                        );
                    }
                }
            }
        }
        // The fixture makes the rust-vs-python difference real: python is TOL.
        let py = &card
            .channels
            .iter()
            .find(|c| c.channel == "python")
            .unwrap()
            .cells[0];
        assert_eq!(py.as_ref().unwrap().state, "TOL");
    }

    /// The uncertainty card's observed and expected values equal the 4.1 table's.
    /// With no catalog-epoch comparison the Uncertainty card says none was computed
    /// instead of drawing 0% bars. Mutation: drop the early return and the text goes.
    #[test]
    fn uncertainty_card_says_plainly_when_no_comparison_was_computed() {
        let (rows, _) = fixture();
        let html = uncertainty_card_html(&uncertainty_card(&rows, &[]));
        assert!(html.contains("<p class=\"vq-null\">not run</p>"), "{html}");
        assert!(!html.contains("within 1σ"), "{html}");
    }

    #[test]
    fn uncertainty_card_equals_the_covariance_table() {
        let (rows, cmps) = fixture();
        let html = render(&rows, &cmps, None);
        let d = summary_of_plain(&html);
        let u = &d.cards.uncertainty;
        let table = between(&html, "<table class=\"agrid covtab\">", "</table>");
        let cells = |label: &str| -> (String, String) {
            let open = format!(">{label}</td><td class=\"r1c\">");
            let i = table.find(&open).unwrap() + open.len();
            let exp = table[i..i + table[i..].find('<').unwrap()].to_string();
            let j = table[i..].find("<td class=\"r1c\">").unwrap() + i + "<td class=\"r1c\">".len();
            let obs = table[j..j + table[j..].find('<').unwrap()].to_string();
            (exp, obs)
        };
        let (exp, obs) = cells("median σ_eq");
        assert_eq!(
            (
                u.median.expected_text.as_str(),
                u.median.observed_text.as_str()
            ),
            (exp.as_str(), obs.as_str())
        );
        let (exp, obs) = cells("within 1σ");
        assert_eq!(
            obs,
            format!(
                "{} ({}/{})",
                u.within_1.percent_text, u.within_1.count, u.within_1.of
            )
        );
        assert_eq!(exp, u.within_1.expected_text);
        let (exp, obs) = cells("within 99.73%");
        assert_eq!(
            obs,
            format!(
                "{} ({}/{})",
                u.within_bound.percent_text, u.within_bound.count, u.within_bound.of
            )
        );
        assert_eq!(exp, u.within_bound.expected_text);
        // The fixture: Apophis is radar-informed and out; 0.5 is excluded with it.
        assert_eq!(u.n_radar_excluded, 1);
        assert_eq!(u.n_objects, 3);
    }

    // ───────── embedded data ─────────

    /// The summary JSON is the one embedded copy, equal to the data computed from
    /// the rows, and under 150 kB.
    #[test]
    fn the_embedded_summary_json_is_small_and_the_cards_render_from_it() {
        let (rows, cmps) = fixture();
        let html = render(&rows, &cmps, Some(FAKE_TS));
        let open = "<script id=\"summary-data\" type=\"application/json\">";
        assert_eq!(html.matches(open).count(), 1, "one embedded summary");
        let raw = between(&html, open, "</script>");
        assert!(
            raw.len() < 150_000,
            "the embedded summary is {} bytes, over the 150 kB budget",
            raw.len()
        );
        let d = summary_of_plain(&html);
        // Every number a card prints is in the data.
        for t in &d.cards.propagation.tools {
            assert!(html.contains(&esc(&t.stat.as_ref().unwrap().median_text)));
        }
        assert!(raw.contains("\"propagation\"") && raw.contains("\"orbit_determination\""));
    }

    // ───────── exceptions ─────────

    fn kinds(d: &SummaryData) -> Vec<ExceptionKind> {
        d.exceptions.iter().map(|c| c.kind).collect()
    }

    fn summary_for(rows: &[ValidationResult], cmps: &[OrbitComparison]) -> SummaryData {
        build_summary(rows, &unify_sigma_eq(rows, cmps), None, &facts_for(rows))
    }

    /// The few-observation disclosure is built from the observations each fit recorded: it
    /// names whatever objects used fewer than three, for whichever tool, and no object by
    /// name. Mutation: a hard-coded object list, or a threshold other than 3, fails here.
    #[test]
    fn the_few_observation_line_follows_the_recorded_observations() {
        let (rows, cmps) = fixture();
        let chip = |rows: &[ValidationResult]| {
            summary_for(rows, &cmps)
                .exceptions
                .into_iter()
                .find(|c| c.kind == ExceptionKind::FewObservationFit)
        };
        assert!(
            chip(&rows).is_none(),
            "no fit used fewer than 3 observations"
        );
        for pair in [("Apophis", "Bennu"), ("Bennu", "Eros")] {
            let mut r = rows.clone();
            for x in r.iter_mut().filter(|x| {
                x.channel == "core"
                    && x.test_type == "orbit_determination"
                    && (x.object == pair.0 || x.object == pair.1)
            }) {
                x.findorb_n_obs_used = Some(2);
                x.findorb_n_obs_rejected = Some(0);
            }
            let c = chip(&r).expect("a 2-observation fit gives the line");
            assert_eq!(
                c.text,
                format!(
                    "2-observation fits vary run to run ({}, {})",
                    pair.0, pair.1
                )
            );
            assert_eq!(c.count, Some(2));
        }
        // Exactly three observations is a determined orbit: no line.
        let mut r = rows.clone();
        for x in r
            .iter_mut()
            .filter(|x| x.channel == "core" && x.test_type == "orbit_determination")
        {
            x.findorb_n_obs_used = Some(3);
        }
        assert!(chip(&r).is_none());
    }

    /// The chips come from the rows by the code `ci-check` uses: change the rows
    /// and the chip changes.
    #[test]
    fn exceptions_follow_the_rows() {
        let (rows, cmps) = fixture();
        let d = summary_for(&rows, &cmps);
        let k = kinds(&d);
        for want in [
            ExceptionKind::FloorExcused,
            ExceptionKind::ReferenceDeclined,
            ExceptionKind::NotAttempted,
            ExceptionKind::FindorbCoverageFloor,
            ExceptionKind::LayupNotConverged,
            ExceptionKind::ExternalRadarNotConverged,
        ] {
            assert!(k.contains(&want), "no {want:?} chip in {k:?}");
        }
        let chip = |d: &SummaryData, kind: ExceptionKind| {
            d.exceptions.iter().find(|c| c.kind == kind).cloned()
        };
        // The excused fit names the object and what it is.
        let excused = chip(&d, ExceptionKind::FloorExcused).unwrap();
        assert_eq!(excused.object.as_deref(), Some("Apophis"));
        assert_eq!(excused.text, "Apophis optical+radar arc not fit");
        // The declined count is `ci-check`'s: both core radar rows.
        assert_eq!(
            chip(&d, ExceptionKind::ReferenceDeclined).unwrap().count,
            Some(2)
        );
        assert_eq!(reference_declined_rows(&rows).len(), 2);
        // find_orb: Bennu is under the floor; layup: two failures, one per flag.
        assert_eq!(
            chip(&d, ExceptionKind::FindorbCoverageFloor).unwrap().count,
            Some(1)
        );
        let layup = chip(&d, ExceptionKind::LayupNotConverged).unwrap();
        assert_eq!(layup.count, Some(2));
        assert!(
            layup.detail.join(" ").contains("FLAG_NO_ROOT_CONVERGED 1"),
            "{}",
            layup.text
        );
        assert!(
            layup.detail.join(" ").contains("FLAG_BUILDUP_FAILED 1"),
            "{}",
            layup.text
        );
        assert_eq!(layup.text, "layup: 2 arcs did not converge");
        // The not-attempted chip is ONE folded chip; each tool is a line inside it.
        let folded = d
            .exceptions
            .iter()
            .filter(|c| c.kind == ExceptionKind::NotAttempted)
            .collect::<Vec<_>>();
        assert_eq!(folded.len(), 1, "one folded not-attempted chip");
        let lines = folded[0].detail.join("\n");
        for want in ["find_orb, layup: ", "GRSS: "] {
            assert!(
                lines.contains(want),
                "`{want}` not in the folded detail: {lines}"
            );
        }
        // GRSS has no fit on Bennu's radar arc.
        let grss = chip(&d, ExceptionKind::ExternalRadarNotConverged).unwrap();
        assert_eq!(grss.object.as_deref(), Some("Bennu"));

        // The Apophis fit converges: the exception goes unused, the chip says so.
        let mut r2 = rows.clone();
        for r in r2.iter_mut().filter(|r| {
            r.channel == "rust"
                && r.test_type == "orbit_determination_radar"
                && r.object == "Apophis"
        }) {
            r.od_converged = Some(true);
        }
        let k2 = kinds(&summary_for(&r2, &cmps));
        assert!(!k2.contains(&ExceptionKind::FloorExcused));
        assert!(k2.contains(&ExceptionKind::FloorUnused));

        // The same fit on another engine: the chip names the failure.
        let mut r3 = rows.clone();
        for r in r3.iter_mut().filter(|r| {
            r.channel == "rust"
                && r.test_type == "orbit_determination_radar"
                && r.object == "Apophis"
        }) {
            r.source_version = Some("empyrean-core 0.12.0".to_string());
        }
        assert!(kinds(&summary_for(&r3, &cmps)).contains(&ExceptionKind::FloorWrongEngine));

        // No declined rows, no layup failure, no under-floor find_orb arc: the
        // chips are gone.
        let mut r4 = rows.clone();
        for r in r4.iter_mut() {
            if r.test_type == "orbit_determination_radar" && r.channel == "core" {
                r.emp_pos_au = Some([1.0, 0.0, 0.0]);
                r.od_converged = Some(true);
            }
            if r.channel == "core" && r.test_type == "orbit_determination" {
                r.layup_converged = Some(true);
                r.findorb_n_obs_used = r.findorb_n_obs_used.map(|_| 100);
            }
        }
        let k4 = kinds(&summary_for(&r4, &cmps));
        assert!(!k4.contains(&ExceptionKind::ReferenceDeclined), "{k4:?}");
        assert!(!k4.contains(&ExceptionKind::LayupNotConverged));
        assert!(!k4.contains(&ExceptionKind::FindorbCoverageFloor));
    }

    fn refused_row(
        object: &str,
        test_type: &str,
        dt: f64,
        reason: &str,
    ) -> crate::schema::RefusedRow {
        crate::schema::RefusedRow {
            object: object.into(),
            test_type: test_type.into(),
            propagation_uncertainty: "monte_carlo".into(),
            dt_days: dt,
            observer: None,
            force_model: "default".into(),
            reason: reason.into(),
        }
    }

    fn no_ref_row(object: &str, test_type: &str, dt: f64) -> crate::schema::NoReferenceRow {
        crate::schema::NoReferenceRow {
            object: object.into(),
            test_type: test_type.into(),
            dt_days: dt,
            observer: None,
            reason: format!(
                "no JPL reference: Horizons has no ephemeris for {object} before 2014-12-31 23:59:07 TDB"
            ),
        }
    }

    const SKY_DIFFERS: &str = "sky convention differs from Horizons astrometric: includes solar light \
                               deflection; Horizons astrometric does not";

    /// OpenOrb ran every ephemeris row and none is compared, as in a real run.
    fn oorb_sky_not_compared(rows: &mut [ValidationResult]) {
        for r in rows
            .iter_mut()
            .filter(|r| r.channel == "core" && r.test_type == "ephemeris")
        {
            r.oorb_time_ms = Some(5.0);
            r.tool_unsupported
                .get_or_insert_with(Default::default)
                .insert("oorb".into(), SKY_DIFFERS.into());
        }
    }

    /// The three chips that replace the cards' footnotes: their text and counts, the partition
    /// (every refused row once, every no-reference row once, every not-compared tool and card
    /// pair on a line), and the cards printing none of it. Mutations: count one test type only
    /// and the refused total drops; skip a card in `not_compared_chip` and its pair is lost.
    #[test]
    fn the_footnotes_are_known_exceptions_chips_and_the_cards_print_none() {
        let (mut rows, cmps) = fixture();
        oorb_sky_not_compared(&mut rows);
        let refused = vec![
            refused_row("Bennu", "ephemeris", 1.0, "empyrean FAIL (step 1 failed)"),
            refused_row("Bennu", "ephemeris", 2.0, "empyrean FAIL (step 2 failed)"),
            refused_row("Bennu", "propagation", 2.0, "empyrean FAIL (step 2 failed)"),
            refused_row(
                "Eros",
                "orbit_determination",
                0.0,
                "second order has no implementation",
            ),
        ];
        let one_ref = vec![
            no_ref_row("2020 CD3", "propagation", -5475.0),
            no_ref_row("2020 CD3", "ephemeris", -5475.0),
        ];
        let facts = RunFacts {
            no_reference: &one_ref,
            engine_refused: &refused,
            ..facts_for(&rows)
        };
        let d = build_summary(&rows, &cmps, None, &facts);
        let chip = |kind: ExceptionKind| d.exceptions.iter().find(|c| c.kind == kind).unwrap();

        // empyrean refused: every row of the run, every test type, once.
        let r = chip(ExceptionKind::EmpyreanRefused);
        assert_eq!(r.text, "4 rows refused");
        assert_eq!(r.count, Some(refused.len()));
        assert_eq!(r.anchor, "refused-messages");
        assert_eq!(
            r.detail,
            [
                "Bennu: 2 ephemeris rows, 1 propagation row",
                "Eros: 1 orbit determination row"
            ]
        );
        let per_object: usize = r
            .detail
            .iter()
            .map(|l| {
                l.split(": ")
                    .nth(1)
                    .unwrap()
                    .split(", ")
                    .map(|p| p.split(' ').next().unwrap().parse::<usize>().unwrap())
                    .sum::<usize>()
            })
            .sum();
        assert_eq!(
            per_object,
            refused.len(),
            "partition: each refused row is in one line"
        );

        // No JPL reference: one object, so one line, no detail.
        let n = chip(ExceptionKind::NoJplReference);
        assert_eq!(
            n.text,
            "2020 CD3: 2 rows have no JPL reference (before 2014-12-31), run by no tool"
        );
        assert_eq!(n.count, Some(2));
        assert!(n.detail.is_empty());
        // Several objects: a count and a line per object.
        let several = vec![
            no_ref_row("A", "propagation", -1.0),
            no_ref_row("B", "propagation", -1.0),
            no_ref_row("B", "ephemeris", -1.0),
        ];
        let d2 = build_summary(
            &rows,
            &cmps,
            None,
            &RunFacts {
                no_reference: &several,
                ..facts_for(&rows)
            },
        );
        let n2 = d2
            .exceptions
            .iter()
            .find(|c| c.kind == ExceptionKind::NoJplReference)
            .unwrap();
        assert_eq!(
            n2.text,
            "3 rows on 2 objects have no JPL reference, run by no tool"
        );
        assert_eq!(n2.detail.len(), 2);
        assert!(
            n2.detail[1].starts_with("B: 2 rows have no JPL reference"),
            "{:?}",
            n2.detail
        );

        // Not compared: OpenOrb's sky positions, one line, one tool.
        let nc = chip(ExceptionKind::NotCompared);
        assert_eq!(nc.text, "1 tool not compared on a card");
        assert_eq!(
            nc.detail,
            [format!(
                "OpenOrb, ephemeris and ephemeris timing: {SKY_DIFFERS}"
            )]
        );
        // Partition: every (tool, card) pair of the cards is on a line.
        let pairs: usize = [
            &d.cards.propagation,
            &d.cards.ephemeris,
            &d.cards.orbit_determination.accuracy,
            &d.cards.propagation_timing,
            &d.cards.ephemeris_timing,
            &d.cards.orbit_determination_timing,
        ]
        .iter()
        .map(|c| c.not_compared.len())
        .sum();
        assert_eq!(pairs, 2);

        // Nothing is on a card: no footnote line, in any card of the layer.
        let layer = layer_html(&d, None);
        let cards = between(
            &layer,
            "<div class=\"vr-cards g6\">",
            "<div class=\"vr-cards g2\">",
        );
        assert!(!cards.contains("vq-null"), "a footnote on a card");
        for words in [
            "not compared",
            "no JPL reference",
            "refused by empyrean",
            "counted against",
        ] {
            assert!(!cards.contains(words), "`{words}` on a card");
        }
        // The chips are folded, closed, and carry no em dash.
        let strip = between(&layer, "id=\"vr-exceptions\"", "</section>");
        assert!(strip.contains("4 rows refused"));
        assert!(!strip.contains('\u{2014}'));
    }

    /// The tools that report a reduced chi-square and no post-fit RMS are named in the OD
    /// Details, read off the registry for the tools the run carries.
    #[test]
    fn the_od_details_name_the_chi_square_only_tools() {
        let (rows, cmps) = fixture();
        let d = summary_for(&rows, &cmps);
        assert!(
            d.cards
                .orbit_determination
                .chi2_only
                .contains(&"layup".to_string()),
            "{:?}",
            d.cards.orbit_determination.chi2_only
        );
        let html = super::super::cards::od_details_html(&d.cards.orbit_determination, &[], false);
        assert!(
            html.contains("title=\"reports a reduced chi-square, no RMS\""),
            "{html}"
        );
        assert!(
            !super::super::cards::od_card_html(&d.cards.orbit_determination)
                .contains("chi-square only")
        );
    }

    /// The strip names only empyrean's own gaps, as plain text links: no pill, no fold, no tool
    /// that is not empyrean. Mutation: render every chip kind (drop the `STRIP_KINDS` filter) and
    /// the pills and folds come back.
    #[test]
    fn the_exceptions_strip_is_empyreans_two_gaps_as_plain_links() {
        let (rows, cmps) = fixture();
        let html = render(&rows, &cmps, None);
        let strip = between(&html, "id=\"vr-exceptions\"", "</section>");
        let strip = &strip[..strip.find("</div>").unwrap()];
        assert!(
            !strip.contains("vr-chip") && !strip.contains("<details"),
            "{strip}"
        );
        assert!(strip.contains("<span class=\"lab\">Known exceptions</span>"));
        assert!(strip.contains("<b>empyrean</b>"));
        // Exactly the exceptions of empyrean's own that no card mark shows.
        let links: Vec<&str> = strip
            .split("<a href=\"#")
            .skip(1)
            .map(|p| &p[p.find('>').unwrap() + 1..p.find("</a>").unwrap()])
            .collect();
        assert_eq!(links, ["Apophis optical+radar arc not fit"], "{strip}");
        // Nothing about another tool, a count of tools, or a pill's words.
        for gone in [
            "Not every tool",
            "coverage floor",
            "did not converge",
            "declined",
            "not compared on a card",
            "vary run to run",
            "no JPL reference",
        ] {
            assert!(!strip.contains(gone), "`{gone}` in the strip: {strip}");
        }
        // With refused rows the second link appears, to the refused-messages block.
        let refused = vec![crate::schema::RefusedRow {
            object: "Bennu".to_string(),
            test_type: "ephemeris".to_string(),
            propagation_uncertainty: "none_detection_on".to_string(),
            dt_days: 30.0,
            observer: Some("500".to_string()),
            force_model: "full".to_string(),
            reason: "engine refused".to_string(),
        }];
        let d = build_summary(
            &rows,
            &unify_sigma_eq(&rows, &cmps),
            None,
            &RunFacts {
                engine_refused: &refused,
                ..facts_for(&rows)
            },
        );
        let layer = layer_html(&d, None);
        let strip = between(&layer, "id=\"vr-exceptions\"", "</section>");
        assert!(
            strip.contains("<a href=\"#refused-messages\">1 ephemeris row refused</a>"),
            "{strip}"
        );
        // No exception, no strip.
        let mut empty = d.clone();
        empty.exceptions.clear();
        assert!(!layer_html(&empty, None).contains("vr-exceptions"));
    }

    /// The floor-exception verdict `ci-check` gates on is the one the strip names.
    #[test]
    fn the_floor_exception_verdict_is_shared_with_the_gate() {
        let e = &FLOOR_EXCEPTIONS[0];
        let multi_line = e.engine.replace(' ', "\n   ");
        assert_eq!(
            floor_exception_verdict(e, false, Some(&multi_line)),
            FloorExceptionVerdict::Excused
        );
        assert_eq!(
            floor_exception_verdict(e, true, Some(e.engine)),
            FloorExceptionVerdict::Unused
        );
        assert_eq!(
            floor_exception_verdict(e, false, Some("other")),
            FloorExceptionVerdict::WrongEngine {
                ran_on: "other".to_string()
            }
        );
        assert_eq!(
            floor_exception_verdict(e, false, None),
            FloorExceptionVerdict::WrongEngine {
                ran_on: String::new()
            }
        );
    }

    // ───────── cite, masthead, scale ─────────

    #[test]
    fn the_cite_block_links_the_archive_only_when_published() {
        let (rows, cmps) = fixture();
        let published = render(&rows, &cmps, Some(FAKE_TS));
        let url = format!(
            "https://storage.googleapis.com/empyrean-validation/archive/{FAKE_TS}/validation_report.html"
        );
        let cite = between(
            &published,
            "<div class=\"vr-cite\" id=\"vr-cite\">",
            "</div>",
        );
        assert!(
            cite.contains(&url),
            "the cite block carries the archive link"
        );
        assert!(cite.contains("empyrean 0.11.0"), "the empyrean version");
        assert!(cite.contains("empyrean-core 0.11.1") && cite.contains("hyperjet 1.15.0"));
        assert!(cite.contains("vr-cite-copy"), "a copy button");
        assert!(
            published.contains(&format!("run {FAKE_TS}")),
            "the masthead names the run"
        );
        let d = summary_of_plain(&published);
        assert_eq!(d.cite.archive_url.as_deref(), Some(url.as_str()));

        let unpublished = render(&rows, &cmps, None);
        let cite = between(
            &unpublished,
            "<div class=\"vr-cite\" id=\"vr-cite\">",
            "</div>",
        );
        assert!(
            !cite.contains("storage.googleapis.com"),
            "an unpublished render has no link"
        );
        assert!(cite.contains("unpublished render"));
        assert!(
            unpublished.contains("unpublished render"),
            "the masthead says so too"
        );
        assert!(summary_of_plain(&unpublished).cite.archive_url.is_none());
    }

    #[test]
    fn the_masthead_is_one_row_with_the_links_the_page_keeps() {
        let (rows, cmps) = fixture();
        let html = render(&rows, &cmps, Some(FAKE_TS));
        let m = between(
            &html,
            "<div class=\"masthead\">",
            "<section class=\"vr-layer\"",
        );
        assert!(m.contains("empyrean <span>validation report</span>"));
        assert!(!m.contains("EMPYREAN") && !m.contains("DYNAMICS"));
        for link in [
            "#vr-cite\">Cite this run",
            "validation.json\" download>Dataset",
            "#appendix\">Runners",
        ] {
            assert!(m.contains(link), "masthead lacks `{link}`");
        }
        assert!(
            m.contains("id=\"theme-toggle\""),
            "the theme toggle is kept"
        );
        assert_eq!(m.matches("<h1>").count(), 1);
    }

    /// The six cards come in order, each links its section, and every tool on an
    /// axis is on its card in registry order with empyrean first; no ranking word.
    #[test]
    fn six_cards_every_tool_registry_order_no_ranking() {
        let (rows, cmps) = fixture();
        let html = render(&rows, &cmps, None);
        let layer = between(&html, "<section class=\"vr-layer\"", "</section>");
        let titles: Vec<&str> = layer
            .match_indices("<h3>")
            .map(|(i, _)| &layer[i + 4..i + 4 + layer[i + 4..].find("</h3>").unwrap()])
            .collect();
        assert_eq!(
            titles,
            [
                "Propagation vs JPL",
                "Ephemeris vs JPL",
                "Orbit determination vs JPL",
                "Propagation timing",
                "Ephemeris timing",
                "Orbit determination timing",
                "Channel fidelity",
                "Uncertainty"
            ]
        );
        let d = summary_of_plain(&html);
        let registry: Vec<&str> = crate::tool_registry::TOOLS.iter().map(|t| t.slug).collect();
        for card in [
            &d.cards.propagation,
            &d.cards.ephemeris,
            &d.cards.propagation_timing,
            &d.cards.ephemeris_timing,
            &d.cards.orbit_determination_timing,
        ] {
            let idx: Vec<usize> = card
                .tools
                .iter()
                .map(|t| registry.iter().position(|s| *s == t.slug).unwrap())
                .collect();
            let mut sorted = idx.clone();
            sorted.sort();
            assert_eq!(idx, sorted, "tools are in registry order");
            assert_eq!(card.empyrean.slug, "empyrean");
        }
        // Every external the registry says ran propagation is on the card.
        let ran: BTreeSet<&str> = tools_in_run(&rows).into_iter().collect();
        for t in &d.cards.propagation_timing.tools {
            assert!(ran.contains(t.slug.as_str()));
        }
        for t in ["assist", "grss", "kete"] {
            assert!(
                d.cards.propagation.tools.iter().any(|x| x.slug == t),
                "{t} on propagation"
            );
        }
        // find_orb propagates the catalog state like the others (`fo -v`): it is on the card.
        assert!(
            d.cards
                .propagation
                .tools
                .iter()
                .any(|x| x.slug == "findorb")
        );
        let lower = layer.to_lowercase();
        for word in ["better", "worse", "faster", "slower", "winner", "rank"] {
            assert!(!lower.contains(word), "the layer says `{word}`");
        }
        for anchor in [
            "s02", "s06", "s08b", "s-prop-c", "s-eph-c", "s-od-c", "s10", "s12",
        ] {
            assert!(
                layer.contains(&format!("href=\"#{anchor}\"")),
                "no link to #{anchor}"
            );
            assert!(
                html.contains(&format!("id=\"{anchor}\"")),
                "#{anchor} is not on the page"
            );
        }
        // Copy rules: no em dash, "au" not "AU", the product in lowercase.
        assert!(!layer.contains('\u{2014}'), "an em dash in the layer");
        assert!(!layer.contains(" AU"), "AU in the layer");
    }

    /// The known-exceptions chip counts objects the way the cards do: an object a
    /// tool did not run is one with no cell on the card.
    #[test]
    fn the_exceptions_chip_counts_objects_the_way_the_cards_do() {
        let (rows, cmps) = fixture();
        let d = summary_for(&rows, &cmps);
        let chip = d
            .exceptions
            .iter()
            .find(|c| c.kind == ExceptionKind::NotAttempted)
            .expect("kete did not run Vesta");
        // kete: Vesta has no propagation cell and no ephemeris cell.
        let kete = d
            .cards
            .propagation
            .tools
            .iter()
            .find(|t| t.slug == "kete")
            .unwrap();
        let not_run = d.cards.propagation.empyrean.objects - kete.objects;
        assert_eq!(not_run, 1);
        let line = chip
            .detail
            .iter()
            .find(|l| l.starts_with("kete"))
            .unwrap_or_else(|| panic!("no kete line in {:?}", chip.detail));
        // The chip's propagation and ephemeris counts are the cards' not-run counts.
        assert!(line.contains(&format!("propagation {not_run}")), "{line}");
        assert!(line.contains(&format!("ephemeris {not_run}")), "{line}");
        // The card says the same: the object, by population, in the row's disclosure.
        assert_eq!(kete.not_run[0].objects, ["Vesta"]);
    }

    /// The two sigma statistics say what they are: the Orbit determination card's is
    /// the fit's distance from JPL's solution in JPL's own sigma, at the fit's own
    /// epoch; the Uncertainty card's is over the optical-only objects.
    #[test]
    fn the_two_sigma_statistics_are_labelled_by_what_they_measure() {
        let (rows, cmps) = fixture();
        let html = render(&rows, &cmps, None);
        let layer = between(&html, "<section class=\"vr-layer\"", "</section>");
        assert!(
            html.contains("<th title=\"median distance from JPL in JPL's own sigma\">"),
            "the OD Details column says what its sigma is"
        );
        let d = summary_for(&rows, &cmps);
        // The Uncertainty card's is over the optical-only objects: the data says so, and the key
        // on the card carries the count.
        assert!(
            d.cards
                .uncertainty
                .subtitle
                .contains("optical-only objects"),
            "the Uncertainty card's is optical-only"
        );
        assert!(
            layer.contains(&format!("n = {}", d.cards.uncertainty.n_objects)),
            "the card key carries n"
        );
        assert!(
            super::super::cards::od_details_html(&d.cards.orbit_determination, &[], false)
                .contains(">arcs fit</th><th>no fit</th><th>not attempted</th>"),
            "the arcs-fit rows say what they count"
        );
        assert!(
            layer.contains("objects run"),
            "the coverage column says what it counts"
        );
    }

    /// The Details sections the cards link to carry the cards' numbers.
    #[test]
    fn the_details_sections_carry_the_cards_numbers() {
        let (rows, cmps) = fixture();
        let html = render(&rows, &cmps, None);
        let d = summary_of_plain(&html);
        for (card, anchor) in [
            (&d.cards.propagation, "s02"),
            (&d.cards.ephemeris, "s06"),
            (&d.cards.propagation_timing, "s-prop-c"),
            (&d.cards.ephemeris_timing, "s-eph-c"),
            (&d.cards.orbit_determination_timing, "s-od-c"),
        ] {
            let table = between(&html, &format!("data-lfl=\"{anchor}\""), "</table>");
            for t in std::iter::once(&card.empyrean).chain(&card.tools) {
                let s = t.stat.as_ref().unwrap();
                // A tool whose number measures something else says so on the number's hover.
                let plain = format!(
                    ">{}</td><td class=\"r1c\">{}</td>",
                    s.median_text, s.p90_text
                );
                let hover = format!(
                    ">{}</span></td><td class=\"r1c\">{}</td>",
                    s.median_text, s.p90_text
                );
                assert!(
                    table.contains(&plain) || table.contains(&hover),
                    "{anchor} {}: the Details table lacks the card's `{} · {}`",
                    t.slug,
                    s.median_text,
                    s.p90_text
                );
            }
        }
        assert!(html.contains("data-lfl=\"s08b\""));
        // The propagation Details no longer carries the first-order arm's number.
        assert!(!html.contains("p90 3.79 km"));
    }

    /// The orbit-determination card keys "position only", k and the epoch line on the
    /// fit's own flags, never on which tool it is.
    #[test]
    fn the_od_card_keys_position_only_on_the_fit_not_the_tool() {
        let (mut rows, cmps) = fixture();
        for r in rows.iter_mut() {
            if let Some(m) = r.fit_vs_jpl.as_mut() {
                if let Some(f) = m.get_mut("findorb") {
                    f.position_only = true;
                    f.k = 3;
                    f.empyrean_offset_km = Some(1.0);
                }
                if let Some(k) = m.get_mut("kete") {
                    k.position_only = false;
                    k.k = 6;
                    k.empyrean_offset_km = None;
                }
            }
        }
        let d = summary_for(&rows, &cmps);
        let acc = &d.cards.orbit_determination.accuracy;
        let row = |slug: &str| acc.tools.iter().find(|t| t.slug == slug).unwrap();
        assert_eq!(row("findorb").qualifier.as_deref(), Some("position only"));
        assert_eq!(row("kete").qualifier, None);
        assert!(row("findorb").lines.iter().any(|l| l.contains("k = 3")));
        assert!(row("kete").lines.iter().any(|l| l.contains("k = 6")));
        assert!(
            row("findorb")
                .lines
                .iter()
                .any(|l| l.contains("plan epoch"))
        );
        assert!(!row("kete").lines.iter().any(|l| l.contains("plan epoch")));
    }

    /// An object empyrean's own fit was refused on is still one of the run's objects:
    /// the coverage counts against all of them, and the refusal is named.
    #[test]
    fn the_od_coverage_counts_against_every_object_including_those_empyrean_was_refused_on() {
        let (mut rows, cmps) = fixture();
        for r in rows.iter_mut().filter(|r| r.object == "Vesta") {
            if let Some(m) = r.fit_vs_jpl.as_mut()
                && let Some(e) = m.get_mut("empyrean")
            {
                e.offset_km = None;
                e.sigma_jpl = None;
                e.note = Some("fitted non-grav terms not recorded in this data".into());
            }
        }
        let d = summary_for(&rows, &cmps);
        let acc = &d.cards.orbit_determination.accuracy;
        assert_eq!(acc.total, OBJECTS.len());
        assert_eq!(acc.empyrean.objects, OBJECTS.len() - 1);
        assert!(
            acc.empyrean
                .not_run_why
                .iter()
                .any(|g| g.population.contains("not recorded") && g.objects == ["Vesta"]),
            "{:?}",
            acc.empyrean.not_run_why
        );
    }

    /// A refused entry (no offset) adds no treatment to the card's count and does not
    /// set k: the treatment line shows only fits that were scored.
    #[test]
    fn a_refused_entry_adds_no_treatment_and_sets_no_k() {
        let (mut rows, cmps) = fixture();
        for r in rows.iter_mut() {
            if let Some(e) = r.fit_vs_jpl.as_mut().and_then(|m| m.get_mut("kete")) {
                if r.object == "Apophis" {
                    // The first entry in object order is a refusal with k = 6, the rest
                    // are k = 3 fits.
                    e.offset_km = None;
                    e.treatment = String::new();
                    e.k = 6;
                } else {
                    e.k = 3;
                }
            }
        }
        let d = summary_for(&rows, &cmps);
        let kete = d
            .cards
            .orbit_determination
            .accuracy
            .tools
            .iter()
            .find(|t| t.slug == "kete")
            .unwrap();
        let treat = kete
            .lines
            .iter()
            .find(|l| l.starts_with("non-gravitational treatment"))
            .unwrap();
        assert!(!treat.contains(":  ("), "no empty treatment: {treat}");
        assert!(!treat.contains("( "), "{treat}");
        assert!(
            kete.lines.iter().any(|l| l.contains("k = 3")),
            "{:?}",
            kete.lines
        );
    }

    /// empyrean's caveats state the independence assumption of sigma_eq and its direction, and the
    /// 3 sigma row is the chi-square bound with the model's
    /// expected median beside it, not sigma_eq <= 3. Mutation: restore `<= 3.0` in
    /// `cov_stats` and the fixture's 1.9 sigma_eq counts inside; drop the note and both fail.
    #[test]
    fn the_uncertainty_card_states_the_independence_assumption_and_the_chi_square_bound() {
        let (rows, cmps) = fixture();
        let html = render(&rows, &cmps, None);
        assert!(
            html.matches(
                "σ_eq treats the two fits as independent; they share observations, so it reads low."
            )
            .count()
                == 1,
            "the note is in empyrean's caveats, once"
        );
        let d = summary_of_plain(&html);
        let u = &d.cards.uncertainty;
        assert_eq!(u.within_bound.expected_text, "99.73%");
        assert_eq!(u.median.expected_text, "0.944");
        assert_eq!(u.within_1.expected_text, "57.7%");
        // The card says "within 99.73%"; the bound and the expectation are stated in s12.
        assert!(html.contains("that is σ_eq at or below 1.83;"));
        assert!(html.contains("<th title=\"the χ(6)/√6 model\">"));
        assert!(!html.contains(">within 3σ<") && !html.contains("fraction ≤ 3σ"));
    }

    /// Each OD row says where its tool's fits start and how they model non-grav, from the tool's
    /// contract. Mutation: drop the `start:` line in `od_card` and every assertion fails.
    #[test]
    fn each_od_row_shows_its_start_and_model_labels() {
        let (rows, cmps) = fixture();
        let d = summary_for(&rows, &cmps);
        let acc = &d.cards.orbit_determination.accuracy;
        let line = |r: &super::cards::LflRow| {
            r.lines
                .iter()
                .find(|l| l.starts_with("start: "))
                .cloned()
                .unwrap_or_else(|| panic!("{}: {:?}", r.slug, r.lines))
        };
        assert_eq!(line(&acc.empyrean), "start: own IOD; model: automatic");
        let by = |slug: &str| line(acc.tools.iter().find(|t| t.slug == slug).unwrap());
        assert_eq!(
            by("findorb"),
            "start: own IOD; model: gravity-only (cannot estimate non-grav)"
        );
        assert_eq!(
            by("kete"),
            "start: own IOD; model: gravity-only (its default fit; told no non-grav term)"
        );
    }

    /// Each OD row says how many of its scored fits lie within JPL's 3 sigma, and every
    /// count in the disclosure either is over the headline's object set or names how
    /// many of its fits are shared with empyrean.
    #[test]
    fn each_od_row_counts_fits_within_jpl_3_sigma_and_names_a_differing_set() {
        let (mut rows, cmps) = fixture();
        // empyrean refused on Bennu: its set is one object short of find_orb's.
        for r in rows.iter_mut().filter(|r| r.object == "Bennu") {
            if let Some(e) = r.fit_vs_jpl.as_mut().and_then(|m| m.get_mut("empyrean")) {
                e.offset_km = None;
                e.sigma_jpl = None;
                e.note = Some("fitted non-grav terms not recorded in this data".into());
            }
        }
        let d = summary_for(&rows, &cmps);
        let acc = &d.cards.orbit_determination.accuracy;
        let line = |row: &super::cards::LflRow, start: &str| {
            row.lines
                .iter()
                .find(|l| l.starts_with(start))
                .cloned()
                .unwrap_or_else(|| panic!("{start}: {:?}", row.lines))
        };
        // empyrean: sigmas 2, 4, 5 on Apophis, Eros and the fourth (Bennu refused): 1 of 3.
        assert_eq!(
            line(&acc.empyrean, "within JPL's 99.73% bound"),
            "within JPL's 99.73% bound: 1 of 3 (3 fits); the bound is the chi-square 99.73% quantile (k = 6: sigma_eq at most 1.83 (d\u{b2} at most 20.06), median 0.94 expected)"
        );
        let fo = acc.tools.iter().find(|t| t.slug == "findorb").unwrap();
        assert_eq!(
            line(fo, "within JPL's 99.73% bound"),
            "within JPL's 99.73% bound: 0 of 3 (3 fits; 2 shared with empyrean); the bound is the chi-square 99.73% quantile (k = 6: sigma_eq at most 1.83 (d\u{b2} at most 20.06), median 0.94 expected)"
        );
        assert!(
            line(fo, "in JPL's own sigma").ends_with("over 3 fits; 2 shared with empyrean"),
            "{:?}",
            fo.lines
        );
        // The count is on the card FACE beside each row's km numbers, not only behind
        // the click. Mutation: drop `within_bound` from the row markup and both go red.
        assert_eq!(acc.empyrean.within_bound, Some((1, 3)));
        assert_eq!(fo.within_bound, Some((0, 3)));
        let face = super::super::cards::od_card_html(&d.cards.orbit_determination);
        // The card prints no count, open or closed; the Details table has it as a column, the
        // differing object set on its hover.
        assert!(
            !face.contains("vq-w3") && !face.contains("within JPL 99.73%"),
            "{face}"
        );
        assert!(!face.contains("99.73%"), "{face}");
        let details =
            super::super::cards::od_details_html(&d.cards.orbit_determination, &[], false);
        for want in [
            "<span title=\"3 fits\">1/3</span>",
            "<span title=\"3 fits; 2 shared with empyrean\">0/3</span>",
        ] {
            assert!(details.contains(want), "{want}: {details}");
        }
    }

    /// With the fit scores the layer is three rows of three cards (propagation, ephemeris and
    /// channel fidelity; the two RMS cards and the coverage card; the three timing cards), the
    /// orbit determination accuracy card is gone from it, and without a coverage file the
    /// Uncertainty card stands in the coverage place. Without the scores the old layout stays.
    #[test]
    fn the_layer_with_fit_scores_is_three_rows_of_three_cards() {
        let (rows, cmps) = fixture();
        let d = summary_for(&rows, &cmps);
        let page = |coverage: Option<&str>| {
            super::super::fit_page::FitPage {
            rms_cards: [
                "<article class=\"vr-card\" data-card=\"fit-rms-fit\"><header><h3>RMS residual, fit data</h3></header></article>".into(),
                "<article class=\"vr-card\" data-card=\"fit-rms-unseen\"><header><h3>RMS residual, unseen data</h3></header></article>".into(),
            ],
            coverage_section: None,
            coverage_card: coverage.map(|h| {
                format!("<article class=\"vr-card\" data-card=\"fit-coverage\"><header><h3>{h}</h3></header></article>")
            }),
            table: String::new(),
            plot: String::new(),
            sidecar: String::new(),
            inline: String::new(),
        }
        };
        let titles = |html: &str| -> Vec<String> {
            html.split("<h3>")
                .skip(1)
                .map(|t| t[..t.find("</h3>").unwrap()].to_string())
                .collect()
        };
        let with = layer_html(
            &d,
            Some(&page(Some(
                "empyrean: predictions outside the stated ellipse",
            ))),
        );
        let t = titles(&with);
        let at = |name: &str| {
            t.iter()
                .position(|x| x == name)
                .unwrap_or_else(|| panic!("{name} missing from {t:?}"))
        };
        assert!(
            at("Propagation vs JPL") < at("Ephemeris vs JPL")
                && at("Ephemeris vs JPL") < at("Channel fidelity")
        );
        assert!(at("Channel fidelity") < at("RMS residual, fit data"));
        assert!(at("RMS residual, fit data") < at("RMS residual, unseen data"));
        assert!(
            at("RMS residual, unseen data")
                < at("empyrean: predictions outside the stated ellipse")
        );
        assert!(at("empyrean: predictions outside the stated ellipse") < at("Propagation timing"));
        assert!(
            at("Propagation timing") < at("Ephemeris timing")
                && at("Ephemeris timing") < at("Orbit determination timing")
        );
        assert_eq!(t.len(), 9, "{t:?}");
        assert!(
            !t.iter().any(|x| x == "Orbit determination vs JPL"),
            "{t:?}"
        );
        assert!(with.contains("vr-cards g9"));
        let bare = layer_html(&d, Some(&page(None)));
        let t = titles(&bare);
        assert_eq!(t.len(), 9, "{t:?}");
        assert!(t.iter().any(|x| x.starts_with("Uncertainty")), "{t:?}");
        let old = layer_html(&d, None);
        assert!(
            !old.contains("vr-cards g9")
                && titles(&old)
                    .iter()
                    .any(|x| x == "Orbit determination vs JPL")
        );
    }

    /// Each object's catalog epoch and the zero-propagation check come from the
    /// dt = 0 row's catalog state and Horizons' at that epoch; the lede states the
    /// span of epochs when they differ, and the disclosure lists every object.
    #[test]
    fn the_lede_states_the_catalog_epochs_and_the_zero_propagation_check() {
        let (mut rows, cmps) = fixture();
        let mut n = 0;
        for r in rows
            .iter_mut()
            .filter(|r| r.channel == "core" && r.test_type == "propagation" && r.dt_days == 0.0)
        {
            n += 1;
            r.epoch_mjd_tdb = 55562.0 + 1000.0 * n as f64;
            r.ic_pos_au = Some([1.0, 0.0, 0.0]);
            r.ref_pos_au = Some([1.0 + 1e-8, 0.0, 0.0]);
            r.ref_vel_au_d = Some([0.0, 0.01, 0.0]);
        }
        assert!(n >= 2, "the fixture has propagation rows at dt = 0");
        let checks = catalog_checks(&rows);
        assert!(checks.len() >= 2);
        let km = 1e-8 * crate::compare::AU_KM;
        for c in &checks {
            assert!((c.offset_km - km).abs() < 1e-6, "{c:?}");
            let speed = 0.01 * crate::compare::AU_KM / 86_400.0;
            assert!((c.offset_seconds - km / speed).abs() < 1e-6, "{c:?}");
        }
        let d = summary_for(&rows, &cmps);
        assert_eq!(d.run.catalog, checks);
        let html = layer_html(&d, None);
        // The scope line states the run's size only; the epoch table is in empyrean's section at
        // the end of the report, one row per object.
        assert!(
            !html.contains("catalog epochs MJD") && !html.contains("vr-catalog"),
            "{html}"
        );
        let fold = catalog_html(&checks);
        assert!(
            fold.starts_with("<details class=\"vr-catalog\"><summary>epoch per object"),
            "{fold}"
        );
        assert_eq!(fold.matches("<tr><td>").count(), checks.len());
        let page = render(&rows, &cmps, None);
        let section = between(&page, "id=\"run-empyrean\"", "id=\"run-");
        assert!(
            section.contains(&fold),
            "the epoch table is in empyrean's section"
        );
        // Rows without a catalog state carry no fold.
        let (rows, cmps) = fixture();
        let d = summary_for(&rows, &cmps);
        assert!(d.run.catalog.is_empty());
        assert!(catalog_html(&d.run.catalog).is_empty());
    }

    /// The type scale: no text under 11 px in the new layer, three families, a
    /// one-column stack at phone width.
    #[test]
    fn the_layer_type_scale_and_phone_stack() {
        for line in SUMMARY_CSS.lines() {
            let mut rest = line;
            while let Some(i) = rest.find("font-size:") {
                let v = rest[i + 10..].trim_start();
                let px: f64 = v
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || *c == '.')
                    .collect::<String>()
                    .parse()
                    .unwrap_or_else(|_| panic!("a font-size without px in `{line}`"));
                assert!(px >= 11.0, "text under 11 px in the layer: `{line}`");
                rest = &rest[i + 10..];
            }
        }
        for face in ["--ed-font-display", "--ed-font-body", "--ed-font-mono"] {
            assert!(SUMMARY_CSS.contains(face), "{face} is not used");
        }
        let phone = between(SUMMARY_CSS, "@media (max-width: 700px)", "\n  }\n");
        assert!(phone.contains(".vr-cards { grid-template-columns: minmax(0, 1fr); }"));
        assert!(
            !SUMMARY_CSS.contains("#fff") && !SUMMARY_CSS.contains("rgb("),
            "colours come from tokens"
        );
    }

    #[test]
    fn axis_labels_carry_units_never_bare_exponents() {
        assert_eq!(axis_text(GridAxis::PropKm, -3), "1 m");
        assert_eq!(axis_text(GridAxis::PropKm, 6), "10⁶ km");
        assert_eq!(axis_text(GridAxis::EphMas, -3), "1 µas");
        assert_eq!(axis_text(GridAxis::EphMas, 3), "1\u{2033}");
        assert_eq!(axis_text(GridAxis::TimingMs, 0), "1 ms");
        assert_eq!(axis_text(GridAxis::TimingMs, 5), "100 s");
        assert_eq!(axis_text(GridAxis::TimingMs, -2), "10 µs");
    }

    // ───────── runner path prefix ─────────

    #[test]
    fn the_runner_work_directory_prefix_is_shortened_once_everywhere() {
        let real = "/home/runner/work/empyrean-validation/empyrean-validation/empyrean-validation/runners/sigmafill/veres2017_sigma_table.csv";
        assert_eq!(
            shorten_runner_path(real),
            "…/empyrean-validation/runners/sigmafill/veres2017_sigma_table.csv"
        );
        assert_eq!(
            shorten_runner_path(
                "file /home/runner/work/r/r/a.py line 3 and /home/runner/work/q/q/b.py"
            ),
            "file …/a.py line 3 and …/b.py"
        );
        assert_eq!(shorten_runner_path("/Users/runner/work/x/x/y"), "…/y");
        // Nothing else changes: other paths, one-segment prefixes and the tool's
        // own punctuation (an em dash) stay as written.
        for keep in [
            "/home/runner/work/a/b/c.py",
            "/home/other/work/a/a/c.py",
            "/home/runner/work/only",
            "failed — see /usr/lib/x.py",
            "",
        ] {
            assert_eq!(shorten_runner_path(keep), keep);
        }
        // The HTML escape and the dataset projection both apply it.
        assert_eq!(
            attr_escape(&format!("<{real}>")),
            "&lt;…/empyrean-validation/runners/sigmafill/veres2017_sigma_table.csv&gt;"
        );
        let mut r = ValidationResult::empty();
        r.notes = format!("could not read {real}");
        r.object = "X".to_string();
        let ds = project_dataset_json(&[r], false).unwrap();
        assert!(!ds.contains("/home/runner"), "{ds}");
        assert!(ds.contains("could not read …/empyrean-validation/runners/"));
    }

    /// A failed fit whose note carries the runner path shows it shortened on the page.
    #[test]
    fn a_failed_fit_note_is_shown_without_the_runner_prefix() {
        let (mut rows, cmps) = fixture();
        for r in rows.iter_mut().filter(|r| {
            r.channel == "rust" && r.test_type == "orbit_determination" && r.object == "Vesta"
        }) {
            r.notes = "no fixture at /home/runner/work/empyrean-validation/empyrean-validation/fixtures/psv/Vesta.psv".to_string();
        }
        let html = render(&rows, &cmps, None);
        if let Some(i) = html.find("/home/runner/work") {
            panic!(
                "a runner path is on the page: {}",
                &html[i.saturating_sub(200)..i + 120]
            );
        }
        assert!(html.contains("no fixture at …/fixtures/psv/Vesta.psv"));
    }

    /// A layup arc with no flag is named by the error layup wrote, whole, never by "no flag
    /// recorded". Mutation: restore `unwrap_or("no flag recorded")` and the detail names no error.
    #[test]
    fn a_layup_arc_with_an_error_and_no_flag_is_named_by_its_error() {
        let (mut rows, cmps) = fixture();
        for r in rows.iter_mut().filter(|r| {
            r.channel == "core" && r.test_type == "orbit_determination" && r.object == "Eros"
        }) {
            r.layup_flag = None;
            r.layup_flag_name = None;
            r.layup_error = Some("orbitfit exit 1: ValueError: too many rows".to_string());
        }
        let d = summary_for(&rows, &cmps);
        let layup = d
            .exceptions
            .iter()
            .find(|c| c.kind == ExceptionKind::LayupNotConverged)
            .unwrap();
        let detail = layup.detail.join(" | ");
        assert!(
            detail.contains("orbitfit exit 1: ValueError: too many rows 1")
                && !detail.contains("no flag recorded"),
            "{detail}"
        );
    }

    /// One σ_eq: the Uncertainty card, the by-object table and the OD card's combined metric
    /// read the one Cartesian score the run carries for empyrean, not the sidecar's Keplerian
    /// one. Mutation: drop the call to `unify_sigma_eq` in `generate_report_corrected` and the
    /// page shows the sidecar value; drop the override in `unify_sigma_eq` and this fails.
    #[test]
    fn one_sigma_eq_on_the_uncertainty_card_and_the_od_table() {
        let (mut rows, cmps) = fixture();
        for r in rows.iter_mut().filter(|r| {
            r.channel == "core"
                && r.test_type == "orbit_determination"
                && r.propagation_uncertainty.is_none()
                && r.object == "Eros"
        }) {
            let mut m = r.fit_vs_jpl.take().unwrap_or_default();
            m.insert(
                "empyrean".to_string(),
                crate::schema::FitVsJpl {
                    epoch_mjd_tdb: 61200.0,
                    fit_epoch_mjd_tdb: 61200.0,
                    offset_km: Some(1.0),
                    k: 6,
                    sigma_jpl: Some(0.5),
                    sigma_combined: Some(0.25),
                    position_only: false,
                    treatment: String::new(),
                    empyrean_offset_km: None,
                    jpl_nongrav: false,
                    note: None,
                },
            );
            r.fit_vs_jpl = Some(m);
        }
        let side = cmps
            .iter()
            .find(|c| c.object == "Eros")
            .unwrap()
            .sigma_equiv_combined;
        assert!((side - 0.25).abs() > 0.1, "the sidecar differs: {side}");
        let mut cmps = cmps;
        let mut ghost = cmps[0].clone();
        ghost.object = "Ghost".to_string();
        cmps.push(ghost);
        let u = unify_sigma_eq(&rows, &cmps);
        let eros = u.iter().find(|c| c.object == "Eros").unwrap();
        assert_eq!(eros.sigma_equiv_combined, 0.25);
        // An object with no Cartesian score has none (NaN), never the Keplerian one.
        let other = u.iter().find(|c| c.object == "Ghost").unwrap();
        assert!(other.sigma_equiv_combined.is_nan());
        // The page's table cell reads the Cartesian score.
        let html = render(&rows, &cmps, None);
        assert!(
            html.contains("converged · σ_eq 0.25"),
            "the table shows the Cartesian σ_eq"
        );
        assert!(!html.contains(&format!("converged · σ_eq {side:.2}")));
        // A run with no Cartesian score at all has no σ_eq anywhere (never the Keplerian one),
        // and s12 says so from the run.
        let bare: Vec<ValidationResult> = Vec::new();
        let none = unify_sigma_eq(&bare, &cmps);
        assert!(none.iter().all(|c| c.sigma_equiv_combined.is_nan()));
        let s12 = build_covariance_realism_html(&bare, &none);
        assert!(
            s12.contains("title=\"this run carries no Cartesian fit_vs_jpl score")
                && s12.contains(">σ_eq withheld</div>")
        );
        let with = build_covariance_realism_html(&rows, &u);
        assert!(!with.contains("this run carries no Cartesian fit_vs_jpl score"));
        let _ = u;
    }

    /// Every text block of the page: the text between block-level tags, outside scripts, styles and
    /// plots. `opened` reads the folds' bodies too; without it a closed fold is its summary line.
    fn text_blocks(html: &str, opened: bool) -> Vec<String> {
        let mut out = Vec::new();
        let (mut cur, mut rest) = (String::new(), &html[html.find("<body").unwrap_or(0)..]);
        // Open folds, innermost last: true while inside that fold's summary.
        let mut folds: Vec<bool> = Vec::new();
        while let Some(lt) = rest.find('<') {
            if folds.iter().all(|in_summary| *in_summary) {
                cur.push_str(&rest[..lt]);
            }
            rest = &rest[lt..];
            let end = if rest.starts_with("<!--") {
                rest.find("-->").map_or(rest.len(), |i| i + 3)
            } else {
                rest.find('>').map_or(rest.len(), |i| i + 1)
            };
            let tag = &rest[1..end];
            let closing = tag.starts_with('/');
            let name: String = tag
                .trim_start_matches('/')
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect();
            rest = &rest[end..];
            match (name.as_str(), closing) {
                ("script" | "style" | "svg", false) => {
                    let close = format!("</{name}>");
                    rest = rest.find(&close).map_or("", |i| &rest[i + close.len()..]);
                }
                ("details", false) => folds.push(opened || tag.contains(" open")),
                ("details", true) => {
                    folds.pop();
                }
                ("summary", _) => {
                    if let Some(f) = folds.last_mut() {
                        *f = opened || !closing;
                    }
                }
                _ => {}
            }
            if !matches!(
                name.as_str(),
                "span" | "b" | "i" | "code" | "small" | "em" | "strong" | "sub" | "sup"
            ) {
                // An entity is one character on the page.
                let mut text = String::new();
                for (i, part) in cur.split('&').enumerate() {
                    match part.split_once(';') {
                        Some((e, tail)) if i > 0 && e.len() <= 7 && !e.contains(' ') => {
                            text.push('.');
                            text.push_str(tail);
                        }
                        _ => text.push_str(part),
                    }
                }
                let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
                if !text.is_empty() {
                    out.push(text);
                }
                cur.clear();
            }
        }
        out
    }

    /// Owner, 2026-12-25: the report is plots and tables, and one section per runner at the end.
    /// So outside those sections no text block, a fold's body included, is longer than a label
    /// (`MAX_BLOCK` characters) or a sentence, there is no Method note, and the references and the
    /// citation are the only prose. In a runner's section a caveat is one short sentence. Mutation:
    /// print the refused rows' messages, a tool's orbit-determination notes, or a line under a
    /// table, and this fails with the text it found.
    #[test]
    fn the_report_is_plots_and_tables_with_the_words_in_the_runner_sections() {
        const MAX_BLOCK: usize = 100;
        // The reader sees what it must: a long cell is found, and a closed fold's body only when
        // it is asked to open the folds.
        let long = "word ".repeat(60);
        let probe = format!(
            "<body><td>{long}</td><details><summary>Method</summary><div>{long}</div></details><p>end</p>"
        );
        assert_eq!(text_blocks(&probe, false).len(), 3);
        assert_eq!(text_blocks(&probe, true).len(), 4);

        let (rows, cmps) = fixture();
        let html = render(&rows, &cmps, None);
        let refused: Vec<crate::schema::RefusedRow> = ["Apophis", "Eros"]
            .iter()
            .map(|o| crate::schema::RefusedRow {
                object: o.to_string(),
                test_type: "ephemeris".to_string(),
                propagation_uncertainty: "none".to_string(),
                dt_days: 0.0,
                observer: None,
                force_model: "standard".to_string(),
                reason: format!("empyrean FAIL ({long})"),
            })
            .collect();
        let refusals = format!(
            "<body>{}<p>",
            super::super::cards::refused_messages_html(&refused)
        );
        let runners = html
            .find("<div class=\"part-head\" id=\"appendix\">")
            .unwrap();
        let after = html.find("<div class=\"section\" id=\"s13\"").unwrap();
        assert!(runners < after);
        let body = text_blocks(&format!("{}<p>", &html[..runners]), true);
        assert!(body.len() > 200, "the page was read: {} blocks", body.len());
        for text in body.into_iter().chain(text_blocks(&refusals, true)) {
            let n = text.chars().count();
            assert!(n <= MAX_BLOCK, "{n} characters: {text}");
            assert!(text != "Method", "a Method note is back");
            // Words closed by a full stop are a sentence, not a label (`orbit det.` is one).
            assert!(
                !(text.ends_with('.') && text.split(' ').count() > 3),
                "a sentence in the body: {text}"
            );
        }
        let section = text_blocks(&format!("<body>{}<p>", &html[runners..after]), true);
        for text in section {
            let n = text.chars().count();
            assert!(n <= 110, "{n} characters in a runner section: {text}");
        }
        for name in ["empyrean", "ASSIST", "find_orb", "GRSS"] {
            assert!(
                html[runners..after].contains(&format!("<div class=\"section-title\">{name} ")),
                "{name} has a section"
            );
        }
        assert!(html[runners..after].contains("<div class=\"panel-title\">Caveats</div>"));
    }

    /// Every fact a removed pill carried is findable below Part 1, and the pills are gone.
    /// Mutations: drop the excused cell reason, the layup tally, the declined line, the
    /// not-on-the-card lines or the OrbFit seed text and its assert fails.
    #[test]
    fn the_pills_are_gone_and_every_fact_is_homed_below() {
        let (mut rows, cmps) = fixture();
        oorb_sky_not_compared(&mut rows);
        let html = render(&rows, &cmps, None);
        let layer = between(&html, "<section class=\"vr-layer\"", "</section>");
        assert!(!layer.contains("vr-chip") && !layer.contains("vr-fold"));
        // Apophis: the headline and the cell.
        assert!(
            html.contains(&format!("(Apophis + radar, excused on {EMPYREAN_VERSION})")),
            "headline"
        );
        assert!(
            html.contains(&format!("no fit: excused on {EMPYREAN_VERSION}")),
            "cell title"
        );
        // layup's flag tally on its headline.
        assert!(
            html.contains("; no fit: 1 buildup failed, 1 no root converged; "),
            "layup tally"
        );
        // The declined radar rows, in empyrean's caveats.
        assert!(html.contains("<li>The core reference declined 2 radar rows.</li>"));
        // OpenOrb's sky positions are not Horizons' quantity: a row of dashes with the reason.
        assert!(
            html.contains(">OpenOrb</td><td class=\"r1c\"><span title=\"sky convention differs"),
            "OpenOrb's dash row"
        );
        // Radar-informed σ_eq is withheld with the run's reason, on the panel headline's hover.
        assert!(html.contains("σ_eq withheld, JPL used radar: Apophis ("));
        // The gravity model of every tool is in its section.
        assert!(
            html.contains("DE440 + JPL&#39;s 16 from BC-405 (fits: all 300)")
                || html.contains("DE440 + JPL's 16 from BC-405 (fits: all 300)")
        );
    }

    /// A two-observation no-fit cell says its fits vary run to run. Mutation: drop the
    /// `MIN_OBS_FOR_A_REPEATABLE_FIT` branch in `external_od_arcs`.
    #[test]
    fn a_two_observation_no_fit_cell_says_it_varies_run_to_run() {
        let (mut rows, cmps) = fixture();
        for x in rows.iter_mut().filter(|x| {
            x.channel == "core" && x.test_type == "orbit_determination" && x.object == "Bennu"
        }) {
            x.findorb_n_obs_used = Some(2);
            x.findorb_n_obs_rejected = Some(881);
        }
        let html = render(&rows, &cmps, None);
        assert!(
            html.contains("-observation fits vary run to run\""),
            "cell title"
        );
    }

    /// OrbFit's settings are exactly what its runner recorded: the report overrides nothing, and
    /// the runner's own text states the start (an IOD-sized offset of JPL's orbit, "needed help to
    /// start"). Mutation: put a rewrite of `seed` back in `config_recorded_subsection` and the
    /// recorded text is replaced and this fails.
    #[test]
    fn orbfits_settings_are_what_the_runner_recorded() {
        const SEED: &str = "an IOD-sized random offset of JPL's orbit (never JPL's orbit), made heliocentric (epoch in TT) by empyrean before the run; neofit2.x refits a prior orbit, so it needed help to start";
        let (mut rows, cmps) = fixture();
        for r in rows.iter_mut().filter(|r| r.channel == "core") {
            r.orbfit_rms_arcsec = Some(0.5);
            let mut m = r.tool_settings.take().unwrap_or_default();
            m.insert(
                "orbfit".to_string(),
                [("seed".to_string(), SEED.to_string())]
                    .into_iter()
                    .collect(),
            );
            r.tool_settings = Some(m);
        }
        let html = render(&rows, &cmps, None);
        assert!(
            html.contains("<code>OrbFit</code>") || html.contains(">OrbFit<"),
            "an OrbFit subsection"
        );
        assert!(!html.contains("the catalog state made heliocentric"));
        assert!(html.contains("neofit2.x refits a prior orbit, so it needed help to start"));
    }
}
