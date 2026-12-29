//! Part 2: every tool on every axis, by population and by object.
//!
//! Each table is drawn from a card ([`super::cards::LflCard`]): the same tools, the same cells and
//! the same reasons for a gap, so a table and the card above it cannot disagree and a tool that
//! reaches a card is in the tables with nothing added here. Tables only (owner, 2026-12-25).

use std::collections::BTreeSet;

use super::cards::{LflCard, LflRow};
use super::summary::Cards;
use super::{
    GRID_SCROLL_STICKY, GridAxis, HATCH_NOT_ATTEMPTED, HATCH_NOT_COMPARED, OdPanelSet, attr_escape,
    build_convergence_matrix_html, build_part2_timing_t1, fold_per_object, od_group_counts,
    part1_section, part2_cell, percentile,
};
use crate::schema::ValidationResult;

/// `(population, its objects)`, in the report's population order, worst first inside a population.
type Blocks<'a> = [(&'a str, Vec<&'a str>)];

/// One column of a table: a row of the card, or a tool the card names as not compared.
enum Column<'a> {
    Row(&'a LflRow),
    NotCompared { label: &'a str, why: &'a str },
}

impl Column<'_> {
    fn label(&self) -> &str {
        match self {
            Column::Row(r) => &r.label,
            Column::NotCompared { label, .. } => label,
        }
    }

    /// The median of the column's cells over `objects` (`None`: every object) and how many of
    /// those objects have a cell.
    fn median(&self, objects: Option<&BTreeSet<&str>>) -> Option<(f64, usize)> {
        let Column::Row(r) = self else { return None };
        let of: Vec<&((String, i64), f64)> = r
            .values
            .iter()
            .filter(|((o, _), _)| objects.is_none_or(|set| set.contains(o.as_str())))
            .collect();
        let mut v: Vec<f64> = of.iter().map(|(_, v)| *v).collect();
        if v.is_empty() {
            return None;
        }
        let n = of
            .iter()
            .map(|((o, _), _)| o)
            .collect::<BTreeSet<_>>()
            .len();
        Some((percentile(&mut v, 0.5), n))
    }

    /// Why the column has no cell for any of `objects`: the card's own reason.
    fn why(&self, objects: &BTreeSet<&str>) -> String {
        match self {
            Column::NotCompared { why, .. } => format!("{HATCH_NOT_COMPARED}: {why}"),
            Column::Row(r) => {
                let whys: BTreeSet<&str> = r
                    .not_run_why
                    .iter()
                    .filter(|g| g.objects.iter().any(|o| objects.contains(o.as_str())))
                    .map(|g| g.population.as_str())
                    .collect();
                if whys.is_empty() {
                    HATCH_NOT_COMPARED.to_string()
                } else {
                    let whys: Vec<&str> = whys.into_iter().collect();
                    format!("{HATCH_NOT_COMPARED}: {}", whys.join("; "))
                }
            }
        }
    }

    fn cell(&self, axis: GridAxis, objects: Option<&BTreeSet<&str>>, count: bool) -> String {
        match self.median(objects) {
            Some((m, n)) => part2_cell(axis, Some(m), false, count.then_some(n)),
            None => format!(
                "<td class=\"gc hatch\" title=\"{}\"></td>",
                attr_escape(&self.why(objects.unwrap_or(&BTreeSet::new())))
            ),
        }
    }
}

/// empyrean, then the card's tools in its order, then the tools it names as not compared.
fn columns(card: &LflCard) -> Vec<Column<'_>> {
    std::iter::once(&card.empyrean)
        .chain(&card.tools)
        .map(Column::Row)
        .chain(
            card.not_compared
                .iter()
                .map(|(label, why)| Column::NotCompared { label, why }),
        )
        .collect()
}

/// The quantity and unit a table's cells are in: the corner of its header.
fn quantity(axis: GridAxis) -> &'static str {
    match axis {
        GridAxis::EphMas => "sky offset <span class=\"u\">(mas)</span>",
        GridAxis::TimingMs => "time <span class=\"u\">(ms)</span>",
        _ => "offset <span class=\"u\">(km)</span>",
    }
}

fn head(axis: GridAxis, reading: &str, cols: &[Column<'_>]) -> String {
    let ths: String = cols
        .iter()
        .map(|c| format!("<th>{}</th>", attr_escape(c.label())))
        .collect();
    format!(
        "<thead><tr><th class=\"gobj\" title=\"{reading}\">{}</th>{ths}</tr></thead>",
        quantity(axis)
    )
}

/// One card by population: each tool's median over the cells behind its number on the card, and
/// the objects they cover. The first row is the card's own median.
fn by_population(card: &LflCard, axis: GridAxis, blocks: &Blocks<'_>, id: &str) -> String {
    let cols = columns(card);
    let mut h = format!(
        "<div class=\"{GRID_SCROLL_STICKY}\"><table class=\"agrid r2grid\" id=\"{id}\">{}<tbody>",
        head(
            axis,
            "median by population, and the objects behind it",
            &cols
        )
    );
    let all = std::iter::once(("all", None)).chain(
        blocks
            .iter()
            .map(|(pop, objs)| (*pop, Some(objs.iter().copied().collect::<BTreeSet<&str>>()))),
    );
    for (name, objects) in all {
        let cells: String = cols
            .iter()
            .map(|c| c.cell(axis, objects.as_ref(), true))
            .collect();
        h.push_str(&format!(
            "<tr class=\"gsub\"><td class=\"gtool\">{}</td>{cells}</tr>",
            attr_escape(name)
        ));
    }
    h.push_str("</tbody></table></div>");
    h
}

/// One card by object: each tool's median over the object's cells.
fn by_object(card: &LflCard, axis: GridAxis, blocks: &Blocks<'_>, id: &str) -> String {
    let cols = columns(card);
    let mut h = format!(
        "<div class=\"{GRID_SCROLL_STICKY}\"><table class=\"agrid r3grid\" id=\"{id}\">{}<tbody>",
        head(axis, "median over the object's horizons", &cols)
    );
    for (pop, objs) in blocks {
        h.push_str(&format!(
            "<tr class=\"gpophdr\"><td class=\"gpopname\" colspan=\"{}\">{} ({})</td></tr>",
            cols.len() + 1,
            attr_escape(pop),
            objs.len()
        ));
        for obj in objs {
            let one: BTreeSet<&str> = [*obj].into();
            let cells: String = cols
                .iter()
                .map(|c| c.cell(axis, Some(&one), false))
                .collect();
            h.push_str(&format!(
                "<tr class=\"gobjr\"><td class=\"gobjname2\">{}</td>{cells}</tr>",
                attr_escape(obj)
            ));
        }
    }
    h.push_str("</tbody></table></div>");
    fold_per_object(h)
}

/// Arcs fit of arcs, every fitter by population: the counts of the arcs panels in Part 1.
fn arcs_by_population(od: &OdPanelSet<'_>) -> String {
    let ths: String = od
        .panels
        .iter()
        .map(|p| format!("<th class=\"od-d\">{}</th>", attr_escape(p.tool_label)))
        .collect();
    let mut h = format!(
        "<div class=\"grid-scroll\"><table class=\"agrid odgrid\" id=\"od-arcs-pop\"><thead><tr><th class=\"gobj\" title=\"arcs fit of arcs, one per object and arc\">arcs fit</th>{ths}</tr></thead><tbody>"
    );
    let cell = |fit: usize, tried: usize, total: usize| {
        if tried == 0 {
            format!("<td class=\"od-d hatch\" title=\"{HATCH_NOT_ATTEMPTED}\"></td>")
        } else {
            format!("<td class=\"od-d\">{fit}/{total}</td>")
        }
    };
    let row = |name: &str, cells: String| {
        format!(
            "<tr class=\"gobjrow\"><td class=\"gobjname\">{}</td>{cells}</tr>",
            attr_escape(name)
        )
    };
    let all: String = od
        .panels
        .iter()
        .map(|p| {
            let c = &p.counts;
            cell(c.fit, c.fit + c.not_converged, c.total())
        })
        .collect();
    h.push_str(&row("all", all));
    for (pop, objs) in &od.block_order {
        let cells: String = od
            .panels
            .iter()
            .map(|p| {
                let c = od_group_counts(&p.optical, &p.radar, objs, &od.radar_objs);
                cell(c.fit, c.fit + c.not_converged, c.total())
            })
            .collect();
        h.push_str(&row(pop, cells));
    }
    h.push_str("</tbody></table></div>");
    h
}

/// The three sections of Part 2, from the cards.
pub(super) fn sections_html(
    results: &[ValidationResult],
    cards: &Cards,
    od: &OdPanelSet<'_>,
    blocks: &Blocks<'_>,
) -> String {
    let (km, mas, ms) = (GridAxis::PropKm, GridAxis::EphMas, GridAxis::TimingMs);
    let accuracy = &cards.orbit_determination.accuracy;
    let section = |id: &str, num: &str, title: &str, a: String, b: String, c: String| {
        part1_section(id, num, title, title, "", &a, &b, &c, "")
    };
    [
        section(
            "s-prop",
            "2.1",
            "Propagation",
            by_object(&cards.propagation, km, blocks, "p2-prop-obj"),
            by_population(&cards.propagation, km, blocks, "p2-prop-pop"),
            format!(
                "<!--LFL:s-prop-c-->{}{}{}",
                build_part2_timing_t1(results),
                by_population(&cards.propagation_timing, ms, blocks, "t2-prop-time"),
                by_object(&cards.propagation_timing, ms, blocks, "g1-prop-time"),
            ),
        ),
        section(
            "s-eph",
            "2.2",
            "Ephemeris",
            by_object(&cards.ephemeris, mas, blocks, "p2-eph-obj"),
            by_population(&cards.ephemeris, mas, blocks, "p2-eph-pop"),
            format!(
                "<!--LFL:s-eph-c-->{}{}",
                by_population(&cards.ephemeris_timing, ms, blocks, "t2-eph-time"),
                by_object(&cards.ephemeris_timing, ms, blocks, "g2-eph-time"),
            ),
        ),
        section(
            "s-od",
            "2.3",
            "Orbit determination",
            by_object(accuracy, km, blocks, "p2-od-obj"),
            format!(
                "{}{}{}",
                by_population(accuracy, km, blocks, "p2-od-pop"),
                arcs_by_population(od),
                // Object and arc by every fitter, each fit with its iteration count or its status.
                fold_per_object(build_convergence_matrix_html(results)),
            ),
            format!(
                "<!--LFL:s-od-c-->{}{}",
                by_population(&cards.orbit_determination_timing, ms, blocks, "t2-od-time"),
                by_object(&cards.orbit_determination_timing, ms, blocks, "g3-od-time"),
            ),
        ),
    ]
    .concat()
}

#[cfg(test)]
mod tests {
    use super::super::cards::Unit;
    use super::*;

    fn row(slug: &str, label: &str, values: &[(&str, i64, f64)]) -> LflRow {
        let mut v: Vec<f64> = values.iter().map(|(_, _, x)| *x).collect();
        LflRow {
            slug: slug.into(),
            label: label.into(),
            qualifier: None,
            stat: super::super::cards::stats(&v, Unit::Km),
            emp_same: None,
            objects: 0,
            cells: values.len(),
            values: values
                .iter()
                .map(|(o, dt, x)| ((o.to_string(), *dt), *x))
                .collect(),
            closer_cells: None,
            tie_cells: None,
            farther_cells: None,
            not_run: Vec::new(),
            not_run_why: Vec::new(),
            note: Some(format!("{}", percentile(&mut v, 0.5))),
            within_bound: None,
            lines: Vec::new(),
            od: None,
            needed_help: false,
        }
    }

    fn card() -> LflCard {
        let mut kete = row("kete", "kete", &[("A", 30, 2.0), ("A", 60, 4.0)]);
        kete.not_run_why = vec![super::super::cards::NotRun {
            population: "force model not supported: DT".into(),
            objects: vec!["B".into()],
        }];
        LflCard {
            anchor: "s02".into(),
            title: String::new(),
            subtitle: String::new(),
            unit: Unit::Km,
            total: 2,
            cell_label: String::new(),
            empyrean_notes: Vec::new(),
            axis: None,
            empyrean: row(
                "empyrean",
                "empyrean",
                &[("A", 30, 1.0), ("A", 60, 3.0), ("B", 30, 9.0)],
            ),
            tools: vec![kete],
            not_compared: vec![("OpenOrb".into(), "sky convention differs".into())],
        }
    }

    fn cells<'a>(html: &'a str, name: &str) -> Vec<&'a str> {
        let at = html
            .find(&format!("\">{name}</td>"))
            .unwrap_or_else(|| panic!("{name}"));
        let tr = &html[at..at + html[at..].find("</tr>").unwrap()];
        tr.split("<td").skip(1).collect()
    }

    /// A table is the card: the first row is each tool's median on the card, every tool of the card
    /// has a column, one the card does not compare is hatched with the card's words, and so is a
    /// population a tool ran nothing of. Mutation: list the tools by hand and the last two fail.
    #[test]
    fn a_table_has_every_tool_of_its_card_and_the_cards_own_numbers() {
        let blocks: Vec<(&str, Vec<&str>)> = vec![("NEO", vec!["A"]), ("Comet", vec!["B"])];
        let html = by_population(&card(), GridAxis::PropKm, &blocks, "x");
        for th in ["<th>empyrean</th>", "<th>kete</th>", "<th>OpenOrb</th>"] {
            assert!(html.contains(th), "{th}");
        }
        assert!(html.contains(">offset <span class=\"u\">(km)</span></th>"));
        let all = cells(&html, "all");
        assert!(
            all[0].contains("title=\"3.00 km\"") && all[0].contains("n 2"),
            "{}",
            all[0]
        );
        assert!(
            all[1].contains("title=\"3.00 km\"") && all[1].contains("n 1"),
            "{}",
            all[1]
        );
        assert!(all[2].contains("hatch") && all[2].contains("sky convention differs"));
        let comet = cells(&html, "Comet");
        assert!(comet[0].contains("title=\"9.00 km\""), "{}", comet[0]);
        assert!(comet[1].contains("hatch") && comet[1].contains("force model not supported: DT"));
        // By object: the same cells, folded.
        let html = by_object(&card(), GridAxis::PropKm, &blocks, "y");
        assert!(html.starts_with("<details") && cells(&html, "A")[1].contains("3.00 km"));
        assert!(cells(&html, "B")[1].contains("force model not supported: DT"));
    }
}
