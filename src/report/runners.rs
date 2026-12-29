//! The end of the report: one section per runner, empyrean first.
//!
//! The report's body is plots and tables only (owner, 2026-12-25). Everything about HOW a number was
//! made is here, once per runner: the calls the runner times, the configuration the run recorded,
//! the rows it did not run, and its caveats. A setting is printed by its head with the runner's own
//! words on hover; a caveat is one short sentence, held to [`CAVEAT_MAX`] by a test.

use std::collections::{BTreeMap, BTreeSet};

use super::{assist_version, attr_escape, cards, cfg_not_recorded, recorded_tool_version};
use crate::adapter::{ALL_NG_TERMS, NgTerm, OdModel, ToolContract};
use crate::schema::ValidationResult;

/// The runners in the order the report prints them: (id, name). The id is the `runners/` directory
/// name; `empyrean` stands for every distribution channel.
pub(super) const RUNNERS: [(&str, &str); 11] = [
    ("empyrean", "empyrean"),
    ("assist", "ASSIST"),
    ("findorb", "find_orb"),
    ("layup", "layup"),
    ("orbfit", "OrbFit"),
    ("grss", "GRSS"),
    ("kete", "kete"),
    ("jorbit", "jorbit"),
    ("oorb", "OpenOrb"),
    ("adam-core-rust", "adam-core (Rust API)"),
    ("adam-core", "adam-core (Python)"),
];

/// How one runner calls its tool, and what a reader has to know about the numbers.
pub(super) struct RunnerNotes {
    pub id: &'static str,
    /// The file that makes the calls, from the repository root.
    pub file: &'static str,
    /// (axis, the timed call as the page prints it, the text of the call in `file`).
    pub calls: &'static [(&'static str, &'static str, &'static str)],
    /// Caveats no contract states. Those a contract states are derived ([`contract_caveats`]).
    pub caveats: &'static [&'static str],
}

/// The longest a caveat may be, in characters.
#[cfg(test)]
const CAVEAT_MAX: usize = 110;

const OWN_SKY: &str = "Its sky positions include solar light deflection and Horizons' do not: ephemerides not compared.";

pub(super) const NOTES: [RunnerNotes; 11] = [
    RunnerNotes {
        id: "empyrean",
        file: "runners/rust/src/runner.rs",
        calls: &[
            ("propagation", "Context::propagate", "ctx.propagate("),
            (
                "ephemeris",
                "Context::generate_ephemeris",
                "ctx.generate_ephemeris(",
            ),
            (
                "orbit determination",
                "Context::determine",
                "ctx.determine(",
            ),
        ],
        caveats: &[
            "Timed with close-approach detection off, as the other tools detect nothing.",
            "σ_eq treats the two fits as independent; they share observations, so it reads low.",
            "σ_eq is withheld where JPL's fit used radar.",
        ],
    },
    RunnerNotes {
        id: "assist",
        file: "runners/assist/run_assist.py",
        calls: &[("propagation", "Simulation.integrate", "sim.integrate(")],
        caveats: &[
            "Timing is the integration alone, without building the simulation.",
            OWN_FORCES,
        ],
    },
    RunnerNotes {
        id: "findorb",
        file: "runners/findorb/run_findorb.py",
        calls: &[(
            "orbit determination",
            "fo OBSERVATIONS -c -d 2",
            "{fo_bin} {obs_file} -c -d 2",
        )],
        caveats: &[
            "Propagates its own fitted orbit, not JPL's state: not on the propagation or ephemeris cards.",
            "Timing includes starting the program.",
        ],
    },
    RunnerNotes {
        id: "layup",
        file: "runners/layup/fit_one.py",
        calls: &[(
            "orbit determination",
            "layup.orbitfit.orbitfit",
            "return orbitfit(",
        )],
        caveats: &["Reports a reduced chi-square and no RMS.", OWN_FORCES],
    },
    RunnerNotes {
        id: "orbfit",
        file: "runners/orbfit/run_orbfit.py",
        calls: &[(
            "orbit determination",
            "neofit2.x < input",
            "neofit2.x < input",
        )],
        caveats: &[],
    },
    RunnerNotes {
        id: "grss",
        file: "runners/grss/run_grss.py",
        calls: &[
            ("propagation", "PropSimulation.integrate", "sim.integrate("),
            ("ephemeris", "PropSimulation.integrate", "sim.integrate("),
            (
                "orbit determination",
                "FitSimulation.filter_lsq",
                "fs.filter_lsq(",
            ),
        ],
        caveats: &[OWN_SKY],
    },
    RunnerNotes {
        id: "kete",
        file: "runners/kete/run_kete.py",
        calls: &[
            ("propagation", "propagate_n_body", "kete.propagate_n_body("),
            ("ephemeris", "propagate_n_body", "kete.propagate_n_body("),
            (
                "initial orbit",
                "initial_orbit_determination",
                "kete.orbit_fitting.initial_orbit_determination(",
            ),
            (
                "orbit determination",
                "fit_orbit",
                "kete.orbit_fitting.fit_orbit(",
            ),
        ],
        caveats: &["Its fit returns no covariance.", OWN_FORCES],
    },
    RunnerNotes {
        id: "jorbit",
        file: "runners/jorbit/run_jorbit.py",
        calls: &[
            ("propagation", "Particle.integrate", "particle.integrate("),
            ("ephemeris", "Particle.ephemeris", "particle.ephemeris("),
        ],
        caveats: &[
            "Ephemerides from the geocentre only: a ground site needs a live Horizons query.",
            OWN_FORCES,
        ],
    },
    RunnerNotes {
        id: "oorb",
        file: "runners/oorb/run_oorb.py",
        calls: &[
            (
                "propagation",
                "pyoorb.oorb_propagation",
                "oorb_propagation(",
            ),
            (
                "ephemeris",
                "pyoorb.oorb_ephemeris_basic",
                "oorb_ephemeris_basic(",
            ),
        ],
        caveats: &[OWN_SKY, OWN_FORCES],
    },
    RunnerNotes {
        id: "adam-core-rust",
        file: "runners/adam-core-rust/src/main.rs",
        calls: &[
            (
                "propagation",
                "AssistPropagator::propagate",
                "assist.propagate(",
            ),
            (
                "ephemeris",
                "AssistPropagator::generate_ephemeris",
                "assist.generate_ephemeris(",
            ),
            ("orbit determination", "run_od", "run_od"),
        ],
        caveats: &[
            "Its profile fills no missing observation sigmas; the suite does, from Vereš et al. 2017.",
            "Observations from space are dropped.",
            OWN_FORCES,
        ],
    },
    RunnerNotes {
        id: "adam-core",
        file: "runners/adam-core/run_adam_core.py",
        calls: &[
            (
                "propagation",
                "ASSISTPropagator.propagate_orbits",
                "prop.propagate_orbits(",
            ),
            (
                "ephemeris",
                "ASSISTPropagator.generate_ephemeris",
                "prop.generate_ephemeris(",
            ),
            ("orbit determination", "run_od", "run_od"),
        ],
        caveats: &["Not on the cards: they show the Rust API of the same release."],
    },
];

/// The terms of JPL's non-gravitational model, as words.
fn term_words(ts: &[NgTerm]) -> String {
    let l: Vec<&str> = ts.iter().map(|t| t.label()).collect();
    match l.as_slice() {
        [init @ .., last] if !init.is_empty() => format!("{} or {last}", init.join(", ")),
        l => l.join(""),
    }
}

/// The caveats a tool's contract states: JPL terms it cannot hold, a start it cannot make, a model
/// its fit does not estimate. Derived, so the section cannot disagree with what the harness does.
pub(super) fn contract_caveats(c: &ToolContract) -> Vec<String> {
    let mut out = Vec::new();
    // A tool that takes JPL's state for a propagation is asked to hold JPL's model there.
    if c.starts_from_state && c.state_out.is_some() {
        let lacks: Vec<NgTerm> = ALL_NG_TERMS
            .iter()
            .copied()
            .filter(|t| !c.holds.contains(t))
            .collect();
        if c.holds.is_empty() {
            out.push("Holds no non-gravitational term.".to_string());
        } else if !lacks.is_empty() {
            out.push(format!("Holds no {} term.", term_words(&lacks)));
        }
    }
    if let Some(s) = c.od_setup {
        if s.needed_help_to_start() {
            out.push(
                "Has no initial orbit determination: fits start from an offset of JPL's orbit."
                    .to_string(),
            );
        }
        match s.model {
            OdModel::GravityOnly => out.push("Fits gravity only.".to_string()),
            OdModel::GravityOnlyByDefault => {
                out.push("Fits gravity only by default.".to_string());
            }
            OdModel::Automatic => {}
        }
    }
    out
}

/// The longest a recorded setting or reason is printed before it is cut.
const SHORT_VALUE: usize = 110;
/// The longest it is before what follows a colon is left to the hover.
const SHORT_BEFORE_COLON: usize = 40;

/// A hash by its first twelve digits; any other word whole.
fn short_digest(word: &str) -> String {
    if word.len() >= 40 && word.chars().all(|c| c.is_ascii_hexdigit()) {
        format!("{}…", &word[..12])
    } else {
        word.to_string()
    }
}

/// A recorded JSON value as words: no quotes, braces or brackets.
fn unwrap_json(full: &str) -> String {
    let t = full.trim();
    if !(t.starts_with('{') || t.starts_with('[')) {
        return t.to_string();
    }
    let bare: String = t.chars().filter(|c| !"{}[]\"".contains(*c)).collect();
    bare.replace(':', " ").replace(',', ", ")
}

/// The head of a recorded text: up to its first parenthesis or semicolon, then, where that is
/// still long, up to its first colon, then cut at [`SHORT_VALUE`] characters.
pub(super) fn short_value(full: &str) -> String {
    let cut = |t: &str, sep: &str| -> String {
        match t.find(sep) {
            Some(i) if i > 0 => t[..i].to_string(),
            _ => t.to_string(),
        }
    };
    let mut t = cut(&cut(&unwrap_json(full), " ("), "; ")
        .split(' ')
        .map(short_digest)
        .collect::<Vec<_>>()
        .join(" ");
    // `30: each object is fit in its own process ...`: the value, then a sentence about it.
    if t.chars().count() > SHORT_BEFORE_COLON {
        t = cut(&t, ": ");
    }
    clip(&t)
}

/// `t`, cut at [`SHORT_VALUE`] characters.
fn clip(t: &str) -> String {
    if t.chars().count() <= SHORT_VALUE {
        return t.to_string();
    }
    let head: String = t.chars().take(SHORT_VALUE - 1).collect();
    format!("{}…", head.trim_end())
}

/// A recorded text as the page prints it: its head, with every word the runner recorded on hover
/// where the head is not all of it.
fn short_value_html(full: &str) -> String {
    let short = short_value(full);
    if short == full {
        return format!("<code>{}</code>", attr_escape(full));
    }
    format!(
        "<code class=\"cut\" title=\"{}\">{}</code>",
        attr_escape(full),
        attr_escape(&short)
    )
}

fn kv(name: &str, value: &str) -> String {
    format!("<tr><td>{}</td><td>{value}</td></tr>", attr_escape(name))
}

fn kv_table(rows: &str) -> String {
    format!(
        "  <div class=\"heatmap-container\"><table class=\"agrid list run-cfg\" data-grid=\"list\"><tbody>{rows}</tbody></table></div>\n"
    )
}

/// The calls a runner times, linked to the file that makes them.
fn call_rows(n: &RunnerNotes) -> String {
    const REPO: &str = "https://github.com/Empyrean-Dynamics/empyrean-validation/blob/main/";
    let mut h = kv(
        "runner",
        &format!(
            "<a href=\"{REPO}{f}\" target=\"_blank\" rel=\"noopener\"><code>{f}</code></a>",
            f = n.file
        ),
    );
    for (axis, call, _) in n.calls {
        h.push_str(&kv(axis, &format!("<code>{}</code>", attr_escape(call))));
    }
    h
}

/// The kind of a reason: the text before its first colon or bracket, so the same reason about
/// different objects is one row.
fn reason_kind(why: &str) -> String {
    let end = [": ", " [", " ("]
        .iter()
        .filter_map(|sep| why.find(sep))
        .filter(|i| *i > 0)
        .min()
        .unwrap_or(why.len());
    short_value(&why[..end])
}

/// The rows a tool named unsupported, one row per kind of reason: how many objects and rows, with
/// every object's own reason on hover. Empty when it ran every row it was handed.
fn not_run_table(results: &[ValidationResult], id: &str) -> String {
    // kind -> (reason -> objects, rows)
    let mut kinds: BTreeMap<String, (BTreeMap<&str, BTreeSet<&str>>, usize)> = BTreeMap::new();
    for r in results {
        if let Some(why) = r.unsupported_by(id) {
            let e = kinds.entry(reason_kind(why)).or_default();
            e.0.entry(why).or_default().insert(r.object.as_str());
            e.1 += 1;
        }
    }
    if kinds.is_empty() {
        return String::new();
    }
    let body: String = kinds
        .iter()
        .map(|(kind, (reasons, n))| {
            let objects: BTreeSet<&str> = reasons.values().flatten().copied().collect();
            let said: Vec<String> = reasons
                .iter()
                .map(|(why, objs)| {
                    let names: Vec<&str> = objs.iter().copied().collect();
                    format!("{}: {why}", names.join(", "))
                })
                .collect();
            format!(
                "<tr><td>{}</td><td><span class=\"cut\" title=\"{}\">{}</span></td><td>{n}</td></tr>",
                attr_escape(kind),
                attr_escape(&said.join("\n")),
                objects.len()
            )
        })
        .collect();
    format!(
        "  <div class=\"heatmap-container cfg-unsupported\" data-tool=\"{id}\"><table class=\"agrid list run-na\" data-grid=\"list\"><thead><tr><th>not run</th><th>objects</th><th>rows</th></tr></thead><tbody>{body}</tbody></table></div>\n"
    )
}

/// The settings `merge-external` folded onto the rows for one tool, as recorded. A setting the
/// runner recorded per object is one row, its distinct heads in a list, every value on hover.
/// Returns what it says of its bodies (for the gravity-model row's hover) and the other rows.
fn recorded_settings(results: &[ValidationResult], id: &str) -> (String, String) {
    let mut by_key: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for m in results
        .iter()
        .filter_map(|r| r.tool_settings.as_ref().and_then(|m| m.get(id)))
    {
        for (k, v) in m {
            by_key.entry(k).or_default().insert(v);
        }
    }
    // What a tool says of its bodies is one row: the declared gravity model, with every recorded
    // value on its hover.
    let mut bodies: Vec<String> = Vec::new();
    let mut rows = String::new();
    for (k, values) in &by_key {
        let all: Vec<&str> = values.iter().copied().collect();
        if BODY_KEYS.contains(k) || (*k == "self_perturbers" && cannot_leave_a_body_out(id)) {
            bodies.push(format!("{}: {}", k.replace('_', " "), all.join("; ")));
            continue;
        }
        let value = match all.as_slice() {
            [one] => short_value_html(one),
            many => {
                let heads: BTreeSet<String> = many.iter().map(|v| short_value(v)).collect();
                let heads: Vec<String> = heads.into_iter().collect();
                format!(
                    "<code class=\"cut\" title=\"{}\">{}</code>",
                    attr_escape(&many.join("\n")),
                    attr_escape(&clip(&heads.join(", ")))
                )
            }
        };
        rows.push_str(&kv(&k.replace('_', " "), &value));
    }
    (bodies.join("\n"), rows)
}

/// The recorded settings that say which bodies a tool integrates.
const BODY_KEYS: [&str; 12] = [
    "asteroid_kernel",
    "asteroid_masses",
    "asteroid_perturbers",
    "force_model",
    "gravity",
    "kernels",
    "model_differences",
    "perturbers",
    "planetary_ephemeris",
    "planets_kernel",
    "spice_planets_kernel",
    "perturbers_mask",
];

/// The caveat of a tool that would perturb an object with itself.
const OWN_FORCES: &str = "Cannot leave a body out of its own forces.";

fn cannot_leave_a_body_out(id: &str) -> bool {
    NOTES
        .iter()
        .any(|n| n.id == id && n.caveats.contains(&OWN_FORCES))
}

fn caveats_html(list: &[String]) -> String {
    if list.is_empty() {
        return String::new();
    }
    let items: String = list
        .iter()
        .map(|c| format!("<li>{}</li>", attr_escape(c)))
        .collect();
    format!(
        "  <div class=\"panel-title\">Caveats</div>\n  <ul class=\"run-caveats\">{items}</ul>\n"
    )
}

/// The caveats of one runner: what its contract states, then its own.
pub(super) fn caveats_of(id: &str) -> Vec<String> {
    let contract = if id == "empyrean" { "rust" } else { id };
    let mut out = crate::adapter::adapter(contract)
        .map(|a| contract_caveats(a.contract))
        .unwrap_or_default();
    if let Some(n) = NOTES.iter().find(|n| n.id == id) {
        out.extend(n.caveats.iter().map(|c| c.to_string()));
    }
    out
}

/// The runners with a section in this report: empyrean, and every tool with a row in the run.
pub(super) fn present(results: &[ValidationResult]) -> Vec<(&'static str, &'static str)> {
    RUNNERS
        .iter()
        .copied()
        .filter(|(id, _)| *id == "empyrean" || super::config_tool_present(results, id))
        .collect()
}

/// A recorded version without the tool's own name in front (`find_orb dc55f7c` is `dc55f7c`).
fn version_only(recorded: &str, id: &str, name: &str) -> String {
    let v = recorded.trim();
    for n in [id, name] {
        let head: String = v.chars().take(n.chars().count()).collect();
        if head.eq_ignore_ascii_case(n) && v[head.len()..].starts_with(' ') {
            return v[head.len()..].trim_start().to_string();
        }
    }
    v.to_string()
}

/// One section per runner. `empyrean_rows` are empyrean's own configuration rows,
/// `empyrean_not_run` the comparisons this run holds nothing for (the report draws no empty
/// section), `empyrean_refused` the rows its engine refused and `empyrean_after` the per-object epoch table, all built by the caller from the run.
pub(super) fn sections_html(
    results: &[ValidationResult],
    empyrean_version: &str,
    empyrean_rows: &str,
    empyrean_not_run: &[String],
    empyrean_refused: &str,
    empyrean_after: &str,
) -> String {
    let mut h = String::new();
    for (i, (id, name)) in present(results).into_iter().enumerate() {
        let empyrean = id == "empyrean";
        let version = match id {
            "empyrean" => Some(empyrean_version.to_string()),
            "assist" => assist_version(results),
            _ => recorded_tool_version(results, id),
        }
        .map(|v| version_only(&v, id, name));
        let version = version.map_or_else(cfg_not_recorded, |v| short_value_html(&v));
        let calls = NOTES
            .iter()
            .find(|n| n.id == id)
            .map(call_rows)
            .unwrap_or_default();
        let mut caveats = caveats_of(id);
        let (bodies, config) = if empyrean {
            caveats.extend_from_slice(empyrean_not_run);
            (String::new(), empyrean_rows.to_string())
        } else {
            recorded_settings(results, id)
        };
        // The Python and Rust packages are one release with one force model.
        let model = cards::gravity_model(if id == "adam-core" {
            "adam-core-rust"
        } else {
            id
        });
        let gravity = if bodies.is_empty() {
            kv("gravity model", model)
        } else {
            kv(
                "gravity model",
                &format!(
                    "<code class=\"cut\" title=\"{}\">{}</code>",
                    attr_escape(&bodies),
                    attr_escape(model)
                ),
            )
        };
        // Configuration on the left; what was not run and the caveats beside it.
        h.push_str(&format!(
            "<div class=\"section runner\" id=\"run-{id}\" data-page=\"both\">\n  <div class=\"section-num\">A.{}</div>\n  <div class=\"section-title\">{name} <span class=\"run-ver\">{version}</span></div>\n  <div class=\"run-grid\"><div>\n{}{}</div><div>\n{}{}</div></div>\n{}</div>\n",
            i + 1,
            kv_table(&format!("{calls}{gravity}{config}")),
            if empyrean { empyrean_after } else { "" },
            caveats_html(&caveats),
            format_args!(
                "{}{}",
                not_run_table(results, id),
                if empyrean { empyrean_refused } else { "" }
            ),
            if id == "assist" {
                super::assist_arms_table(results)
            } else {
                String::new()
            },
        ));
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every external tool of the registry and empyrean has a section, notes and a contract, and
    /// the calls the page prints are calls the runner's file makes. Mutation: rename a call in
    /// NOTES and this fails.
    #[test]
    fn every_runner_has_notes_whose_calls_its_file_makes() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for (id, _) in RUNNERS {
            let n = NOTES
                .iter()
                .find(|n| n.id == id)
                .unwrap_or_else(|| panic!("{id} has no notes"));
            let src = std::fs::read_to_string(root.join(n.file))
                .unwrap_or_else(|e| panic!("{}: {e}", n.file));
            assert!(!n.calls.is_empty(), "{id} names no call");
            for (axis, _, call) in n.calls {
                assert!(
                    src.contains(call),
                    "{} does not call {call} ({axis})",
                    n.file
                );
            }
            let contract = if id == "empyrean" { "rust" } else { id };
            assert!(
                crate::adapter::adapter(contract).is_some(),
                "{id} has no contract"
            );
        }
        for t in crate::tool_registry::externals() {
            assert!(
                RUNNERS.iter().any(|(id, _)| *id == t.slug),
                "{} is compared and has no section",
                t.slug
            );
        }
    }

    /// A caveat is one short sentence, and the contract's own caveats follow the contract.
    #[test]
    fn caveats_are_short_and_follow_the_contracts() {
        for (id, _) in RUNNERS {
            let list = caveats_of(id);
            assert!(list.len() <= 6, "{id} has {} caveats", list.len());
            for c in &list {
                assert!(c.chars().count() <= CAVEAT_MAX, "{id}: {c}");
                assert!(c.ends_with('.') && !c.contains('\u{2014}'), "{id}: {c}");
            }
        }
        let has = |id: &str, what: &str| caveats_of(id).iter().any(|c| c.contains(what));
        assert!(has("assist", "Holds no DT, AMRAT or RHO term."));
        assert!(has("empyrean", "Holds no AMRAT or RHO term."));
        assert!(has("jorbit", "Holds no non-gravitational term."));
        assert!(has("grss", "fits start from an offset of JPL's orbit"));
        assert!(has("orbfit", "fits start from an offset of JPL's orbit"));
        assert!(!has("findorb", "fits start from an offset"));
        assert!(has("findorb", "Fits gravity only."));
        // A tool that only fits is not told what it cannot hold in a propagation.
        assert!(!has("orbfit", "Holds no") && !has("findorb", "Holds no"));
    }

    /// The printed head of a recorded text: whole when short, else cut at its first parenthesis,
    /// semicolon or colon, with the rest on hover.
    #[test]
    fn a_recorded_text_is_printed_by_its_head() {
        assert_eq!(short_value("CORE_OD_V1"), "CORE_OD_V1");
        assert_eq!(short_value("de440.bsp (sha256 a4ce9bf9)"), "de440.bsp");
        assert_eq!(
            short_value(
                "self-perturber: the tool integrates the sixteen perturbers and has no per-body exclusion"
            ),
            "self-perturber"
        );
        assert_eq!(
            short_value("force model not supported: AMRAT, RHO (JPL's model includes more)"),
            "force model not supported: AMRAT, RHO"
        );
        assert_eq!(
            short_value(
                "EFCC18 bias.dat sha256 ef6a50830bb83d8b1161e7acb391eed988ea9708e9fbcccc0c834da6109476e3"
            ),
            "EFCC18 bias.dat sha256 ef6a50830bb8…"
        );
        assert_eq!(
            version_only("find_orb dc55f7c", "findorb", "find_orb"),
            "dc55f7c"
        );
        assert_eq!(
            version_only("orbfit 0a72ed7c2c52", "orbfit", "OrbFit"),
            "0a72ed7c2c52"
        );
        assert_eq!(version_only("1.1.0", "layup", "layup"), "1.1.0");
        assert_eq!(
            short_value("30: each object is fit in its own child process"),
            "30"
        );
        assert_eq!(
            short_value(r#"{"method":"cmc2003","chi2_reject":8.0}"#),
            "method cmc2003, chi2_reject 8.0"
        );
        let long = "x".repeat(200);
        assert_eq!(short_value(&long).chars().count(), SHORT_VALUE);
        let html = short_value_html("de440.bsp (sha256 a4ce9bf9)");
        assert!(
            html.contains("title=\"de440.bsp (sha256 a4ce9bf9)\"") && html.contains(">de440.bsp<")
        );
        assert!(!short_value_html("CORE_OD_V1").contains("title="));
    }
}
