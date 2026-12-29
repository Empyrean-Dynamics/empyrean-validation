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
pub(super) const RUNNERS: [(&str, &str); 10] = [
    ("empyrean", "empyrean"),
    ("assist", "ASSIST"),
    ("findorb", "find_orb"),
    ("layup", "layup"),
    ("orbfit", "OrbFit"),
    ("grss", "GRSS"),
    ("kete", "kete"),
    ("jorbit", "jorbit"),
    ("oorb", "OpenOrb"),
    ("adam-core-rust", "adam-core"),
];

/// One command a runner times: the call, and only the flags the runner sets on it (owner,
/// 2026-12-25). A flag left at the tool's default is not named.
pub(super) struct Command {
    pub axis: &'static str,
    /// The call as the page prints it.
    pub call: &'static str,
    /// The text of the call in one of the runner's files, held to them by a test.
    #[cfg_attr(not(test), allow(dead_code))]
    pub at: &'static str,
    /// Each flag as the page prints it, and its text in one of the runner's files.
    pub flags: &'static [(&'static str, &'static str)],
}

/// How one runner calls its tool, and what a reader has to know about the numbers.
pub(super) struct RunnerNotes {
    pub id: &'static str,
    /// The files that make the calls, from the repository root; the first is linked.
    pub files: &'static [&'static str],
    pub commands: &'static [Command],
    /// Caveats no contract states. Those a contract states are derived ([`contract_caveats`]).
    pub caveats: &'static [&'static str],
}

/// The longest a caveat may be, in characters.
#[cfg(test)]
const CAVEAT_MAX: usize = 110;

const OWN_SKY: &str = "Its sky positions include solar light deflection and Horizons' do not: ephemerides not compared.";

const PROP: &str = "propagation";
const EPH: &str = "ephemeris";
const OD: &str = "orbit determination";

pub(super) const NOTES: [RunnerNotes; 10] = [
    RunnerNotes {
        id: "empyrean",
        files: &["runners/rust/src/runner.rs"],
        commands: &[
            Command {
                axis: PROP,
                call: "Context::propagate",
                at: "ctx.propagate(",
                flags: &[
                    ("force_model=Standard", "force_model: tier"),
                    ("frame=ICRF", "frame: Frame::ICRF"),
                    (
                        "excluded_perturbers=[self]",
                        "excluded_perturbers: excluded",
                    ),
                    (
                        "detection_enabled=false (timed row)",
                        "events.detection_enabled = false",
                    ),
                    ("A1, A2, A3", "with_nongrav("),
                    ("g(r)", "with_g_function("),
                    ("DT", "with_non_grav_dt("),
                ],
            },
            Command {
                axis: EPH,
                call: "Context::generate_ephemeris",
                at: "ctx.generate_ephemeris(",
                flags: &[
                    (
                        "force_model=Standard",
                        "EphemerisConfig::with_force_model(ForceModelTier::Standard)",
                    ),
                    (
                        "excluded_perturbers=[self]",
                        "eph_config.propagation.excluded_perturbers",
                    ),
                    ("A1, A2, A3", "with_nongrav("),
                    ("g(r)", "with_g_function("),
                    ("DT", "with_non_grav_dt("),
                ],
            },
            Command {
                axis: OD,
                call: "Context::determine",
                at: "ctx.determine(",
                flags: &[
                    ("max_iterations=100", "max_iterations,"),
                    ("excluded_perturbers=[self]", "excluded_perturbers"),
                ],
            },
        ],
        caveats: &[
            "Past a close Earth encounter the integration frame alone moves its answer by up to 1.5 km.",
            "σ_eq treats the two fits as independent; they share observations, so it reads low.",
            "σ_eq is withheld where JPL's fit used radar.",
        ],
    },
    RunnerNotes {
        id: "assist",
        files: &["runners/assist/run_assist.py"],
        commands: &[Command {
            axis: PROP,
            call: "Simulation.integrate",
            at: "sim.integrate(",
            flags: &[
                (
                    "particle_params=[A1, A2, A3]",
                    "extras.particle_params = np.array([a1, a2, a3])",
                ),
                ("alpha, nk, nm, nn, r0", "extras.alpha = gr_alpha"),
            ],
        }],
        caveats: &[
            "Timing is the integration alone, without building the simulation.",
            OWN_FORCES,
        ],
    },
    RunnerNotes {
        id: "findorb",
        files: &[
            "runners/findorb/findorb_state.py",
            "runners/findorb/run_findorb.py",
        ],
        commands: &[
            Command {
                axis: PROP,
                call: "fo",
                at: "str(fo_bin), f\"-o{name}\"",
                flags: &[
                    ("-o<number>", "f\"-o{name}\""),
                    ("-c -q -i", "\"-c\", \"-q\", \"-i\""),
                    ("-E 0,17", "STATE_VECTORS, OBSERVABLES = \"0,17\", \"5,17\""),
                    ("-C Sun", "SUN_CODE = \"Sun\""),
                    ("-v<epoch>,<state>,eq,A1=,A2=,A3=", "f\"A{i}={a!r}\""),
                    ("ASTEROID_PERT_LIST=<JPL's 16>", "pert_list=FC.JPL_SIXTEEN"),
                ],
            },
            Command {
                axis: EPH,
                call: "fo",
                at: "str(fo_bin), f\"-o{name}\"",
                flags: &[
                    ("-o<number>", "f\"-o{name}\""),
                    ("-c -q -i", "\"-c\", \"-q\", \"-i\""),
                    ("-E 5,17", "STATE_VECTORS, OBSERVABLES = \"0,17\", \"5,17\""),
                    ("-C <site>", "OBSERVABLES, row[\"observer\"]"),
                    ("-v<epoch>,<state>,eq,A1=,A2=,A3=", "f\"A{i}={a!r}\""),
                    ("ASTEROID_PERT_LIST=<JPL's 16>", "pert_list=FC.JPL_SIXTEEN"),
                    ("DISABLE_LIGHT_BENDING=1", "\"DISABLE_LIGHT_BENDING=1\""),
                ],
            },
            Command {
                axis: OD,
                call: "fo <observations>",
                at: "{fo_bin} {obs_file} -c -i",
                flags: &[("-c -i", "{obs_file} -c -i")],
            },
        ],
        caveats: &["Timing includes starting the program."],
    },
    RunnerNotes {
        id: "layup",
        files: &["runners/layup/fit_one.py"],
        commands: &[Command {
            axis: OD,
            call: "orbitfit",
            at: "return orbitfit(",
            flags: &[
                ("iod=\"auto\"", "iod=\"auto\""),
                ("engine=\"cartesian\"", "engine=\"cartesian\""),
                ("fit_nongrav=\"auto\"", "fit_nongrav=\"auto\""),
                ("debias=True", "debias=True"),
                ("weight_data=\"supplied\"", "weight_data=\"supplied\""),
                ("num_workers=1", "num_workers=1"),
            ],
        }],
        caveats: &[
            "Reports a reduced chi-square and no RMS.",
            "The suite runs its orbit fit only; it can also propagate and predict.",
            OWN_FORCES,
        ],
    },
    RunnerNotes {
        id: "orbfit",
        files: &["runners/orbfit/run_orbfit.py"],
        commands: &[Command {
            axis: OD,
            call: "neofit2.x",
            at: "neofit2.x < input",
            flags: &[
                ("neofit.nop.std", "neofit.nop.std"),
                ("AST17", "ast_files/AST17.bai AST17.bai"),
            ],
        }],
        caveats: &[
            "Its own starting program fits 20 of 46 objects in 10 minutes each; the offset fits 36.",
            "The suite runs its orbit fit only; it can also propagate and predict.",
        ],
    },
    RunnerNotes {
        id: "grss",
        files: &["runners/grss/run_grss.py"],
        commands: &[
            Command {
                axis: PROP,
                call: "PropSimulation.integrate",
                at: "sim.integrate(",
                flags: &[
                    (
                        "de_kernel=440",
                        "libgrss.PropSimulation(name, t0, de_kernel, kernel_path)",
                    ),
                    ("remove_body(self)", "sim.remove_body(body)"),
                    ("NongravParameters(A1, A2, A3, g(r))", "NongravParameters"),
                ],
            },
            Command {
                axis: EPH,
                call: "PropSimulation.integrate",
                at: "sim.integrate(",
                flags: &[
                    (
                        "de_kernel=440",
                        "libgrss.PropSimulation(name, t0, de_kernel, kernel_path)",
                    ),
                    ("remove_body(self)", "sim.remove_body(body)"),
                    ("NongravParameters(A1, A2, A3, g(r))", "NongravParameters"),
                    ("evalApparentState=True", "evalApparentState"),
                    ("convergedLightTime=True", "convergedLightTime"),
                    ("tEvalMargin=1.0", "sim.tEvalMargin = 1.0"),
                ],
            },
            Command {
                axis: OD,
                call: "FitSimulation.filter_lsq",
                at: "fs.filter_lsq(",
                flags: &[
                    ("n_iter_max=10", "n_iter_max=ctx[\"n_iter_max\"]"),
                    (
                        "cov_init=diag(1e-8, 1e-10)",
                        "np.diag([1e-8, 1e-8, 1e-8, 1e-10, 1e-10, 1e-10]",
                    ),
                    (
                        "analytic_partials=True",
                        "fs.analytic_partials = ctx[\"analytic_partials\"]",
                    ),
                    ("deweight_obs(5)", "deweight_obs(df, 5, verbose)"),
                ],
            },
        ],
        caveats: &["Has no initial orbit determination.", OWN_SKY],
    },
    RunnerNotes {
        id: "kete",
        files: &["runners/kete/run_kete.py"],
        commands: &[
            Command {
                axis: PROP,
                call: "propagate_n_body",
                at: "kete.propagate_n_body(",
                flags: &[
                    ("include_asteroids=True", "\"include_asteroids\": True"),
                    ("suppress_errors=False", "\"suppress_errors\": False"),
                    (
                        "non_gravs=[new_comet(A1, A2, A3, g(r), DT)]",
                        "kete.propagation.NonGravModel.new_comet(",
                    ),
                    ("own mass set to zero (self-perturbers)", "masses_left_out("),
                    ("register_mass(Pluto)", "register_pluto("),
                ],
            },
            Command {
                axis: EPH,
                call: "propagate_n_body, propagate_two_body",
                at: "propagate_two_body",
                flags: &[
                    ("include_asteroids=True", "\"include_asteroids\": True"),
                    ("suppress_errors=False", "\"suppress_errors\": False"),
                    (
                        "non_gravs=[new_comet(A1, A2, A3, g(r), DT)]",
                        "kete.propagation.NonGravModel.new_comet(",
                    ),
                ],
            },
            Command {
                axis: OD,
                call: "initial_orbit_determination, fit_orbit",
                at: "kete.orbit_fitting.fit_orbit(",
                flags: &[("include_asteroids=True", "\"include_asteroids\": True")],
            },
        ],
        caveats: &[],
    },
    RunnerNotes {
        id: "jorbit",
        files: &["runners/jorbit/run_jorbit.py"],
        commands: &[
            Command {
                axis: PROP,
                call: "Particle.integrate",
                at: "particle.integrate(",
                flags: &[
                    (
                        "gravity=\"default solar system\"",
                        "\"default solar system\"",
                    ),
                    ("A1, A2, A3 (inverse-square g(r))", "nongrav_acceleration"),
                    ("own body out of Ephemeris(ssos=...)", "_ephemeris_without("),
                ],
            },
            Command {
                axis: EPH,
                call: "Particle.ephemeris",
                at: "particle.ephemeris(",
                flags: &[
                    (
                        "gravity=\"default solar system\"",
                        "\"default solar system\"",
                    ),
                    (
                        "observer=<harness position of the site>",
                        "observer=obs_pos",
                    ),
                ],
            },
        ],
        caveats: &["The inverse-square g(r) is measured from the barycentre, not the Sun."],
    },
    RunnerNotes {
        id: "oorb",
        files: &["runners/oorb/run_oorb.py", "runners/oorb/pyoorb_patch.py"],
        commands: &[
            Command {
                axis: PROP,
                call: "pyoorb.oorb_propagation",
                at: "oorb_propagation(",
                flags: &[
                    ("in_dynmodel=\"N\"", "DYNMODEL_NBODY = \"N\""),
                    (
                        "sixteen SB441-N16 asteroids (private asteroid_indices.txt)",
                        "asteroid_indices.txt",
                    ),
                ],
            },
            Command {
                axis: EPH,
                call: "pyoorb.oorb_ephemeris_basic",
                at: "oorb_ephemeris_basic(",
                flags: &[
                    ("in_dynmodel=\"N\"", "DYNMODEL_NBODY = \"N\""),
                    ("in_obscode=<site>", "in_obscode=obs_code"),
                    (
                        "sixteen SB441-N16 asteroids (private asteroid_indices.txt)",
                        "asteroid_indices.txt",
                    ),
                ],
            },
        ],
        caveats: &[OWN_SKY],
    },
    RunnerNotes {
        id: "adam-core-rust",
        files: &[
            "runners/adam-core-rust/src/main.rs",
            "runners/adam-core-rust/src/od.rs",
        ],
        commands: &[
            Command {
                axis: PROP,
                call: "AssistPropagator::propagate",
                at: "assist.propagate(",
                flags: &[("covariance=None", "covariance")],
            },
            Command {
                axis: EPH,
                call: "AssistPropagator::generate_ephemeris",
                at: "assist.generate_ephemeris(",
                flags: &[],
            },
            Command {
                axis: OD,
                call: "run_od",
                at: "run_od",
                flags: &[("CORE_OD_V1", "CORE_OD_V1")],
            },
        ],
        caveats: &[
            "Its profile fills no missing observation sigmas; the suite does, from Vereš et al. 2017.",
            "Observations from space and from roving stations are dropped.",
            OWN_FORCES,
        ],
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
        } else if !c.external && lacks.contains(&NgTerm::Amrat) {
            // The engine takes an AMRAT (`with_srp`); the runner does not pass it on these rows.
            let rest: Vec<NgTerm> = lacks
                .iter()
                .copied()
                .filter(|t| *t != NgTerm::Amrat)
                .collect();
            if !rest.is_empty() {
                out.push(format!("Holds no {} term.", term_words(&rest)));
            }
            out.push("AMRAT is not passed to it.".to_string());
        } else if !lacks.is_empty() {
            out.push(format!("Holds no {} term.", term_words(&lacks)));
        }
    }
    if let Some(s) = c.od_setup {
        if s.needed_help_to_start() {
            out.push("Fits start from an offset of JPL's orbit.".to_string());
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
            f = n.files[0]
        ),
    );
    for c in n.commands {
        let flags: String = c
            .flags
            .iter()
            .map(|(flag, _)| format!("<li><code>{}</code></li>", attr_escape(flag)))
            .collect();
        h.push_str(&kv(
            c.axis,
            &format!(
                "<code>{}</code><ul class=\"flags\">{flags}</ul>",
                attr_escape(c.call)
            ),
        ));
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
/// every object's own reason on hover. A row is one test of one object, horizon and site: the merge
/// repeats it on every uncertainty method, which is not more rows not run. Empty when the tool ran
/// every row it was handed.
fn not_run_table(results: &[ValidationResult], id: &str) -> String {
    // kind -> (reason -> objects, rows)
    type Rows<'a> = BTreeSet<(&'a str, &'a str, i64, &'a str)>;
    let mut kinds: BTreeMap<String, (BTreeMap<&str, BTreeSet<&str>>, Rows<'_>)> = BTreeMap::new();
    for r in results {
        if let Some(why) = r.unsupported_by(id) {
            let e = kinds.entry(reason_kind(why)).or_default();
            e.0.entry(why).or_default().insert(r.object.as_str());
            e.1.insert((
                r.test_type.as_str(),
                r.object.as_str(),
                r.dt_days as i64,
                r.observer.as_deref().unwrap_or(""),
            ));
        }
    }
    if kinds.is_empty() {
        return String::new();
    }
    let body: String = kinds
        .iter()
        .map(|(kind, (reasons, rows))| {
            let n = rows.len();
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
        let model = cards::gravity_model(id);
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
            let src: String = n
                .files
                .iter()
                .map(|f| {
                    std::fs::read_to_string(root.join(f)).unwrap_or_else(|e| panic!("{f}: {e}"))
                })
                .collect();
            assert!(!n.commands.is_empty(), "{id} names no command");
            for c in n.commands {
                assert!(
                    src.contains(c.at),
                    "{id} does not call {} ({})",
                    c.at,
                    c.axis
                );
                for (flag, at) in c.flags {
                    assert!(
                        src.contains(at),
                        "{id} {}: {flag} is not set by `{at}`",
                        c.axis
                    );
                    assert!(flag.chars().count() <= 80, "{id}: {flag}");
                }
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

    /// The not-run count is of tests, not of merged rows: the merge repeats a tool's row on every
    /// uncertainty method. Mutation: count the rows and this reads 6.
    #[test]
    fn a_row_not_run_is_counted_once_whatever_the_methods() {
        let mut rows = Vec::new();
        for method in [
            "none_detection_on",
            "first_order_detection_on",
            "auto_detection_on",
        ] {
            for dt in [30.0, 60.0] {
                let mut r = ValidationResult::empty();
                r.channel = "core".into();
                r.object = "67P".into();
                r.test_type = "propagation".into();
                r.dt_days = dt;
                r.propagation_uncertainty = Some(method.into());
                r.tool_unsupported =
                    Some([("findorb".into(), "force model not supported: DT".into())].into());
                rows.push(r);
            }
        }
        let html = not_run_table(&rows, "findorb");
        assert!(html.contains("<td>2</td></tr>"), "{html}");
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
        assert!(has("empyrean", "Holds no RHO term."));
        assert!(has("empyrean", "AMRAT is not passed to it."));
        assert!(!has("empyrean", "Holds no AMRAT"));
        assert!(has("jorbit", "Holds no DT, g(r), AMRAT or RHO term."));
        assert!(has("findorb", "Holds no DT, g(r), AMRAT or RHO term."));
        assert!(has("grss", "Fits start from an offset of JPL's orbit."));
        assert!(has("orbfit", "Fits start from an offset of JPL's orbit."));
        assert!(!has("findorb", "Fits start from an offset"));
        assert!(has("findorb", "Fits gravity only."));
        // A tool that only fits is not told what it cannot hold in a propagation.
        assert!(!has("orbfit", "Holds no"));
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
