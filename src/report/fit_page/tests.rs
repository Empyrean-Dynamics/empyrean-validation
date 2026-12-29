use super::*;
use serde_json::{Value, json};

fn night(i: usize) -> i32 {
    20_200_101 + i as i32
}

/// One set of one object, as `score-fits` writes it.
fn set_json(
    nights: usize,
    tools: &[(&str, Option<f64>)],
    cmps: &[(&str, &str)],
    scored_rows: usize,
    too_close: usize,
) -> Value {
    let t: serde_json::Map<String, Value> = tools
        .iter()
        .map(|(id, rms)| {
            (
                (*id).to_string(),
                json!({"ra_mas": vec![100; nights], "dec_mas": vec![-50; nights], "rms": rms, "rms_raw": rms}),
            )
        })
        .collect();
    let c: serde_json::Map<String, Value> = cmps
        .iter()
        .map(|(id, call)| {
            (
                (*id).to_string(),
                json!({"ratio": 1.0, "p": 0.5, "call": call}),
            )
        })
        .collect();
    json!({
        "n_rows": scored_rows + too_close,
        "n_scored_rows": scored_rows,
        "not_debiased": 0,
        "left_out": {"station_not_placed": {}, "too_close": too_close},
        "nights": {
            "stn": vec!["F51"; nights],
            "night": (0..nights).map(night).collect::<Vec<_>>(),
            "sigma": vec![1.0; nights],
            "rows": vec![1; nights],
        },
        "tools": t,
        "comparisons": c,
    })
}

fn object(sets: Vec<(&str, Value)>) -> Value {
    json!({"cut": "2020-02-01", "sets": sets.into_iter().map(|(k, v)| (k.to_string(), v)).collect::<serde_json::Map<_, _>>()})
}

fn file(objects: Vec<(&str, Value)>) -> FitScoresIn {
    let o: serde_json::Map<String, Value> = objects
        .into_iter()
        .map(|(n, v)| (n.to_string(), v))
        .collect();
    read_fit_scores(&json!({"schema_version": SCHEMA_VERSION, "objects": o}).to_string()).unwrap()
}

fn order(names: &[&str]) -> Vec<(String, String)> {
    names
        .iter()
        .map(|n| (n.to_string(), "NEO".to_string()))
        .collect()
}

fn no_gaps() -> BTreeMap<(String, String), Gap> {
    BTreeMap::new()
}

/// The text of every `title="..."` of the cells of the given classes.
fn cell_titles(html: &str, classes: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for class in classes {
        let pat = format!("<td class=\"{class}\" title=\"");
        let mut rest = html;
        while let Some(i) = rest.find(&pat) {
            let tail = &rest[i + pat.len()..];
            let end = tail.find('"').unwrap();
            out.push(tail[..end].to_string());
            rest = &tail[end..];
        }
    }
    out
}

/// The row of an object in the table.
fn row_of<'a>(html: &'a str, name: &str) -> &'a str {
    let start = html.find(&format!("<tr data-o=\"{name}\"")).unwrap();
    let tail = &html[start..];
    &tail[..tail.find("</tr>").unwrap()]
}

#[test]
fn a_gap_reason_is_a_fixed_phrase_and_never_a_log_line() {
    let raws = [
        "fit failed: ValueError: no such file /tmp/run7/od/Eros.psv",
        "Traceback (most recent call last):\n  File \"/usr/lib/x.py\", line 3",
        "Error: the thing at /home/runner/work/x failed",
        "timed out: 600 s",
        "no start",
        "did not converge",
        "force model not supported: AMRAT (JPL's model includes solar radiation pressure)",
        "crashed: SIGSEGV (core dumped) --flag=/x/y",
        "no observation fixture at fixtures/psv/2P_Encke.psv",
        "the orbit came from under half of the observations",
        "layup: exception in orbitfit, see /logs/layup.log",
        "the process crashed hard",
        "orbitfit exit 1: ValueError: Observatory code 'W84' is not in the station list",
        "fit failed: KeyError: 'O59'",
        "ValueError: The observations do not constrain the fit parameters",
        "ValueError: Propagation detected an impact with Earth at time 5.2",
        "layup flag 3, FLAG_NO_ROOT_CONVERGED: candidates were produced, none converged",
        "",
    ];
    let vocabulary: BTreeSet<String> = [
        "an orbit from under half of the observations, not a fit",
        "it ran out of time",
        "no starting orbit was available",
        "the tool does not model this object",
        "the object is its own perturber, which the tool cannot leave out",
        "the suite did not run it on this object",
        "the fit did not converge",
        "a station is missing from its station list",
        "the observations do not constrain the fit",
        "the orbit hit a planet during the fit",
        "the tool stopped with an error",
        "the fit failed",
        "it was not run on this object",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for raw in raws {
        for no_fit in [true, false] {
            let r = plain_reason(no_fit, raw);
            assert!(vocabulary.contains(&r), "{raw:?} gave {r:?}");
            for bad in ["/", "Error:", "Traceback", ".psv", "--"] {
                assert!(!r.contains(bad), "{raw:?} gave {r:?}");
            }
        }
    }
    // The words decide the phrase, in the order a reader would give them.
    assert_eq!(
        plain_reason(true, "did not converge"),
        "the fit did not converge"
    );
    assert_eq!(
        plain_reason(false, "no start"),
        "no starting orbit was available"
    );
    assert_eq!(plain_reason(true, "???"), "the fit failed");
    assert_eq!(plain_reason(false, "???"), "it was not run on this object");
}

#[test]
fn no_hover_of_the_table_carries_a_log_line() {
    let sc = file(vec![(
        "Eros",
        object(vec![(
            "fit",
            set_json(
                20,
                &[("empyrean", Some(0.5)), ("findorb", None)],
                &[],
                40,
                0,
            ),
        )]),
    )]);
    let cols = vec![
        ToolCol {
            id: "empyrean".into(),
            label: "empyrean".into(),
        },
        ToolCol {
            id: "orbfit".into(),
            label: "OrbFit".into(),
        },
        ToolCol {
            id: "grss".into(),
            label: "GRSS".into(),
        },
        ToolCol {
            id: "findorb".into(),
            label: "find_orb".into(),
        },
    ];
    let mut gaps = no_gaps();
    gaps.insert(
        ("Eros".into(), "orbfit".into()),
        Gap::NoFit(plain_reason(
            true,
            "fit failed: ValueError at /tmp/x/Eros.psv\nTraceback",
        )),
    );
    gaps.insert(
        ("Eros".into(), "grss".into()),
        Gap::NotRun(plain_reason(false, "Error: crashed in /opt/grss")),
    );
    let html = matrix_html(&sc, &cols, &gaps, &order(&["Eros"]), "fit");
    let titles = cell_titles(&html, &["na", "un"]);
    assert_eq!(titles.len(), 3, "{titles:?}");
    for t in &titles {
        for bad in ["/", "Error:", "Traceback"] {
            assert!(!t.contains(bad), "{t}");
        }
    }
    assert!(
        titles
            .iter()
            .any(|t| t == "Eros, OrbFit: the tool stopped with an error")
    );
}

#[test]
fn a_cell_is_shaded_only_where_there_are_fifteen_nights() {
    let tools = [("empyrean", Some(0.5)), ("findorb", Some(0.9))];
    let sc = file(vec![
        (
            "Many",
            object(vec![("fit", set_json(15, &tools, &[], 30, 0))]),
        ),
        (
            "Few",
            object(vec![("fit", set_json(14, &tools, &[], 28, 0))]),
        ),
    ]);
    let cols = tool_columns(&sc).unwrap();
    let html = matrix_html(&sc, &cols, &no_gaps(), &order(&["Many", "Few"]), "fit");
    let many = row_of(&html, "Many");
    assert!(
        many.contains("class=\"c0\"") && many.contains("class=\"c2\""),
        "{many}"
    );
    let few = row_of(&html, "Few");
    assert_eq!(few.matches("class=\"cf\"").count(), 2, "{few}");
    assert!(
        !few.contains("class=\"c0\"") && !few.contains("class=\"c2\""),
        "{few}"
    );
    assert!(few.contains("fewer than 15 station-nights"));
    assert!(!many.contains("fewer than 15"));
}

#[test]
fn the_shade_steps_are_five_percent_one_fifth_and_double() {
    assert_eq!(shade(1.0, 1.0, false), "0");
    assert_eq!(shade(1.049, 1.0, false), "0");
    assert_eq!(shade(1.05, 1.0, false), "1");
    assert_eq!(shade(1.199, 1.0, false), "1");
    assert_eq!(shade(1.2, 1.0, false), "2");
    assert_eq!(shade(1.999, 1.0, false), "2");
    assert_eq!(shade(2.0, 1.0, false), "3");
    assert_eq!(shade(9.0, 1.0, true), "f");
}

#[test]
fn a_fitted_cell_with_no_rms_says_why_in_one_reason() {
    let tools_none = [("empyrean", None), ("findorb", None)];
    let sc = file(vec![
        (
            "Close",
            object(vec![("fit", set_json(0, &tools_none, &[], 0, 50))]),
        ),
        (
            "Short",
            object(vec![("fit", set_json(2, &tools_none, &[], 4, 0))]),
        ),
    ]);
    let mut sc = sc;
    // A tool the set has no entry for and the run does not list as a gap was fitted.
    for o in sc.objects.values_mut() {
        for s in o.sets.values_mut() {
            s.tools.remove("findorb");
        }
    }
    let cols = vec![
        ToolCol {
            id: "empyrean".into(),
            label: "empyrean".into(),
        },
        ToolCol {
            id: "findorb".into(),
            label: "find_orb".into(),
        },
    ];
    let html = matrix_html(&sc, &cols, &no_gaps(), &order(&["Close", "Short"]), "fit");
    let titles = cell_titles(&html, &["un"]);
    assert!(
        titles.contains(&format!("Close, find_orb: {TOO_CLOSE_REASON}")),
        "{titles:?}"
    );
    assert!(
        titles.contains(&format!("Short, find_orb: {FEW_NIGHTS_REASON}")),
        "{titles:?}"
    );
    assert!(!html.contains("<i>fit</i>"), "no cell prints a word");
}

#[test]
fn the_unseen_card_counts_the_objects_that_have_unseen_observations() {
    let tools = [("empyrean", Some(0.5)), ("findorb", Some(0.6))];
    let sc = file(vec![
        (
            "A",
            object(vec![
                ("fit", set_json(20, &tools, &[], 40, 0)),
                (
                    "unseen",
                    set_json(20, &tools, &[("findorb", "none")], 40, 0),
                ),
            ]),
        ),
        ("B", object(vec![("fit", set_json(20, &tools, &[], 40, 0))])),
        ("C", object(vec![("fit", set_json(20, &tools, &[], 40, 0))])),
    ]);
    let cols = tool_columns(&sc).unwrap();
    let fit = rms_card_html(
        &sc,
        &cols,
        &no_gaps(),
        "fit",
        "RMS residual, fit data",
        "#a",
    );
    let new = rms_card_html(
        &sc,
        &cols,
        &no_gaps(),
        "unseen",
        "RMS residual, unseen data",
        "#a",
    );
    assert!(fit.contains("<b>3</b>/3"), "{fit}");
    assert!(new.contains("<b>1</b>/1"), "{new}");
    assert!(!new.contains("/3"), "{new}");
}

#[test]
fn a_tool_rows_bar_has_the_five_segments_in_order_and_counts_each_call() {
    let tools = |t: Option<f64>| {
        let mut v = vec![("empyrean", Some(0.5))];
        if t.is_some() {
            v.push(("findorb", t));
        }
        v
    };
    let obj = |t: Option<f64>, call: Option<&'static str>| {
        let cmps: Vec<(&str, &str)> = call.map(|c| ("findorb", c)).into_iter().collect();
        object(vec![("fit", set_json(20, &tools(t), &cmps, 40, 0))])
    };
    let sc = file(vec![
        ("A", obj(Some(0.9), Some("lower"))),
        ("B", obj(Some(0.3), Some("higher"))),
        ("C", obj(Some(0.5), Some("none"))),
        ("D", obj(Some(0.5), None)),
        ("E", obj(None, None)),
    ]);
    let cols = tool_columns(&sc).unwrap();
    let mut gaps = no_gaps();
    gaps.insert(
        ("E".into(), "findorb".into()),
        Gap::NoFit("the fit failed".into()),
    );
    let card = rms_card_html(&sc, &cols, &gaps, "fit", "t", "#a");
    let row = &card[card.find("find_orb").unwrap()..];
    let bar = &row[row.find("<span class=\"tb\">").unwrap()..];
    let bar = &bar[..bar.find("</span>").unwrap()];
    let at = |c: &str| {
        bar.find(&format!("<i class=\"{c}\" style=\"flex:1\""))
            .unwrap()
    };
    assert!(
        at("b") < at("s") && at("s") < at("w") && at("w") < at("u") && at("u") < at("n"),
        "{bar}"
    );
    assert!(
        bar.contains("title=\"empyrean lower 1\"") && bar.contains("title=\"find_orb lower 1\""),
        "{bar}"
    );
    assert!(
        bar.contains("title=\"not judged 1\"") && bar.contains("title=\"no fit 1\""),
        "{bar}"
    );
    // Its fit count leaves out the one with no fit.
    assert!(row.contains("<b>4</b>/5"), "{row}");
}

#[test]
fn jpls_orbit_sits_below_a_rule_and_a_tool_that_needed_help_is_marked() {
    let tools = [
        ("empyrean", Some(0.5)),
        ("grss", Some(0.5)),
        ("jpl", Some(0.5)),
    ];
    let sc = file(vec![(
        "A",
        object(vec![("fit", set_json(20, &tools, &[], 40, 0))]),
    )]);
    let cols = tool_columns(&sc).unwrap();
    let card = rms_card_html(&sc, &cols, &no_gaps(), "fit", "t", "#a");
    let details = |name: &str| -> &str {
        card.split("<details ")
            .find(|d| {
                d.contains(&format!(
                    "<span class=\"vq-t\">{}<",
                    name.replace('\'', "&#39;")
                ))
            })
            .unwrap()
    };
    assert!(details("JPL's orbit").starts_with("class=\"vq ref\""));
    assert!(details("GRSS").starts_with("class=\"vq help\""));
    assert!(details("empyrean").starts_with("class=\"vq me\""));
    assert_eq!(
        cols.last().unwrap().label,
        JPL_LABEL,
        "JPL's orbit is the last column"
    );
}

#[test]
fn the_columns_are_empyrean_then_the_registry_then_jpl_and_a_stranger_is_refused() {
    let tools = [
        ("jpl", Some(1.0)),
        ("kete", Some(1.0)),
        ("empyrean", Some(1.0)),
        ("findorb", Some(1.0)),
        ("orbfit", Some(1.0)),
    ];
    let sc = file(vec![(
        "A",
        object(vec![("fit", set_json(5, &tools, &[], 10, 0))]),
    )]);
    let ids: Vec<String> = tool_columns(&sc)
        .unwrap()
        .into_iter()
        .map(|c| c.id)
        .collect();
    assert_eq!(ids, vec!["empyrean", "findorb", "orbfit", "kete", "jpl"]);
    let strange = file(vec![(
        "A",
        object(vec![(
            "fit",
            set_json(
                5,
                &[("empyrean", Some(1.0)), ("mystery", Some(1.0))],
                &[],
                10,
                0,
            ),
        )]),
    )]);
    let e = tool_columns(&strange).unwrap_err();
    assert!(e.contains("mystery"), "{e}");
}

#[test]
fn the_file_is_refused_in_a_layout_it_does_not_know_and_when_it_names_an_error() {
    let e =
        read_fit_scores(&json!({"schema_version": SCHEMA_VERSION + 1, "objects": {}}).to_string())
            .unwrap_err();
    assert!(e.contains("layout"), "{e}");
    let e = read_fit_scores(
        &json!({"schema_version": SCHEMA_VERSION, "objects": {}, "errors": {"Eros": "boom"}})
            .to_string(),
    )
    .unwrap_err();
    assert!(e.contains("Eros"), "{e}");
    assert!(read_fit_scores("not json").is_err());
}

#[test]
fn days_count_from_the_first_of_january_2000() {
    assert_eq!(day_number(20_000_101), 0);
    assert_eq!(day_number(20_000_102), 1);
    assert_eq!(day_number(20_000_301), 60, "2000 is a leap year");
    assert_eq!(day_number(20_010_101), 366);
    assert_eq!(day_number(19_700_101), -10_957);
    assert_eq!(day_number(19_991_231), -1);
    assert_eq!(
        iso_day_number("2020-02-01").unwrap(),
        day_number(20_200_201)
    );
    assert!(iso_day_number("2020").is_err());
}

#[test]
fn the_sidecar_holds_every_night_as_columns_with_the_set_and_a_cut_only_where_there_is_unseen_data()
{
    let sc = file(vec![
        (
            "Seen",
            object(vec![
                (
                    "fit",
                    set_json(
                        3,
                        &[("empyrean", Some(0.5)), ("findorb", Some(0.6))],
                        &[],
                        6,
                        0,
                    ),
                ),
                ("unseen", set_json(2, &[("empyrean", Some(0.5))], &[], 4, 0)),
            ]),
        ),
        (
            "Plain",
            object(vec![(
                "fit",
                set_json(2, &[("empyrean", Some(0.5))], &[], 4, 0),
            )]),
        ),
    ]);
    // The fit set's nights arrive out of order; the sidecar puts each set by day.
    let mut sc = sc;
    {
        let s = sc
            .objects
            .get_mut("Seen")
            .unwrap()
            .sets
            .get_mut("fit")
            .unwrap();
        s.nights.night.reverse();
        for t in s.tools.values_mut() {
            t.ra_mas = vec![30, 20, 10];
        }
    }
    let cols = tool_columns(&sc).unwrap();
    let v: Value = serde_json::from_str(&sidecar_json(&sc, &cols).unwrap()).unwrap();
    let seen = &v["objects"]["Seen"];
    let d: Vec<i64> = seen["d"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect();
    assert_eq!(d.len(), 5);
    assert!(d[0] < d[1] && d[1] < d[2] && d[3] < d[4], "{d:?}");
    assert_eq!(seen["z"], json!([0, 0, 0, 1, 1]));
    // The reversed nights were 3rd, 2nd, 1st in the file: the residual follows its night.
    assert_eq!(seen["t"]["empyrean"]["ra"], json!([10, 20, 30, 100, 100]));
    assert_eq!(
        seen["t"]["empyrean"]["dec"],
        json!([-50, -50, -50, -50, -50])
    );
    // A tool with no orbit in the unseen set has no residual on its nights.
    assert_eq!(seen["t"]["findorb"]["ra"], json!([10, 20, 30, null, null]));
    assert_eq!(seen["cut"], json!(day_number(20_200_201)));
    assert_eq!(seen["st"], json!(["F51"]));
    assert!(v["objects"]["Plain"]["cut"].is_null());
    assert_eq!(v["unit"], json!("mas"));
}

#[test]
fn an_object_with_no_night_is_still_offered_and_a_length_mismatch_is_refused() {
    let sc = file(vec![(
        "Close",
        object(vec![("fit", set_json(0, &[("empyrean", None)], &[], 0, 9))]),
    )]);
    let cols = tool_columns(&sc).unwrap();
    let v: Value = serde_json::from_str(&sidecar_json(&sc, &cols).unwrap()).unwrap();
    assert_eq!(v["objects"]["Close"]["d"], json!([]));
    assert_eq!(v["objects"]["Close"]["t"]["empyrean"]["ra"], json!([]));
    let mut bad = file(vec![(
        "A",
        object(vec![(
            "fit",
            set_json(3, &[("empyrean", Some(1.0))], &[], 6, 0),
        )]),
    )]);
    bad.objects
        .get_mut("A")
        .unwrap()
        .sets
        .get_mut("fit")
        .unwrap()
        .tools
        .get_mut("empyrean")
        .unwrap()
        .ra_mas
        .pop();
    let e = sidecar_json(&bad, &tool_columns(&bad).unwrap()).unwrap_err();
    assert!(e.contains("A") && e.contains("empyrean"), "{e}");
}

#[test]
fn the_coverage_card_puts_a_share_on_a_log_axis_from_a_tenth_of_a_percent() {
    let cov = Coverage {
        schema_version: crate::coverage::SCHEMA_VERSION,
        engine_version: "v".into(),
        arm: crate::coverage::ARM.into(),
        draws: 10,
        interval: 0.95,
        min_trace_ratio: 1.0,
        objects: vec![],
        groups: vec![crate::coverage::Group {
            group: "comets".into(),
            objects: 6,
            predictions: 12_345,
            levels: vec![crate::coverage::Level {
                sigma: 1,
                d2_over: 1.0,
                observed: 0.01,
                lo: 0.0005,
                hi: 0.1,
                expected: 0.6065,
            }],
        }],
    };
    let h = coverage_card_html(&cov, Some("#s15"));
    // 1% is a third of the way, 10% two thirds, below 0.1% is the left edge.
    assert!(h.contains("class=\"ob\" style=\"left:33.3%\""), "{h}");
    assert!(
        h.contains("class=\"wh\" style=\"left:0.0%;width:66.7%\""),
        "{h}"
    );
    assert!(h.contains("comets <span>6 objects"), "{h}");
    assert!(h.contains("12\u{202f}345 predictions"), "{h}");
    assert!(h.contains("<a href=\"#s15\">Details</a>"));
    assert!(
        h.contains("Partial-arc predictions outside empyrean's stated ellipse"),
        "{h}"
    );
    assert!(!coverage_card_html(&cov, None).contains("Details"));
}

#[test]
fn the_page_and_the_files_that_publish_it_agree_on_every_sidecar() {
    // Every file the page fetches from beside itself must be in each list that copies the page:
    // the per-release publisher, the latest and archive copies and the artifact of the workflow.
    let out = std::path::Path::new("results/validation_report.html");
    let publish = include_str!("../../../scripts/publish-release.sh");
    let workflow = include_str!("../../../.github/workflows/validation.yml");
    let makefile = include_str!("../../../Makefile");
    for (what, path) in [
        ("data", crate::report::dataset_path_for(out)),
        ("predict", crate::report::predict_path_for(out)),
        ("fits", crate::report::fits_path_for(out)),
    ] {
        let name = path.file_name().unwrap().to_str().unwrap();
        assert!(
            publish.contains(name),
            "{what}: {name} is not in scripts/publish-release.sh"
        );
        assert!(
            workflow.contains(&format!("results/{name}")),
            "{what}: {name} is not in the workflow"
        );
    }
    let fits = crate::report::fits_path_for(out);
    let name = fits.file_name().unwrap().to_str().unwrap();
    assert_eq!(
        workflow.matches(&format!("results/{name}")).count(),
        4,
        "latest, archive, the required paths and the artifact each name the residuals file"
    );
    assert!(
        makefile.contains("validation_report.fits.json"),
        "the Makefile removes it with the page"
    );
}

#[test]
fn a_missing_station_reads_as_a_missing_station_and_a_crash_as_a_stop() {
    assert_eq!(
        plain_reason(
            true,
            "orbitfit exit 1: ValueError: Observatory code 'W84' is not in the station list"
        ),
        "a station is missing from its station list"
    );
    assert_eq!(
        plain_reason(true, "fit failed: KeyError: 'O59'"),
        "a station is missing from its station list"
    );
    // Only the keyword "crash" holds this one.
    assert_eq!(
        plain_reason(true, "the process crashed hard"),
        "the tool stopped with an error"
    );
}

#[test]
fn the_older_tables_hovers_keep_their_lead_and_lose_the_tools_own_message() {
    let t = "no fit: fit failed: LinAlgError: SVD did not converge";
    assert_eq!(plain_title(t), "no fit: the fit did not converge");
    assert_eq!(
        plain_title(
            "not compared: did not converge; fit failed: LinAlgError: SVD did not converge; no start"
        ),
        "not compared: did not converge; the fit did not converge; no start"
    );
    assert_eq!(
        plain_title("2014 AA, C/2023 A3: ValueError\n2020 AV2, Duende: did not converge"),
        "2014 AA, C/2023 A3: the tool stopped with an error\n2020 AV2, Duende: did not converge"
    );
    assert_eq!(
        plain_title(
            "no fit: orbitfit exit 1: ValueError: Observatory code 'W84' is not in the station list"
        ),
        "no fit: a station is missing from its station list"
    );
    assert_eq!(
        plain_title("x; no fit: 1 FLAG_BUILDUP_FAILED, 1 FLAG_NO_ROOT_CONVERGED; y"),
        "x; no fit: 1 buildup failed, 1 no root converged; y"
    );
    // A hover that is already plain is untouched, and so is the page around it.
    assert_eq!(
        plain_title("54 of 55 arcs fit \u{b7} 1 no fit"),
        "54 of 55 arcs fit \u{b7} 1 no fit"
    );
    let page = "<td title=\"no fit: Traceback (most recent call last)\">x</td><p>Error: kept</p><td title=\"ok\">";
    let out = plain_titles(page);
    assert!(
        out.contains("<p>Error: kept</p>")
            && out.contains("title=\"ok\"")
            && !out.contains("Traceback"),
        "{out}"
    );
}

/// The set of an object seen only too close: no scored night, the dates of its rows in `observed`.
fn too_close_set(observed: usize, tools: &[(&str, Option<f64>)]) -> Value {
    let mut v = set_json(0, tools, &[], 0, observed);
    v["observed"] = json!({
        "stn": vec!["F51"; observed],
        "night": (0..observed).map(night).collect::<Vec<_>>(),
        "sigma": vec![1.0; observed],
        "rows": vec![1; observed],
    });
    v
}

#[test]
fn an_object_seen_only_too_close_prints_its_nights_and_no_word_in_its_cells() {
    let tools = [("empyrean", None), ("findorb", None)];
    let sc = file(vec![(
        "Near",
        object(vec![("fit", too_close_set(12, &tools))]),
    )]);
    let cols = tool_columns(&sc).unwrap();
    let html = matrix_html(&sc, &cols, &no_gaps(), &order(&["Near"]), "fit");
    let row = row_of(&html, "Near");
    // The nights column is the station-nights it was observed on, not the scored ones (none).
    assert!(row.contains("<td class=\"x\">12</td>"), "{row}");
    // Its cells are the outlined not-scored cell with the reason on the hover, and no text.
    assert!(!row.contains("<i>"), "{row}");
    assert_eq!(
        row.matches("<td class=\"un\" title=\"Near, ").count(),
        2,
        "{row}"
    );
    assert!(row.contains(TOO_CLOSE_REASON));
    assert!(row.matches("></td>").count() >= 2);
    for c in cell_titles(&html, &["un"]) {
        assert!(!c.is_empty());
    }
}

#[test]
fn the_plot_data_gives_an_object_with_no_scored_night_its_dates_and_a_band_per_tool() {
    let tools = [("empyrean", None), ("findorb", None), ("orbfit", None)];
    let mut sc = file(vec![(
        "Near",
        object(vec![("fit", too_close_set(12, &tools))]),
    )]);
    sc.objects
        .get_mut("Near")
        .unwrap()
        .sets
        .get_mut("fit")
        .unwrap()
        .tools
        .remove("orbfit");
    let cols = vec![
        ToolCol {
            id: "empyrean".into(),
            label: "empyrean".into(),
        },
        ToolCol {
            id: "findorb".into(),
            label: "find_orb".into(),
        },
        ToolCol {
            id: "orbfit".into(),
            label: "OrbFit".into(),
        },
    ];
    let v: Value = serde_json::from_str(&sidecar_json(&sc, &cols).unwrap()).unwrap();
    // The axis is the observation dates, never a placeholder.
    let o = &v["objects"]["Near"];
    assert_eq!(
        (o["lo"].as_i64(), o["hi"].as_i64()),
        (Some(day_number(night(0))), Some(day_number(night(11))))
    );
    assert_eq!(o["d"], json!([]));
    let mut gaps = no_gaps();
    gaps.insert(
        ("Near".into(), "orbfit".into()),
        Gap::NoFit("the fit did not converge".into()),
    );
    let why = band_reasons(&sc, &cols, &gaps);
    // A fitted but unscored tool is outlined with its reason; only a real no-fit is hatched.
    assert_eq!(
        why["Near"]["empyrean"],
        ["u".to_string(), TOO_CLOSE_REASON.to_string()]
    );
    assert_eq!(why["Near"]["findorb"][0], "u");
    assert_eq!(
        why["Near"]["orbfit"],
        ["n".to_string(), "the fit did not converge".to_string()]
    );
    // An object with no date at all has no axis.
    let none = file(vec![(
        "Void",
        object(vec![("fit", set_json(0, &[("empyrean", None)], &[], 0, 0))]),
    )]);
    let v: Value =
        serde_json::from_str(&sidecar_json(&none, &tool_columns(&none).unwrap()).unwrap()).unwrap();
    assert!(v["objects"]["Void"]["lo"].is_null() && v["objects"]["Void"]["hi"].is_null());
}

#[test]
fn the_key_names_the_cells_with_under_fifteen_nights() {
    let sc = file(vec![(
        "A",
        object(vec![(
            "fit",
            set_json(3, &[("empyrean", Some(1.0))], &[], 6, 0),
        )]),
    )]);
    let cols = tool_columns(&sc).unwrap();
    let h = table_html(&sc, &cols, &no_gaps(), &order(&["A"]));
    assert!(
        h.contains("<i class=\"cf\"></i><span>under 15 nights</span>"),
        "{h}"
    );
}

#[test]
fn the_cards_say_how_many_objects_the_medians_cover() {
    let tools = [
        ("empyrean", Some(0.5)),
        ("findorb", Some(0.6)),
        ("orbfit", None),
    ];
    let sc = file(vec![
        ("A", object(vec![("fit", set_json(20, &tools, &[], 40, 0))])),
        ("B", object(vec![("fit", set_json(20, &tools, &[], 40, 0))])),
    ]);
    let cols = vec![
        ToolCol {
            id: "empyrean".into(),
            label: "empyrean".into(),
        },
        ToolCol {
            id: "findorb".into(),
            label: "find_orb".into(),
        },
        ToolCol {
            id: "orbfit".into(),
            label: "OrbFit".into(),
        },
    ];
    let card = rms_card_html(&sc, &cols, &no_gaps(), "fit", "t", "#a");
    // empyrean scored 2; OrbFit was fitted on both and scored on neither.
    assert!(
        card.contains("fitted 2 of 2; the medians cover the 2 scored on both"),
        "{card}"
    );
    assert!(
        card.contains("fitted 2 of 2; the medians cover the 0 scored on both"),
        "{card}"
    );
    assert!(
        card.contains("<div>scored 2</div>") && card.contains("<div>scored 0</div>"),
        "{card}"
    );
}

fn cov_of(engine: &str) -> Coverage {
    Coverage {
        schema_version: crate::coverage::SCHEMA_VERSION,
        engine_version: engine.into(),
        arm: crate::coverage::ARM.into(),
        draws: 10,
        interval: 0.95,
        min_trace_ratio: 1.0,
        groups: vec![],
        objects: vec![
            crate::coverage::ObjectRow {
                object: "Eros".into(),
                group: "asteroids".into(),
                predictions: 1234,
                outside: [0.5, 0.2, 0.01],
            },
            crate::coverage::ObjectRow {
                object: "Encke".into(),
                group: "comets".into(),
                predictions: 99,
                outside: [0.9, 0.7, 0.4],
            },
            crate::coverage::ObjectRow {
                object: "Oumuamua".into(),
                group: "interstellar".into(),
                predictions: 500,
                outside: [0.8, 0.5, 0.2],
            },
        ],
    }
}

#[test]
fn the_by_object_section_is_sorted_by_the_share_outside_three_sigma_with_the_expected_in_the_header()
 {
    let h = coverage_section_html(&cov_of("empyrean-core 0.11.1"), "4.2");
    let at = |n: &str| {
        h.find(&format!("<th class=\"o\" scope=\"row\">{n}</th>"))
            .unwrap()
    };
    assert!(
        at("Encke") < at("Oumuamua") && at("Oumuamua") < at("Eros"),
        "{h}"
    );
    assert!(
        h.contains("id=\"s-cov\"")
            && h.contains(">4.2<")
            && h.contains("Predictions outside the stated ellipse, by object")
    );
    // The header: one column for the object, group, predictions and each sigma, then the expected.
    for want in [
        "outside 1\u{3c3}",
        "outside 2\u{3c3}",
        "outside 3\u{3c3}",
        "<th scope=\"col\">61%</th>",
        "<th scope=\"col\">14%</th>",
        "<th scope=\"col\">1.1%</th>",
    ] {
        assert!(h.contains(want), "{want}: {h}");
    }
    assert!(h.contains("1\u{202f}234"));
    // A share more than twice the expected one is marked.
    assert!(
        h.contains("<td class=\"hi\">70%</td>") && h.contains("<td class=\"\">50%</td>"),
        "{h}"
    );
}

#[test]
fn predictions_from_another_engine_than_the_reports_are_refused_by_name() {
    assert!(check_engine(&cov_of("empyrean-core 0.11.1\nvilleneuve 1.26.5"), "0.11.1").is_ok());
    let e = check_engine(&cov_of("empyrean-core 0.11.0\nvilleneuve 1.26.5"), "0.11.1").unwrap_err();
    assert!(
        e.contains("empyrean-core 0.11.0") && e.contains("0.11.1") && e.contains("coverage.json"),
        "{e}"
    );
    assert!(check_engine(&cov_of("something else"), "0.11.1").is_err());
    // The engine the predictions came from is a row of empyrean's settings table.
    let rows = scoring_rows_html(Some(&cov_of("empyrean-core 0.11.1\nvilleneuve 1.26.5")));
    assert!(
        rows.contains(
            "<tr><td>prediction engine</td><td>empyrean-core 0.11.1, villeneuve 1.26.5</td></tr>"
        ),
        "{rows}"
    );
    assert!(!scoring_rows_html(None).contains("prediction engine"));
}

#[test]
fn a_tool_that_waits_for_a_key_or_prints_a_flag_is_made_plain() {
    assert_eq!(
        plain_title("no fit: stdout tail: Name (Ctrl-D to quit)?"),
        "no fit: the tool stopped with an error"
    );
    assert_eq!(
        plain_title("stderr: it broke"),
        "the tool stopped with an error"
    );
    assert_eq!(
        plain_title(
            "no fit: layup flag 3, FLAG_NO_ROOT_CONVERGED: candidates were produced, none converged"
        ),
        "no fit: the fit did not converge"
    );
    assert!(!plain_titles("<td title=\"x flag 2 y\">").contains("flag 2"));
}

/// The plot's decisions run under node, from the text the page carries.
fn run_node(body: &str) -> Option<String> {
    let node = std::process::Command::new("node").arg("--version").output();
    if node.is_err() {
        assert!(
            std::env::var_os("CI").is_none(),
            "node is not on this CI runner image: the plot test cannot run"
        );
        eprintln!("node not found: skipping the plot test locally");
        return None;
    }
    let js = FIT_JS;
    let a = js
        .find("// PURE_BEGIN")
        .expect("the script marks its pure part");
    let b = js
        .find("// PURE_END")
        .expect("the script marks its pure part");
    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("plot.js");
    std::fs::write(
        &script,
        format!("{}\nconst assert = require('assert');\n{body}", &js[a..b]),
    )
    .unwrap();
    let out = std::process::Command::new("node")
        .arg(&script)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn the_plot_window_the_scale_labels_and_the_bands_follow_their_rules_under_node() {
    let _ = run_node(
        r#"
// With unseen data: the cut back by 1100 days, or 1.5 times the unseen span if longer.
assert.deepStrictEqual(fitPlotWindow({lo: 0, hi: 5000, cut: 4800}), {lo: 3700, hi: 5000});
assert.deepStrictEqual(fitPlotWindow({lo: 0, hi: 5000, cut: 2000}), {lo: 0, hi: 5000}, 'a long unseen span reaches further back');
assert.deepStrictEqual(fitPlotWindow({lo: -9000, hi: 5000, cut: 2000}), {lo: 2000 - 4500, hi: 5000});
assert.deepStrictEqual(fitPlotWindow({lo: 4000, hi: 5000, cut: 4800}), {lo: 4000, hi: 5000}, 'never before the first date');
// Without: the whole arc, at most 20 years.
assert.deepStrictEqual(fitPlotWindow({lo: 100, hi: 3000, cut: null}), {lo: 100, hi: 3000});
assert.deepStrictEqual(fitPlotWindow({lo: 0, hi: 9000, cut: null}), {lo: 9000 - 7305, hi: 9000});
// One night alone gets a week around it.
assert.deepStrictEqual(fitPlotWindow({lo: 100, hi: 100, cut: null}), {lo: 96.5, hi: 103.5});
// No date, no axis.
assert.strictEqual(fitPlotWindow({lo: null, hi: null, cut: null}), null);
// Every dashed line drawn is labelled, and the top of the scale too.
const asinh = (v) => Math.asinh(v / 0.3), h2 = 20;
const Y = (top) => (v) => Math.max(-1, Math.min(1, asinh(v) / asinh(top))) * h2;
assert.deepStrictEqual(fitScaleLabels(1, Y(1)).map((q) => q.v), [1]);
assert.deepStrictEqual(fitScaleLabels(3, Y(3)).map((q) => q.v), [1, 3]);
assert.deepStrictEqual(fitScaleLabels(30, Y(30)).map((q) => q.v), [1, 10, 30]);
// The top moves up where it would sit on the line below it.
const l = fitScaleLabels(30, Y(30));
assert.ok(l[2].dy < l[1].dy, JSON.stringify(l));
// A row with nothing to draw: hatched for a failed fit, outlined for the rest, with its reason.
const why = {empyrean: ['u', 'seen only too close'], orbfit: ['n', 'the fit did not converge']};
assert.deepStrictEqual(fitBand(why, 'orbfit', 'x'), {kind: 'n', reason: 'the fit did not converge'});
assert.deepStrictEqual(fitBand(why, 'empyrean', 'x'), {kind: 'u', reason: 'seen only too close'});
assert.deepStrictEqual(fitBand(why, 'kete', 'fallback'), {kind: 'u', reason: 'fallback'});
"#,
    );
}
