//! `empyrean-validation` CLI — channel-agnostic meta operations.
//!
//! Subcommands:
//!
//! - [`plan`](PlanArgs) — generate a [`ValidationPlan`] JSON using the
//!   shared [`crate::catalog`] and [`crate::plan::build_plan`]. Output
//!   is the canonical fixture every per-channel runner consumes.
//! - [`strip-plan`](StripPlanArgs) — reduce a channel-result JSON (the
//!   rust reference's) to the canonical plan, keeping only the
//!   plan-contract keys and popping everything else.
//! - [`arm-plan`](ArmPlanArgs) — clone every propagation row of a source
//!   arm (`--from`) into one or more destination arms (`--to`), rewriting
//!   only `propagation_uncertainty`. Used to derive the detection-off /
//!   tolerance / prebuilt-system timing arms from the `none_detection_on`
//!   and `first_order_detection_on` grids.
//! - [`merge-external`](MergeExternalArgs) — fold ASSIST and find_orb
//!   per-channel JSONs into a base channel JSON (typically the rust
//!   runner's), populating the `assist_*` / `findorb_*` fields on each
//!   row so the report can show 3-way comparisons.
//! - [`report`](ReportArgs) — render an HTML validation report from
//!   one or more channel JSONs (rust must be present as the reference
//!   channel) via [`crate::report::generate_report`].
//! - [`ci-check`](CiCheckArgs) — read the CI summary JSON written by
//!   `report --summary` and exit non-zero if any channel in
//!   `--strict-channels` is absent from the summary, failed binding
//!   fidelity at 1e-10, or fell below a `--min-rows` per-axis floor, or
//!   if any object `--plan` names has no reference-channel row.
//!
//! Per-channel runners (the binaries that actually execute
//! propagation / ephemeris / OD against a specific empyrean
//! distribution layer or external reference) live next to that
//! channel's own crate / package — `empyrean-core/src/bin/validate.rs`,
//! `empyrean-validation/runners/assist/run_assist.py`, etc. This CLI
//! never invokes them; it only handles the channel-agnostic glue.

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use empyrean_validation::{
    catalog::{
        RADAR_FIXTURE_OBJECTS, ValidationObject, all_objects, filter_by_name, filter_by_population,
    },
    comparators::{self, ComparatorOutcome, Folded, read_tool_records},
    inputs::{InputProduct, cache_file_name, missing_input},
    plan::{PlanConfig, build_plan},
    report::{
        FLOOR_EXCEPTIONS, FloorExceptionVerdict, SUMMARY_TEST_TYPES, floor_exception_verdict,
        generate_report,
    },
    schema::{OrbitComparison, ValidationResult, channels, test_types},
};

#[derive(Parser, Debug)]
#[command(
    name = "empyrean-validation",
    version,
    about = "Cross-channel validation framework — plan generator, external merge, report renderer, CI gate"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Generate a validation plan JSON (test grid + IC + Horizons references).
    Plan(PlanArgs),
    /// Strip a channel-result JSON down to the canonical plan contract.
    StripPlan(StripPlanArgs),
    /// Clone every propagation row of a source arm into one or more
    /// destination arms (rewriting only `propagation_uncertainty`).
    ArmPlan(ArmPlanArgs),
    /// Merge ASSIST / find_orb per-channel JSONs into a rust-channel JSON.
    /// Boxed: this variant's argument struct is far larger than the others, so
    /// keeping it behind a pointer keeps `Command` small.
    MergeExternal(Box<MergeExternalArgs>),
    /// Render an HTML report from one or more channel JSONs.
    Report(ReportArgs),
    /// Read a CI summary JSON and exit non-zero on fidelity failures.
    CiCheck(CiCheckArgs),
    /// List the catalog objects a run would cover, with CI-safe slugs.
    ListObjects(ListObjectsArgs),
    /// Generate the walk-forward window manifest from the pinned fixtures.
    Windows(WindowsArgs),
    /// Score walk-forward prediction sidecars against the window manifest.
    ScorePredictions(ScorePredictionsArgs),
}

#[derive(Parser, Debug)]
struct WindowsArgs {
    /// Optical PSV fixture directory (sibling `manifest.json` supplies the
    /// snapshot id).
    #[arg(long, default_value = "fixtures/psv")]
    fixtures_dir: PathBuf,
    /// Output manifest path.
    #[arg(short, long, default_value = "fixtures/windows.json")]
    output: PathBuf,
    /// Nights per walk step in the base schedule.
    #[arg(long, default_value_t = 1)]
    bundle_nights: u32,
    /// EFCC2020 debias table directory. Required unless --no-debias.
    #[arg(long)]
    debias_dir: Option<PathBuf>,
    /// Generate without debias corrections — an explicit, loud choice.
    #[arg(long, default_value_t = false)]
    no_debias: bool,
}

#[derive(Parser, Debug)]
struct ScorePredictionsArgs {
    /// Window manifest path.
    #[arg(long, default_value = "fixtures/windows.json")]
    manifest: PathBuf,
    /// Prediction sidecar JSONL path(s) (`*_predictions.jsonl`, `.gz` ok).
    #[arg(long, required = true)]
    predictions: Vec<PathBuf>,
    /// Window-record sidecar JSONL path(s) (`*_windows.jsonl`).
    #[arg(long)]
    windows: Vec<PathBuf>,
    /// Scored-prediction JSONL output.
    #[arg(long, default_value = "results/validation_predict_scored.jsonl")]
    out_scored: PathBuf,
    /// Surface-aggregate JSON output (what the report embeds).
    #[arg(long, default_value = "results/validation_predict_agg.json")]
    out_agg: PathBuf,
    /// Which σ table scores this pass.
    #[arg(long, default_value = "pinned")]
    sigma_table: String,
    /// Score against raw (undebiased) positions — the sensitivity arm.
    #[arg(long, default_value_t = false)]
    raw_positions: bool,
    /// Which predictive law scores each row: `own` (the arm's recorded error
    /// law — the ranking view), `normal`, or `student-t`. A series with no
    /// recorded law is refused under `own`.
    #[arg(long, default_value = "own")]
    scoring_law: String,
    /// Degrees of freedom ν for a pinned `--scoring-law student-t`.
    #[arg(long)]
    scoring_nu: Option<f64>,
    /// Baseline series (`config_arm`) for the paired log-score difference;
    /// defaults to the normal-law, rejection-off arm.
    #[arg(long)]
    baseline_series: Option<String>,
}

#[derive(Parser, Debug)]
struct ListObjectsArgs {
    /// Subset of object names to include (case-insensitive). Empty = all.
    #[arg(long, value_delimiter = ',')]
    only: Vec<String>,
    /// Subset of populations to include. Empty = all.
    #[arg(long, value_delimiter = ',')]
    populations: Vec<String>,
    /// `json` emits `[{"name","slug"}]` for a CI matrix; `lines` emits
    /// `<slug>\t<name>` for shell consumption.
    #[arg(long, default_value = "json")]
    format: String,
}

#[derive(Parser, Debug)]
struct PlanArgs {
    /// Output JSON path.
    #[arg(short, long, default_value = "results/validation_plan.json")]
    output: PathBuf,
    /// Subset of object names to include (case-insensitive). Empty = all.
    #[arg(long, value_delimiter = ',')]
    only: Vec<String>,
    /// Subset of populations to include. Empty = all.
    #[arg(long, value_delimiter = ',')]
    populations: Vec<String>,
    /// Force model tiers to evaluate (one row per tier per object/dt).
    #[arg(long, value_delimiter = ',', default_values_t = ["standard".to_string()])]
    tiers: Vec<String>,
    /// Emit both first-order-with-cov and f64-no-cov rows so the
    /// report can axis on uncertainty method. Set `false` to emit
    /// f64-no-cov only.
    #[arg(long, default_value_t = true)]
    uncertainty_axis: bool,
    /// Pinned inputs snapshot directory for SBDB / Horizons (the suite reads
    /// this and nothing else; CI sets it via the Makefile's CACHE_DIR).
    #[arg(long, default_value = "fixtures")]
    cache_dir: PathBuf,
}

#[derive(Parser, Debug)]
struct StripPlanArgs {
    /// Channel-result JSON to derive the plan from (the rust reference's
    /// unified `validation_rust.json`).
    #[arg(short, long)]
    input: PathBuf,
    /// Output plan JSON path.
    #[arg(short, long, default_value = "results/validation_plan.json")]
    output: PathBuf,
}

#[derive(Parser, Debug)]
struct ArmPlanArgs {
    /// Plan JSON to read the source arm's propagation rows from.
    #[arg(short, long, default_value = "results/validation_plan.json")]
    input: PathBuf,
    /// Output JSON path.
    #[arg(short, long)]
    output: PathBuf,
    /// Source arm: clone every propagation row whose `propagation_uncertainty`
    /// equals this (e.g. `none_detection_on`, `first_order_detection_on`).
    #[arg(long)]
    from: String,
    /// Destination arm(s): each source row is cloned once per value, with
    /// `propagation_uncertainty` rewritten to it (e.g.
    /// `none_detection_off,none_detection_off_eps1e-6`).
    #[arg(long, value_delimiter = ',', required = true)]
    to: Vec<String>,
    /// Emit ONLY the newly cloned rows (the subset the core replay runs
    /// against). Default: emit the full input plan with the new rows appended.
    #[arg(long, default_value_t = false)]
    new_only: bool,
}

#[derive(Parser, Debug)]
struct MergeExternalArgs {
    /// Base channel JSON (usually the rust runner's
    /// `validation_rust.json`) — its `assist_*` / `findorb_*` fields
    /// are populated in place.
    #[arg(short, long)]
    input: PathBuf,
    /// Output JSON path. Defaults to overwriting `--input`.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// ASSIST per-channel JSON (from `runners/assist/run_assist.py`).
    #[arg(long)]
    assist: Option<PathBuf>,
    /// Core first-order STM sidecar (from `validate-core --stm-output`). Each
    /// `{object, dt_days, propagation_uncertainty, emp_stm}` record is folded as
    /// `emp_stm` onto the matching core propagation row — the empyrean side of
    /// the STM-agreement comparison. The pinned validation schema the core links
    /// has no STM field, so the STM travels out of band here.
    #[arg(long)]
    core_stm: Option<PathBuf>,
    /// Finite-difference STM sidecar for the STM-validation panel. Each
    /// `{object, dt_days, propagation_uncertainty, fd_stm, var_stm_fixed}` record
    /// is folded as `fd_stm` (the ASSIST single-particle central finite-difference
    /// reference) and `var_stm_fixed` (the corrected ASSIST variational STM) onto
    /// the matching core row.
    #[arg(long)]
    core_fd_stm: Option<PathBuf>,
    /// find_orb per-channel JSON (from `runners/findorb/run_findorb.py`).
    #[arg(long)]
    findorb: Option<PathBuf>,
    /// find_orb radar-augmented JSON (the second pass over `fixtures/psv-radar/`,
    /// run with `--test-type orbit_determination_radar`). Its rows attach to the
    /// `orbit_determination_radar` OD rows.
    #[arg(long)]
    findorb_radar: Option<PathBuf>,
    /// OpenOrb (oorb) per-channel JSON (from `runners/oorb/run_oorb.py`).
    /// Folds propagation + ephemeris fields onto matching rust rows.
    #[arg(long)]
    oorb: Option<PathBuf>,
    /// OrbFit per-channel JSON (from `runners/orbfit/run_orbfit.py`).
    /// Folds OD-row fields (RMS + observation counts) onto matching
    /// rust rows.
    #[arg(long)]
    orbfit: Option<PathBuf>,
    /// layup per-channel JSON (from `runners/layup/run_layup.py`).
    /// Folds OD-row fields (χ² / reduced-χ² / observation count /
    /// convergence) onto matching rows.
    #[arg(long)]
    layup: Option<PathBuf>,
    /// adam-core per-channel JSON (from `runners/adam-core/run_adam_core.py`).
    /// Folds propagation + ephemeris + OD fields (the released adam-core
    /// 0.8.0 / adam-assist 0.7.0, CORE_OD_V1) onto matching rows, with its
    /// version and settings.
    #[arg(long)]
    adam_core: Option<PathBuf>,
    /// adam-core Rust-API per-channel JSON (from `runners/adam-core-rust`).
    /// The same adam-core release through its public Rust crates (adam_core
    /// 0.8.0 + adam_assist 0.7.0); folds the same fields as `--adam-core`
    /// under its own tool id, `adam-core-rust`.
    #[arg(long)]
    adam_core_rust: Option<PathBuf>,
    /// kete per-channel JSON (from `runners/kete/run_kete.py`). Currently
    /// folds per-row wall-clock timing only (`kete_time_ms`) — kete is not
    /// yet a selectable comparison tool in the report registry.
    #[arg(long)]
    kete: Option<PathBuf>,
    /// jorbit per-channel JSON (from `runners/jorbit/run_jorbit.py`).
    /// Folds per-row wall-clock timing only (`jorbit_time_ms`).
    #[arg(long)]
    jorbit: Option<PathBuf>,
    /// GRSS per-channel JSON (from `runners/grss/run_grss.py`). Folds
    /// propagation + ephemeris + OD fields onto matching rows — the widest
    /// external reference in the suite.
    #[arg(long)]
    grss: Option<PathBuf>,
    /// GRSS radar-augmented JSON (its `--radar` pass over
    /// `fixtures/psv-radar/`). Its rows attach to the
    /// `orbit_determination_radar` OD rows, the same way `--findorb-radar`
    /// does.
    #[arg(long)]
    grss_radar: Option<PathBuf>,
    /// JPL SBDB cache directory (e.g. `$CACHE_DIR/sbdb`). Reads each OD
    /// object's cached SBDB response and folds JPL's own reported fit
    /// quality (normalized RMS, n_obs_used, radar counts, data-arc,
    /// condition code, provenance) onto its OD rows as the `ref_od_*`
    /// reference — making JPL a full OD tool alongside find_orb / layup.
    #[arg(long)]
    jpl_sbdb_cache: Option<PathBuf>,
    /// A file of `TOOL=REASON` lines, one per comparator whose file never
    /// arrived (its leg failed and staged nothing). Each is recorded as
    /// `failed: <reason>` in the comparator sidecar so the report names it,
    /// exactly like a comparator whose file was present but malformed.
    #[arg(long = "comparator-absent-file")]
    comparator_absent_file: Option<PathBuf>,
}

#[derive(Parser, Debug)]
struct ReportArgs {
    /// One or more JSON files of `ValidationResult` rows. Repeat the
    /// flag or comma-separate. The `rust` channel must be present in
    /// at least one input as the reference.
    #[arg(short, long, value_delimiter = ',', required = true)]
    results: Vec<PathBuf>,
    /// Output HTML path.
    #[arg(short, long, default_value = "results/validation_report.html")]
    output: PathBuf,
    /// Optional CI summary JSON: per-channel pass count + max diffs.
    /// Use `ci-check` to gate a CI workflow on the contents.
    #[arg(long)]
    summary: Option<PathBuf>,
    /// Walk-forward predictive-power aggregate(s) (`score-predictions
    /// --out-agg`), for Part 4.2. Repeat the flag or comma-separate.
    ///
    /// Multiple files are treated as disjoint shards of ONE walk and are merged
    /// by concatenating their families; shards whose `snapshot_id` differ are
    /// refused rather than pooled. Aggregates only — the per-prediction JSONL
    /// stays off the page; only the per-object timeline travels, as a sidecar.
    #[arg(long, value_delimiter = ',')]
    predict_agg: Vec<PathBuf>,
    /// Additional walk RUN aggregate(s) (`score-predictions --out-agg`), each
    /// rendered as its own block in Part 4.2 after the production content.
    /// Repeat the flag or comma-separate.
    ///
    /// Unlike `--predict-agg`, these are NOT shards of the production walk and
    /// are NEVER merged into it: each file is one independent run (its own
    /// engine build, arms and scoring), rendered on its own so two runs are
    /// never silently pooled under one tool with near-duplicate arm names.
    #[arg(long, value_delimiter = ',')]
    predict_run: Vec<PathBuf>,
    /// The pinned snapshot's SBDB directory (`fixtures/sbdb`). With it the
    /// summary's input-covariance check also compares every uncertainty row's
    /// `input_cov_source` to the snapshot's own orbit id for that object;
    /// without it the check still requires the `sbdb:<orbit_id>` form and the
    /// seed on every uncertainty row.
    #[arg(long)]
    sbdb_dir: Option<PathBuf>,
    /// The `YYYYMMDD_HHMMSS` timestamp the publish step files this run's archive
    /// under (`archive/<timestamp>/`). The workflow mints it once, before the
    /// report is rendered, and both the render and the upload use it. The cite
    /// block links the permanent archive page with it. Omit it for a render that
    /// is not published (a PR run, act, local): the report then says so and
    /// carries no link.
    #[arg(long)]
    archive_timestamp: Option<String>,
}

#[derive(Parser, Debug)]
struct CiCheckArgs {
    /// CI summary JSON written by `report --summary`.
    #[arg(short, long)]
    summary: PathBuf,
    /// Channels that must pass binding fidelity (1e-10) on every row.
    /// Comma-separated. Channels not in this list are surfaced in the
    /// report but don't fail CI.
    ///
    /// A strict channel that is ABSENT from the summary is a failure, not
    /// a skip — a channel that produced no output at all is the most
    /// severe outcome available, and the gate must not read it as silence.
    #[arg(long, value_delimiter = ',', default_values_t = ["c".to_string(), "cli".to_string(), "python".to_string()])]
    strict_channels: Vec<String>,
    /// Minimum compared-row count per test type, as `<test_type>=<count>`
    /// or `<channel>:<test_type>=<count>`. Repeatable and/or comma-separated,
    /// e.g. `--min-rows orbit_determination=50,rust:orbit_determination_radar=5`.
    ///
    /// Unscoped entries are enforced against every strict channel. Aggregate
    /// row counts cannot catch a single dead axis: a run with the full
    /// propagation and ephemeris grid and ZERO orbit-determination rows has
    /// tens of thousands of compared rows and passes an aggregate check
    /// without having tested orbit determination at all. That is precisely
    /// the state this suite shipped in. Floors are per-axis for that reason.
    ///
    /// A `<channel>:` prefix scopes the floor to one named channel, which
    /// need NOT be strict. That exists because an axis can be real and worth
    /// gating while living on only one channel: `orbit_determination_radar`
    /// is produced by the rust runner and by nothing else
    /// (`empyrean_validation::plan::PLAN_RUST_ONLY_TEST_TYPES`,
    /// `empyrean-s1ab`), so its floor belongs on `rust`. A scoped floor on a
    /// channel missing from the summary is a failure, exactly like a strict
    /// channel that produced nothing.
    ///
    /// Scale these when running an object subset; prefer `--catalog-floors`
    /// for a full-catalog run so the numbers cannot drift from the catalog.
    #[arg(long, value_delimiter = ',')]
    min_rows: Vec<String>,
    /// Enforce the per-axis floors implied by the catalog, on top of any
    /// `--min-rows` given. Only valid for a FULL-catalog run.
    ///
    /// The floors are not free-standing numbers, they are facts about the
    /// catalog: one `orbit_determination` row per catalog object, and one
    /// `orbit_determination_radar` row per object with a manifest-pinned radar
    /// fixture. Spelling them as literals in the workflow meant adding a
    /// catalog object silently under-strictened the gate — the floor stayed
    /// at the old count and the new object's absence from the OD axis would
    /// have passed. Derived here instead, from
    /// [`empyrean_validation::catalog`], so the two cannot drift.
    #[arg(long)]
    catalog_floors: bool,
    /// The plan the run replayed (`results/validation_plan.json`). Every
    /// object it names must have at least one reference-channel row in the
    /// summary (`reference_rows_by_object`, written by `report --summary`);
    /// objects with none fail the gate by name.
    ///
    /// The per-axis NOTE for unreferenced rows stays a note: an axis the
    /// reference does not run is a known gap. An object with no reference
    /// rows at all is not: the reference leg that should have replayed it
    /// delivered nothing, every other channel's rows for it went
    /// unreferenced, and the strict-channel check passed on the rest.
    #[arg(long)]
    plan: Option<PathBuf>,
    /// The external comparators this run requested (the workflow's
    /// `EXTERNAL_TOOLS`, comma-separated, plus `jpl-sbdb`, the pinned SBDB OD
    /// reference every reduce merges). Every one must have merged, and every
    /// one of its merge paths must have landed more than 0 rows
    /// ([`COMPARATOR_MERGE_PATHS`]); a failure names the comparator, the path
    /// and the reason (absent, failed with its error, or 0 rows). Only valid
    /// for a FULL-catalog run: a subset can legitimately produce 0 on a path
    /// (act's find_orb leg writes no propagation rows), so a subset run omits
    /// the flag and keeps the NOTE on a failed comparator. A summary that
    /// carries no per-path counts fails the requirement rather than passing it.
    #[arg(long, value_delimiter = ',')]
    require_comparators: Vec<String>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Command::Plan(args) => plan(args),
        Command::StripPlan(args) => strip_plan(args),
        Command::ArmPlan(args) => arm_plan(args),
        Command::MergeExternal(args) => merge_external(*args),
        Command::Report(args) => report(args),
        Command::CiCheck(args) => ci_check(args),
        Command::ListObjects(args) => list_objects(args),
        Command::Windows(args) => empyrean_validation::windows::run(
            &args.fixtures_dir,
            &args.output,
            &empyrean_validation::windows::WindowsOptions {
                bundle_nights: args.bundle_nights,
                debias_dir: args.debias_dir.clone(),
                no_debias: args.no_debias,
            },
        )
        .map_err(Into::into),
        Command::ScorePredictions(args) => {
            use empyrean_validation::predict_compare::ScoringLawOpt;
            let scoring_law = match args.scoring_law.as_str() {
                "own" => ScoringLawOpt::Own,
                "normal" => ScoringLawOpt::Normal,
                "student-t" => ScoringLawOpt::StudentT,
                other => {
                    return Err(format!(
                        "unknown --scoring-law {other:?} (own | normal | student-t)"
                    )
                    .into());
                }
            };
            empyrean_validation::predict_compare::run(
                &args.manifest,
                &args.predictions,
                &args.windows,
                &args.out_scored,
                &args.out_agg,
                &empyrean_validation::predict_compare::ScoreOptions {
                    sigma_table: args.sigma_table.clone(),
                    apply_debias: !args.raw_positions,
                    scoring_law,
                    scoring_nu: args.scoring_nu,
                    baseline_series: args.baseline_series.clone(),
                },
            )
            .map_err(Into::into)
        }
    }
}

/// Resolve `--populations` / `--only` to a concrete object set.
///
/// Shared by `plan` and `list-objects` on purpose: the CI matrix is generated
/// from `list-objects` and every leg's reference shard is generated by `plan`
/// restricted to one of those names. If the two resolved their filters
/// independently they could drift, and the failure would be an object that the
/// matrix never covers — silently absent from the report rather than loudly
/// missing. One function, one answer.
fn select_objects(
    populations: &[String],
    only: &[String],
) -> Result<Vec<&'static ValidationObject>, Box<dyn std::error::Error>> {
    let pool: Vec<&ValidationObject> = if populations.is_empty() {
        all_objects()
    } else {
        let pops: Vec<&str> = populations.iter().map(String::as_str).collect();
        filter_by_population(&pops)
    };
    let selected: Vec<&ValidationObject> = if only.is_empty() {
        pool
    } else {
        let names: Vec<&str> = only.iter().map(String::as_str).collect();
        let by_name = filter_by_name(&names);
        // An `--only` name that matches nothing in the catalog is a typo or a
        // renamed object, not a request for fewer objects. Say so, naming it.
        let unmatched: Vec<&str> = names
            .iter()
            .copied()
            .filter(|n| {
                !by_name
                    .iter()
                    .any(|o| o.name.eq_ignore_ascii_case(n.trim()))
            })
            .collect();
        if !unmatched.is_empty() {
            return Err(format!(
                "--only named {} object(s) that are not in the catalog: {}. \
                 A misspelled object would otherwise silently narrow the run.",
                unmatched.len(),
                unmatched.join(", ")
            )
            .into());
        }
        pool.into_iter()
            .filter(|o| by_name.iter().any(|m| m.name == o.name))
            .collect()
    };
    if selected.is_empty() {
        return Err("no matching objects after filters".into());
    }
    Ok(selected)
}

/// Filesystem- and CI-safe token for an object name.
///
/// Object names carry spaces, slashes and apostrophes (`46P/Wirtanen`,
/// `1I/'Oumuamua`), none of which survive a shell word, an artifact name or a
/// path component intact. Anything outside `[A-Za-z0-9._-]` collapses to `_`.
fn object_slug(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn list_objects(args: ListObjectsArgs) -> Result<(), Box<dyn std::error::Error>> {
    let selected = select_objects(&args.populations, &args.only)?;

    // A slug collision would make two objects share one shard directory and
    // one artifact name: the second silently overwrites the first, and the
    // report shows a full catalog while one object was never actually run.
    // Refuse to emit a matrix that could do that.
    let mut seen: std::collections::HashMap<String, &str> = std::collections::HashMap::new();
    for o in &selected {
        let slug = object_slug(o.name);
        if let Some(prev) = seen.insert(slug.clone(), o.name) {
            return Err(format!(
                "object slug collision: {:?} and {:?} both slugify to {:?}. \
                 They would share a shard directory and one would overwrite \
                 the other. Rename one, or widen object_slug().",
                prev, o.name, slug
            )
            .into());
        }
    }

    match args.format.as_str() {
        "json" => {
            let rows: Vec<serde_json::Value> = selected
                .iter()
                .map(|o| serde_json::json!({ "name": o.name, "slug": object_slug(o.name) }))
                .collect();
            println!("{}", serde_json::to_string(&rows)?);
        }
        "lines" => {
            for o in &selected {
                println!("{}\t{}", object_slug(o.name), o.name);
            }
        }
        other => {
            return Err(format!("unknown --format {other:?} (expected `json` or `lines`)").into());
        }
    }
    eprintln!("Listed {} objects", selected.len());
    Ok(())
}

fn plan(args: PlanArgs) -> Result<(), Box<dyn std::error::Error>> {
    let selected = select_objects(&args.populations, &args.only)?;
    eprintln!(
        "Building plan for {} objects, tiers={:?}, uncertainty_axis={}",
        selected.len(),
        args.tiers,
        args.uncertainty_axis
    );

    let cache_dir = expand_tilde(&args.cache_dir);
    let sbdb_cache_dir = cache_dir.join("sbdb");
    let horizons_cache_dir = cache_dir.join("horizons");

    let config = PlanConfig {
        tiers: args.tiers,
        uncertainty_axis: args.uncertainty_axis,
    };

    let plan = build_plan(&selected, &config, &sbdb_cache_dir, &horizons_cache_dir)?;

    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.output, serde_json::to_string_pretty(&plan)?)?;
    eprintln!(
        "Wrote {} plan rows to {}",
        plan.len(),
        args.output.display()
    );
    Ok(())
}

/// Reduce a channel-result JSON to the canonical plan.
///
/// The transformation itself lives in [`empyrean_validation::plan`] — the
/// crate that owns the schema owns the plan contract, so a schema change and
/// a plan change land together instead of drifting apart in a shell one-liner.
/// This replaces an inline Python strip in the Makefile that ran under the
/// empyrean wheel's interpreter, which also means plan generation no longer
/// depends on the wheel venv existing.
fn strip_plan(args: StripPlanArgs) -> Result<(), Box<dyn std::error::Error>> {
    let raw = std::fs::read_to_string(&args.input)
        .map_err(|e| format!("read {}: {e}", args.input.display()))?;
    let rows: Vec<serde_json::Value> =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", args.input.display()))?;
    let (plan, drops) = empyrean_validation::plan::strip_to_plan(&rows)?;

    // Same assertion the Makefile makes on the finished plan, made here at
    // the point the rows are actually discarded, so the message can name the
    // input file that came up empty.
    //
    // Counted by NAME against the OD family, not as "anything that is not
    // propagation or ephemeris". The complement counts a typo'd test type as
    // OD, and it counts any of the narrower recovery axes as if they were the
    // OD axis — a plan of nothing but `non_grav_recovery` rows satisfied the
    // old form while carrying not one differential-correction row of the axis
    // this assertion exists to protect. Both halves are checked: the family
    // must be non-empty, and `orbit_determination` itself must be present.
    let n_od = plan
        .iter()
        .filter(|r| {
            r["test_type"]
                .as_str()
                .is_some_and(test_types::is_orbit_determination)
        })
        .count();
    let n_optical = plan
        .iter()
        .filter(|r| r["test_type"].as_str() == Some(test_types::ORBIT_DETERMINATION))
        .count();
    if n_od > 0 && n_optical == 0 {
        return Err(format!(
            "{} carries {n_od} orbit-determination-family row(s) but ZERO \
             `{}` rows. The other family axes ({}) are checks layered on top of \
             the optical fit, not substitutes for it — a plan with only those \
             deletes the OD axis proper while still looking non-empty.",
            args.input.display(),
            test_types::ORBIT_DETERMINATION,
            test_types::ORBIT_DETERMINATION_FAMILY[1..].join(", "),
        )
        .into());
    }
    if n_od == 0 {
        return Err(format!(
            "{} carries ZERO orbit-determination rows ({} rows in, {} plan rows out). \
             The plan would delete the OD axis from every downstream channel while \
             each one reported success.",
            args.input.display(),
            rows.len(),
            plan.len()
        )
        .into());
    }

    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.output, serde_json::to_string_pretty(&plan)?)?;
    eprintln!(
        "Wrote {} plan rows to {} ({} OD; {})",
        plan.len(),
        args.output.display(),
        n_od,
        drops
    );
    // Name the rust-only test types explicitly on every strip. The rows are
    // dropped by policy (empyrean-s1ab), and a policy nobody is reminded of
    // becomes a defect nobody remembers to undo.
    if drops.rust_only_test_type > 0 {
        eprintln!(
            "  NOTE: {} row(s) dropped as rust-only test types [{}] — no replay \
             driver can fit them yet (empyrean-s1ab). They stay gated by a \
             `rust:`-scoped ci-check row floor.",
            drops.rust_only_test_type,
            empyrean_validation::plan::PLAN_RUST_ONLY_TEST_TYPES.join(", ")
        );
    }
    Ok(())
}

/// Clone every propagation row of the `--from` arm into each `--to` arm.
///
/// The timing arms are DERIVED, not regenerated. Regenerating from the rust
/// channel cannot express them — the public wrapper cannot disable event
/// detection or attach a covariance on demand — so the honest source is the
/// existing `--from` rows, whose object/offset/force-model grid is exactly
/// the grid the destination arms measure. Every field except
/// `propagation_uncertainty` is carried through byte-for-byte, so the new
/// rows deserialize as valid `ValidationResult`s and the core replay compares
/// them against Horizons the same way it does the source rows.
fn arm_plan(args: ArmPlanArgs) -> Result<(), Box<dyn std::error::Error>> {
    let raw = std::fs::read_to_string(&args.input)
        .map_err(|e| format!("read {}: {e}", args.input.display()))?;
    let rows: Vec<serde_json::Value> =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", args.input.display()))?;

    // A clone with only `propagation_uncertainty` rewritten. Any other field
    // touched here would silently make the arm measure a different test than
    // the source row it is derived from.
    let clone_as = |row: &serde_json::Value, variant: &str| -> serde_json::Value {
        let mut c = row.clone();
        c["propagation_uncertainty"] = serde_json::Value::String(variant.to_string());
        c
    };

    let is_source_prop = |row: &serde_json::Value| -> bool {
        row["test_type"].as_str() == Some(test_types::PROPAGATION)
            && row["propagation_uncertainty"].as_str() == Some(args.from.as_str())
    };

    // Grouped by destination arm (all of arm 1, then all of arm 2, …).
    let mut new_rows: Vec<serde_json::Value> = Vec::new();
    let mut per_variant: Vec<(String, usize)> = Vec::new();
    for variant in &args.to {
        let mut n = 0usize;
        for row in &rows {
            if is_source_prop(row) {
                new_rows.push(clone_as(row, variant));
                n += 1;
            }
        }
        per_variant.push((variant.clone(), n));
    }

    if new_rows.is_empty() {
        return Err(format!(
            "{} carries ZERO `{}` propagation rows to clone. The destination \
             arms cannot be derived from a plan that has no `{}` propagation grid.",
            args.input.display(),
            args.from,
            args.from,
        )
        .into());
    }

    let n_new = new_rows.len();
    let mut out: Vec<serde_json::Value> = if args.new_only {
        Vec::with_capacity(n_new)
    } else {
        rows.clone()
    };
    out.extend(new_rows);

    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.output, serde_json::to_string_pretty(&out)?)?;
    let breakdown = per_variant
        .iter()
        .map(|(v, n)| format!("{n} {v}"))
        .collect::<Vec<_>>()
        .join(" + ");
    eprintln!(
        "Wrote {} rows to {} ({breakdown} new{})",
        out.len(),
        args.output.display(),
        if args.new_only {
            ", subset only"
        } else {
            ", appended to the input plan"
        }
    );
    Ok(())
}

/// Run one comparator's load and merge on its own.
///
/// The fold either lands whole or not at all: rows are snapshotted first and
/// restored when it fails, so a comparator that dies halfway (a bad record, an
/// engine error in the middle of a multi-pass fold) leaves nothing of itself on
/// the rows. The failure is named with its reason on stderr and recorded in the
/// outcome list that becomes the sidecar the report reads; the merge goes on to
/// the next comparator.
fn isolated_merge(
    tool: &str,
    rows: &mut Vec<ValidationResult>,
    outcomes: &mut Vec<ComparatorOutcome>,
    fold: impl FnOnce(&mut Vec<ValidationResult>) -> Result<Folded, Box<dyn std::error::Error>>,
) {
    let snapshot = rows.clone();
    match fold(rows) {
        Ok(folded) => outcomes.push(ComparatorOutcome::folded(tool, folded)),
        Err(e) => {
            *rows = snapshot;
            let outcome = ComparatorOutcome::failed(tool, e.to_string());
            eprintln!(
                "  COMPARATOR FAILED --{tool}: {} -- skipped; the merge, the report and ci-check go on.",
                outcome.reason.as_deref().unwrap_or_default()
            );
            outcomes.push(outcome);
        }
    }
}

fn merge_external(args: MergeExternalArgs) -> Result<(), Box<dyn std::error::Error>> {
    let raw = std::fs::read_to_string(&args.input)
        .map_err(|e| format!("read {}: {e}", args.input.display()))?;
    let mut rows: Vec<ValidationResult> = serde_json::from_str(&raw)?;
    let mut outcomes: Vec<ComparatorOutcome> = Vec::new();

    // A comparator the caller already knows did not deliver (its leg failed and
    // staged nothing) is recorded the same way as one whose file is bad, so the
    // published page names it.
    let absent_specs = match &args.comparator_absent_file {
        Some(path) => std::fs::read_to_string(path)
            .map_err(|e| format!("read {}: {e}", path.display()))?
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(str::to_string)
            .collect(),
        None => Vec::<String>::new(),
    };
    for spec in &absent_specs {
        let (tool, reason) = spec.split_once('=').ok_or_else(|| {
            format!("--comparator-absent-file expects TOOL=REASON lines, got `{spec}`")
        })?;
        eprintln!("  COMPARATOR FAILED --{tool}: {reason} -- skipped.");
        outcomes.push(ComparatorOutcome::failed(tool, reason));
    }

    if let Some(path) = &args.core_stm {
        isolated_merge("core-stm", &mut rows, &mut outcomes, |rows| {
            let n = merge_core_stm(rows, path)?;
            eprintln!("Merged {n} core first-order STM rows (emp_stm)");
            Ok(Folded::single("stm", n))
        });
    }
    if let Some(path) = &args.core_fd_stm {
        isolated_merge("core-fd-stm", &mut rows, &mut outcomes, |rows| {
            let n = merge_core_fd_stm(rows, path)?;
            eprintln!("Merged {n} finite-difference STM reference rows (fd_stm)");
            Ok(Folded::single("fd-stm", n))
        });
    }
    if let Some(path) = &args.assist {
        isolated_merge("assist", &mut rows, &mut outcomes, |rows| {
            let (n, n_standalone) = merge_assist(rows, path)?;
            eprintln!("Merged {n} ASSIST rows");
            Ok(Folded::with_paths(
                n,
                &[("folded", n), ("standalone", n_standalone)],
            ))
        });
    }
    if let Some(path) = &args.findorb {
        isolated_merge("findorb", &mut rows, &mut outcomes, |rows| {
            let n = merge_findorb(rows, path)?;
            eprintln!("Merged {n} find_orb rows");
            let (np, ne) = merge_findorb_ephem(rows, path)?;
            if np + ne > 0 {
                eprintln!("Merged {np} find_orb propagation + {ne} ephemeris reference rows");
            }
            Ok(Folded::with_paths(
                n,
                &[("od", n), ("propagation", np), ("ephemeris", ne)],
            ))
        });
    }
    if let Some(path) = &args.findorb_radar {
        isolated_merge("findorb-radar", &mut rows, &mut outcomes, |rows| {
            let n = merge_findorb(rows, path)?;
            eprintln!("Merged {n} find_orb radar rows");
            // The reference channel now carries orbit_determination_radar rows
            // (every channel replays the radar arc), so find_orb's radar fits
            // should fold onto them. Zero folds out of a non-empty input file is
            // therefore an anomaly, not the by-design outcome it once was -- say
            // it out loud rather than let it hide behind an otherwise-silent
            // success.
            if n == 0 {
                eprintln!(
                    "  NOTE: find_orb ran its radar pass but no reference row accepted it. \
                     The reference channel was expected to carry orbit_determination_radar \
                     rows for the radar objects; none matched. Check that the radar OD rows \
                     were replayed into the reference channel. find_orb's radar fits are \
                     preserved verbatim in {}.",
                    path.display()
                );
            }
            Ok(Folded::single("radar", n))
        });
    }
    if let Some(path) = &args.oorb {
        isolated_merge("oorb", &mut rows, &mut outcomes, |rows| {
            let n = merge_oorb(rows, path)?;
            eprintln!("Merged {n} OpenOrb rows");
            Ok(Folded::single("rows", n))
        });
    }
    if let Some(path) = &args.orbfit {
        isolated_merge("orbfit", &mut rows, &mut outcomes, |rows| {
            let n = merge_orbfit(rows, path)?;
            eprintln!("Merged {n} OrbFit rows");
            Ok(Folded::single("rows", n))
        });
    }
    if let Some(path) = &args.layup {
        isolated_merge("layup", &mut rows, &mut outcomes, |rows| {
            let n = merge_layup(rows, path)?;
            eprintln!("Merged {n} layup rows");
            Ok(Folded::single("rows", n))
        });
    }
    if let Some(path) = &args.adam_core {
        isolated_merge("adam-core", &mut rows, &mut outcomes, |rows| {
            let n = merge_adam_core(rows, path)?;
            eprintln!("Merged {n} adam-core rows");
            Ok(Folded::single("rows", n))
        });
    }
    if let Some(path) = &args.adam_core_rust {
        isolated_merge("adam-core-rust", &mut rows, &mut outcomes, |rows| {
            let n = merge_adam_core_rust(rows, path)?;
            eprintln!("Merged {n} adam-core-rust rows");
            Ok(Folded::single("rows", n))
        });
    }
    if let Some(path) = &args.kete {
        isolated_merge("kete", &mut rows, &mut outcomes, |rows| {
            let n = merge_tool_times(rows, path, "kete", "kete_time_ms", |r, v| {
                r.kete_time_ms = v
            })?;
            eprintln!("Merged {n} kete timing rows");
            Ok(Folded::single("timing", n))
        });
    }
    if let Some(path) = &args.jorbit {
        isolated_merge("jorbit", &mut rows, &mut outcomes, |rows| {
            let n = merge_tool_times(rows, path, "jorbit", "jorbit_time_ms", |r, v| {
                r.jorbit_time_ms = v
            })?;
            eprintln!("Merged {n} jorbit timing rows");
            Ok(Folded::single("timing", n))
        });
    }
    if let Some(path) = &args.grss {
        isolated_merge("grss", &mut rows, &mut outcomes, |rows| {
            let n = merge_grss(rows, path)?;
            eprintln!("Merged {n} GRSS rows");
            Ok(Folded::single("rows", n))
        });
    }
    if let Some(path) = &args.grss_radar {
        isolated_merge("grss-radar", &mut rows, &mut outcomes, |rows| {
            let n = merge_grss(rows, path)?;
            eprintln!("Merged {n} GRSS radar rows");
            // Same as `--findorb-radar`: the reference channel now carries
            // orbit_determination_radar rows, so GRSS's radar fits should fold
            // onto them. Zero folds out of a non-empty input file is an anomaly,
            // not a by-design outcome -- say it out loud.
            if n == 0 {
                eprintln!(
                    "  NOTE: GRSS ran its radar pass but no reference row accepted it. \
                     The reference channel was expected to carry orbit_determination_radar \
                     rows for the radar objects; none matched. Check that the radar OD rows \
                     were replayed into the reference channel. GRSS's radar fits -- including \
                     its delay/Doppler residual RMS, an axis no other channel measures -- are \
                     preserved verbatim in {}.",
                    path.display()
                );
            }
            Ok(Folded::single("radar", n))
        });
    }
    if let Some(dir) = &args.jpl_sbdb_cache {
        isolated_merge("jpl-sbdb", &mut rows, &mut outcomes, |rows| {
            let n = merge_jpl(rows, dir)?;
            eprintln!("Merged {n} JPL SBDB OD-reference rows");
            Ok(Folded::single("od-reference", n))
        });
    }

    let out_path = args.output.unwrap_or(args.input);
    std::fs::write(&out_path, serde_json::to_string_pretty(&rows)?)?;
    comparators::write_sidecar(&out_path, &outcomes)?;
    eprintln!("Wrote merged results to {}", out_path.display());
    let failed: Vec<&ComparatorOutcome> = outcomes.iter().filter(|o| o.is_failed()).collect();
    if !failed.is_empty() {
        eprintln!(
            "{} comparator(s) failed and were skipped: {}",
            failed.len(),
            failed
                .iter()
                .map(|o| format!("{} ({})", o.tool, o.failure_line().unwrap_or_default()))
                .collect::<Vec<_>>()
                .join("; ")
        );
    }
    Ok(())
}

/// Parse a JSON `6×6` array-of-arrays into `[[f64; 6]; 6]`. Returns `None`
/// unless the value is exactly a 6-row, 6-column matrix of finite numbers — a
/// malformed or absent STM must stay `None` (not a silently zeroed matrix that
/// would read as a real, wildly-disagreeing STM in the comparison).
fn parse_stm_6x6(v: &serde_json::Value) -> Option<[[f64; 6]; 6]> {
    let rows = v.as_array()?;
    if rows.len() != 6 {
        return None;
    }
    let mut out = [[0.0_f64; 6]; 6];
    for (i, row) in rows.iter().enumerate() {
        let cols = row.as_array()?;
        if cols.len() != 6 {
            return None;
        }
        for (j, x) in cols.iter().enumerate() {
            let f = x.as_f64()?;
            if !f.is_finite() {
                return None;
            }
            out[i][j] = f;
        }
    }
    Some(out)
}

/// Fold Empyrean's own first-order 6×6 STMs from the `validate-core --stm-output`
/// sidecar onto the matching core propagation rows as `emp_stm`. Keyed on
/// object + dt + `propagation_uncertainty`, so the `first_order_detection_on`
/// and `first_order_detection_off` sidecar records land on their own rows. The
/// core links a pinned validation schema with no STM field, so its replay writes
/// the STM here rather than on the row; this is where it rejoins the row.
/// Returns the number of rows that received an `emp_stm`.
fn merge_core_stm(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    let recs = read_tool_records(path)?;
    let mut idx: std::collections::HashMap<(String, i64, Option<String>), &serde_json::Value> =
        Default::default();
    for a in &recs {
        if let (Some(o), Some(d)) = (a["object"].as_str(), a["dt_days"].as_f64()) {
            let unc = a["propagation_uncertainty"].as_str().map(str::to_string);
            idx.insert((o.to_string(), d as i64, unc), a);
        }
    }
    let mut n = 0;
    for r in rows.iter_mut() {
        if r.test_type != "propagation" {
            continue;
        }
        let key = (
            r.object.clone(),
            r.dt_days as i64,
            r.propagation_uncertainty.clone(),
        );
        let Some(a) = idx.get(&key) else { continue };
        if let Some(stm) = parse_stm_6x6(&a["emp_stm"]) {
            r.emp_stm = Some(stm);
            n += 1;
        }
    }
    Ok(n)
}

/// Fold the finite-difference STM reference (and the corrected ASSIST
/// variational STM) from the FD sidecar onto matching core propagation rows,
/// keyed on object + dt + `propagation_uncertainty`. Sets `fd_stm` and, when
/// present, `var_stm_fixed`. Returns the number of rows that received an
/// `fd_stm`.
fn merge_core_fd_stm(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    let recs = read_tool_records(path)?;
    let mut idx: std::collections::HashMap<(String, i64, Option<String>), &serde_json::Value> =
        Default::default();
    for a in &recs {
        if let (Some(o), Some(d)) = (a["object"].as_str(), a["dt_days"].as_f64()) {
            let unc = a["propagation_uncertainty"].as_str().map(str::to_string);
            idx.insert((o.to_string(), d as i64, unc), a);
        }
    }
    let mut n = 0;
    for r in rows.iter_mut() {
        if r.test_type != "propagation" {
            continue;
        }
        let key = (
            r.object.clone(),
            r.dt_days as i64,
            r.propagation_uncertainty.clone(),
        );
        let Some(a) = idx.get(&key) else { continue };
        if let Some(stm) = parse_stm_6x6(&a["fd_stm"]) {
            r.fd_stm = Some(stm);
            n += 1;
        }
        if let Some(stm) = parse_stm_6x6(&a["var_stm_fixed"]) {
            r.var_stm_fixed = Some(stm);
        }
    }
    Ok(n)
}

/// The ASSIST configuration whose numbers the pre-six-arm report showed — the
/// adam-assist defaults (epsilon 1e-6, min_dt 1e-9, adaptive_mode 1, dt 1e-6).
/// Its two arms fold onto the matching core rows so every existing
/// empyrean-vs-ASSIST panel keeps working unchanged; the other five arms live
/// only as standalone rows.
const ASSIST_BACKCOMPAT_CONFIG: &str = "assist_asteroid_institute";

/// Read `assist_pos_au` off a raw ASSIST JSON row.
fn assist_pos3(a: &serde_json::Value) -> Option<[f64; 3]> {
    let arr = a["assist_pos_au"].as_array()?;
    if arr.len() != 3 {
        return None;
    }
    Some([arr[0].as_f64()?, arr[1].as_f64()?, arr[2].as_f64()?])
}

/// One-line resolved-settings string for a standalone ASSIST arm row's `notes`,
/// built from the runner's `assist_config_settings` (read back off the sim after
/// attach + config). The report reads this to render the per-configuration
/// provenance without a schema field for it.
fn assist_settings_note(a: &serde_json::Value) -> String {
    let s = &a["assist_config_settings"];
    if !s.is_object() {
        return String::new();
    }
    format!(
        "config={} integrator={} epsilon={} min_dt={} adaptive_mode={} initial_dt={} (assist {} rebound {})",
        s["config"].as_str().unwrap_or("?"),
        s["integrator"].as_str().unwrap_or("?"),
        s["ias15_epsilon"].as_f64().unwrap_or(f64::NAN),
        s["ias15_min_dt"].as_f64().unwrap_or(f64::NAN),
        s["ias15_adaptive_mode"].as_str().unwrap_or("?"),
        s["initial_dt"].as_f64().unwrap_or(f64::NAN),
        s["assist_version"].as_str().unwrap_or("?"),
        s["rebound_version"].as_str().unwrap_or("?"),
    )
}

/// Snapshot of a core empyrean f64 propagation row, folded onto the standalone
/// ASSIST arm rows: propagated position (AU), wall-clock (ms), and population.
type CoreF64Snapshot = ([f64; 3], Option<f64>, String);

/// Fold the ASSIST channel onto the core reference and append the standalone
/// per-arm rows. Two things happen:
///
/// 1. **Backward-compatible fold.** The `assist_asteroid_institute` arms (the
///    configuration the report's ASSIST panels were built on) fold onto the
///    matching core `none_detection_on` / `first_order_detection_on` rows exactly
///    as before, so every existing empyrean-vs-ASSIST panel renders unchanged.
/// 2. **Standalone arm rows.** ALL six arms (three configurations × variational
///    off/on) are appended as `channel = "assist"` rows carrying their own
///    `assist_time_ms` / `assist_vs_horizons_km` / `assist_stm`, plus the
///    empyrean position (`emp_pos_au`) and STM (`emp_stm`) folded from the core
///    reference so the report can show per-configuration position agreement and
///    per-arm STM agreement. `emp_vs_assist_km` and `speed_ratio` are computed
///    here. The resolved integrator settings ride in `notes`.
///
/// A record ASSIST named unsupported (`assist_unsupported`, a self-perturber)
/// carries no number: step 1 folds its reason into `tool_unsupported` on the
/// reference rows through [`record_tool_config`], and step 2 appends no arm row
/// for it, since an arm row without a time reads as a capped FAIL.
///
/// Returns the number of rows folded onto the core reference (the backward-compat
/// count) and the number of standalone per-arm rows appended; the outcome
/// records both as merge paths.
fn merge_assist(
    rows: &mut Vec<ValidationResult>,
    path: &std::path::Path,
) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let assist = read_tool_records(path)?;
    let au_km = empyrean_validation::compare::AU_KM;

    // Snapshot the core empyrean outputs BEFORE any mutation: the propagated
    // position + timing off the f64 row, and the STM off the first-order row,
    // keyed by (object, dt). The standalone arm rows fold these on.
    let mut core_f64: std::collections::HashMap<(String, i64), CoreF64Snapshot> =
        Default::default();
    let mut core_fo_stm: std::collections::HashMap<(String, i64), [[f64; 6]; 6]> =
        Default::default();
    for r in rows.iter() {
        if r.channel != "core" || r.test_type != "propagation" {
            continue;
        }
        let key = (r.object.clone(), r.dt_days as i64);
        match r.propagation_uncertainty.as_deref() {
            Some("none_detection_on") => {
                if let Some(pos) = r.emp_pos_au {
                    core_f64.insert(key, (pos, r.emp_time_ms, r.population.clone()));
                }
            }
            Some("first_order_detection_on") => {
                if let Some(stm) = r.emp_stm {
                    core_fo_stm.insert(key, stm);
                }
            }
            _ => {}
        }
    }

    // 1. Backward-compatible fold onto core rows (asteroid_institute config only).
    let mut idx: std::collections::HashMap<(String, i64, String), &serde_json::Value> =
        Default::default();
    for a in &assist {
        if let (Some(o), Some(d), Some(arm)) = (
            a["object"].as_str(),
            a["dt_days"].as_f64(),
            a["propagation_uncertainty"].as_str(),
        ) {
            idx.insert((o.to_string(), d as i64, arm.to_string()), a);
        }
    }
    let mut n_folded = 0;
    for r in rows.iter_mut() {
        if r.test_type != "propagation" || r.channel == "assist" {
            continue;
        }
        // The core arm each backward-compat ASSIST arm folds onto; `auto`
        // pairs with the first-order arm (its closest REBOUND analogue).
        let core_arm = match r.propagation_uncertainty.as_deref() {
            Some("auto_detection_on") => "first_order_detection_on",
            Some(other) => other,
            None => continue,
        };
        let arm = if core_arm == "none_detection_on" {
            format!("{ASSIST_BACKCOMPAT_CONFIG}_variational_off")
        } else if core_arm == "first_order_detection_on" {
            format!("{ASSIST_BACKCOMPAT_CONFIG}_variational_on")
        } else {
            continue;
        };
        let key = (r.object.clone(), r.dt_days as i64, arm);
        let Some(a) = idx.get(&key) else { continue };
        record_tool_config(r, "assist", a, "assist");
        r.assist_vs_horizons_km = a["assist_vs_horizons_km"].as_f64();
        r.assist_time_ms = a["assist_time_ms"].as_f64();
        r.assist_call_time_ms = a["assist_call_time_ms"].as_f64();
        if let Some(stm) = parse_stm_6x6(&a["assist_stm"]) {
            r.assist_stm = Some(stm);
        }
        if let (Some(emp), Some(ast)) = (&r.emp_pos_au, assist_pos3(a)) {
            let d = [emp[0] - ast[0], emp[1] - ast[1], emp[2] - ast[2]];
            r.emp_vs_assist_km = Some((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() * au_km);
        }
        if let (Some(emp), Some(ast)) = (r.emp_time_ms, r.assist_time_ms)
            && ast > 0.0
        {
            r.speed_ratio = Some(emp / ast);
        }
        n_folded += 1;
    }

    // 2. Standalone per-arm rows (all six arms), appended as channel="assist".
    let mut appended: Vec<ValidationResult> = Vec::new();
    for a in &assist {
        let (Some(object), Some(dt), Some(arm)) = (
            a["object"].as_str(),
            a["dt_days"].as_f64(),
            a["propagation_uncertainty"].as_str(),
        ) else {
            continue;
        };
        if a["assist_unsupported"].is_string() {
            // Not run: its reason is on the reference rows (step 1), not an arm row.
            continue;
        }
        let key = (object.to_string(), dt as i64);
        let variational = a["variational"].as_bool().unwrap_or(arm.ends_with("_on"));
        let mut row = ValidationResult::empty();
        row.object = object.to_string();
        row.channel = "assist".to_string();
        row.test_type = "propagation".to_string();
        row.propagation_uncertainty = Some(arm.to_string());
        row.force_model = a["force_model"].as_str().unwrap_or("full").to_string();
        row.epoch_mjd_tdb = a["epoch_mjd_tdb"].as_f64().unwrap_or(0.0);
        row.dt_days = dt;
        row.t_mjd_tdb = a["t_mjd_tdb"].as_f64().unwrap_or(0.0);
        row.population = a["population"]
            .as_str()
            .map(str::to_string)
            .or_else(|| core_f64.get(&key).map(|(_, _, p)| p.clone()))
            .unwrap_or_default();
        row.assist_vs_horizons_km = a["assist_vs_horizons_km"].as_f64();
        row.assist_time_ms = a["assist_time_ms"].as_f64();
        row.assist_call_time_ms = a["assist_call_time_ms"].as_f64();
        if let Some(stm) = parse_stm_6x6(&a["assist_stm"]) {
            row.assist_stm = Some(stm);
        }
        // Fold the empyrean reference outputs so the arm row is self-contained.
        if let Some((pos, emp_ms, _)) = core_f64.get(&key) {
            row.emp_pos_au = Some(*pos);
            row.emp_time_ms = *emp_ms;
            if let Some(ast) = assist_pos3(a) {
                let d = [pos[0] - ast[0], pos[1] - ast[1], pos[2] - ast[2]];
                row.emp_vs_assist_km =
                    Some((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() * au_km);
            }
            if let (Some(emp), Some(ast)) = (*emp_ms, row.assist_time_ms)
                && ast > 0.0
            {
                row.speed_ratio = Some(emp / ast);
            }
        }
        if variational && let Some(stm) = core_fo_stm.get(&key) {
            row.emp_stm = Some(*stm);
        }
        // Resolved settings + any FAIL reason travel in notes.
        let mut note = assist_settings_note(a);
        if let Some(reason) = a["notes"].as_str().filter(|s| s.contains("WALL-CLOCK CAP")) {
            note = format!("{reason} | {note}");
        }
        row.notes = note;
        appended.push(row);
    }
    let n_appended = appended.len();
    rows.append(&mut appended);
    eprintln!("  (appended {n_appended} standalone per-arm ASSIST rows across six arms)");

    Ok((n_folded, n_appended))
}

fn merge_findorb(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    let fo = read_tool_records(path)?;
    // Key on (object, test_type) so the optical find_orb fit attaches to the
    // `orbit_determination` row and the radar-augmented fit (find_orb run over
    // the fixtures/psv-radar/ files, which carry the ADES <radar> table)
    // attaches to the `orbit_determination_radar` row — same object, distinct
    // fit. Older single-pass find_orb files omit `test_type`; default those to
    // the optical OD for backward compatibility.
    let mut idx: std::collections::HashMap<(String, String), &serde_json::Value> =
        Default::default();
    for f in &fo {
        if let Some(o) = f["object"].as_str() {
            let tt = f["test_type"]
                .as_str()
                .unwrap_or("orbit_determination")
                .to_string();
            idx.insert((o.to_string(), tt), f);
        }
    }
    let mut n = 0;
    for r in rows.iter_mut() {
        if r.test_type != "orbit_determination" && r.test_type != "orbit_determination_radar" {
            continue;
        }
        let Some(f) = idx.get(&(r.object.clone(), r.test_type.clone())) else {
            continue;
        };
        r.findorb_rms_residual = f["fo_rms_residual"].as_f64();
        r.findorb_n_obs_used = f["fo_n_obs_used"].as_u64().map(|v| v as u32);
        r.findorb_time_ms = f["fo_time_ms"].as_f64();
        r.findorb_n_obs_rejected = f["fo_n_obs_rejected"].as_u64().map(|v| v as u32);
        record_tool_config(r, "findorb", f, "fo");
        n += 1;
    }
    Ok(n)
}

/// Fold OpenOrb (oorb) per-channel JSON into the rust rows.
///
/// OpenOrb covers propagation + ephemeris (Granvik et al.; not OD —
/// oorb's Ranging / LSL is a multi-stage pipeline that doesn't fit the
/// per-row replay model). Keyed by (object, dt_days) on propagation
/// rows and (object, dt_days, observer) on ephemeris rows.
fn merge_oorb(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    let oo = read_tool_records(path)?;
    let mut prop_idx: std::collections::HashMap<(String, i64), &serde_json::Value> =
        Default::default();
    let mut eph_idx: std::collections::HashMap<(String, i64, String), &serde_json::Value> =
        Default::default();
    for o in &oo {
        let (Some(name), Some(dt)) = (o["object"].as_str(), o["dt_days"].as_f64()) else {
            continue;
        };
        match o["test_type"].as_str() {
            Some("propagation") => {
                prop_idx.insert((name.to_string(), dt as i64), o);
            }
            Some("ephemeris") => {
                if let Some(obs) = o["observer"].as_str() {
                    eph_idx.insert((name.to_string(), dt as i64, obs.to_string()), o);
                }
            }
            _ => {}
        }
    }
    let mut n = 0;
    for r in rows.iter_mut() {
        match r.test_type.as_str() {
            "propagation" => {
                let Some(o) = prop_idx.get(&(r.object.clone(), r.dt_days as i64)) else {
                    continue;
                };
                r.oorb_vs_horizons_km = o["oorb_vs_horizons_km"].as_f64();
                r.oorb_time_ms = o["oorb_time_ms"].as_f64();
                if let (Some(emp), Some(arr)) = (&r.emp_pos_au, o["oorb_pos_au"].as_array())
                    && arr.len() == 3
                {
                    let oo_pos = [
                        arr[0].as_f64().unwrap_or(0.0),
                        arr[1].as_f64().unwrap_or(0.0),
                        arr[2].as_f64().unwrap_or(0.0),
                    ];
                    let dx = emp[0] - oo_pos[0];
                    let dy = emp[1] - oo_pos[1];
                    let dz = emp[2] - oo_pos[2];
                    r.emp_vs_oorb_km = Some(
                        (dx * dx + dy * dy + dz * dz).sqrt() * empyrean_validation::compare::AU_KM,
                    );
                }
                record_tool_config(r, "oorb", o, "oorb");
                n += 1;
            }
            "ephemeris" => {
                let Some(obs) = r.observer.as_deref() else {
                    continue;
                };
                let key = (r.object.clone(), r.dt_days as i64, obs.to_string());
                let Some(o) = eph_idx.get(&key) else { continue };
                r.oorb_separation_arcsec = o["oorb_separation_arcsec"].as_f64();
                r.oorb_d_ra_arcsec = o["oorb_d_ra_arcsec"].as_f64();
                r.oorb_d_dec_arcsec = o["oorb_d_dec_arcsec"].as_f64();
                r.oorb_d_rho_km = o["oorb_d_rho_km"].as_f64();
                r.oorb_time_ms = o["oorb_time_ms"].as_f64();
                record_tool_config(r, "oorb", o, "oorb");
                n += 1;
            }
            _ => {}
        }
    }
    Ok(n)
}

/// Fold OrbFit per-channel JSON into the rust rows.
///
/// OrbFit covers orbit determination only (the canonical CMC2003
/// rejection implementation; OrbFit Consortium / IAU MPC). Keyed by
/// object — same as `merge_findorb` — since OD rows have one fit per
/// object per arc.
fn merge_orbfit(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    let of = read_tool_records(path)?;
    let mut idx: std::collections::HashMap<String, &serde_json::Value> = Default::default();
    for f in &of {
        if let Some(o) = f["object"].as_str() {
            idx.insert(o.to_string(), f);
        }
    }
    let mut n = 0;
    for r in rows.iter_mut() {
        if r.test_type != "orbit_determination" {
            continue;
        }
        let Some(f) = idx.get(&r.object) else {
            continue;
        };
        r.orbfit_rms_arcsec = f["orbfit_rms_arcsec"].as_f64();
        r.orbfit_n_obs_used = f["orbfit_n_obs_used"].as_u64().map(|v| v as u32);
        r.orbfit_n_obs_rejected = f["orbfit_n_obs_rejected"].as_u64().map(|v| v as u32);
        r.orbfit_time_ms = f["orbfit_time_ms"].as_f64();
        r.orbfit_error = f["orbfit_error"].as_str().map(String::from);
        record_tool_config(r, "orbfit", f, "orbfit");
        n += 1;
    }
    Ok(n)
}

/// Fold layup per-channel JSON into the OD rows.
///
/// layup covers orbit determination only (independent MIT-licensed,
/// ASSIST-backed fitter; Smithsonian / CfA). Keyed by object — same as
/// `merge_orbfit` — since OD rows have one fit per object per arc. layup
/// reports a weighted χ² (not an arcsec RMS), so the folded fields are
/// χ² / reduced-χ² / observation count / convergence.
fn merge_layup(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    let lu = read_tool_records(path)?;
    let mut idx: std::collections::HashMap<String, &serde_json::Value> = Default::default();
    for f in &lu {
        if let Some(o) = f["object"].as_str() {
            idx.insert(o.to_string(), f);
        }
    }
    let mut n = 0;
    for r in rows.iter_mut() {
        if r.test_type != "orbit_determination" {
            continue;
        }
        let Some(f) = idx.get(&r.object) else {
            continue;
        };
        r.layup_chi2 = f["layup_chi2"].as_f64();
        r.layup_reduced_chi2 = f["layup_reduced_chi2"].as_f64();
        r.layup_n_obs_used = f["layup_n_obs_used"].as_u64().map(|v| v as u32);
        r.layup_converged = f["layup_converged"].as_bool();
        r.layup_flag = f["layup_flag"].as_i64().map(|v| v as i32);
        r.layup_flag_name = f["layup_flag_name"].as_str().map(str::to_string);
        r.layup_flag_meaning = f["layup_flag_meaning"].as_str().map(str::to_string);
        r.layup_time_ms = f["layup_time_ms"].as_f64();
        record_tool_config(r, "layup", f, "layup");
        n += 1;
    }
    Ok(n)
}

/// Record a tool's version, settings and unsupported reason on a row, from the tool
/// runner's own record.
///
/// Every runner names its fields with one prefix (`fo`, `oorb`, `adam_core`, ...):
/// `<prefix>_version` is a string, `<prefix>_settings` an object of settings, and
/// `<prefix>_unsupported` the named reason the tool produced no result for the row.
/// Values are stored exactly as the runner recorded them (non-string JSON setting
/// values are rendered as JSON text) under the tool id, so one code path carries
/// every tool's record; an absent field leaves the row untouched, so the report can
/// say "not recorded" instead of inventing a value.
fn record_tool_config(r: &mut ValidationResult, tool: &str, o: &serde_json::Value, prefix: &str) {
    let (version_key, settings_key) = (format!("{prefix}_version"), format!("{prefix}_settings"));
    if let Some(why) = o[format!("{prefix}_unsupported").as_str()].as_str() {
        r.tool_unsupported
            .get_or_insert_with(Default::default)
            .insert(tool.to_string(), why.to_string());
    }
    if let Some(v) = o[version_key.as_str()].as_str() {
        r.tool_versions
            .get_or_insert_with(Default::default)
            .insert(tool.to_string(), v.to_string());
    }
    if let Some(map) = o[settings_key.as_str()].as_object() {
        let entry = r
            .tool_settings
            .get_or_insert_with(Default::default)
            .entry(tool.to_string())
            .or_default();
        for (k, v) in map {
            let text = match v.as_str() {
                Some(t) => t.to_string(),
                None => v.to_string(),
            };
            entry.insert(k.clone(), text);
        }
    }
}

/// Fold adam-core per-channel JSON (the Python package) onto the reference rows.
fn merge_adam_core(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    merge_adam_core_channel(rows, path, "adam-core")
}

/// Fold adam-core Rust-API per-channel JSON onto the reference rows.
fn merge_adam_core_rust(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    merge_adam_core_channel(rows, path, "adam-core-rust")
}

/// Fold one adam-core channel's JSON onto the reference rows.
///
/// adam-core (the released 0.8.0 with ASSIST through adam-assist 0.7.0) covers all
/// three axes, and its two channels (the Python package, `adam-core`, and the Rust
/// API, `adam-core-rust`) write the same fields under their own prefixes, so one
/// merge serves both. It routes by test type like [`merge_oorb`] and
/// [`merge_grss`]: propagation by (object, dt), ephemeris by (object, dt,
/// observer), OD by object. A row the runner could not compute (a self-perturber,
/// a refused or failed fit) carries `<prefix>_unsupported` with the tool's own
/// reason; it is folded into `tool_unsupported`, never dropped. The runner's
/// version and settings ride along on every folded row.
fn merge_adam_core_channel(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
    tool: &str,
) -> Result<usize, Box<dyn std::error::Error>> {
    let prefix = empyrean_validation::schema::ADAM_CORE_TOOLS
        .iter()
        .find(|(t, _)| *t == tool)
        .map(|(_, p)| *p)
        .ok_or_else(|| format!("{tool} is not an adam-core channel"))?;
    let key = |name: &str| format!("{prefix}_{name}");
    let txt = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let ac: Vec<serde_json::Value> = serde_json::from_str(&txt)?;
    let mut prop_idx: std::collections::HashMap<(String, i64), &serde_json::Value> =
        Default::default();
    let mut eph_idx: std::collections::HashMap<(String, i64, String), &serde_json::Value> =
        Default::default();
    let mut od_idx: std::collections::HashMap<String, &serde_json::Value> = Default::default();
    for o in &ac {
        let Some(name) = o["object"].as_str() else {
            continue;
        };
        match o["test_type"].as_str() {
            Some("propagation") => {
                if let Some(dt) = o["dt_days"].as_f64() {
                    prop_idx.insert((name.to_string(), dt as i64), o);
                }
            }
            Some("ephemeris") => {
                if let (Some(dt), Some(obs)) = (o["dt_days"].as_f64(), o["observer"].as_str()) {
                    eph_idx.insert((name.to_string(), dt as i64, obs.to_string()), o);
                }
            }
            Some("orbit_determination") => {
                od_idx.insert(name.to_string(), o);
            }
            _ => {}
        }
    }
    let mut n = 0;
    for r in rows.iter_mut() {
        let o = match r.test_type.as_str() {
            "propagation" => prop_idx.get(&(r.object.clone(), r.dt_days as i64)).copied(),
            "ephemeris" => r.observer.as_deref().and_then(|obs| {
                eph_idx
                    .get(&(r.object.clone(), r.dt_days as i64, obs.to_string()))
                    .copied()
            }),
            "orbit_determination" => od_idx.get(&r.object).copied(),
            _ => None,
        };
        let Some(o) = o else { continue };
        let test_type = r.test_type.clone();
        let f = r
            .adam_core_fields_mut(tool)
            .expect("an adam-core channel id has fields");
        *f.time_ms = o[key("time_ms").as_str()].as_f64();
        match test_type.as_str() {
            "propagation" => {
                *f.vs_horizons_km = o[key("vs_horizons_km").as_str()].as_f64();
            }
            "ephemeris" => {
                *f.separation_arcsec = o[key("separation_arcsec").as_str()].as_f64();
                *f.d_ra_arcsec = o[key("d_ra_arcsec").as_str()].as_f64();
                *f.d_dec_arcsec = o[key("d_dec_arcsec").as_str()].as_f64();
                *f.d_rho_km = o[key("d_rho_km").as_str()].as_f64();
            }
            _ => {
                *f.chi2 = o[key("chi2").as_str()].as_f64();
                *f.reduced_chi2 = o[key("reduced_chi2").as_str()].as_f64();
                *f.n_obs_used = o[key("n_obs_used").as_str()].as_u64().map(|v| v as u32);
                *f.n_obs_rejected = o[key("n_obs_rejected").as_str()].as_u64().map(|v| v as u32);
                *f.converged = o[key("converged").as_str()].as_bool();
                *f.sigma_source = o[key("sigma_source").as_str()].as_object().map(|m| {
                    m.iter()
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect::<std::collections::BTreeMap<_, _>>()
                });
            }
        }
        record_tool_config(r, tool, o, prefix);
        n += 1;
    }
    Ok(n)
}

/// Fold GRSS per-channel JSON onto the reference rows.
///
/// GRSS (Makadia et al.) is the widest external reference in the suite: it
/// covers propagation, ephemeris and orbit determination, and — with find_orb
/// — is one of only two that ingests radar astrometry. So this merge spans all
/// three axes rather than one, keyed the way each axis needs:
///
/// - `propagation` by (object, dt_days), like [`merge_oorb`]. Deliberately
///   NOT keyed on `propagation_uncertainty`: GRSS propagates state only, so
///   its single row is the right comparison for both of empyrean's
///   uncertainty modes, and the runner emits one row per (object, dt) for
///   exactly that reason.
/// - `ephemeris` by (object, dt_days, observer).
/// - OD by (object, test_type), like [`merge_findorb`], so the optical fit
///   lands on the `orbit_determination` row and the radar-augmented fit
///   (GRSS's `--radar` pass over `fixtures/psv-radar/`) on the
///   `orbit_determination_radar` row.
fn merge_grss(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    let gr = read_tool_records(path)?;
    let mut prop_idx: std::collections::HashMap<(String, i64), &serde_json::Value> =
        Default::default();
    let mut eph_idx: std::collections::HashMap<(String, i64, String), &serde_json::Value> =
        Default::default();
    let mut od_idx: std::collections::HashMap<(String, String), &serde_json::Value> =
        Default::default();
    for g in &gr {
        let Some(name) = g["object"].as_str() else {
            continue;
        };
        let dt = g["dt_days"].as_f64().unwrap_or(0.0) as i64;
        match g["test_type"].as_str() {
            Some("propagation") => {
                prop_idx.insert((name.to_string(), dt), g);
            }
            Some("ephemeris") => {
                if let Some(obs) = g["observer"].as_str() {
                    eph_idx.insert((name.to_string(), dt, obs.to_string()), g);
                }
            }
            // Exact-string exclusion of `covariance_realism`, not a family
            // test: this index is one-record-per-(object, test_type), so a
            // walk family record here would collapse every window onto the
            // last one, silently. Walk predictions merge through their own
            // per-(object, window) sidecar path instead.
            Some(tt)
                if empyrean_validation::schema::test_types::is_orbit_determination(tt)
                    && tt != empyrean_validation::schema::test_types::COVARIANCE_REALISM =>
            {
                od_idx.insert((name.to_string(), tt.to_string()), g);
            }
            _ => {}
        }
    }
    let mut n = 0;
    for r in rows.iter_mut() {
        let g = match r.test_type.as_str() {
            "propagation" => prop_idx.get(&(r.object.clone(), r.dt_days as i64)),
            "ephemeris" => {
                let Some(obs) = r.observer.as_deref() else {
                    continue;
                };
                eph_idx.get(&(r.object.clone(), r.dt_days as i64, obs.to_string()))
            }
            tt if empyrean_validation::schema::test_types::is_orbit_determination(tt)
                && tt != empyrean_validation::schema::test_types::COVARIANCE_REALISM =>
            {
                od_idx.get(&(r.object.clone(), r.test_type.clone()))
            }
            _ => continue,
        };
        let Some(g) = g else { continue };
        // Timing and the failure reason are axis-independent: a row that
        // failed carries `grss_error` and no numbers, which is how the report
        // tells "GRSS tried and could not" from "GRSS was never asked".
        r.grss_time_ms = g["grss_time_ms"].as_f64();
        r.grss_error = g["grss_error"].as_str().map(String::from);
        // A named force-model difference travels on every axis, because it
        // applies to the number on the row rather than to one kind of number.
        r.grss_model_note = g["grss_model_note"].as_str().map(String::from);
        record_tool_config(r, "grss", g, "grss");
        match r.test_type.as_str() {
            "propagation" => {
                r.grss_vs_horizons_km = g["grss_vs_horizons_km"].as_f64();
                if let (Some(emp), Some(arr)) = (&r.emp_pos_au, g["grss_pos_au"].as_array())
                    && arr.len() == 3
                {
                    let gp = [
                        arr[0].as_f64().unwrap_or(0.0),
                        arr[1].as_f64().unwrap_or(0.0),
                        arr[2].as_f64().unwrap_or(0.0),
                    ];
                    let (dx, dy, dz) = (emp[0] - gp[0], emp[1] - gp[1], emp[2] - gp[2]);
                    r.emp_vs_grss_km = Some(
                        (dx * dx + dy * dy + dz * dz).sqrt() * empyrean_validation::compare::AU_KM,
                    );
                }
            }
            "ephemeris" => {
                r.grss_separation_arcsec = g["grss_separation_arcsec"].as_f64();
                r.grss_d_ra_arcsec = g["grss_d_ra_arcsec"].as_f64();
                r.grss_d_dec_arcsec = g["grss_d_dec_arcsec"].as_f64();
                r.grss_d_rho_km = g["grss_d_rho_km"].as_f64();
            }
            _ => {
                r.grss_rms_arcsec = g["grss_rms_arcsec"].as_f64();
                r.grss_chi2 = g["grss_chi2"].as_f64();
                r.grss_reduced_chi2 = g["grss_reduced_chi2"].as_f64();
                r.grss_converged = g["grss_converged"].as_bool();
                r.grss_n_obs_used = g["grss_n_obs_used"].as_u64().map(|v| v as u32);
                r.grss_n_obs_rejected = g["grss_n_obs_rejected"].as_u64().map(|v| v as u32);
                r.grss_n_obs_unsupported = g["grss_n_obs_unsupported"].as_u64().map(|v| v as u32);
                r.grss_rms_delay_us = g["grss_rms_delay_us"].as_f64();
                r.grss_rms_doppler_hz = g["grss_rms_doppler_hz"].as_f64();
                r.grss_n_delay_used = g["grss_n_delay_used"].as_u64().map(|v| v as u32);
                r.grss_n_doppler_used = g["grss_n_doppler_used"].as_u64().map(|v| v as u32);
                r.grss_sigma_pos_km = g["grss_sigma_pos_km"].as_f64();
            }
        }
        n += 1;
    }
    Ok(n)
}

/// A timing-only tool's records by (object, test_type, dt, observer): the timing,
/// when the tool ran the row, and the record itself.
type ToolTimeIndex<'a> =
    std::collections::HashMap<(String, String, i64, String), (Option<f64>, &'a serde_json::Value)>;

/// Fold one external tool's per-row wall-clock timings onto matching rows,
/// keyed by (object, test_type, dt, observer?), with the tool's recorded version,
/// settings and unsupported reason (see [`record_tool_config`]). A record the tool
/// did not run carries no timing but its `<prefix>_unsupported` reason, and is
/// folded all the same. Used for the kete / jorbit runners, whose comparison axes
/// are not yet wired into the report registry — only their timing feeds the
/// performance strip.
fn merge_tool_times(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
    tool: &str,
    field: &str,
    set: impl Fn(&mut ValidationResult, Option<f64>),
) -> Result<usize, Box<dyn std::error::Error>> {
    let ext = read_tool_records(path)?;
    let prefix = tool.replace('-', "_");
    let unsupported_key = format!("{prefix}_unsupported");
    let mut idx: ToolTimeIndex = Default::default();
    for o in &ext {
        let (Some(name), Some(tt)) = (o["object"].as_str(), o["test_type"].as_str()) else {
            continue;
        };
        let t = o[field].as_f64();
        if t.is_none() && o[unsupported_key.as_str()].as_str().is_none() {
            continue;
        }
        let dt = o["dt_days"].as_f64().unwrap_or(0.0) as i64;
        let obs = o["observer"].as_str().unwrap_or("").to_string();
        idx.insert((name.to_string(), tt.to_string(), dt, obs), (t, o));
    }
    let mut n = 0;
    for r in rows.iter_mut() {
        let key = (
            r.object.clone(),
            r.test_type.clone(),
            r.dt_days as i64,
            r.observer.clone().unwrap_or_default(),
        );
        if let Some(&(t, o)) = idx.get(&key) {
            if t.is_some() {
                set(r, t);
            }
            record_tool_config(r, tool, o, &prefix);
            n += 1;
        }
    }
    Ok(n)
}

/// Fold find_orb's ephemeris-stage rows (its own fitted orbit propagated by
/// find_orb to the plan's epochs) onto matching propagation / ephemeris rows.
///
/// Propagation: fo emits GEOCENTRIC equatorial-J2000 geometric vectors
/// (AU / AU/day); convert to SSB with Earth's DE440 state (the wrapper's
/// geocentric "500" observer) and diff against the row's Horizons reference
/// and Empyrean position. Ephemeris: fo emits astrometric RA/Dec + range per
/// site; diff against the row's Horizons reference angles.
///
/// Semantics note: these are fit-then-propagate comparisons — find_orb
/// propagates its own fit, NOT the plan's initial conditions, so the diffs
/// include the fit-vs-JPL-orbit difference (unlike ASSIST / OpenOrb).
fn merge_findorb_ephem(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let fo = read_tool_records(path)?;
    let vec3 = |v: &serde_json::Value| -> Option<[f64; 3]> {
        let a = v.as_array()?;
        if a.len() != 3 {
            return None;
        }
        Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
    };
    let mut prop_idx: std::collections::HashMap<(String, i64), [f64; 3]> = Default::default();
    let mut eph_idx: std::collections::HashMap<(String, i64, String), (f64, f64, f64)> =
        Default::default();
    for o in &fo {
        let (Some(name), Some(dt)) = (o["object"].as_str(), o["dt_days"].as_f64()) else {
            continue;
        };
        match o["test_type"].as_str() {
            Some("propagation") => {
                if let Some(p) = vec3(&o["fo_geo_pos_au"]) {
                    prop_idx.insert((name.to_string(), dt as i64), p);
                }
            }
            Some("ephemeris") => {
                if let (Some(obs), Some(ra), Some(dec), Some(delta)) = (
                    o["observer"].as_str(),
                    o["fo_ra_deg"].as_f64(),
                    o["fo_dec_deg"].as_f64(),
                    o["fo_delta_au"].as_f64(),
                ) {
                    eph_idx.insert(
                        (name.to_string(), dt as i64, obs.to_string()),
                        (ra, dec, delta),
                    );
                }
            }
            _ => {}
        }
    }
    if prop_idx.is_empty() && eph_idx.is_empty() {
        return Ok((0, 0));
    }

    // Earth's SSB position at every matched propagation epoch, batched
    // through the wrapper's geocentric ("500") observer. A failure here is
    // loud: silently skipping the conversion would fabricate a comparison.
    let mut earth_at: std::collections::HashMap<u64, [f64; 3]> = Default::default();
    if !prop_idx.is_empty() {
        let mut epochs: Vec<f64> = rows
            .iter()
            .filter(|r| {
                r.test_type == "propagation"
                    && prop_idx.contains_key(&(r.object.clone(), r.dt_days as i64))
            })
            .map(|r| r.t_mjd_tdb)
            .collect();
        epochs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        epochs.dedup();
        if !epochs.is_empty() {
            let ctx = empyrean::Context::from_data_dir(None)
                .map_err(|e| format!("merge --findorb: engine context for Earth SSB state: {e}"))?;
            let eps: Vec<empyrean::Epoch> = epochs
                .iter()
                .map(|&t| empyrean::Epoch::from_mjd_tdb(t))
                .collect();
            // (ICRF, SSB) is the wrapper's construction basis: the observers
            // come back exactly as constructed, with no transform applied.
            // That is what this conversion needs — find_orb's geocentric
            // vectors are added to Earth's SSB position in the same frame the
            // plan's `ref_pos_au` lives in — and it keeps the 0.9.0 numbers
            // bit-for-bit, where the basis was implicit.
            let observers = ctx
                .get_observers(&["500"], &eps, empyrean::Frame::ICRF, empyrean::Origin::SSB)
                .map_err(|e| format!("merge --findorb: Earth (500) observer states: {e}"))?;
            for o in &observers {
                let t = o
                    .epoch
                    .mjd_tdb()
                    .map_err(|e| format!("merge --findorb: observer epoch: {e}"))?;
                earth_at.insert(t.to_bits(), o.position);
            }
        }
    }

    let (mut n_prop, mut n_eph) = (0, 0);
    for r in rows.iter_mut() {
        match r.test_type.as_str() {
            "propagation" => {
                let Some(geo) = prop_idx.get(&(r.object.clone(), r.dt_days as i64)) else {
                    continue;
                };
                let Some(earth) = earth_at.get(&r.t_mjd_tdb.to_bits()) else {
                    continue;
                };
                let fo_ssb = [geo[0] + earth[0], geo[1] + earth[1], geo[2] + earth[2]];
                if let Some(rf) = &r.ref_pos_au {
                    let d = ((fo_ssb[0] - rf[0]).powi(2)
                        + (fo_ssb[1] - rf[1]).powi(2)
                        + (fo_ssb[2] - rf[2]).powi(2))
                    .sqrt();
                    r.findorb_vs_horizons_km = Some(d * empyrean_validation::compare::AU_KM);
                }
                if let Some(emp) = &r.emp_pos_au {
                    let d = ((fo_ssb[0] - emp[0]).powi(2)
                        + (fo_ssb[1] - emp[1]).powi(2)
                        + (fo_ssb[2] - emp[2]).powi(2))
                    .sqrt();
                    r.emp_vs_findorb_km = Some(d * empyrean_validation::compare::AU_KM);
                }
                n_prop += 1;
            }
            "ephemeris" => {
                let Some(obs) = r.observer.as_deref() else {
                    continue;
                };
                let key = (r.object.clone(), r.dt_days as i64, obs.to_string());
                let Some(&(ra_deg, dec_deg, delta_au)) = eph_idx.get(&key) else {
                    continue;
                };
                let (Some(ref_ra), Some(ref_dec)) = (r.ref_ra_rad, r.ref_dec_rad) else {
                    continue;
                };
                let fo_ra = ra_deg.to_radians();
                let fo_dec = dec_deg.to_radians();
                let mut d_ra = (fo_ra - ref_ra).rem_euclid(std::f64::consts::TAU);
                if d_ra > std::f64::consts::PI {
                    d_ra -= std::f64::consts::TAU;
                }
                r.findorb_d_ra_arcsec = Some((d_ra * fo_dec.cos()).to_degrees() * 3600.0);
                r.findorb_d_dec_arcsec = Some((fo_dec - ref_dec).to_degrees() * 3600.0);
                r.findorb_separation_arcsec =
                    Some(empyrean_validation::compare::angular_separation_arcsec(
                        fo_ra, fo_dec, ref_ra, ref_dec,
                    ));
                if let Some(rho) = r.ref_rho_au {
                    r.findorb_d_rho_km =
                        Some((delta_au - rho) * empyrean_validation::compare::AU_KM);
                }
                n_eph += 1;
            }
            _ => {}
        }
    }
    Ok((n_prop, n_eph))
}

/// JPL's own reported orbit-solution quality, parsed from a cached SBDB
/// response. Fields mirror the SBDB `orbit` block; SBDB reports several as
/// JSON strings, so parsing is number-or-string tolerant.
#[derive(Clone)]
struct SbdbOdRef {
    rms: Option<f64>,
    n_obs_used: Option<u32>,
    n_del_obs_used: Option<u32>,
    n_dop_obs_used: Option<u32>,
    data_arc_days: Option<u32>,
    condition_code: Option<u8>,
    soln_date: Option<String>,
    pe_used: Option<String>,
    sb_used: Option<String>,
}

/// Read `{sbdb_cache_dir}/{sbdb_query with spaces→underscores}.json` and
/// extract the JPL fit quality from `response.orbit`. Returns `None` if the
/// cache file is absent or has no orbit block (the object is simply skipped).
/// Read JPL's SBDB OD reference for `sbdb_query` from the pinned snapshot.
///
/// The SBDB response lives in the sealed inputs snapshot, so the file's
/// ABSENCE is a gap in the pinned inputs — fatal ([`Err`]), naming the key and
/// the directory — not a silently dropped OD reference as it used to be. A
/// present response with no published orbit is a different, legitimate case
/// (short-arc impactors have no JPL solution): that returns `Ok(None)` and the
/// caller skips it without fabricating a reference.
fn read_sbdb_od_ref(
    sbdb_cache_dir: &std::path::Path,
    sbdb_query: &str,
) -> Result<Option<SbdbOdRef>, String> {
    // The snapshot file is named by the engine's disk-cache rule, never a
    // reader-local spelling of it (see `cache_file_name`).
    let path = sbdb_cache_dir.join(cache_file_name(sbdb_query));
    let txt = std::fs::read_to_string(&path).map_err(|e| {
        missing_input(
            sbdb_query,
            InputProduct::Sbdb,
            sbdb_query,
            sbdb_cache_dir,
            &e.to_string(),
        )
    })?;
    let d: serde_json::Value = serde_json::from_str(&txt).map_err(|e| {
        format!(
            "{}: SBDB snapshot file is not valid JSON: {e}",
            path.display()
        )
    })?;
    let o = &d["response"]["orbit"];
    if !o.is_object() {
        return Ok(None);
    }
    let f64_of = |v: &serde_json::Value| {
        v.as_f64()
            .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
    };
    let u32_of = |v: &serde_json::Value| {
        v.as_u64()
            .map(|x| x as u32)
            .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
    };
    let u8_of = |v: &serde_json::Value| {
        v.as_u64()
            .map(|x| x as u8)
            .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
    };
    let str_of = |v: &serde_json::Value| v.as_str().map(|s| s.to_string());
    Ok(Some(SbdbOdRef {
        rms: f64_of(&o["rms"]),
        n_obs_used: u32_of(&o["n_obs_used"]),
        n_del_obs_used: u32_of(&o["n_del_obs_used"]),
        n_dop_obs_used: u32_of(&o["n_dop_obs_used"]),
        data_arc_days: u32_of(&o["data_arc"]),
        condition_code: u8_of(&o["condition_code"]),
        soln_date: str_of(&o["soln_date"]),
        pe_used: str_of(&o["pe_used"]),
        sb_used: str_of(&o["sb_used"]),
    }))
}

/// Fold JPL's SBDB fit quality onto every OD row as the `ref_od_*` reference.
/// Objects are matched to their SBDB record via the catalog's `sbdb_query`;
/// each cache file is read at most once. `ref_od_reduced_chi2` is `rms²`
/// (the SBDB normalized RMS ≈ √reduced-χ², so this is comparable to layup's
/// reduced χ², modulo the k-dof correction).
fn merge_jpl(
    rows: &mut [ValidationResult],
    sbdb_cache_dir: &std::path::Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    let query_of: std::collections::HashMap<&str, &str> = all_objects()
        .into_iter()
        .map(|o| (o.name, o.sbdb_query))
        .collect();
    let mut cache: std::collections::HashMap<String, Option<SbdbOdRef>> = Default::default();
    let mut n = 0;
    for r in rows.iter_mut() {
        if r.test_type != "orbit_determination" {
            continue;
        }
        let Some(&query) = query_of.get(r.object.as_str()) else {
            continue;
        };
        if !cache.contains_key(query) {
            // `?` here fails the merge if the SBDB snapshot file is missing —
            // the OD reference is no longer silently dropped. A present file
            // with no orbit resolves to `None` and is skipped below.
            let od = read_sbdb_od_ref(sbdb_cache_dir, query)?;
            cache.insert(query.to_string(), od);
        }
        let Some(od) = cache.get(query).unwrap() else {
            continue;
        };
        r.ref_od_rms_normalized = od.rms;
        r.ref_od_reduced_chi2 = od.rms.map(|x| x * x);
        r.ref_od_n_obs_used = od.n_obs_used;
        r.ref_od_n_del_obs_used = od.n_del_obs_used;
        r.ref_od_n_dop_obs_used = od.n_dop_obs_used;
        r.ref_od_data_arc_days = od.data_arc_days;
        r.ref_od_condition_code = od.condition_code;
        r.ref_od_soln_date = od.soln_date.clone();
        r.ref_od_pe_used = od.pe_used.clone();
        r.ref_od_sb_used = od.sb_used.clone();
        n += 1;
    }
    Ok(n)
}

fn report(args: ReportArgs) -> Result<(), Box<dyn std::error::Error>> {
    let mut all: Vec<ValidationResult> = Vec::new();
    let mut orbit_comparisons: Vec<OrbitComparison> = Vec::new();
    // Every sidecar path that was looked for and not found, so an absence can
    // be reported with the names that were actually tried.
    let mut sidecars_tried: Vec<PathBuf> = Vec::new();
    let mut sidecar_found: Option<PathBuf> = None;
    // The comparators `merge-external` skipped, read from the sidecar it writes
    // beside its merged output, so the page names every one.
    let mut comparator_outcomes: Vec<ComparatorOutcome> = Vec::new();
    for path in &args.results {
        if let Some(found) = comparators::read_sidecar(path)? {
            for c in &found {
                if let Some(line) = c.failure_line() {
                    eprintln!("  COMPARATOR FAILED --{}: {line}", c.tool);
                }
            }
            comparator_outcomes.extend(found);
        }
        let raw =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let rows: Vec<ValidationResult> =
            serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
        eprintln!(
            "Loaded {} rows from {} (channels: {})",
            rows.len(),
            path.display(),
            distinct_channels(&rows).join(", ")
        );
        all.extend(rows);

        // Pick up the orbit-comparison sidecar if it exists. Try
        // the canonical `{stem}_compare.jsonl` first, then fall back
        // to the OD-specific sibling `*_rust_od_compare.jsonl` for the
        // Makefile's merged / unified rust outputs (which inherit the
        // sidecar from the upstream `validate od` step but don't carry
        // it forward in the file name).
        for cmp_path in compare_sidecar_candidates(path) {
            if !cmp_path.exists() {
                sidecars_tried.push(cmp_path);
                continue;
            }
            let raw = std::fs::read_to_string(&cmp_path)
                .map_err(|e| format!("read {}: {e}", cmp_path.display()))?;
            let mut n = 0;
            for line in raw.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let c: OrbitComparison = serde_json::from_str(line)
                    .map_err(|e| format!("parse {}: {e}", cmp_path.display()))?;
                orbit_comparisons.push(c);
                n += 1;
            }
            eprintln!("Loaded {n} orbit comparisons from {}", cmp_path.display(),);
            if n == 0 {
                eprintln!(
                    "  WARNING: {} is present but empty. §12 of the report will render \
                     nothing. The OD pass ran and wrote a sidecar with no comparisons in \
                     it — check the `validate od` log for fits that produced no orbit.",
                    cmp_path.display()
                );
            }
            sidecar_found = Some(cmp_path);
            // First sidecar wins — don't double-load if both candidates exist.
            break;
        }
    }
    // An OD run with no sidecar anywhere is an error, not a skip.
    //
    // `validate od` always writes `{stem}_compare.jsonl` next to its output,
    // so if the OD channel produced rows the sidecar existed at some point;
    // its absence here means it was not carried across a job boundary. That
    // is what happened in CI: prep's upload step listed only the four channel
    // JSONs, the file stayed in prep's workspace, and the reader below
    // `continue`d past the absence and exited 0 — so §12 was empty in every
    // published report, silently, for reasons no log line ever mentioned.
    // Same silent-empty family as the dead OD channel itself, so it fails the
    // same way: loudly, naming what it looked for.
    if sidecar_found.is_none() && all.iter().any(is_od_row) {
        let od_channels: Vec<String> = {
            let mut c: Vec<String> = all
                .iter()
                .filter(|r| is_od_row(r))
                .map(|r| r.channel.clone())
                .collect();
            c.sort();
            c.dedup();
            c
        };
        return Err(format!(
            "orbit-determination rows are present (channels: {}) but no orbit-comparison \
             sidecar was found. §12 of the report would render empty with no explanation. \
             Looked for: {}. `validate od` writes `<output>_compare.jsonl` beside its \
             output — stage it alongside the channel JSONs (it is part of the \
             prep-plan-and-rust artifact).",
            od_channels.join(", "),
            sidecars_tried
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
        .into());
    }
    if !all.iter().any(|r| r.channel == "rust") {
        return Err(
            "no rows with channel=rust found in inputs; at least one rust JSON is required as the reference"
                .into(),
        );
    }
    // Load and merge the walk-forward predictive-power aggregates (Part 4.2).
    let mut aggregates: Vec<empyrean_validation::predict_schema::PredictAggregates> = Vec::new();
    for path in &args.predict_agg {
        let raw =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let agg: empyrean_validation::predict_schema::PredictAggregates =
            serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
        eprintln!(
            "Loaded {} surface cells, {} per-object summaries, {} walk timelines, {} reduced-χ² \
             histograms and {} calibration cells from {} (snapshot {}, profile {})",
            agg.cells.len(),
            agg.per_object.len(),
            agg.per_window.len(),
            agg.reduced_chi2.len(),
            agg.calibration.len(),
            path.display(),
            agg.snapshot_id,
            agg.profile,
        );
        aggregates.push(agg);
    }
    let predict_agg = empyrean_validation::report::merge_predict_aggregates(aggregates)?;

    // Additional runs: each loaded on its own and NEVER merged — one block per
    // run in Part 4.2 (no snapshot pooling, no near-duplicate arm collision).
    let mut predict_runs: Vec<empyrean_validation::predict_schema::PredictAggregates> = Vec::new();
    for path in &args.predict_run {
        let raw =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let agg: empyrean_validation::predict_schema::PredictAggregates =
            serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
        eprintln!(
            "Loaded additional run: {} surface cells, {} calibration cells, {} engine-version \
             series from {} (snapshot {}, profile {})",
            agg.cells.len(),
            agg.calibration.len(),
            agg.engine_versions.len(),
            path.display(),
            agg.snapshot_id,
            agg.profile,
        );
        predict_runs.push(agg);
    }

    generate_report(
        &all,
        &orbit_comparisons,
        &args.output,
        args.summary.as_deref(),
        predict_agg.as_ref(),
        &predict_runs,
        &comparator_outcomes,
        args.archive_timestamp.as_deref(),
    )
    .map_err(|e| format!("report: {e}"))?;
    eprintln!("Wrote report to {}", args.output.display());
    if let Some(p) = &args.summary {
        // The input-covariance gate: every uncertainty row names the SBDB
        // covariance it started from. Computed over every row of every input,
        // written into the summary for `ci-check`.
        let expected = match &args.sbdb_dir {
            Some(dir) => Some(empyrean_validation::seed::snapshot_orbit_ids(dir)?),
            None => None,
        };
        let failures = empyrean_validation::seed::input_cov_failures(&all, expected.as_ref());
        let raw = std::fs::read_to_string(p).map_err(|e| format!("read {}: {e}", p.display()))?;
        let mut summary: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", p.display()))?;
        summary["n_input_cov_failures"] = serde_json::json!(failures.len());
        summary["input_cov_failures"] = serde_json::json!(failures);
        std::fs::write(
            p,
            serde_json::to_string_pretty(&summary).unwrap_or_default(),
        )
        .map_err(|e| format!("write {}: {e}", p.display()))?;
        eprintln!("Wrote CI summary to {}", p.display());
    }
    Ok(())
}

/// Is this an orbit-determination row — i.e. a row produced by a
/// differential-correction fit rather than a propagate / ephemeris call?
///
/// `covariance_realism` is in the OD *family* (its rows come from DC fits)
/// but is excluded here on purpose: the walk family's data travels in the
/// prediction sidecars, not the orbit-comparison sidecar, so a walk-only
/// results file must not demand a `*_compare.jsonl` it never produces.
fn is_od_row(r: &ValidationResult) -> bool {
    test_types::is_orbit_determination(&r.test_type)
        && r.test_type != test_types::COVARIANCE_REALISM
}

/// Candidate sidecar paths for the orbit-comparison data associated
/// with a results JSON. The Makefile path is:
///
/// ```text
/// validate od --output validation_rust_od.json       # writes
///   ↳ validation_rust_od_compare.jsonl               # sidecar
/// jq merge → validation_rust.json                    # no sidecar emitted
/// validate merge-external → validation_rust_merged.json  # no sidecar emitted
/// ```
///
/// When the report is invoked on `validation_rust_merged.json` (or the
/// pre-merge `validation_rust.json`), the canonical
/// `{stem}_compare.jsonl` lookup misses the only sidecar that actually
/// exists, leaving §12 of the HTML report empty (empyrean-urfu). Return
/// the canonical candidate first, then the `*_rust_od_compare.jsonl`
/// fallback so report() can pick up the upstream sidecar.
fn compare_sidecar_candidates(main_path: &std::path::Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Some(stem) = main_path.file_stem().and_then(|s| s.to_str()) else {
        return out;
    };
    let Some(parent) = main_path.parent() else {
        return out;
    };
    // 1. Canonical: same stem with `_compare.jsonl` suffix.
    out.push(parent.join(format!("{stem}_compare.jsonl")));
    // 2. If the stem looks like a merged/unified rust output, also try
    //    the OD-specific sidecar (`_od_compare.jsonl`). Covers the
    //    `validation_rust_merged.json` and `validation_rust.json`
    //    cases produced by the Makefile.
    let od_stem = if let Some(base) = stem.strip_suffix("_rust_merged") {
        Some(format!("{base}_rust_od"))
    } else {
        stem.strip_suffix("_rust")
            .map(|base| format!("{base}_rust_od"))
    };
    if let Some(od_stem) = od_stem {
        out.push(parent.join(format!("{od_stem}_compare.jsonl")));
    }
    out
}

/// One `--min-rows` floor: "this test type must have compared at least this
/// many rows".
#[derive(Debug, Clone, PartialEq, Eq)]
struct RowFloor {
    /// `None` → the floor applies to every `--strict-channels` entry.
    /// `Some(c)` → it applies to channel `c` alone, strict or not.
    channel: Option<String>,
    test_type: String,
    floor: u64,
}

impl std::fmt::Display for RowFloor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.channel {
            Some(c) => write!(f, "{c}:{}>={}", self.test_type, self.floor),
            None => write!(f, "{}>={}", self.test_type, self.floor),
        }
    }
}

/// Parse `--min-rows [channel:]test_type=count` entries into [`RowFloor`]s.
///
/// A malformed entry is an error, never a skipped floor: a typo'd floor that
/// silently enforced nothing would reproduce the exact class of defect these
/// floors exist to catch. The channel name on a scoped floor is checked for
/// membership for the same reason — `--min-rows rst:...=5` must read as "you
/// typed it wrong", not as "that channel produced nothing".
fn parse_min_rows(specs: &[String]) -> Result<Vec<RowFloor>, String> {
    specs
        .iter()
        .map(|spec| {
            let (lhs, n) = spec.split_once('=').ok_or_else(|| {
                format!("--min-rows expects [<channel>:]<test_type>=<count>, got {spec:?}")
            })?;
            let (channel, tt) = match lhs.split_once(':') {
                Some((c, t)) => (Some(c.trim()), t.trim()),
                None => (None, lhs.trim()),
            };
            if tt.is_empty() {
                return Err(format!("--min-rows entry {spec:?} has an empty test type"));
            }
            if !test_types::ALL.contains(&tt) {
                return Err(format!(
                    "--min-rows entry {spec:?}: {tt:?} is not a known test type (known: {}). \
                     A floor on a name no channel emits enforces nothing while reading as \
                     'that axis was never exercised' — the exact confusion these floors \
                     exist to remove.",
                    test_types::ALL.join(", ")
                ));
            }
            if !SUMMARY_TEST_TYPES.contains(&tt) {
                return Err(format!(
                    "--min-rows entry {spec:?}: {tt:?} is a real test type but is not rolled \
                     up into validation_summary.json (rolled up: {}), so the gate cannot see \
                     it and the floor could never be satisfied. Add it to \
                     empyrean_validation::report::SUMMARY_TEST_TYPES first.",
                    SUMMARY_TEST_TYPES.join(", ")
                ));
            }
            let channel = match channel {
                None => None,
                Some("") => {
                    return Err(format!("--min-rows entry {spec:?} has an empty channel"));
                }
                Some(c) => {
                    if !KNOWN_CHANNELS.contains(&c) {
                        return Err(format!(
                            "--min-rows entry {spec:?}: {c:?} is not a known channel \
                             (known: {})",
                            KNOWN_CHANNELS.join(", ")
                        ));
                    }
                    Some(c.to_string())
                }
            };
            let floor: u64 = n
                .trim()
                .parse()
                .map_err(|e| format!("--min-rows entry {spec:?}: bad count: {e}"))?;
            Ok(RowFloor {
                channel,
                test_type: tt.to_string(),
                floor,
            })
        })
        .collect()
}

/// The per-axis row floors a full-catalog run must clear, derived from the
/// catalog rather than written out as numbers.
///
/// - `orbit_determination` — one row per catalog object. The rust OD pass
///   emits exactly one, success or failure row, for every object it is given,
///   and every replay channel replays what the plan carries. Unscoped, so it
///   applies to every strict channel.
/// - `orbit_determination_radar` — one row per object with a manifest-pinned radar
///   fixture, scoped to `rust`. The radar rows ride the plan and the python
///   and cli drivers replay them, but the reference channel has no
///   optical+radar arm: at the bound tag it writes the row back empty, and
///   the summary drops that declined row from the pairing (as empyrean-core
///   #26 does at the source, in no tag yet), so no channel's radar row is
///   ever compared (`n_compared` is structurally 0 there) and the floor can
///   only live where the rows are produced for certain (`empyrean-s1ab`).
///   One fit is excused from its converged count by name, keyed to the rc1
///   engine ([`FLOOR_EXCEPTIONS`], `empyrean-a7f5f`).
fn catalog_row_floors() -> Vec<RowFloor> {
    vec![
        RowFloor {
            channel: None,
            test_type: test_types::ORBIT_DETERMINATION.to_string(),
            floor: all_objects().len() as u64,
        },
        RowFloor {
            channel: Some(channels::RUST.to_string()),
            test_type: test_types::ORBIT_DETERMINATION_RADAR.to_string(),
            floor: RADAR_FIXTURE_OBJECTS.len() as u64,
        },
    ]
}

/// The merge paths each requested comparator must fill on a full-catalog run:
/// `(tool id as EXTERNAL_TOOLS spells it, the comparator outcome it lands on,
/// the merge path)`. One tool id can land on more than one outcome (find_orb's
/// and GRSS's radar passes are their own comparators) and one outcome can have
/// more than one path (find_orb's OD, propagation and ephemeris references;
/// ASSIST's folded reference rows and its standalone per-arm rows). The names
/// are the ones `merge-external` records in [`ComparatorOutcome::paths`].
/// `jpl-sbdb` is not a tool of `EXTERNAL_TOOLS`: the workflow adds it, because
/// every reduce merges the pinned SBDB OD reference.
const COMPARATOR_MERGE_PATHS: [(&str, &str, &str); 16] = [
    ("assist", "assist", "folded"),
    ("assist", "assist", "standalone"),
    ("findorb", "findorb", "od"),
    ("findorb", "findorb", "propagation"),
    ("findorb", "findorb", "ephemeris"),
    ("findorb", "findorb-radar", "radar"),
    ("grss", "grss", "rows"),
    ("grss", "grss-radar", "radar"),
    ("oorb", "oorb", "rows"),
    ("orbfit", "orbfit", "rows"),
    ("layup", "layup", "rows"),
    ("adam-core", "adam-core", "rows"),
    ("adam-core-rust", "adam-core-rust", "rows"),
    ("kete", "kete", "timing"),
    ("jorbit", "jorbit", "timing"),
    ("jpl-sbdb", "jpl-sbdb", "od-reference"),
];

/// Merge paths that legitimately land 0 rows on a full catalog, each with its
/// reason: `(comparator outcome, path, reason)`. A path in this table is
/// excused by name and printed as a NOTE; it is never skipped silently. It is
/// empty: on the full-catalog hosted run 44355534056 every path of every
/// comparator landed rows (find_orb's propagation and ephemeris references and
/// both radar passes included). The act legs' empty find_orb propagation path
/// is a subset-run property, and a subset run does not apply the requirement.
const LEGITIMATELY_EMPTY_PATHS: [(&str, &str, &str); 0] = [];

/// Why the full-catalog comparator requirement fails for this summary, one line
/// per comparator and path, plus the NOTEs for excused paths.
///
/// `requested` are tool ids; one the table does not know is an error (a typo
/// must not read as "required nothing"). A summary with no `comparators` array
/// fails every requested path, and a merged comparator whose outcome carries no
/// per-path counts fails with the count missing, never passes.
fn comparator_requirement_outcome(
    summary: &serde_json::Value,
    requested: &[String],
    empty_ok: &[(&str, &str, &str)],
) -> Result<GateOutcome, String> {
    let mut out = GateOutcome::default();
    let mut seen: Vec<&str> = Vec::new();
    for id in requested.iter().map(|s| s.trim()).filter(|s| !s.is_empty()) {
        if !COMPARATOR_MERGE_PATHS
            .iter()
            .any(|(tool, _, _)| *tool == id)
        {
            let known: Vec<&str> = COMPARATOR_MERGE_PATHS
                .iter()
                .map(|(tool, _, _)| *tool)
                .fold(Vec::new(), |mut acc, t| {
                    if !acc.contains(&t) {
                        acc.push(t);
                    }
                    acc
                });
            return Err(format!(
                "--require-comparators names `{id}`, which is not a comparator this suite merges (known: {})",
                known.join(", ")
            ));
        }
        if !seen.contains(&id) {
            seen.push(id);
        }
    }
    let comparators = summary["comparators"].as_array();
    for id in seen {
        for (_, outcome_tool, path) in COMPARATOR_MERGE_PATHS.iter().filter(|(t, _, _)| *t == id) {
            let who = format!("comparator {id} ({outcome_tool}), merge path {path}");
            let Some(comparators) = comparators else {
                out.failures.push(format!(
                    "{who}: the summary has no `comparators` array, so the merge outcome cannot be read"
                ));
                continue;
            };
            let Some(c) = comparators
                .iter()
                .find(|c| c["tool"].as_str() == Some(*outcome_tool))
            else {
                out.failures.push(format!(
                    "{who}: ABSENT: it was requested but no merge outcome was recorded for `{outcome_tool}` (its leg staged nothing and nothing named why)"
                ));
                continue;
            };
            if c["status"].as_str() == Some("failed") {
                out.failures.push(format!(
                    "{who}: FAILED: {}",
                    c["reason"].as_str().unwrap_or("no reason recorded")
                ));
                continue;
            }
            let Some(rows) = c["paths"]
                .as_array()
                .and_then(|ps| ps.iter().find(|p| p["path"].as_str() == Some(*path)))
                .and_then(|p| p["rows"].as_u64())
            else {
                out.failures.push(format!(
                    "{who}: the summary records no row count for this path (a summary written before per-path counts, or a merge that did not record it), so the requirement cannot be verified"
                ));
                continue;
            };
            if rows == 0 {
                match empty_ok
                    .iter()
                    .find(|(t, p, _)| t == outcome_tool && p == path)
                {
                    Some((_, _, why)) => out.notes.push(format!(
                        "ci-check: NOTE {who}: merged 0 rows, excused by name: {why}"
                    )),
                    None => out.failures.push(format!(
                        "{who}: merged 0 rows (a full-catalog run must land rows on every path)"
                    )),
                }
            }
        }
    }
    Ok(out)
}

/// Channel names a `--min-rows` floor (or `--strict-channels`) may name.
///
/// The `channels` module constants plus the externally-merged comparators that
/// only ever appear as their own result JSON. Validated against so a typo is
/// "you typed it wrong", not "that channel produced nothing".
const KNOWN_CHANNELS: [&str; 15] = [
    channels::RUST,
    channels::PYTHON,
    channels::C,
    channels::CLI,
    channels::CORE,
    channels::ASSIST,
    channels::FINDORB,
    channels::KETE,
    "oorb",
    "jorbit",
    "layup",
    "adam-core",
    "adam-core-rust",
    "orbfit",
    "grss",
];

/// Every reason this summary fails the gate, as human-readable lines.
///
/// Split out from [`ci_check`] so the gate's logic is testable without a
/// process exit — a gate nobody can write a test against is a gate nobody
/// notices has stopped checking anything.
#[cfg(test)]
fn ci_check_failures(
    channels: &[serde_json::Value],
    strict_channels: &[String],
    min_rows: &[RowFloor],
    summary_path: &std::path::Path,
) -> Vec<String> {
    ci_check_outcome(channels, strict_channels, min_rows, summary_path).failures
}

/// What the channel and floor checks found: the failures, and the NOTEs for
/// every row a floor excused or an exception left unused. Notes never change
/// the verdict; they exist so an excused row is printed rather than hidden.
#[derive(Debug, Default)]
struct GateOutcome {
    failures: Vec<String>,
    notes: Vec<String>,
}

/// [`ci_check_failures`] with the notes the floors produce (see
/// [`floor_outcome`]).
fn ci_check_outcome(
    channels: &[serde_json::Value],
    strict_channels: &[String],
    min_rows: &[RowFloor],
    summary_path: &std::path::Path,
) -> GateOutcome {
    let mut failures = Vec::new();
    let mut notes = Vec::new();
    for want in strict_channels {
        // Absence check FIRST. The previous gate iterated the summary and
        // `continue`d past any channel not in --strict-channels, which meant
        // a strict channel missing from the summary entirely was never
        // examined — the gate passed on a channel that had produced nothing.
        let Some(ch) = channels
            .iter()
            .find(|c| c["channel"].as_str() == Some(want.as_str()))
        else {
            let present: Vec<&str> = channels
                .iter()
                .filter_map(|c| c["channel"].as_str())
                .collect();
            failures.push(format!(
                "{want}: ABSENT from {} — the channel produced no rows at all \
                 (present: [{}])",
                summary_path.display(),
                present.join(", ")
            ));
            continue;
        };

        let passing = ch["n_passing"].as_u64().unwrap_or(0);
        let total = ch["n_total_compared"].as_u64().unwrap_or(0);
        // Identical orbit-determination refusals — both sides refuse the same
        // fit by design — are parity, already folded into n_passing by the
        // summary. Surface the count so the gate's pass line reads honestly
        // (empyrean-57o6n).
        let refused = ch["n_refused_identically"].as_u64().unwrap_or(0);
        if total == 0 {
            failures.push(format!("{want}: no rows compared"));
        } else if passing < total {
            failures.push(format!(
                "{want}: {passing}/{total} rows passed at 1e-10 \
                 ({refused} refused identically) (expected 100%)"
            ));
            // Name every refusal mismatch so a red is actionable: one side
            // delivered an orbit the other refused.
            if let Some(mismatches) = ch["refusal_mismatches"].as_array() {
                for m in mismatches {
                    let obj = m["object"].as_str().unwrap_or("?");
                    let tt = m["test_type"].as_str().unwrap_or("?");
                    let method = m["method"].as_str().unwrap_or("?");
                    let side = m["delivered_side"].as_str().unwrap_or("?");
                    // The row's offset and observer, as the unjudged and
                    // missing lines name them: a propagation / ephemeris
                    // mismatch is one of many rows per object and method.
                    let at = match m["dt_days"].as_f64() {
                        Some(dt) => {
                            let obs = m["observer"]
                                .as_str()
                                .map(|o| format!(" / {o}"))
                                .unwrap_or_default();
                            format!(" / dt {dt:+.0} d{obs}")
                        }
                        None => String::new(),
                    };
                    failures.push(format!(
                        "{want}: refusal mismatch — {obj} / {tt}{at} / {method}: \
                         {side} delivered, the other refused"
                    ));
                }
            }
            // Name every pair whose two rows started from different input
            // covariances (the cross-channel provenance check).
            if let Some(mm) = ch["cov_source_mismatches"].as_array() {
                for m in mm {
                    let obj = m["object"].as_str().unwrap_or("?");
                    let tt = m["test_type"].as_str().unwrap_or("?");
                    let dt = m["dt_days"].as_f64().unwrap_or(f64::NAN);
                    let obs = m["observer"]
                        .as_str()
                        .map(|o| format!(" / {o}"))
                        .unwrap_or_default();
                    let method = m["method"].as_str().unwrap_or("?");
                    let reference = m["reference_source"].as_str().unwrap_or("missing");
                    let channel = m["channel_source"].as_str().unwrap_or("missing");
                    failures.push(format!(
                        "{want}: input covariance differs — {obj} / {tt} / dt {dt:+.0} d{obs} / \
                         {method}: the reference started from `{reference}`, {want} from `{channel}`"
                    ));
                }
            }
            // Name every pair the summary could not judge (no comparable
            // metric, no delivery verdict covering both sides) so a shortfall
            // of one row points at the row instead of sending a reader
            // through the artifacts.
            if let Some(unjudged) = ch["unjudged_rows"].as_array() {
                for u in unjudged {
                    let obj = u["object"].as_str().unwrap_or("?");
                    let tt = u["test_type"].as_str().unwrap_or("?");
                    let dt = u["dt_days"].as_f64().unwrap_or(f64::NAN);
                    let obs = u["observer"]
                        .as_str()
                        .map(|o| format!(" / {o}"))
                        .unwrap_or_default();
                    let method = u["method"].as_str().unwrap_or("?");
                    let reason = u["reason"].as_str().unwrap_or("?");
                    failures.push(format!(
                        "{want}: unjudged — {obj} / {tt} / dt {dt:+.0} d{obs} / {method}: {reason}"
                    ));
                }
            }
        }

        // Reference rows the channel emitted nothing for. `passing == total`
        // counts only the pairs the channel's own rows formed, so a skipped
        // reference row was invisible and a channel could skip any row and
        // still pass. Every reference row of a test type the channel produces
        // must have the channel's row; the summary excuses only the test types
        // the channel does not produce at this pin, and names the rest.
        match ch["missing_rows"].as_array() {
            None => failures.push(format!(
                "{want}: the summary carries no missing_rows; it predates the \
                 reference row coverage check, so regenerate it with this build of `report`"
            )),
            Some(missing) if !missing.is_empty() => {
                failures.push(format!(
                    "{want}: {} reference row(s) of a test type {want} produces have no {want} row",
                    missing.len()
                ));
                for m in missing {
                    let obj = m["object"].as_str().unwrap_or("?");
                    let tt = m["test_type"].as_str().unwrap_or("?");
                    let dt = m["dt_days"].as_f64().unwrap_or(f64::NAN);
                    let obs = m["observer"]
                        .as_str()
                        .map(|o| format!(" / {o}"))
                        .unwrap_or_default();
                    let method = m["method"].as_str().unwrap_or("?");
                    failures.push(format!(
                        "{want}: missing — {obj} / {tt} / dt {dt:+.0} d{obs} / {method}: \
                         the reference row has no {want} row"
                    ));
                }
            }
            Some(_) => {}
        }

        // Unscoped per-axis floors apply to every strict channel. Scoped
        // floors are handled below, against the one channel they name.
        for f in min_rows.iter().filter(|f| f.channel.is_none()) {
            let o = floor_outcome(ch, want, f, true);
            failures.extend(o.failures);
            notes.extend(o.notes);
        }
    }

    // Channel-scoped floors. The channel need not be strict — `rust` is the
    // reference, never strict, and yet it is the only channel that carries
    // the radar OD axis (empyrean-s1ab). Absence is a failure here for the
    // same reason it is for a strict channel: a floor that evaluates to
    // nothing because its channel vanished is a gate that stopped checking.
    for f in min_rows.iter().filter(|f| f.channel.is_some()) {
        let want = f.channel.as_deref().expect("filtered to Some");
        let Some(ch) = channels
            .iter()
            .find(|c| c["channel"].as_str() == Some(want))
        else {
            let present: Vec<&str> = channels
                .iter()
                .filter_map(|c| c["channel"].as_str())
                .collect();
            failures.push(format!(
                "{want}: ABSENT from {} — a row floor is scoped to it ({f}) but the \
                 channel produced no rows at all (present: [{}])",
                summary_path.display(),
                present.join(", ")
            ));
            continue;
        };
        let strict = strict_channels.iter().any(|s| s == want);
        let o = floor_outcome(ch, want, f, strict);
        failures.extend(o.failures);
        notes.extend(o.notes);
    }
    GateOutcome { failures, notes }
}

/// The distinct objects a plan names, in plan order.
///
/// Only the `object` key is read; serde skips the rest of each row, so the
/// full plan parses without building its rows.
fn planned_objects(path: &std::path::Path) -> Result<Vec<String>, String> {
    #[derive(serde::Deserialize)]
    struct PlanRow {
        object: String,
    }
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let rows: Vec<PlanRow> =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
    let mut seen = std::collections::HashSet::new();
    Ok(rows
        .into_iter()
        .filter_map(|r| seen.insert(r.object.clone()).then_some(r.object))
        .collect())
}

/// The reference's declined radar rows the summary dropped from the pairing
/// (`n_reference_declined`, `reference_declined_rows`), as a NOTE, or a failure
/// when the summary carries no count.
///
/// A summary without the count predates the rule: its radar rows were paired
/// against the reference's empty ones and read as unjudged, so it must not
/// pass silently as though nothing had been dropped.
fn reference_declined_outcome(summary: &serde_json::Value) -> GateOutcome {
    let Some(n) = summary["n_reference_declined"].as_u64() else {
        return GateOutcome {
            failures: vec![
                "the summary carries no n_reference_declined; it predates the declined \
                 reference radar row rule, so regenerate it with this build of `report`"
                    .to_string(),
            ],
            notes: Vec::new(),
        };
    };
    if n == 0 {
        return GateOutcome::default();
    }
    let named: Vec<String> = summary["reference_declined_rows"]
        .as_array()
        .map(|rows| {
            rows.iter()
                .map(|r| {
                    format!(
                        "{} / {}",
                        r["object"].as_str().unwrap_or("?"),
                        r["test_type"].as_str().unwrap_or("?")
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    GateOutcome {
        failures: Vec::new(),
        notes: vec![format!(
            "ci-check: NOTE {n} reference (core) radar row(s) were declined by the reference \
             (neither a comparable metric nor a delivery signal) and dropped from the pairing, \
             as empyrean-core #26 does at the source; every channel's radar row reads as \
             unreferenced [{}]",
            named.join(", ")
        )],
    }
}

/// The summary-level checks `ci-check` makes beyond the per-channel ones: the
/// declined reference radar rows, and the input-covariance gate.
fn summary_level_outcome(summary: &serde_json::Value) -> GateOutcome {
    let declined = reference_declined_outcome(summary);
    let input_cov = input_cov_outcome(summary);
    GateOutcome {
        failures: declined
            .failures
            .into_iter()
            .chain(input_cov.failures)
            .collect(),
        notes: declined.notes.into_iter().chain(input_cov.notes).collect(),
    }
}

/// The input-covariance gate: every propagation and ephemeris uncertainty row
/// names the SBDB covariance it started from (`input_cov_source =
/// sbdb:<orbit_id>`, matching the pinned snapshot). `report` computes the failing
/// rows into the summary; this fails each one by name (the first 25, then the
/// count). A summary without the count predates the rule and is refused.
fn input_cov_outcome(summary: &serde_json::Value) -> GateOutcome {
    let Some(n) = summary["n_input_cov_failures"].as_u64() else {
        return GateOutcome {
            failures: vec![
                "the summary carries no n_input_cov_failures; it predates the input-covariance \
                 gate, so regenerate it with this build of `report`"
                    .to_string(),
            ],
            notes: Vec::new(),
        };
    };
    let named: Vec<&str> = summary["input_cov_failures"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();
    let mut failures: Vec<String> = named
        .iter()
        .take(25)
        .map(|f| format!("input covariance: {f}"))
        .collect();
    if n as usize > failures.len() {
        failures.push(format!(
            "input covariance: {n} uncertainty row(s) in all fail the input-covariance gate \
             ({} named above)",
            failures.len()
        ));
    }
    GateOutcome {
        failures,
        notes: Vec::new(),
    }
}

/// Why the summary fails the `--plan` check: planned objects with no
/// reference-channel row, named in plan order.
///
/// Split out from [`ci_check`] for the same reason as [`ci_check_failures`]:
/// the gate's logic is testable without a process exit.
fn reference_coverage_failures(summary: &serde_json::Value, planned: &[String]) -> Vec<String> {
    if planned.is_empty() {
        return vec![
            "the plan names no objects; there is nothing to check reference coverage against"
                .to_string(),
        ];
    }
    let Some(by_object) = summary["reference_rows_by_object"].as_object() else {
        return vec![
            "the summary carries no reference_rows_by_object; it predates per-object \
             reference counts, so regenerate it with this build of `report`"
                .to_string(),
        ];
    };
    let channel = summary["reference_channel"].as_str().unwrap_or("core");
    let missing: Vec<&str> = planned
        .iter()
        .map(String::as_str)
        .filter(|o| {
            by_object
                .get(*o)
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0)
                == 0
        })
        .collect();
    if missing.is_empty() {
        return Vec::new();
    }
    vec![format!(
        "reference leg missing: {}; {} of {} planned objects have no {channel} rows, \
         so no other channel's rows for them were compared",
        missing.join(", "),
        missing.len(),
        planned.len()
    )]
}

/// Evaluate one row floor against one summary channel entry.
///
/// Two metrics, because a floor has two things to say:
///
/// - `n_rows` — the channel PRODUCED this many rows on this axis. Checked
///   always. This is the structural-death check: an axis nobody ran.
/// - `n_compared` — this many of them paired with a reference row and were
///   actually diffed. Checked only for `--strict-channels`, whose whole job is
///   to match the reference. It is meaningless for an axis the reference does
///   not run: the reference channel has no optical+radar arm and its empty
///   `orbit_determination_radar` row is dropped from the pairing
///   (empyrean-s1ab), so every channel's `n_compared` on that axis is
///   structurally 0 and a floor on it would fail forever no matter how much
///   radar work ran.
///
/// `by_test_type` is keyed by test type; a missing key and a zero count are the
/// same failure — the axis was not exercised — and are reported as such rather
/// than skipped.
///
/// A fit named in [`FLOOR_EXCEPTIONS`] for this channel and axis is excused
/// from the CONVERGED check, by object, only while the engine that ran it is
/// the one the exception is keyed to; see [`apply_floor_exceptions`].
fn floor_outcome(ch: &serde_json::Value, channel: &str, f: &RowFloor, strict: bool) -> GateOutcome {
    let (tt, floor) = (&f.test_type, f.floor);
    let entry = &ch["by_test_type"][tt];
    if entry.is_null() {
        return GateOutcome {
            failures: vec![format!(
                "{channel}: {tt} is absent from the summary (floor is {floor}) — \
                 that axis was never exercised"
            )],
            notes: Vec::new(),
        };
    }
    let mut out = Vec::new();
    let excused = apply_floor_exceptions(entry, channel, tt, &mut out);
    // `n_rows` predates nothing — it was added with the scoped floors. Treat a
    // summary that lacks it as a hard error rather than skipping the check: a
    // stale summary silently passing a floor is the defect, not the fix.
    let rows_ok = match entry["n_rows"].as_u64() {
        Some(n) if n >= floor => true,
        Some(n) => {
            out.push(format!(
                "{channel}: {tt} produced {n} rows, floor is {floor}"
            ));
            false
        }
        None => {
            out.push(format!(
                "{channel}: {tt} carries no n_rows count (floor is {floor}) — the summary \
                 predates per-axis row counts; regenerate it with this build of `report`"
            ));
            false
        }
    };
    // A row floor alone gates for EXISTENCE, not health: the runners emit a
    // failure row for every non-convergent or unreadable case, so a floor
    // counting rows is satisfied by total breakage of the axis it protects.
    // Strict channels get their health check from the separate
    // `passing == total` assertion, but a rust-only axis has no reference
    // channel and so no strict check to fall back on — the convergence count
    // is the only thing standing between "the pass ran" and "the pass worked".
    // Only when the row floor PASSED. If it failed, the row shortage already
    // explains the convergence shortage and reporting both says the same thing
    // twice — worse, it would claim the pass ran when it may not have.
    if rows_ok {
        match entry["n_converged"].as_u64() {
            Some(n) if n + excused.count >= floor => {}
            Some(n) => out.push(format!(
                "{channel}: {tt} produced {} rows but only {n} CONVERGED ({} excused by name), \
                 floor is {floor} — the pass ran and emitted failure rows rather than being skipped",
                entry["n_rows"].as_u64().unwrap_or(0),
                excused.count
            )),
            None => out.push(format!(
                "{channel}: {tt} carries no n_converged count (floor is {floor}) — the summary \
                 predates per-axis convergence counts; regenerate it with this build of `report`"
            )),
        }
    }
    if strict {
        match entry["n_compared"].as_u64() {
            Some(n) if n >= floor => {}
            Some(n) => out.push(format!(
                "{channel}: {tt} compared {n} rows, floor is {floor}"
            )),
            None => out.push(format!(
                "{channel}: {tt} carries no n_compared count (floor is {floor})"
            )),
        }
    }
    GateOutcome {
        failures: out,
        notes: excused.notes,
    }
}

/// What [`apply_floor_exceptions`] found on one axis.
#[derive(Default)]
struct Excused {
    /// Unconverged fits excused from the CONVERGED check.
    count: u64,
    /// One NOTE per exception that applied or went unused.
    notes: Vec<String>,
}

/// Apply [`FLOOR_EXCEPTIONS`] to one channel and axis of the summary.
///
/// For each exception on this channel and test type, read the summary's
/// `fit_rows` for the excepted object:
///
/// - the row ran on any engine but the one the exception is keyed to: the
///   exception itself FAILS, converged or not, saying it must be re-examined;
/// - the engine matches and the fit did not converge: excused, NOTE names the
///   fit and the engine, one more row counts toward the CONVERGED floor;
/// - the engine matches and the fit converged (it is platform-marginal): the
///   NOTE says the exception went unused.
///
/// No row for the object (a subset run) leaves the exception silent: nothing
/// ran that it could excuse. A summary with no `fit_rows` for an axis that has
/// an exception predates the field, which is a failure, never a pass.
fn apply_floor_exceptions(
    entry: &serde_json::Value,
    channel: &str,
    tt: &str,
    failures: &mut Vec<String>,
) -> Excused {
    let mut out = Excused::default();
    for e in FLOOR_EXCEPTIONS
        .iter()
        .filter(|e| e.channel == channel && e.test_type == tt)
    {
        let Some(rows) = entry["fit_rows"].as_array() else {
            failures.push(format!(
                "{channel}: {tt} carries no fit_rows, which the floor exception for {} needs; \
                 the summary predates it, so regenerate it with this build of `report`",
                e.object
            ));
            continue;
        };
        for row in rows
            .iter()
            .filter(|r| r["object"].as_str() == Some(e.object))
        {
            // The verdict is the library's, the one the report's known-exceptions
            // strip names; this gate only turns it into failures and notes.
            let verdict = floor_exception_verdict(
                e,
                row["converged"].as_bool() != Some(false),
                row["source_version"].as_str(),
            );
            if let FloorExceptionVerdict::WrongEngine { ran_on } = &verdict {
                failures.push(format!(
                    "{channel}: floor exception FAILED: {} / {tt} is excused only on the rc1 \
                     engine [{}], but this row ran on [{}]; the exception is keyed to the rc1 \
                     engine and must be re-examined",
                    e.object,
                    e.engine,
                    if ran_on.is_empty() {
                        "no source_version"
                    } else {
                        ran_on
                    }
                ));
            } else if verdict == FloorExceptionVerdict::Excused {
                out.count += 1;
                out.notes.push(format!(
                    "ci-check: {channel}: NOTE the {} / {tt} fit did not converge and is excused \
                     from the converged floor by name on the rc1 engine [{}]: {}",
                    e.object, e.engine, e.reason
                ));
            } else {
                out.notes.push(format!(
                    "ci-check: {channel}: NOTE the floor exception for {} / {tt} went unused: \
                     the fit converged on the rc1 engine [{}]",
                    e.object, e.engine
                ));
            }
        }
    }
    out
}

fn ci_check(args: CiCheckArgs) -> Result<(), Box<dyn std::error::Error>> {
    let raw = std::fs::read_to_string(&args.summary)
        .map_err(|e| format!("read {}: {e}", args.summary.display()))?;
    let summary: serde_json::Value = serde_json::from_str(&raw)?;
    let channels = summary["channels"]
        .as_array()
        .ok_or("summary missing channels array")?;
    let mut min_rows = parse_min_rows(&args.min_rows)?;
    if args.catalog_floors {
        min_rows.extend(catalog_row_floors());
    }
    let GateOutcome {
        mut failures,
        mut notes,
    } = ci_check_outcome(channels, &args.strict_channels, &min_rows, &args.summary);
    let summary_level = summary_level_outcome(&summary);
    failures.extend(summary_level.failures);
    notes.extend(summary_level.notes);
    // Printed before the verdict, pass or fail: an excused or dropped row is
    // never hidden behind a green.
    for note in &notes {
        eprintln!("{note}");
    }
    let planned = match &args.plan {
        Some(plan) => Some(planned_objects(plan)?),
        None => None,
    };
    if let Some(planned) = &planned {
        failures.extend(reference_coverage_failures(&summary, planned));
    }

    // On a full-catalog run the workflow names the comparators it requested; every
    // one of them and every one of its merge paths must have landed rows. This is
    // the one place an external reference's absence fails the gate: a full
    // run that quietly lost a comparator (as run 44355534056 lost find_orb) has
    // not been the validation of record, whatever else it passed.
    if !args.require_comparators.is_empty() {
        let required = comparator_requirement_outcome(
            &summary,
            &args.require_comparators,
            &LEGITIMATELY_EMPTY_PATHS,
        )?;
        for note in &required.notes {
            eprintln!("{note}");
        }
        failures.extend(required.failures);
    }

    // A comparator `merge-external` skipped is never a gate failure unless the
    // run required it (above): an external reference that did not deliver does
    // not make the engine wrong. It is named here beside the verdict so the
    // gate's green is not read as "every comparator ran".
    if let Some(comparators) = summary["comparators"].as_array() {
        for c in comparators
            .iter()
            .filter(|c| c["status"].as_str() == Some("failed"))
        {
            eprintln!(
                "ci-check: NOTE comparator {} failed and is absent from the report: {}",
                c["tool"].as_str().unwrap_or("?"),
                c["reason"].as_str().unwrap_or("no reason recorded")
            );
        }
    }

    if failures.is_empty() {
        // One pass line per strict channel, carrying the refused-identically
        // count beside the passed count so the gate's green reads the same
        // spelling the summary and report carry (empyrean-57o6n).
        for want in &args.strict_channels {
            if let Some(ch) = channels
                .iter()
                .find(|c| c["channel"].as_str() == Some(want.as_str()))
            {
                let passing = ch["n_passing"].as_u64().unwrap_or(0);
                let total = ch["n_total_compared"].as_u64().unwrap_or(0);
                let refused = ch["n_refused_identically"].as_u64().unwrap_or(0);
                eprintln!(
                    "ci-check: {want}: {passing}/{total} rows passed at 1e-10 \
                     ({refused} refused identically)"
                );
                // Rows the channel emitted with no reference row are not
                // compared; say so, per axis, so an un-gated axis reads as
                // un-gated rather than as green.
                let unreferenced = ch["n_unreferenced"].as_u64().unwrap_or(0);
                if unreferenced > 0 {
                    let per_axis: Vec<String> = ch["by_test_type"]
                        .as_object()
                        .map(|m| {
                            m.iter()
                                .filter_map(|(tt, x)| {
                                    let n = x["n_unreferenced"].as_u64().unwrap_or(0);
                                    (n > 0).then(|| format!("{tt}: {n}"))
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    eprintln!(
                        "ci-check: {want}: NOTE {unreferenced} row(s) had no reference row and \
                         were not compared [{}]",
                        per_axis.join(", ")
                    );
                }
                eprintln!(
                    "ci-check: {want}: every reference row of a test type {want} produces \
                     has a {want} row"
                );
                // Reference rows of a test type the channel does not produce at
                // this pin are excused, not compared; say so, per type.
                let not_produced: Vec<String> = ch["not_produced_by_test_type"]
                    .as_object()
                    .map(|m| {
                        m.iter()
                            .filter_map(|(tt, n)| n.as_u64().map(|n| format!("{tt}: {n}")))
                            .collect()
                    })
                    .unwrap_or_default();
                if !not_produced.is_empty() {
                    eprintln!(
                        "ci-check: {want}: NOTE reference row(s) of a test type {want} does not \
                         produce at this pin were not required [{}]",
                        not_produced.join(", ")
                    );
                }
            }
        }
        eprintln!(
            "ci-check: all strict channels [{}] passed binding fidelity at 1e-10",
            args.strict_channels.join(", ")
        );
        if let (Some(planned), Some(plan)) = (&planned, &args.plan) {
            eprintln!(
                "ci-check: every object in {} ({}) has reference rows",
                plan.display(),
                planned.len()
            );
        }
        if !args.require_comparators.is_empty() {
            eprintln!(
                "ci-check: every requested comparator [{}] merged, and every one of its merge paths landed rows",
                args.require_comparators.join(", ")
            );
        }
        if min_rows.is_empty() {
            eprintln!(
                "ci-check: no per-axis row floors were requested \
                 (--min-rows / --catalog-floors)"
            );
        } else {
            eprintln!(
                "ci-check: per-axis row floors met [{}]",
                min_rows
                    .iter()
                    .map(RowFloor::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        Ok(())
    } else {
        for f in &failures {
            eprintln!("ci-check FAIL: {f}");
        }
        std::process::exit(1);
    }
}

fn distinct_channels(rows: &[ValidationResult]) -> Vec<String> {
    let mut seen: std::collections::BTreeSet<String> = Default::default();
    for r in rows {
        seen.insert(r.channel.clone());
    }
    seen.into_iter().collect()
}

fn expand_tilde(p: &std::path::Path) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    p.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn od_row(object: &str) -> ValidationResult {
        let mut r = ValidationResult::empty();
        r.object = object.into();
        r.test_type = "orbit_determination".into();
        r
    }

    // ── ci-check gate ────────────────────────────────────────────────
    //
    // The gate that shipped had two holes, both of which let a channel that
    // computed nothing report success. These tests pin both shut.

    /// A summary channel entry with the given per-axis counts. Rows produced
    /// and rows compared are equal here — the interesting case where they
    /// differ gets its own builder, [`summary_channel_split`].
    fn summary_channel(name: &str, by_tt: &[(&str, u64)]) -> serde_json::Value {
        let split: Vec<(&str, u64, u64)> = by_tt.iter().map(|(tt, n)| (*tt, *n, *n)).collect();
        summary_channel_split(name, &split)
    }

    /// A summary channel entry with per-axis (rows produced, rows compared)
    /// counts that may differ — the shape a rust-only axis takes. Every row
    /// counts as converged; the failure-row case has its own helper below.
    fn summary_channel_split(name: &str, by_tt: &[(&str, u64, u64)]) -> serde_json::Value {
        let split: Vec<(&str, u64, u64, u64)> =
            by_tt.iter().map(|(tt, r, c)| (*tt, *r, *r, *c)).collect();
        summary_channel_split_conv(name, &split)
    }

    /// As above, but with the converged count stated separately, so a test can
    /// build the "the pass ran and emitted nothing but failure rows" shape.
    fn summary_channel_split_conv(
        name: &str,
        by_tt: &[(&str, u64, u64, u64)],
    ) -> serde_json::Value {
        let total: u64 = by_tt.iter().map(|(_, _, _, n)| *n).sum();
        let by_test_type: serde_json::Map<String, serde_json::Value> = by_tt
            .iter()
            .map(|(tt, rows, converged, compared)| {
                (
                    (*tt).to_string(),
                    serde_json::json!({
                        "n_rows": rows,
                        "n_converged": converged,
                        "n_compared": compared,
                        "fit_rows": [],
                    }),
                )
            })
            .collect();
        serde_json::json!({
            "channel": name,
            "n_rows": total,
            "n_passing": total,
            "n_total_compared": total,
            "missing_rows": [],
            "not_produced_by_test_type": {},
            "by_test_type": by_test_type,
        })
    }

    fn strict(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| (*s).to_string()).collect()
    }

    fn check(channels: &[serde_json::Value], names: &[&str], floors: &[&str]) -> Vec<String> {
        let min_rows = parse_min_rows(&strict(floors)).expect("floors parse");
        ci_check_failures(
            channels,
            &strict(names),
            &min_rows,
            std::path::Path::new("results/validation_summary.json"),
        )
    }

    #[test]
    fn ci_check_fails_when_a_strict_channel_is_absent() {
        // Hole 1: the gate iterated the summary's channels and skipped any
        // that were not strict, so a strict channel MISSING from the summary
        // was never examined at all — the most severe outcome available read
        // as silence.
        let channels = vec![summary_channel("python", &[("propagation", 100)])];
        let failures = check(&channels, &["python", "core"], &[]);
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(failures[0].starts_with("core: ABSENT"), "{failures:?}");
        assert!(failures[0].contains("python"), "lists what was present");

        // Present channels are still checked normally.
        assert!(check(&channels, &["python"], &[]).is_empty());
    }

    /// A compared pair the summary could not judge is named in the failure
    /// list — object, axis, offset, method and the side that lacked the
    /// signal — so a one-row shortfall is actionable from the log alone.
    #[test]
    fn ci_check_names_every_unjudged_row() {
        let mut ch = summary_channel("core", &[("orbit_determination", 1)]);
        ch["n_passing"] = serde_json::json!(0);
        ch["unjudged_rows"] = serde_json::json!([{
            "object": "Apophis",
            "test_type": "orbit_determination",
            "dt_days": 0.0,
            "observer": null,
            "method": "—",
            "reason": "the reference row carries neither a comparable metric nor a delivery signal",
        }]);
        let failures = check(&[ch], &["core"], &[]);
        assert_eq!(failures.len(), 2, "{failures:?}");
        assert!(
            failures[0].starts_with("core: 0/1 rows passed"),
            "{failures:?}"
        );
        assert!(
            failures[1].contains(
                "unjudged — Apophis / orbit_determination / dt +0 d / —: \
                 the reference row carries neither a comparable metric nor a delivery signal"
            ),
            "{failures:?}"
        );
    }

    /// A reference row a strict channel emitted nothing for fails the gate by
    /// name, after a count line, even though every pair the channel did form
    /// passed (the shape that read "python: 1238/1238 rows passed").
    #[test]
    fn ci_check_names_every_missing_reference_row() {
        let mut ch = summary_channel("python", &[("ephemeris", 10)]);
        ch["missing_rows"] = serde_json::json!([{
            "object": "Vesta",
            "test_type": "ephemeris",
            "dt_days": -5475.0,
            "observer": "W84",
            "method": "second order",
        }]);
        let failures = check(&[ch.clone()], &["python"], &[]);
        assert_eq!(failures.len(), 2, "{failures:?}");
        assert_eq!(
            failures[0],
            "python: 1 reference row(s) of a test type python produces have no python row"
        );
        assert_eq!(
            failures[1],
            "python: missing — Vesta / ephemeris / dt -5475 d / W84 / second order: \
             the reference row has no python row"
        );
        // Only strict channels are held to it.
        assert!(check(&[ch], &[], &[]).is_empty());
    }

    /// A refusal mismatch on an ephemeris row names the row's offset and
    /// observer, as the unjudged and missing lines do.
    #[test]
    fn ci_check_names_the_row_of_a_refusal_mismatch() {
        let mut ch = summary_channel("python", &[("ephemeris", 1)]);
        ch["n_passing"] = serde_json::json!(0);
        ch["refusal_mismatches"] = serde_json::json!([{
            "object": "Vesta",
            "test_type": "ephemeris",
            "dt_days": 365.0,
            "observer": "F51",
            "method": "sigma-point",
            "delivered_side": "reference",
        }]);
        let failures = check(&[ch], &["python"], &[]);
        assert_eq!(failures.len(), 2, "{failures:?}");
        assert_eq!(
            failures[1],
            "python: refusal mismatch — Vesta / ephemeris / dt +365 d / F51 / sigma-point: \
             reference delivered, the other refused"
        );
    }

    /// A summary written before the coverage check existed carries no
    /// missing_rows; it must not pass by having nothing to read.
    #[test]
    fn ci_check_refuses_a_summary_without_missing_rows() {
        let mut ch = summary_channel("python", &[("ephemeris", 10)]);
        ch.as_object_mut().unwrap().remove("missing_rows");
        let failures = check(&[ch], &["python"], &[]);
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(
            failures[0].contains("carries no missing_rows"),
            "{failures:?}"
        );
    }

    /// End to end through the renderer: a strict channel that skipped a
    /// reference row it produces fails naming it; the transport rows the
    /// channel does not produce at this pin do not fail it.
    #[test]
    fn report_summary_feeds_the_missing_row_gate() {
        let dir = tempfile::tempdir().unwrap();
        let row = |channel: &str, test_type: &str, dt: f64| {
            let mut r = ValidationResult::empty();
            r.channel = channel.into();
            r.object = "Bennu".into();
            r.test_type = test_type.into();
            r.dt_days = dt;
            // An identical position on both sides: a pair that passes.
            r.emp_pos_au = Some([1.0, 0.0, 0.0]);
            r
        };
        let run = |python: &[ValidationResult]| {
            let results = vec![
                // The renderer requires the rust reference file; rust is not
                // strict here.
                write_results(
                    dir.path(),
                    "validation_rust.json",
                    &[row("rust", "propagation", 30.0)],
                ),
                write_results(
                    dir.path(),
                    "validation_core.json",
                    &[
                        row("core", "propagation", 30.0),
                        row("core", "propagation", 90.0),
                        row("core", test_types::ORBIT_DETERMINATION_TRANSPORT, 0.0),
                    ],
                ),
                write_results(dir.path(), "validation_python.json", python),
            ];
            let summary_path = dir.path().join("validation_summary.json");
            report(ReportArgs {
                results,
                output: dir.path().join("report.html"),
                summary: Some(summary_path.clone()),
                predict_agg: vec![],
                predict_run: vec![],
                sbdb_dir: None,
                archive_timestamp: None,
            })
            .expect("report");
            let summary: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&summary_path).unwrap()).unwrap();
            let channels = summary["channels"].as_array().unwrap().clone();
            check(&channels, &["python", "core"], &[])
        };
        // Every propagation row present; the transport row is not produced.
        let full = [
            row("python", "propagation", 30.0),
            row("python", "propagation", 90.0),
        ];
        let failures = run(&full);
        assert!(failures.is_empty(), "{failures:?}");
        // One propagation row skipped: named.
        let failures = run(&full[..1]);
        assert_eq!(failures.len(), 2, "{failures:?}");
        assert!(
            failures[1].starts_with("python: missing — Bennu / propagation / dt +90 d / —:"),
            "{failures:?}"
        );
    }

    #[test]
    fn ci_check_fails_on_a_zero_row_od_axis_that_aggregates_green() {
        // Hole 2: the gate asserted aggregate row counts only. This is the
        // exact shape that shipped — a full propagation + ephemeris grid and
        // ZERO orbit-determination rows. 12,194 rows compared, 100% passing,
        // and the OD axis never ran.
        let channels = vec![summary_channel(
            "core",
            &[("propagation", 4854), ("ephemeris", 7340)],
        )];

        // Aggregate-only: green, exactly as before.
        assert!(check(&channels, &["core"], &[]).is_empty());

        // With floors: caught, and the message names the axis.
        let failures = check(
            &channels,
            &["core"],
            &["orbit_determination=50", "orbit_determination_radar=5"],
        );
        assert_eq!(failures.len(), 2, "{failures:?}");
        assert!(
            failures[0].contains("orbit_determination is absent"),
            "{failures:?}"
        );
        assert!(
            failures[1].contains("orbit_determination_radar is absent"),
            "{failures:?}"
        );
    }

    #[test]
    fn ci_check_floor_is_a_floor_not_an_equality() {
        let at_floor = vec![summary_channel("core", &[("orbit_determination", 50)])];
        assert!(check(&at_floor, &["core"], &["orbit_determination=50"]).is_empty());

        let above = vec![summary_channel("core", &[("orbit_determination", 55)])];
        assert!(check(&above, &["core"], &["orbit_determination=50"]).is_empty());

        // One short — a partially-run catalog is a failure, not a pass. A
        // strict channel reports both halves: it produced 49 and compared 49.
        let below = vec![summary_channel("core", &[("orbit_determination", 49)])];
        let failures = check(&below, &["core"], &["orbit_determination=50"]);
        assert_eq!(failures.len(), 2, "{failures:?}");
        assert!(
            failures
                .iter()
                .any(|f| f.contains("produced 49 rows, floor is 50")),
            "{failures:?}"
        );
        assert!(
            failures
                .iter()
                .any(|f| f.contains("compared 49 rows, floor is 50")),
            "{failures:?}"
        );
    }

    #[test]
    fn min_rows_rejects_malformed_specs() {
        // A typo'd floor that silently enforced nothing would reproduce the
        // very defect the floors exist to catch, so parsing is strict.
        assert!(parse_min_rows(&strict(["orbit_determination=50"].as_ref())).is_ok());
        assert!(parse_min_rows(&strict(["orbit_determination"].as_ref())).is_err());
        assert!(parse_min_rows(&strict(["=50"].as_ref())).is_err());
        assert!(parse_min_rows(&strict(["orbit_determination=lots"].as_ref())).is_err());
        // Channel-scoped form.
        assert_eq!(
            parse_min_rows(&strict(["rust:orbit_determination_radar=5"].as_ref())).unwrap(),
            vec![RowFloor {
                channel: Some("rust".into()),
                test_type: "orbit_determination_radar".into(),
                floor: 5,
            }]
        );
        assert!(parse_min_rows(&strict([":orbit_determination=5"].as_ref())).is_err());
        // A channel name nobody emits must read as "you typed it wrong", not
        // as "that channel produced nothing".
        assert!(parse_min_rows(&strict(["rst:orbit_determination=5"].as_ref())).is_err());
    }

    #[test]
    fn min_rows_rejects_unknown_test_types() {
        // Syntax alone is not enough. A typo parsed cleanly and then reported
        // "that axis was never exercised" — indistinguishable from a genuinely
        // dead axis, which is the confusion the floors exist to remove.
        let err = parse_min_rows(&strict(["orbit_determinaton=50"].as_ref()))
            .expect_err("typo must be rejected");
        assert!(err.contains("not a known test type"), "{err}");
        assert!(
            err.contains("orbit_determination"),
            "lists the known set: {err}"
        );

        // A real test type that the summary does not roll up is a different
        // error, because it is a different fix.
        let err = parse_min_rows(&strict(["dt_recovery=1"].as_ref()))
            .expect_err("un-rolled-up axis must be rejected");
        assert!(err.contains("SUMMARY_TEST_TYPES"), "{err}");

        // Everything the summary does roll up parses, scoped or not.
        for tt in SUMMARY_TEST_TYPES {
            parse_min_rows(&strict([format!("{tt}=1").as_str()].as_ref()))
                .unwrap_or_else(|e| panic!("{tt}: {e}"));
            parse_min_rows(&strict([format!("rust:{tt}=1").as_str()].as_ref()))
                .unwrap_or_else(|e| panic!("rust:{tt}: {e}"));
        }
    }

    #[test]
    fn catalog_floors_track_the_catalog() {
        // The 50 and the 5 used to be literals in the workflow, coupled to the
        // catalog by nothing. Derived now, so adding a catalog object raises
        // the floor with it instead of silently under-strictening the gate.
        let floors = catalog_row_floors();
        assert_eq!(
            floors,
            vec![
                RowFloor {
                    channel: None,
                    test_type: "orbit_determination".into(),
                    floor: all_objects().len() as u64,
                },
                RowFloor {
                    channel: Some("rust".into()),
                    test_type: "orbit_determination_radar".into(),
                    floor: RADAR_FIXTURE_OBJECTS.len() as u64,
                },
            ]
        );
        // And they are the numbers the workflow used to spell out, so this is
        // a re-derivation of the same gate rather than a quiet loosening.
        assert_eq!(floors[0].floor, 50);
        assert_eq!(floors[1].floor, 5);
    }

    #[test]
    fn catalog_floors_pass_a_full_catalog_run_and_fail_a_short_one() {
        let n = all_objects().len() as u64;
        let radar = RADAR_FIXTURE_OBJECTS.len() as u64;
        let full = vec![
            summary_channel("core", &[("orbit_determination", n)]),
            summary_channel_split(
                "rust",
                &[
                    ("orbit_determination", n, n),
                    ("orbit_determination_radar", radar, 0),
                ],
            ),
        ];
        let floors = catalog_row_floors();
        assert!(
            ci_check_failures(
                &full,
                &strict(&["core"]),
                &floors,
                std::path::Path::new("results/validation_summary.json"),
            )
            .is_empty()
        );

        // One catalog object missing from the OD axis.
        let short = vec![
            summary_channel("core", &[("orbit_determination", n - 1)]),
            summary_channel_split(
                "rust",
                &[
                    ("orbit_determination", n, n),
                    ("orbit_determination_radar", radar, 0),
                ],
            ),
        ];
        let failures = ci_check_failures(
            &short,
            &strict(&["core"]),
            &floors,
            std::path::Path::new("results/validation_summary.json"),
        );
        assert!(!failures.is_empty(), "a short catalog must fail the gate");
    }

    #[test]
    fn scoped_floors_gate_a_non_strict_channel() {
        // Radar OD is produced only by the rust runner (empyrean-s1ab), and
        // rust is never a strict channel — it IS the reference. A floor that
        // could only be expressed against a strict channel would therefore
        // have to be dropped entirely, silently un-gating the axis. Scoped
        // floors exist so it stays gated where the rows actually are.
        //
        // Note the (rows, compared) split on the rust radar axis: 5 rows
        // produced, 0 compared. That is not a degenerate case, it is THE
        // case — the reference channel's radar rows are declined and dropped,
        // so a compared-count floor could never pass. Non-strict channels are
        // floored on rows produced for exactly this reason.
        let channels = vec![
            summary_channel("core", &[("orbit_determination", 50)]),
            summary_channel_split(
                "rust",
                &[
                    ("orbit_determination", 50, 50),
                    ("orbit_determination_radar", 5, 0),
                ],
            ),
        ];
        assert!(
            check(
                &channels,
                &["core"],
                &["orbit_determination=50", "rust:orbit_determination_radar=5"],
            )
            .is_empty()
        );

        // A row floor alone gates for EXISTENCE, not health. The runners emit
        // a failure row for every non-convergent or unreadable case — that is
        // deliberate, since a silent skip is what left this channel dead for
        // months — so an axis that ran and failed COMPLETELY still satisfies a
        // row floor. On a strict channel the separate passing==total assertion
        // catches it; a rust-only axis has no reference and therefore no such
        // check, so without a convergence floor the radar axis would be gated
        // for having been attempted rather than for having worked.
        let all_failed = vec![
            summary_channel("core", &[("orbit_determination", 50)]),
            summary_channel_split_conv(
                "rust",
                &[
                    ("orbit_determination", 50, 50, 50),
                    // 5 rows produced, ZERO converged: every radar fit failed.
                    ("orbit_determination_radar", 5, 0, 0),
                ],
            ),
        ];
        let failures = check(
            &all_failed,
            &["core"],
            &["orbit_determination=50", "rust:orbit_determination_radar=5"],
        );
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(
            failures[0].contains("only 0 CONVERGED"),
            "the convergence shortfall must be named, not the row count: {failures:?}"
        );

        // The scoped floor is enforced against rust ALONE — core carries no
        // radar rows by design and must not be failed for it.
        let short = vec![
            summary_channel("core", &[("orbit_determination", 50)]),
            summary_channel_split(
                "rust",
                &[
                    ("orbit_determination", 50, 50),
                    ("orbit_determination_radar", 4, 0),
                ],
            ),
        ];
        let failures = check(
            &short,
            &["core"],
            &["orbit_determination=50", "rust:orbit_determination_radar=5"],
        );
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(
            failures[0].starts_with("rust: orbit_determination_radar produced 4 rows, floor is 5"),
            "{failures:?}"
        );
    }

    #[test]
    fn strict_channel_floors_check_produced_and_compared() {
        // A strict channel that emitted the rows but paired none of them has
        // not exercised the axis — the reference never saw its work. Rows
        // produced alone is the weaker claim, and for a strict channel the
        // stronger one is available and must be made.
        let channels = vec![summary_channel_split(
            "core",
            &[("orbit_determination", 50, 0)],
        )];
        let failures = check(&channels, &["core"], &["orbit_determination=50"]);
        assert!(
            failures
                .iter()
                .any(|f| f == "core: orbit_determination compared 0 rows, floor is 50"),
            "{failures:?}"
        );
        // …and the rows-produced half stays silent: the channel did emit 50.
        assert!(
            !failures.iter().any(|f| f.contains("produced")),
            "{failures:?}"
        );
    }

    #[test]
    fn scoped_floor_on_an_absent_channel_fails() {
        // Same severity as an absent strict channel: a floor whose channel
        // vanished evaluates to nothing, which is a gate that stopped
        // checking rather than a gate that passed.
        let channels = vec![summary_channel("core", &[("orbit_determination", 50)])];
        let failures = check(&channels, &["core"], &["rust:orbit_determination_radar=5"]);
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(failures[0].starts_with("rust: ABSENT"), "{failures:?}");
        assert!(
            failures[0].contains("rust:orbit_determination_radar>=5"),
            "names the floor that could not be evaluated: {failures:?}"
        );
    }

    // ── ci-check: the declined radar rows and the floor exception ────

    /// The rc1 engine stamp as the rust runner writes it: one multi-line
    /// string, columns padded with spaces.
    const RC1_STAMP: &str = "empyrean-core 0.11.1\nvilleneuve    1.26.5+72dc426\n\
                             scott         1.19.5+f6d217a\nnolan         1.15.0";

    /// A rust channel with the radar axis carrying `rows` fits: (object,
    /// converged, engine stamp). The axis counts follow the rows.
    fn rust_radar(rows: &[(&str, bool, &str)]) -> serde_json::Value {
        let n = rows.len() as u64;
        let converged = rows.iter().filter(|r| r.1).count() as u64;
        let mut ch =
            summary_channel_split_conv("rust", &[("orbit_determination_radar", n, converged, 0)]);
        ch["by_test_type"]["orbit_determination_radar"]["fit_rows"] = rows
            .iter()
            .map(|(o, c, v)| serde_json::json!({"object": o, "converged": c, "source_version": v}))
            .collect::<Vec<_>>()
            .into();
        ch
    }

    fn radar_outcome(ch: serde_json::Value, floor: u64) -> GateOutcome {
        let spec = format!("rust:orbit_determination_radar={floor}");
        let min_rows = parse_min_rows(&strict(&[spec.as_str()])).expect("floor parses");
        ci_check_outcome(
            &[ch],
            &[],
            &min_rows,
            std::path::Path::new("results/validation_summary.json"),
        )
    }

    const FIVE: [(&str, bool, &str); 4] = [
        ("Eros", true, RC1_STAMP),
        ("Bennu", true, RC1_STAMP),
        ("Didymos", true, RC1_STAMP),
        ("Toutatis", true, RC1_STAMP),
    ];

    fn five_with(apophis: (bool, &str)) -> serde_json::Value {
        let mut rows: Vec<(&str, bool, &str)> = FIVE.to_vec();
        rows.push(("Apophis", apophis.0, apophis.1));
        rust_radar(&rows)
    }

    /// The Apophis fit unconverged on the rc1 engine is excused by name: the
    /// 4/5 floor passes, the NOTE names the fit and the engine.
    #[test]
    fn floor_exception_excuses_the_apophis_fit_on_the_rc1_engine() {
        let o = radar_outcome(five_with((false, RC1_STAMP)), 5);
        assert!(o.failures.is_empty(), "{:?}", o.failures);
        assert_eq!(o.notes.len(), 1, "{:?}", o.notes);
        assert_eq!(
            o.notes[0],
            "ci-check: rust: NOTE the Apophis / orbit_determination_radar fit did not converge \
             and is excused from the converged floor by name on the rc1 engine \
             [empyrean-core 0.11.1 villeneuve 1.26.5+72dc426 scott 1.19.5+f6d217a nolan 1.15.0]: \
             the optical+radar fit exhausts damping on the 0.11.0 engine (identical to rc.1) on every platform \
             (beads a7f5f, slpum, wka0f)"
        );
    }

    /// Any other engine fails the exception itself, converged or not.
    #[test]
    fn floor_exception_fails_on_any_other_engine_converged_or_not() {
        for converged in [false, true] {
            let o = radar_outcome(
                five_with((converged, "empyrean-core 0.12.0\nscott 1.20.0")),
                5,
            );
            assert!(
                o.failures.iter().any(|f| f.starts_with(
                    "rust: floor exception FAILED: Apophis / orbit_determination_radar is excused only on the rc1 engine"
                ) && f.contains("must be re-examined")
                    && f.contains("[empyrean-core 0.12.0 scott 1.20.0]")),
                "converged={converged}: {:?}",
                o.failures
            );
            assert!(o.notes.is_empty(), "{:?}", o.notes);
        }
        // A row with no engine stamp at all is not the rc1 engine either.
        let mut rows: Vec<(&str, bool, &str)> = FIVE.to_vec();
        rows.push(("Apophis", false, ""));
        let o = radar_outcome(rust_radar(&rows), 5);
        assert!(
            o.failures.iter().any(|f| f.contains("[no source_version]")),
            "{:?}",
            o.failures
        );
    }

    /// The fit converged on the rc1 engine (it is platform-marginal): the gate
    /// passes and says the exception went unused.
    #[test]
    fn floor_exception_notes_when_unused_on_the_rc1_engine() {
        let o = radar_outcome(five_with((true, RC1_STAMP)), 5);
        assert!(o.failures.is_empty(), "{:?}", o.failures);
        assert_eq!(o.notes.len(), 1, "{:?}", o.notes);
        assert_eq!(
            o.notes[0],
            "ci-check: rust: NOTE the floor exception for Apophis / orbit_determination_radar \
             went unused: the fit converged on the rc1 engine \
             [empyrean-core 0.11.1 villeneuve 1.26.5+72dc426 scott 1.19.5+f6d217a nolan 1.15.0]"
        );
    }

    /// The exception excuses Apophis and nothing else: a second unconverged
    /// radar object still fails the converged floor.
    #[test]
    fn floor_exception_does_not_excuse_a_second_unconverged_object() {
        let rows = [
            ("Eros", true, RC1_STAMP),
            ("Bennu", true, RC1_STAMP),
            ("Didymos", true, RC1_STAMP),
            ("Toutatis", false, RC1_STAMP),
            ("Apophis", false, RC1_STAMP),
        ];
        let o = radar_outcome(rust_radar(&rows), 5);
        assert_eq!(o.failures.len(), 1, "{:?}", o.failures);
        assert!(
            o.failures[0].contains("only 3 CONVERGED (1 excused by name), floor is 5"),
            "{:?}",
            o.failures
        );
        // Without Apophis in the summary the exception is silent and a
        // Toutatis failure fails alone.
        let o = radar_outcome(
            rust_radar(&[("Eros", true, RC1_STAMP), ("Toutatis", false, RC1_STAMP)]),
            2,
        );
        assert_eq!(o.failures.len(), 1, "{:?}", o.failures);
        assert!(o.notes.is_empty(), "{:?}", o.notes);
    }

    /// The exception only applies to the axis and channel it names: Apophis
    /// unconverged on another test type is not excused.
    #[test]
    fn floor_exception_is_scoped_to_its_channel_and_axis() {
        let mut ch = summary_channel_split_conv("rust", &[("orbit_determination", 5, 4, 0)]);
        ch["by_test_type"]["orbit_determination"]["fit_rows"] = serde_json::json!([
            {"object": "Apophis", "converged": false, "source_version": RC1_STAMP}
        ]);
        let min_rows = parse_min_rows(&strict(&["rust:orbit_determination=5"])).unwrap();
        let o = ci_check_outcome(
            &[ch],
            &[],
            &min_rows,
            std::path::Path::new("results/validation_summary.json"),
        );
        assert_eq!(o.failures.len(), 1, "{:?}", o.failures);
        assert!(
            o.failures[0].contains("only 4 CONVERGED"),
            "{:?}",
            o.failures
        );
    }

    /// A summary with no `fit_rows` on the excepted axis predates the field:
    /// it fails rather than passing as though no fit had failed.
    #[test]
    fn floor_exception_refuses_a_summary_without_fit_rows() {
        let mut ch = five_with((false, RC1_STAMP));
        ch["by_test_type"]["orbit_determination_radar"]
            .as_object_mut()
            .unwrap()
            .remove("fit_rows");
        let o = radar_outcome(ch, 5);
        assert!(
            o.failures.iter().any(|f| f.contains("carries no fit_rows")),
            "{:?}",
            o.failures
        );
    }

    /// The NOTE for the reference's declined radar rows, and the refusal of a
    /// summary that carries no count.
    #[test]
    fn declined_reference_rows_are_a_note_and_a_missing_count_fails() {
        let summary = serde_json::json!({
            "n_reference_declined": 1,
            "reference_declined_rows": [
                {"object": "Apophis", "test_type": "orbit_determination_radar"}
            ],
        });
        let o = reference_declined_outcome(&summary);
        assert!(o.failures.is_empty(), "{:?}", o.failures);
        assert_eq!(
            o.notes,
            vec![
                "ci-check: NOTE 1 reference (core) radar row(s) were declined by the reference \
                 (neither a comparable metric nor a delivery signal) and dropped from the pairing, \
                 as empyrean-core #26 does at the source; every channel's radar row reads as \
                 unreferenced [Apophis / orbit_determination_radar]"
                    .to_string()
            ]
        );
        // Nothing declined: silent.
        let none = reference_declined_outcome(&serde_json::json!({"n_reference_declined": 0}));
        assert!(none.failures.is_empty() && none.notes.is_empty());
        // An older summary has no count: it must not pass.
        let old = reference_declined_outcome(&serde_json::json!({}));
        assert_eq!(old.failures.len(), 1, "{:?}", old.failures);
        assert!(old.failures[0].contains("no n_reference_declined"));
    }

    // ── ci-check: the input-covariance gate ───────────────────────────

    /// `ci-check` fails each row `report` found without the SBDB covariance it
    /// must start from, by name, and refuses a summary that predates the gate.
    /// Mutations: drop `input_cov_outcome` from `ci_check` (nothing fails),
    /// drop the old-summary refusal (a stale summary passes), or truncate the
    /// named rows (the name assertion goes red).
    #[test]
    fn ci_check_fails_each_row_without_the_sbdb_covariance_by_name() {
        let clean = serde_json::json!({
            "n_reference_declined": 0,
            "n_input_cov_failures": 0,
            "input_cov_failures": [],
        });
        assert!(summary_level_outcome(&clean).failures.is_empty());

        let failing = serde_json::json!({
            "n_reference_declined": 0,
            "n_input_cov_failures": 2,
            "input_cov_failures": [
                "rust: Apophis / propagation / first_order_detection_on dt=365: input_cov_source is missing",
                "python: Bennu / ephemeris / auto_detection_on dt=30 / W84: input_cov_source `synthetic` is not `sbdb:<orbit_id>`"
            ],
        });
        let f = summary_level_outcome(&failing).failures;
        assert_eq!(f.len(), 2, "{f:?}");
        assert!(
            f[0].contains("Apophis") && f[0].contains("first_order_detection_on"),
            "{f:?}"
        );
        assert!(
            f[1].contains("Bennu") && f[1].contains("synthetic"),
            "{f:?}"
        );

        // More rows than are named: the count is stated.
        let many: Vec<String> = (0..40).map(|i| format!("row {i}")).collect();
        let big = serde_json::json!({
            "n_reference_declined": 0,
            "n_input_cov_failures": 40,
            "input_cov_failures": many,
        });
        let f = summary_level_outcome(&big).failures;
        assert_eq!(f.len(), 26, "25 named rows and the count: {f:?}");
        assert!(f[25].contains("40 uncertainty row(s)"), "{f:?}");

        // A summary from before the gate is refused, not read as clean.
        let old = summary_level_outcome(&serde_json::json!({"n_reference_declined": 0}));
        assert_eq!(old.failures.len(), 1);
        assert!(old.failures[0].contains("predates the input-covariance gate"));
    }

    // ── ci-check --plan: reference rows per planned object ───────────

    fn summary_with_reference(counts: &[(&str, u64)]) -> serde_json::Value {
        let by_object: serde_json::Map<String, serde_json::Value> = counts
            .iter()
            .map(|(o, n)| ((*o).to_string(), serde_json::json!(n)))
            .collect();
        serde_json::json!({
            "channels": [],
            "reference_channel": "core",
            "reference_rows_by_object": by_object,
        })
    }

    #[test]
    fn reference_coverage_passes_when_every_planned_object_has_reference_rows() {
        let summary = summary_with_reference(&[("Bennu", 730), ("Eris", 625), ("Vesta", 625)]);
        let failures = reference_coverage_failures(&summary, &strict(&["Bennu", "Eris"]));
        assert!(failures.is_empty(), "{failures:?}");
    }

    #[test]
    fn reference_coverage_fails_naming_every_planned_object_without_reference_rows() {
        // A zero count and an absent key are the same failure: the reference
        // delivered nothing for the object.
        let summary = summary_with_reference(&[("Bennu", 730), ("Eris", 0)]);
        let failures =
            reference_coverage_failures(&summary, &strict(&["Bennu", "Eris", "2024 PT5"]));
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(
            failures[0].starts_with("reference leg missing: Eris, 2024 PT5;"),
            "{failures:?}"
        );
        assert!(
            failures[0].contains("2 of 3 planned objects have no core rows"),
            "{failures:?}"
        );
    }

    #[test]
    fn reference_coverage_refuses_a_stale_summary_and_an_empty_plan() {
        // A summary written before the per-object counts existed must not
        // pass the check by having nothing to read.
        let stale = serde_json::json!({ "channels": [] });
        let failures = reference_coverage_failures(&stale, &strict(&["Bennu"]));
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(
            failures[0].contains("no reference_rows_by_object"),
            "{failures:?}"
        );
        let summary = summary_with_reference(&[("Bennu", 730)]);
        let failures = reference_coverage_failures(&summary, &[]);
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(failures[0].contains("names no objects"), "{failures:?}");
    }

    #[test]
    fn planned_objects_are_distinct_and_in_plan_order() {
        let dir = tempfile::tempdir().unwrap();
        let plan = dir.path().join("validation_plan.json");
        std::fs::write(
            &plan,
            r#"[{"object":"Eris","test_type":"propagation","dt_days":1.0},
                {"object":"1I/'Oumuamua","test_type":"ephemeris","observer":"500"},
                {"object":"Eris","test_type":"orbit_determination"}]"#,
        )
        .unwrap();
        assert_eq!(
            planned_objects(&plan).unwrap(),
            strict(&["Eris", "1I/'Oumuamua"])
        );
        let err = planned_objects(&dir.path().join("absent.json")).unwrap_err();
        assert!(err.contains("absent.json"), "{err}");
    }

    /// End to end through the renderer: the summary `report` writes carries
    /// the per-object reference counts, and the gate fails naming the object
    /// whose reference rows never arrived while the replay channel's rows for
    /// it sat unreferenced.
    #[test]
    fn report_summary_feeds_the_reference_coverage_gate() {
        let dir = tempfile::tempdir().unwrap();
        let row = |channel: &str, object: &str| {
            let mut r = ValidationResult::empty();
            r.channel = channel.into();
            r.object = object.into();
            r.test_type = "propagation".into();
            r
        };
        let results = vec![
            write_results(
                dir.path(),
                "validation_rust.json",
                &[row("rust", "Bennu"), row("rust", "Eris")],
            ),
            write_results(
                dir.path(),
                "validation_python.json",
                &[row("python", "Bennu"), row("python", "Eris")],
            ),
            write_results(dir.path(), "validation_core.json", &[row("core", "Bennu")]),
        ];
        let summary_path = dir.path().join("validation_summary.json");
        report(ReportArgs {
            results,
            output: dir.path().join("report.html"),
            summary: Some(summary_path.clone()),
            predict_agg: vec![],
            predict_run: vec![],
            sbdb_dir: None,
            archive_timestamp: None,
        })
        .expect("report");
        let summary: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&summary_path).unwrap()).unwrap();
        assert_eq!(
            summary["reference_rows_by_object"],
            serde_json::json!({ "Bennu": 1 })
        );
        let failures = reference_coverage_failures(&summary, &strict(&["Bennu", "Eris"]));
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(
            failures[0].starts_with("reference leg missing: Eris;"),
            "{failures:?}"
        );
        assert!(reference_coverage_failures(&summary, &strict(&["Bennu"])).is_empty());
    }

    // ── orbit-comparison sidecar ─────────────────────────────────────

    /// Write a one-channel results JSON and return its path.
    fn write_results(dir: &std::path::Path, name: &str, rows: &[ValidationResult]) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, serde_json::to_string(rows).unwrap()).unwrap();
        p
    }

    fn rust_od_rows() -> Vec<ValidationResult> {
        let mut od = od_row("Eros");
        od.channel = "rust".into();
        let mut prop = ValidationResult::empty();
        prop.object = "Eros".into();
        prop.channel = "rust".into();
        prop.test_type = "propagation".into();
        vec![od, prop]
    }

    #[test]
    fn report_fails_loudly_when_the_od_sidecar_is_absent() {
        // The reader used to `continue` past a missing sidecar and exit 0, so
        // §12 was empty in every published report and nothing said why. If OD
        // rows are present the sidecar existed upstream; its absence here
        // means it was never carried across the job boundary.
        let dir = tempfile::tempdir().unwrap();
        let results = write_results(dir.path(), "validation_rust.json", &rust_od_rows());
        let err = report(ReportArgs {
            results: vec![results],
            output: dir.path().join("report.html"),
            summary: None,
            predict_agg: vec![],
            predict_run: vec![],
            sbdb_dir: None,
            archive_timestamp: None,
        })
        .expect_err("absent sidecar must fail");
        let msg = err.to_string();
        assert!(msg.contains("no orbit-comparison sidecar"), "{msg}");
        // Names both candidates it looked for, so the fix is obvious.
        assert!(msg.contains("validation_rust_compare.jsonl"), "{msg}");
        assert!(msg.contains("validation_rust_od_compare.jsonl"), "{msg}");
    }

    #[test]
    fn report_accepts_an_od_run_whose_sidecar_is_staged() {
        let dir = tempfile::tempdir().unwrap();
        let results = write_results(dir.path(), "validation_rust.json", &rust_od_rows());
        // Present but empty is a warning, not a failure: `validate od` writes
        // the file unconditionally, and a fit that produced no comparison is a
        // different problem from a file that never travelled.
        std::fs::write(dir.path().join("validation_rust_od_compare.jsonl"), "").unwrap();
        report(ReportArgs {
            results: vec![results],
            output: dir.path().join("report.html"),
            summary: None,
            predict_agg: vec![],
            predict_run: vec![],
            sbdb_dir: None,
            archive_timestamp: None,
        })
        .expect("staged sidecar");
    }

    #[test]
    fn report_does_not_demand_a_sidecar_without_od_rows() {
        // A propagation/ephemeris-only run never invokes `validate od`, so
        // there is no sidecar to miss and no §12 to fill.
        let dir = tempfile::tempdir().unwrap();
        let mut prop = ValidationResult::empty();
        prop.object = "Eros".into();
        prop.channel = "rust".into();
        prop.test_type = "propagation".into();
        let results = write_results(dir.path(), "validation_rust.json", &[prop]);
        report(ReportArgs {
            results: vec![results],
            output: dir.path().join("report.html"),
            summary: None,
            predict_agg: vec![],
            predict_run: vec![],
            sbdb_dir: None,
            archive_timestamp: None,
        })
        .expect("prop-only run needs no sidecar");
    }

    #[test]
    fn merge_layup_folds_onto_od_rows_only() {
        // A propagation row for the same object must be left untouched: layup
        // is an OD-only reference, keyed by (object, orbit_determination).
        let mut rows = vec![od_row("Eros"), {
            let mut p = ValidationResult::empty();
            p.object = "Eros".into();
            p.test_type = "propagation".into();
            p
        }];

        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"[{{"object":"Eros","test_type":"orbit_determination",
                 "layup_chi2":10.5,"layup_reduced_chi2":1.05,
                 "layup_n_obs_used":512,"layup_converged":false,
                 "layup_flag":3,"layup_flag_name":"FLAG_NO_ROOT_CONVERGED",
                 "layup_flag_meaning":"none converged",
                 "layup_time_ms":42.0}}]"#
        )
        .unwrap();

        let n = merge_layup(&mut rows, f.path()).unwrap();
        assert_eq!(n, 1, "exactly the OD row should be merged");

        let od = &rows[0];
        assert_eq!(od.layup_chi2, Some(10.5));
        assert_eq!(od.layup_reduced_chi2, Some(1.05));
        assert_eq!(od.layup_n_obs_used, Some(512));
        assert_eq!(od.layup_converged, Some(false));
        assert_eq!(od.layup_flag, Some(3));
        assert_eq!(
            od.layup_flag_name.as_deref(),
            Some("FLAG_NO_ROOT_CONVERGED")
        );
        assert_eq!(od.layup_flag_meaning.as_deref(), Some("none converged"));
        assert_eq!(od.layup_time_ms, Some(42.0));

        // Propagation row for the same object stays clear.
        assert_eq!(rows[1].layup_chi2, None);
    }

    #[test]
    fn merge_layup_skips_objects_without_a_layup_record() {
        // An OD row whose object has no layup fit stays None — no silent
        // fabrication, no cross-object leakage.
        let mut rows = vec![od_row("Bennu")];
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(f, r#"[{{"object":"Eros","layup_chi2":9.0}}]"#).unwrap();
        let n = merge_layup(&mut rows, f.path()).unwrap();
        assert_eq!(n, 0);
        assert_eq!(rows[0].layup_chi2, None);
    }

    /// Every external merge folds the runner's `<prefix>_version` and
    /// `<prefix>_settings` onto the row it touches, through the same maps adam-core
    /// uses, so the Configurations appendix can state each tool's record.
    #[test]
    fn every_external_merge_records_the_tools_version_and_settings() {
        type Merge = fn(
            &mut [ValidationResult],
            &std::path::Path,
        ) -> Result<usize, Box<dyn std::error::Error>>;
        fn rows() -> Vec<ValidationResult> {
            let mut prop = ValidationResult::empty();
            prop.object = "Eros".into();
            prop.test_type = "propagation".into();
            prop.dt_days = 30.0;
            vec![prop, od_row("Eros")]
        }
        fn check(tool: &str, r: &ValidationResult) {
            assert_eq!(
                r.tool_versions.as_ref().expect(tool)[tool],
                format!("{tool} 1.2.3"),
                "{tool} version"
            );
            let s = &r.tool_settings.as_ref().expect(tool)[tool];
            assert_eq!(s["knob"], "on", "{tool} string setting");
            assert_eq!(s["n"], "3", "{tool} non-string setting as JSON text");
        }
        let cases: [(&str, &str, &str, Merge, usize); 5] = [
            (
                "findorb",
                "fo",
                r#""test_type":"orbit_determination","fo_rms_residual":0.4"#,
                merge_findorb,
                1,
            ),
            (
                "oorb",
                "oorb",
                r#""test_type":"propagation","dt_days":30.0,"oorb_vs_horizons_km":1.0"#,
                merge_oorb,
                0,
            ),
            (
                "orbfit",
                "orbfit",
                r#""test_type":"orbit_determination","orbfit_rms_arcsec":0.5"#,
                merge_orbfit,
                1,
            ),
            (
                "layup",
                "layup",
                r#""test_type":"orbit_determination","layup_chi2":1.0"#,
                merge_layup,
                1,
            ),
            (
                "grss",
                "grss",
                r#""test_type":"propagation","dt_days":30.0,"grss_time_ms":2.0"#,
                merge_grss,
                0,
            ),
        ];
        for (tool, prefix, body, merge, at) in cases {
            let mut rows = rows();
            let mut f = tempfile::NamedTempFile::new().unwrap();
            write!(
                f,
                r#"[{{"object":"Eros",{body},"{prefix}_version":"{tool} 1.2.3","{prefix}_settings":{{"knob":"on","n":3}}}}]"#
            )
            .unwrap();
            assert_eq!(
                merge(&mut rows, f.path()).unwrap(),
                1,
                "{tool} folds one row"
            );
            check(tool, &rows[at]);
            assert!(
                rows[1 - at].tool_versions.is_none(),
                "{tool}: an untouched row stays clear"
            );
        }
        for tool in ["kete", "jorbit"] {
            let mut rows = rows();
            let mut f = tempfile::NamedTempFile::new().unwrap();
            write!(
                f,
                r#"[{{"object":"Eros","test_type":"propagation","dt_days":30.0,"{tool}_time_ms":4.0,"{tool}_version":"{tool} 1.2.3","{tool}_settings":{{"knob":"on","n":3}}}}]"#
            )
            .unwrap();
            let n = merge_tool_times(
                &mut rows,
                f.path(),
                tool,
                &format!("{tool}_time_ms"),
                |r, v| r.kete_time_ms = v,
            )
            .unwrap();
            assert_eq!(n, 1, "{tool} folds one row");
            check(tool, &rows[0]);
        }
    }

    /// Every external merge folds the runner's `<prefix>_unsupported` reason into
    /// `tool_unsupported` under the tool id, through the one path that carries
    /// versions and settings, so no tool's named unsupported row collapses into a
    /// blank. Each record here carries ONLY the reason (no number, no timing): the
    /// row a tool did not run is still folded.
    #[test]
    fn every_external_merge_folds_the_tools_unsupported_reason() {
        type Merge = fn(
            &mut [ValidationResult],
            &std::path::Path,
        ) -> Result<usize, Box<dyn std::error::Error>>;
        fn rows() -> Vec<ValidationResult> {
            let mut prop = ValidationResult::empty();
            prop.object = "Vesta".into();
            prop.test_type = "propagation".into();
            prop.dt_days = 30.0;
            let mut eph = ValidationResult::empty();
            eph.object = "Vesta".into();
            eph.test_type = "ephemeris".into();
            eph.dt_days = 30.0;
            eph.observer = Some("W84".into());
            vec![prop, eph, od_row("Vesta")]
        }
        fn kete_time(r: &mut ValidationResult, v: Option<f64>) {
            r.kete_time_ms = v;
        }
        fn jorbit_time(r: &mut ValidationResult, v: Option<f64>) {
            r.jorbit_time_ms = v;
        }
        fn kete(
            rows: &mut [ValidationResult],
            p: &std::path::Path,
        ) -> Result<usize, Box<dyn std::error::Error>> {
            merge_tool_times(rows, p, "kete", "kete_time_ms", kete_time)
        }
        fn jorbit(
            rows: &mut [ValidationResult],
            p: &std::path::Path,
        ) -> Result<usize, Box<dyn std::error::Error>> {
            merge_tool_times(rows, p, "jorbit", "jorbit_time_ms", jorbit_time)
        }
        // (tool id, field prefix, the record's keys, merge, rows it lands on)
        let prop = r#""test_type":"propagation","dt_days":30.0"#;
        let eph = r#""test_type":"ephemeris","dt_days":30.0,"observer":"W84""#;
        let od = r#""test_type":"orbit_determination""#;
        type Case = (
            &'static str,
            &'static str,
            Vec<&'static str>,
            Merge,
            Vec<usize>,
        );
        let cases: Vec<Case> = vec![
            ("findorb", "fo", vec![od], merge_findorb, vec![2]),
            ("oorb", "oorb", vec![prop, eph], merge_oorb, vec![0, 1]),
            ("orbfit", "orbfit", vec![od], merge_orbfit, vec![2]),
            ("layup", "layup", vec![od], merge_layup, vec![2]),
            (
                "grss",
                "grss",
                vec![prop, eph, od],
                merge_grss,
                vec![0, 1, 2],
            ),
            (
                "adam-core",
                "adam_core",
                vec![prop, eph, od],
                merge_adam_core,
                vec![0, 1, 2],
            ),
            (
                "adam-core-rust",
                "adam_core_rust",
                vec![prop, eph, od],
                merge_adam_core_rust,
                vec![0, 1, 2],
            ),
            ("kete", "kete", vec![prop, eph, od], kete, vec![0, 1, 2]),
            ("jorbit", "jorbit", vec![prop, eph], jorbit, vec![0, 1]),
        ];
        for (tool, prefix, keys, merge, on) in cases {
            let mut rows = rows();
            let why =
                format!("self-perturber: {tool} cannot leave the object out of its own forces");
            let records: Vec<String> = keys
                .iter()
                .map(|k| format!(r#"{{"object":"Vesta",{k},"{prefix}_unsupported":"{why}"}}"#))
                .collect();
            let mut f = tempfile::NamedTempFile::new().unwrap();
            write!(f, "[{}]", records.join(",")).unwrap();
            assert_eq!(
                merge(&mut rows, f.path()).unwrap(),
                on.len(),
                "{tool} folds every reason-only record"
            );
            for (i, r) in rows.iter().enumerate() {
                if on.contains(&i) {
                    assert_eq!(r.unsupported_by(tool), Some(why.as_str()), "{tool} row {i}");
                    assert_eq!(
                        r.tool_unsupported.as_ref().unwrap().len(),
                        1,
                        "{tool}: only its own id"
                    );
                } else {
                    assert!(r.tool_unsupported.is_none(), "{tool}: row {i} untouched");
                }
            }
        }
    }

    /// ASSIST's named unsupported rows (a self-perturber: one record per arm with
    /// `assist_unsupported` and no number, as run_assist.py writes them) fold the
    /// reason onto every reference row of the object, append no standalone arm
    /// row (one without a time would count as a capped FAIL), and reach the
    /// report's Configurations appendix with the object. The object ASSIST ran
    /// keeps its numbers and its six arm rows.
    #[test]
    fn merge_assist_folds_a_self_perturbers_reason_and_appends_no_arm_row() {
        const ARMS: [&str; 6] = [
            "assist_default_variational_off",
            "assist_default_variational_on",
            "assist_layup_variational_off",
            "assist_layup_variational_on",
            "assist_asteroid_institute_variational_off",
            "assist_asteroid_institute_variational_on",
        ];
        let why = "self-perturber: ASSIST integrates the sixteen SB441-N16 perturbers of \
                   sb441-n16.bsp and has no per-body exclusion, so the object would sit on \
                   its own 1/r² singularity";
        let mut rows = Vec::new();
        for (object, population) in [("Vesta", "Self-Perturber"), ("Eros", "NEO")] {
            for channel in ["rust", "core"] {
                for arm in ["none_detection_on", "first_order_detection_on"] {
                    let mut r = ValidationResult::empty();
                    r.object = object.into();
                    r.population = population.into();
                    r.channel = channel.into();
                    r.test_type = "propagation".into();
                    r.dt_days = 30.0;
                    r.propagation_uncertainty = Some(arm.into());
                    r.emp_pos_au = Some([1.0, 0.0, 0.0]);
                    rows.push(r);
                }
            }
        }
        let mut records = Vec::new();
        for arm in ARMS {
            let variational = arm.ends_with("_on");
            records.push(serde_json::json!({
                "object": "Vesta", "population": "Self-Perturber", "dt_days": 30.0,
                "test_type": "assist", "propagation_uncertainty": arm,
                "variational": variational, "assist_unsupported": why,
                "assist_version": "1.2.3",
            }));
            records.push(serde_json::json!({
                "object": "Eros", "population": "NEO", "dt_days": 30.0,
                "test_type": "assist", "propagation_uncertainty": arm,
                "variational": variational, "assist_vs_horizons_km": 0.001,
                "assist_time_ms": 2.0, "assist_pos_au": [1.0, 0.0, 0.0],
                "assist_version": "1.2.3",
            }));
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("validation_assist.json");
        std::fs::write(&path, serde_json::to_string(&records).unwrap()).unwrap();

        assert_eq!(
            merge_assist(&mut rows, &path).unwrap().0,
            8,
            "four reference rows per object"
        );
        for r in rows.iter().filter(|r| r.channel != "assist") {
            if r.object == "Vesta" {
                assert_eq!(r.unsupported_by("assist"), Some(why), "{}", r.channel);
                assert!(r.assist_time_ms.is_none() && r.emp_vs_assist_km.is_none());
            } else {
                assert!(r.tool_unsupported.is_none());
                assert_eq!(r.assist_time_ms, Some(2.0));
            }
        }
        let arm_rows: Vec<&ValidationResult> =
            rows.iter().filter(|r| r.channel == "assist").collect();
        assert_eq!(arm_rows.len(), 6, "the six arms of Eros only");
        assert!(arm_rows.iter().all(|r| r.object == "Eros"));

        let results = write_results(dir.path(), "validation_core_merged.json", &rows);
        let out = dir.path().join("report.html");
        report(ReportArgs {
            results: vec![results],
            output: out.clone(),
            summary: None,
            predict_agg: vec![],
            predict_run: vec![],
            sbdb_dir: None,
            archive_timestamp: None,
        })
        .unwrap();
        let html = std::fs::read_to_string(&out).unwrap();
        let cfg = &html[html.find("id=\"s05c\"").expect("Configurations section")..];
        let block = cfg
            .split("<div class=\"cfg-unsupported\" data-tool=\"assist\">")
            .nth(1)
            .expect("ASSIST's unsupported rows in Configurations");
        let block = block.split("</table>").next().unwrap();
        assert!(
            block.contains(why) && block.contains("Vesta") && !block.contains("Eros"),
            "the reason with its object"
        );
    }

    /// The Rust-API channel folds into its own fields and its own tool id, and
    /// leaves the Python package's untouched (and the reverse): the two channels
    /// of one release sit side by side on the same reference row.
    #[test]
    fn merge_adam_core_rust_folds_into_its_own_fields_beside_the_python_channel() {
        let mut prop = ValidationResult::empty();
        prop.object = "Eros".into();
        prop.test_type = "propagation".into();
        prop.dt_days = 30.0;
        let mut eph = ValidationResult::empty();
        eph.object = "Eros".into();
        eph.test_type = "ephemeris".into();
        eph.dt_days = 30.0;
        eph.observer = Some("W84".into());
        let mut rows = vec![prop, eph, od_row("Eros")];
        let mut py = tempfile::NamedTempFile::new().unwrap();
        write!(
            py,
            r#"[{{"object":"Eros","test_type":"propagation","dt_days":30.0,
                "adam_core_vs_horizons_km":0.25,"adam_core_version":"0.8.0",
                "adam_core_settings":{{"obscodes_source":"mpc-obscodes 2026.11.7"}}}}]"#
        )
        .unwrap();
        let mut rs = tempfile::NamedTempFile::new().unwrap();
        write!(
            rs,
            r#"[{{"object":"Eros","test_type":"propagation","dt_days":30.0,
                "adam_core_rust_vs_horizons_km":0.26,"adam_core_rust_time_ms":2.0,
                "adam_core_rust_version":"0.8.0",
                "adam_core_rust_settings":{{"obscodes":"mpc-obscodes 2026.4.23"}}}},
              {{"object":"Eros","test_type":"ephemeris","dt_days":30.0,"observer":"W84",
                "adam_core_rust_d_rho_km":-0.07}},
              {{"object":"Eros","test_type":"orbit_determination",
                "adam_core_rust_converged":true,"adam_core_rust_reduced_chi2":0.4,
                "adam_core_rust_n_obs_used":100,"adam_core_rust_n_obs_rejected":2,
                "adam_core_rust_sigma_source":{{"reported":3,"filled":97}},
                "adam_core_converged":false}}]"#
        )
        .unwrap();
        assert_eq!(merge_adam_core(&mut rows, py.path()).unwrap(), 1);
        assert_eq!(merge_adam_core_rust(&mut rows, rs.path()).unwrap(), 3);
        assert_eq!(rows[0].adam_core_vs_horizons_km, Some(0.25));
        assert_eq!(rows[0].adam_core_rust_vs_horizons_km, Some(0.26));
        assert_eq!(rows[1].adam_core_rust_d_rho_km, Some(-0.07));
        assert_eq!(rows[1].adam_core_d_rho_km, None);
        assert_eq!(rows[2].adam_core_rust_converged, Some(true));
        assert_eq!(rows[2].adam_core_rust_n_obs_rejected, Some(2));
        assert_eq!(
            rows[2].adam_core_converged, None,
            "a Python-prefixed field in the Rust file is not read"
        );
        assert_eq!(
            rows[2].adam_core_rust_sigma_source.as_ref().unwrap()["filled"],
            97
        );
        let settings = rows[0].tool_settings.as_ref().unwrap();
        assert_eq!(
            settings["adam-core"]["obscodes_source"],
            "mpc-obscodes 2026.11.7"
        );
        assert_eq!(
            settings["adam-core-rust"]["obscodes"],
            "mpc-obscodes 2026.4.23"
        );
        assert_eq!(
            rows[0].tool_versions.as_ref().unwrap()["adam-core-rust"],
            "0.8.0"
        );
    }

    #[test]
    fn merge_adam_core_routes_by_test_type_and_carries_reasons_and_settings() {
        let mut prop = ValidationResult::empty();
        prop.object = "Eros".into();
        prop.test_type = "propagation".into();
        prop.dt_days = 30.0;
        let mut eph = ValidationResult::empty();
        eph.object = "Eros".into();
        eph.test_type = "ephemeris".into();
        eph.dt_days = 30.0;
        eph.observer = Some("W84".into());
        let mut rows = vec![prop, eph, od_row("Eros"), od_row("Vesta"), od_row("Bennu")];
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"[
              {{"object":"Eros","test_type":"propagation","dt_days":30.0,
                "adam_core_vs_horizons_km":0.27,"adam_core_time_ms":3.0,
                "adam_core_version":"0.8.0",
                "adam_core_settings":{{"epsilon":"1e-06","planets_kernel":"de440.bsp (sha256 a4ce)"}}}},
              {{"object":"Eros","test_type":"ephemeris","dt_days":30.0,"observer":"W84",
                "adam_core_separation_arcsec":0.0002,"adam_core_d_rho_km":-0.1}},
              {{"object":"Eros","test_type":"orbit_determination",
                "adam_core_chi2":10.5,"adam_core_reduced_chi2":0.9,"adam_core_n_obs_used":512,
                "adam_core_n_obs_rejected":3,"adam_core_converged":true,
                "adam_core_sigma_source":{{"reported":10,"filled":2,
                  "filled_by_level":{{"station":1,"catalog":1}}}},
                "adam_core_version":"0.8.0","adam_core_settings":{{"profile":"CORE_OD_V1"}}}},
              {{"object":"Vesta","test_type":"orbit_determination","adam_core_converged":false,
                "adam_core_unsupported":"self-perturber: adam-assist 0.7.0 offers no planets-only force model"}}
            ]"#
        )
        .unwrap();
        let n = merge_adam_core(&mut rows, f.path()).unwrap();
        assert_eq!(n, 4, "prop + eph + two OD rows fold; Bennu has no record");
        assert_eq!(rows[0].adam_core_vs_horizons_km, Some(0.27));
        assert_eq!(
            rows[0].adam_core_separation_arcsec, None,
            "prop row takes no eph field"
        );
        assert_eq!(rows[1].adam_core_separation_arcsec, Some(0.0002));
        assert_eq!(rows[1].adam_core_d_rho_km, Some(-0.1));
        assert_eq!(rows[2].adam_core_reduced_chi2, Some(0.9));
        assert_eq!(rows[2].adam_core_n_obs_rejected, Some(3));
        assert_eq!(rows[2].adam_core_converged, Some(true));
        let ss = rows[2].adam_core_sigma_source.as_ref().unwrap();
        assert_eq!(ss["reported"], serde_json::json!(10));
        // The unsupported reason survives with the tool's own words.
        assert_eq!(rows[3].adam_core_converged, Some(false));
        assert!(
            rows[3]
                .unsupported_by("adam-core")
                .unwrap()
                .contains("planets-only")
        );
        // Versions and settings ride along, exactly as recorded.
        assert_eq!(
            rows[0].tool_versions.as_ref().unwrap()["adam-core"],
            "0.8.0"
        );
        assert_eq!(
            rows[0].tool_settings.as_ref().unwrap()["adam-core"]["epsilon"],
            "1e-06"
        );
        // An object with no adam-core record stays untouched.
        assert_eq!(rows[4].adam_core_reduced_chi2, None);
        assert!(rows[4].tool_versions.is_none() && rows[4].tool_settings.is_none());
    }

    #[test]
    fn merge_adam_core_rows_round_trip_through_the_schema() {
        let mut r = od_row("Eros");
        r.adam_core_reduced_chi2 = Some(0.9);
        r.tool_versions = Some([("adam-core".to_string(), "0.8.0".to_string())].into());
        let s = serde_json::to_string(&r).unwrap();
        assert!(s.contains("adam_core_reduced_chi2") && s.contains("tool_versions"));
        let back: ValidationResult = serde_json::from_str(&s).unwrap();
        assert_eq!(back, r);
        // None fields stay out of the JSON (the schema omits them).
        assert!(
            !serde_json::to_string(&od_row("Bennu"))
                .unwrap()
                .contains("adam-core")
        );
    }

    #[test]
    fn merge_grss_folds_every_axis_onto_the_right_rows() {
        // GRSS is the only external reference covering all three axes, so the
        // merge has to route by test type: propagation → position diffs,
        // ephemeris → sky-plane offsets, OD → fit quality. A field landing on
        // the wrong axis would read as a comparison that was never made.
        let mut rows = vec![
            {
                let mut p = ValidationResult::empty();
                p.object = "Eros".into();
                p.test_type = "propagation".into();
                p.dt_days = 365.0;
                p.emp_pos_au = Some([1.0, 2.0, 3.0]);
                p
            },
            {
                let mut e = ValidationResult::empty();
                e.object = "Eros".into();
                e.test_type = "ephemeris".into();
                e.dt_days = 365.0;
                e.observer = Some("500".into());
                e
            },
            od_row("Eros"),
        ];

        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"[{{"object":"Eros","test_type":"propagation","dt_days":365.0,
                  "grss_vs_horizons_km":12.5,"grss_pos_au":[1.0,2.0,3.000001],
                  "grss_time_ms":9.5}},
                {{"object":"Eros","test_type":"ephemeris","dt_days":365.0,
                  "observer":"500","grss_separation_arcsec":0.004,
                  "grss_d_ra_arcsec":-0.003,"grss_d_dec_arcsec":0.002,
                  "grss_d_rho_km":5.5,"grss_time_ms":11.0}},
                {{"object":"Eros","test_type":"orbit_determination",
                  "grss_rms_arcsec":0.52,"grss_chi2":100.0,
                  "grss_reduced_chi2":0.11,"grss_converged":true,
                  "grss_n_obs_used":13081,"grss_n_obs_rejected":63,
                  "grss_n_obs_unsupported":6,"grss_sigma_pos_km":14.9,
                  "grss_time_ms":6081.0}}]"#
        )
        .unwrap();

        let n = merge_grss(&mut rows, f.path()).unwrap();
        assert_eq!(n, 3, "one row per axis should merge");

        let (prop, eph, od) = (&rows[0], &rows[1], &rows[2]);
        assert_eq!(prop.grss_vs_horizons_km, Some(12.5));
        assert_eq!(prop.grss_time_ms, Some(9.5));
        // |empyrean − GRSS| computed from the raw vectors, not copied.
        let d = prop.emp_vs_grss_km.expect("emp_vs_grss_km");
        assert!(
            (d - 1e-6 * empyrean_validation::compare::AU_KM).abs() < 1e-6,
            "emp_vs_grss_km was {d}"
        );
        // Propagation rows carry no OD or sky-plane fields.
        assert_eq!(prop.grss_rms_arcsec, None);
        assert_eq!(prop.grss_separation_arcsec, None);

        assert_eq!(eph.grss_separation_arcsec, Some(0.004));
        assert_eq!(eph.grss_d_ra_arcsec, Some(-0.003));
        assert_eq!(eph.grss_d_dec_arcsec, Some(0.002));
        assert_eq!(eph.grss_d_rho_km, Some(5.5));
        assert_eq!(eph.grss_vs_horizons_km, None);

        assert_eq!(od.grss_rms_arcsec, Some(0.52));
        assert_eq!(od.grss_reduced_chi2, Some(0.11));
        assert_eq!(od.grss_converged, Some(true));
        assert_eq!(od.grss_n_obs_used, Some(13081));
        assert_eq!(od.grss_n_obs_rejected, Some(63));
        assert_eq!(od.grss_n_obs_unsupported, Some(6));
        assert_eq!(od.grss_sigma_pos_km, Some(14.9));
        assert_eq!(od.grss_vs_horizons_km, None);
    }

    #[test]
    fn merge_grss_radar_pass_lands_on_the_radar_od_row_only() {
        // The optical and radar-augmented fits are two different fits of the
        // same object, so they must not overwrite each other: keyed by
        // (object, test_type) exactly like merge_findorb.
        let mut rows = vec![od_row("Apophis"), {
            let mut r = od_row("Apophis");
            r.test_type = "orbit_determination_radar".into();
            r
        }];
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"[{{"object":"Apophis","test_type":"orbit_determination_radar",
                  "grss_rms_arcsec":0.44,"grss_rms_delay_us":0.669,
                  "grss_rms_doppler_hz":0.067,"grss_n_delay_used":20,
                  "grss_n_doppler_used":30,"grss_sigma_pos_km":1.27}}]"#
        )
        .unwrap();
        let n = merge_grss(&mut rows, f.path()).unwrap();
        assert_eq!(n, 1, "only the radar OD row accepts the radar fit");
        assert_eq!(rows[1].grss_rms_delay_us, Some(0.669));
        assert_eq!(rows[1].grss_n_delay_used, Some(20));
        assert_eq!(rows[1].grss_n_doppler_used, Some(30));
        // The optical OD row is untouched — a radar residual on the optical
        // row would claim a radar fit that never happened.
        assert_eq!(rows[0].grss_rms_arcsec, None);
        assert_eq!(rows[0].grss_rms_delay_us, None);
    }

    #[test]
    fn merge_grss_carries_the_model_note_on_every_axis() {
        // `grss_model_note` is not a failure — the row has real numbers — but it
        // says the comparison is not like-for-like (GRSS has no non-grav DT
        // term). It must reach propagation, ephemeris AND OD rows: the caveat
        // is a property of the force model, not of one kind of measurement, and
        // a propagation offset four orders of magnitude out with no note
        // attached reads as an unexplained numerical outlier.
        let note = "plan carries a Marsden non-grav time delay DT=+45.689 d; \
                    GRSS's NongravParameters has no DT term";
        let mut rows = vec![
            {
                let mut p = ValidationResult::empty();
                p.object = "67P".into();
                p.test_type = "propagation".into();
                p.dt_days = 5475.0;
                p
            },
            {
                let mut e = ValidationResult::empty();
                e.object = "67P".into();
                e.test_type = "ephemeris".into();
                e.dt_days = 5475.0;
                e.observer = Some("500".into());
                e
            },
            od_row("67P"),
        ];
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"[{{"object":"67P","test_type":"propagation","dt_days":5475.0,
                  "grss_vs_horizons_km":1377.1,"grss_model_note":"{note}"}},
                {{"object":"67P","test_type":"ephemeris","dt_days":5475.0,
                  "observer":"500","grss_separation_arcsec":1.5,
                  "grss_model_note":"{note}"}},
                {{"object":"67P","test_type":"orbit_determination",
                  "grss_rms_arcsec":7.054,"grss_converged":false,
                  "grss_model_note":"{note}"}}]"#
        )
        .unwrap();
        let n = merge_grss(&mut rows, f.path()).unwrap();
        assert_eq!(n, 3);
        for (i, r) in rows.iter().enumerate() {
            assert!(
                r.grss_model_note
                    .as_deref()
                    .is_some_and(|s| s.contains("no DT term")),
                "row {i} ({}) lost the model note",
                r.test_type
            );
            // The note is NOT an error: the row's number stands.
            assert_eq!(r.grss_error, None, "row {i} invented a failure");
        }
        assert_eq!(rows[0].grss_vs_horizons_km, Some(1377.1));
        assert_eq!(rows[2].grss_rms_arcsec, Some(7.054));
    }

    #[test]
    fn merge_grss_carries_the_failure_reason_not_a_blank() {
        // A GRSS fit that ran and did not converge must stay visible: the
        // numeric fields are absent but `grss_error` says why, the same
        // contract `orbfit_error` has. A blank row would be
        // indistinguishable from "GRSS was never asked".
        let mut rows = vec![od_row("Bennu")];
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"[{{"object":"Bennu","test_type":"orbit_determination",
                  "grss_error":"GRSS LSQ did not converge in 10 iteration(s)",
                  "grss_time_ms":1930.0}}]"#
        )
        .unwrap();
        let n = merge_grss(&mut rows, f.path()).unwrap();
        assert_eq!(n, 1);
        assert!(
            rows[0]
                .grss_error
                .as_deref()
                .unwrap()
                .contains("did not converge")
        );
        assert_eq!(rows[0].grss_rms_arcsec, None);
        assert_eq!(rows[0].grss_time_ms, Some(1930.0));
    }

    #[test]
    fn merge_grss_skips_objects_and_axes_it_has_no_record_for() {
        // No cross-object leakage and no cross-dt leakage: a GRSS row for
        // Eros at dt=365 must not fold onto Bennu, nor onto Eros at dt=90.
        let mut rows = vec![od_row("Bennu"), {
            let mut p = ValidationResult::empty();
            p.object = "Eros".into();
            p.test_type = "propagation".into();
            p.dt_days = 90.0;
            p
        }];
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"[{{"object":"Eros","test_type":"propagation","dt_days":365.0,
                  "grss_vs_horizons_km":12.5}}]"#
        )
        .unwrap();
        let n = merge_grss(&mut rows, f.path()).unwrap();
        assert_eq!(n, 0);
        assert_eq!(rows[0].grss_rms_arcsec, None);
        assert_eq!(rows[1].grss_vs_horizons_km, None);
    }

    #[test]
    fn merge_findorb_ephem_folds_sky_plane_offsets() {
        // An ephemeris entry folds signed RA/Dec offsets vs the row's own
        // Horizons reference; a propagation entry with no matching row is
        // ignored (and must NOT force an engine context in CI).
        let mut r = ValidationResult::empty();
        r.object = "Apophis".into();
        r.test_type = "ephemeris".into();
        r.dt_days = 30.0;
        r.observer = Some("W84".into());
        r.ref_ra_rad = Some(100.0_f64.to_radians());
        r.ref_dec_rad = Some(10.0_f64.to_radians());
        r.ref_rho_au = Some(1.5);
        let mut rows = vec![r];

        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"[{{"object":"Apophis","test_type":"ephemeris","dt_days":30.0,
                 "observer":"W84","fo_ra_deg":100.001,"fo_dec_deg":10.0005,
                 "fo_delta_au":1.5001}},
                {{"object":"Nonexistent","test_type":"propagation","dt_days":0.0,
                 "fo_geo_pos_au":[1.0,2.0,3.0],"fo_geo_vel_au_d":[0,0,0]}}]"#
        )
        .unwrap();
        let (np, ne) = merge_findorb_ephem(&mut rows, f.path()).unwrap();
        assert_eq!((np, ne), (0, 1));

        let r = &rows[0];
        // dRA·cosδ = 0.001° · cos(10.0005°) · 3600 ≈ 3.545″
        let d_ra = r.findorb_d_ra_arcsec.unwrap();
        assert!((d_ra - 0.001 * 10.0005_f64.to_radians().cos() * 3600.0).abs() < 1e-6);
        let d_dec = r.findorb_d_dec_arcsec.unwrap();
        assert!((d_dec - 0.0005 * 3600.0).abs() < 1e-6);
        let sep = r.findorb_separation_arcsec.unwrap();
        assert!((sep - (d_ra * d_ra + d_dec * d_dec).sqrt()).abs() < 1e-4);
        let d_rho = r.findorb_d_rho_km.unwrap();
        assert!((d_rho - 0.0001 * empyrean_validation::compare::AU_KM).abs() < 1e-3);
    }

    /// Write a mock SBDB cache file under `dir/{query}.json` for `merge_jpl`.
    fn write_sbdb(dir: &std::path::Path, query: &str, orbit_json: &str) {
        write_sbdb_file(dir, &cache_file_name(query), orbit_json);
    }

    /// Write an SBDB snapshot file under a literal file name, so a test pins
    /// the name the snapshot uses instead of re-deriving it.
    fn write_sbdb_file(dir: &std::path::Path, file_name: &str, orbit_json: &str) {
        std::fs::write(
            dir.join(file_name),
            format!(r#"{{"response":{{"orbit":{orbit_json}}}}}"#),
        )
        .unwrap();
    }

    #[test]
    fn merge_jpl_resolves_a_comet_query_to_the_snapshot_file_name() {
        // The snapshot holds C/2023 A3's SBDB response as C_2023_A3.json (the
        // engine's disk-cache name). Replacing only spaces looked for
        // C/2023_A3.json and failed the full-catalog merge on a file the
        // snapshot carries.
        let dir = tempfile::tempdir().unwrap();
        write_sbdb_file(
            dir.path(),
            "C_2023_A3.json",
            r#"{"rms":".5","n_obs_used":402}"#,
        );
        let mut rows = vec![od_row("C/2023 A3")];
        let n = merge_jpl(&mut rows, dir.path()).unwrap();
        assert_eq!(n, 1);
        assert_eq!(rows[0].ref_od_n_obs_used, Some(402));
    }

    #[test]
    fn merge_jpl_folds_sbdb_fit_quality_onto_od_rows() {
        // SBDB reports several fields as JSON strings (rms, data_arc,
        // condition_code); the merge must parse them, and reduced_chi2 = rms².
        let dir = tempfile::tempdir().unwrap();
        write_sbdb(
            dir.path(),
            "Apophis",
            r#"{"rms":".28","n_obs_used":7370,"n_del_obs_used":20,
                "n_dop_obs_used":30,"data_arc":"6599","condition_code":"0",
                "soln_date":"2024-01-01 00:00:00","pe_used":"DE441","sb_used":"SB441-N16"}"#,
        );
        let mut rows = vec![od_row("Apophis"), {
            let mut p = ValidationResult::empty();
            p.object = "Apophis".into();
            p.test_type = "propagation".into();
            p
        }];
        let n = merge_jpl(&mut rows, dir.path()).unwrap();
        assert_eq!(n, 1, "only the OD row is merged");

        let od = &rows[0];
        assert_eq!(od.ref_od_rms_normalized, Some(0.28));
        assert_eq!(od.ref_od_reduced_chi2, Some(0.28 * 0.28)); // rms²
        assert_eq!(od.ref_od_n_obs_used, Some(7370));
        assert_eq!(od.ref_od_n_del_obs_used, Some(20));
        assert_eq!(od.ref_od_n_dop_obs_used, Some(30));
        assert_eq!(od.ref_od_data_arc_days, Some(6599));
        assert_eq!(od.ref_od_condition_code, Some(0));
        assert_eq!(od.ref_od_pe_used.as_deref(), Some("DE441"));
        // Propagation row for the same object stays clear.
        assert_eq!(rows[1].ref_od_n_obs_used, None);
    }

    #[test]
    fn merge_jpl_handles_space_in_query() {
        // "2020 AV2" resolves to cache file "2020_AV2.json".
        let dir = tempfile::tempdir().unwrap();
        write_sbdb(dir.path(), "2020 AV2", r#"{"rms":".5","n_obs_used":402}"#);
        let mut rows = vec![od_row("2020 AV2")];
        let n = merge_jpl(&mut rows, dir.path()).unwrap();
        assert_eq!(n, 1);
        assert_eq!(rows[0].ref_od_n_obs_used, Some(402));
        assert_eq!(rows[0].ref_od_reduced_chi2, Some(0.25));
    }

    #[test]
    fn merge_jpl_errors_when_the_sbdb_snapshot_file_is_missing() {
        // The inputs are sealed: an OD object whose SBDB file is absent from
        // the snapshot is a gap in the pinned inputs, not a silently dropped
        // reference. The merge fails, naming the key and the directory.
        let dir = tempfile::tempdir().unwrap();
        write_sbdb(dir.path(), "2020 AV2", r#"{"rms":".5","n_obs_used":402}"#);
        let mut rows = vec![od_row("2020 AV2"), od_row("Bennu")];
        let err = merge_jpl(&mut rows, dir.path()).unwrap_err().to_string();
        assert!(err.contains("SBDB"), "names the product: {err}");
        assert!(
            err.contains("sealed"),
            "states the inputs are sealed: {err}"
        );
        // The key is the catalog's sbdb_query for Bennu, not its display name.
        let bennu_query = all_objects()
            .into_iter()
            .find(|o| o.name == "Bennu")
            .unwrap()
            .sbdb_query;
        assert!(err.contains(bennu_query), "names the lookup key: {err}");
    }

    #[test]
    fn merge_jpl_skips_an_object_whose_sbdb_record_has_no_orbit() {
        // SBDB legitimately has no published orbit for short-arc impactors;
        // the file is present but carries `orbit: null`. That is a real
        // absence of a comparison, not a snapshot miss: skip it, do not error
        // and do not fabricate a reference.
        let dir = tempfile::tempdir().unwrap();
        write_sbdb(dir.path(), "2020 AV2", r#"{"rms":".5","n_obs_used":402}"#);
        write_sbdb(dir.path(), "Bennu", "null");
        let mut rows = vec![od_row("2020 AV2"), od_row("Bennu")];
        let n = merge_jpl(&mut rows, dir.path()).unwrap();
        assert_eq!(n, 1, "only the object with a published orbit is merged");
        assert_eq!(rows[0].ref_od_n_obs_used, Some(402));
        assert_eq!(rows[1].ref_od_n_obs_used, None); // Bennu: no orbit, skipped
    }

    // ── Per-object CI fan-out: slugs and selection ──────────────────

    #[test]
    fn slug_survives_the_characters_real_object_names_carry() {
        // Spaces, slashes and apostrophes all appear in the live catalog and
        // none of them survives a shell word, an artifact name or a path
        // component intact.
        assert_eq!(object_slug("2024 YR4"), "2024_YR4");
        assert_eq!(object_slug("46P/Wirtanen"), "46P_Wirtanen");
        assert_eq!(object_slug("1I/'Oumuamua"), "1I__Oumuamua");
        assert_eq!(object_slug("103P/Hartley 2"), "103P_Hartley_2");
        // Already-safe characters pass through untouched.
        assert_eq!(object_slug("Apophis"), "Apophis");
        assert_eq!(object_slug("a.b-c_d"), "a.b-c_d");
    }

    #[test]
    fn every_catalog_slug_is_unique() {
        // This is the invariant the CI fan-out rests on: each object gets one
        // matrix leg, one shard directory and one artifact name, all keyed by
        // slug. A collision would make two objects share a shard directory so
        // the second silently overwrites the first — and the report would show
        // a full catalog while one object was never actually run.
        let mut seen: std::collections::HashMap<String, &str> = std::collections::HashMap::new();
        for o in all_objects() {
            let slug = object_slug(o.name);
            assert!(
                !slug.is_empty(),
                "object {:?} slugified to the empty string",
                o.name
            );
            if let Some(prev) = seen.insert(slug.clone(), o.name) {
                panic!(
                    "slug collision: {:?} and {:?} both give {slug:?}",
                    prev, o.name
                );
            }
        }
        assert_eq!(seen.len(), all_objects().len());
    }

    #[test]
    fn unmatched_only_name_is_an_error_not_a_narrower_run() {
        // A misspelled object in --only used to silently shrink the run: the
        // matrix would simply not cover it, and nothing downstream could tell
        // "not requested" from "requested and lost".
        let err = select_objects(&[], &["Apophis".into(), "Aphophis".into()])
            .expect_err("a name absent from the catalog must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains("Aphophis"),
            "error must name the offender: {msg}"
        );
    }

    #[test]
    fn selection_is_case_insensitive_and_order_independent() {
        let a = select_objects(&[], &["apophis".into(), "BENNU".into()]).unwrap();
        let b = select_objects(&[], &["Bennu".into(), "Apophis".into()]).unwrap();
        assert_eq!(a.len(), 2);
        let names_a: std::collections::HashSet<&str> = a.iter().map(|o| o.name).collect();
        let names_b: std::collections::HashSet<&str> = b.iter().map(|o| o.name).collect();
        assert_eq!(names_a, names_b);
    }

    #[test]
    fn empty_selection_covers_the_whole_catalog() {
        // The CI default is an empty OBJECTS, and it must mean "everything" —
        // an empty filter that quietly resolved to an empty set would fan out
        // zero legs and produce an empty-but-green run.
        assert_eq!(select_objects(&[], &[]).unwrap().len(), all_objects().len());
    }

    // ── per-comparator isolation (merge-external) ──────────────────────────

    /// Every merge flag that takes a per-row JSON file, with a well-formed file
    /// for it. A malformed or empty file on any ONE of them must fail that
    /// comparator only.
    const FILE_COMPARATOR_FLAGS: [&str; 12] = [
        "core-stm",
        "core-fd-stm",
        "assist",
        "findorb",
        "findorb-radar",
        "oorb",
        "orbfit",
        "layup",
        "kete",
        "jorbit",
        "grss",
        "grss-radar",
    ];

    fn merge_args(dir: &std::path::Path, flags: &[(&str, &std::path::Path)]) -> MergeExternalArgs {
        let base = write_results(dir, "base.json", &[od_row("Eros")]);
        let mut argv: Vec<String> = vec![
            "merge-external".into(),
            "-i".into(),
            base.display().to_string(),
            "-o".into(),
            dir.join("merged.json").display().to_string(),
        ];
        for (flag, path) in flags {
            argv.push(format!("--{flag}"));
            argv.push(path.display().to_string());
        }
        MergeExternalArgs::parse_from(argv)
    }

    fn good_layup(dir: &std::path::Path) -> PathBuf {
        let p = dir.join("good-layup.json");
        std::fs::write(
            &p,
            r#"[{"object":"Eros","test_type":"orbit_determination","layup_chi2":10.5}]"#,
        )
        .unwrap();
        p
    }

    fn outcome<'a>(outcomes: &'a [ComparatorOutcome], tool: &str) -> &'a ComparatorOutcome {
        outcomes
            .iter()
            .find(|o| o.tool == tool)
            .unwrap_or_else(|| panic!("no outcome for {tool}: {outcomes:?}"))
    }

    #[test]
    fn a_bad_file_fails_only_its_own_comparator_for_every_comparator_class() {
        // One malformed and one empty file per comparator flag, each alongside a
        // good layup file: the merge must still succeed, still fold layup, name
        // the bad tool with its parse error, and leave every other row alone.
        for flag in FILE_COMPARATOR_FLAGS {
            for (kind, body, reason_has) in [
                ("malformed", r#"[{"object":"Eros","test_ty"#, "parse"),
                ("empty", "", "file is empty"),
            ] {
                let dir = tempfile::tempdir().unwrap();
                let bad = dir.path().join(format!("{flag}.json"));
                std::fs::write(&bad, body).unwrap();
                let layup = good_layup(dir.path());
                let kete = dir.path().join("good-kete.json");
                std::fs::write(
                    &kete,
                    r#"[{"object":"Eros","test_type":"orbit_determination","kete_time_ms":3.0}]"#,
                )
                .unwrap();
                // The layup comparator itself is the bad one in one case; a good
                // kete file then proves the rest of the merge went on.
                let (flags, good_name): (Vec<(&str, &std::path::Path)>, &str) = if flag == "layup" {
                    (
                        vec![("layup", bad.as_path()), ("kete", kete.as_path())],
                        "kete",
                    )
                } else {
                    (
                        vec![("layup", layup.as_path()), (flag, bad.as_path())],
                        "layup",
                    )
                };
                let bad_path = bad.clone();
                let args = merge_args(dir.path(), &flags);
                merge_external(args).unwrap_or_else(|e| {
                    panic!("--{flag} {kind} file aborted the whole merge: {e}")
                });

                let outcomes = comparators::read_sidecar(&dir.path().join("merged.json"))
                    .unwrap()
                    .expect("sidecar written");
                let o = outcome(&outcomes, flag);
                assert!(o.is_failed(), "--{flag} {kind}: {o:?}");
                let reason = o.reason.as_deref().unwrap();
                assert!(reason.contains(reason_has), "--{flag} {kind}: {reason}");
                assert!(
                    reason.contains(&bad_path.display().to_string()),
                    "the reason must name the file: {reason}"
                );
                assert!(!outcome(&outcomes, good_name).is_failed());

                let merged: Vec<ValidationResult> = serde_json::from_str(
                    &std::fs::read_to_string(dir.path().join("merged.json")).unwrap(),
                )
                .unwrap();
                if good_name == "layup" {
                    assert_eq!(merged[0].layup_chi2, Some(10.5), "--{flag}");
                } else {
                    assert_eq!(merged[0].kete_time_ms, Some(3.0), "--{flag}");
                    assert_eq!(merged[0].layup_chi2, None, "failed layup left no trace");
                }
            }
        }
    }

    #[test]
    fn a_failed_comparator_that_changed_rows_first_leaves_nothing_behind() {
        let mut rows = vec![od_row("Eros")];
        let before = rows.clone();
        let mut outcomes = Vec::new();
        isolated_merge("layup", &mut rows, &mut outcomes, |rows| {
            rows[0].layup_chi2 = Some(1.0);
            rows.push(od_row("Bennu"));
            Err("died halfway".into())
        });
        assert_eq!(rows, before, "the half-applied fold must be undone");
        assert_eq!(outcomes.len(), 1);
        assert!(outcomes[0].is_failed());
        assert_eq!(outcomes[0].failure_line().unwrap(), "failed: died halfway");
    }

    #[test]
    fn an_absent_comparator_is_recorded_and_named() {
        let dir = tempfile::tempdir().unwrap();
        let absent = dir.path().join("absent.txt");
        std::fs::write(&absent, "orbfit=leg did not deliver\n\n").unwrap();
        let mut args = merge_args(dir.path(), &[]);
        args.comparator_absent_file = Some(absent);
        merge_external(args).unwrap();
        let outcomes = comparators::read_sidecar(&dir.path().join("merged.json"))
            .unwrap()
            .unwrap();
        assert_eq!(
            outcome(&outcomes, "orbfit").failure_line().unwrap(),
            "failed: leg did not deliver"
        );
        std::fs::write(dir.path().join("bad.txt"), "no-equals-sign\n").unwrap();
        let mut bad = merge_args(dir.path(), &[]);
        bad.comparator_absent_file = Some(dir.path().join("bad.txt"));
        assert!(
            merge_external(bad).is_err(),
            "a malformed spec is a usage error"
        );
    }

    #[test]
    fn a_clean_merge_writes_an_all_merged_sidecar_replacing_a_stale_one() {
        let dir = tempfile::tempdir().unwrap();
        let merged = dir.path().join("merged.json");
        comparators::write_sidecar(&merged, &[ComparatorOutcome::failed("kete", "stale")]).unwrap();
        let layup = good_layup(dir.path());
        merge_external(merge_args(dir.path(), &[("layup", layup.as_path())])).unwrap();
        let outcomes = comparators::read_sidecar(&merged).unwrap().unwrap();
        assert_eq!(
            outcomes,
            vec![ComparatorOutcome::folded(
                "layup",
                Folded::single("rows", 1)
            )]
        );
    }

    #[test]
    fn a_missing_sbdb_snapshot_fails_only_the_jpl_comparator() {
        let dir = tempfile::tempdir().unwrap();
        let mut args = merge_args(dir.path(), &[]);
        args.jpl_sbdb_cache = Some(dir.path().join("no-such-sbdb"));
        merge_external(args).unwrap();
        let outcomes = comparators::read_sidecar(&dir.path().join("merged.json"))
            .unwrap()
            .unwrap();
        assert!(outcome(&outcomes, "jpl-sbdb").is_failed());
    }

    #[test]
    fn the_report_names_a_failed_comparator_on_the_page_and_in_the_summary() {
        let dir = tempfile::tempdir().unwrap();
        let mut prop = ValidationResult::empty();
        prop.object = "Eros".into();
        prop.channel = "rust".into();
        prop.test_type = "propagation".into();
        let results = write_results(dir.path(), "validation_core_merged.json", &[prop]);
        comparators::write_sidecar(
            &results,
            &[
                ComparatorOutcome::merged("assist", 4),
                ComparatorOutcome::failed("kete", "parse /x/kete.json: EOF while parsing"),
            ],
        )
        .unwrap();
        let out = dir.path().join("report.html");
        let summary = dir.path().join("summary.json");
        report(ReportArgs {
            results: vec![results],
            output: out.clone(),
            summary: Some(summary.clone()),
            predict_agg: vec![],
            predict_run: vec![],
            sbdb_dir: None,
            archive_timestamp: None,
        })
        .unwrap();
        let html = std::fs::read_to_string(&out).unwrap();
        let cfg = &html[html.find("id=\"s05c\"").expect("Configurations section")..];
        assert!(
            cfg.contains("<code>kete</code>: failed: parse /x/kete.json: EOF while parsing"),
            "the failed comparator must read on the page"
        );
        assert!(
            !cfg.contains("<code>assist</code>"),
            "a merged comparator is not a failure line"
        );
        let sum: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&summary).unwrap()).unwrap();
        let listed = sum["comparators"].as_array().unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[1]["status"], "failed");
        assert_eq!(listed[1]["reason"], "parse /x/kete.json: EOF while parsing");
    }

    #[test]
    fn the_report_without_a_sidecar_carries_an_empty_comparator_list() {
        let dir = tempfile::tempdir().unwrap();
        let mut prop = ValidationResult::empty();
        prop.object = "Eros".into();
        prop.channel = "rust".into();
        prop.test_type = "propagation".into();
        let results = write_results(dir.path(), "validation_rust.json", &[prop]);
        let summary = dir.path().join("summary.json");
        report(ReportArgs {
            results: vec![results],
            output: dir.path().join("r.html"),
            summary: Some(summary.clone()),
            predict_agg: vec![],
            predict_run: vec![],
            sbdb_dir: None,
            archive_timestamp: None,
        })
        .unwrap();
        let sum: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&summary).unwrap()).unwrap();
        assert_eq!(sum["comparators"].as_array().unwrap().len(), 0);
    }

    // ── the full-catalog comparator requirement (ci-check) ─────────────────

    /// The run's `EXTERNAL_TOOLS` on the full-catalog hosted run 44355534056,
    /// plus `jpl-sbdb`, which the workflow adds.
    const FULL_RUN_TOOLS: [&str; 11] = [
        "assist",
        "findorb",
        "oorb",
        "kete",
        "jorbit",
        "layup",
        "adam-core",
        "adam-core-rust",
        "orbfit",
        "grss",
        "jpl-sbdb",
    ];

    fn tools(ids: &[&str]) -> Vec<String> {
        ids.iter().map(|s| s.to_string()).collect()
    }

    /// A summary whose comparators carry every path of `COMPARATOR_MERGE_PATHS`
    /// with `rows` rows, the way a clean full-catalog merge writes it.
    fn full_summary(rows: usize) -> serde_json::Value {
        let mut by_outcome: std::collections::BTreeMap<&str, Vec<(&str, usize)>> =
            Default::default();
        for (_, outcome_tool, path) in COMPARATOR_MERGE_PATHS {
            by_outcome
                .entry(outcome_tool)
                .or_default()
                .push((path, rows));
        }
        let outcomes: Vec<ComparatorOutcome> = by_outcome
            .into_iter()
            .map(|(tool, paths)| {
                ComparatorOutcome::folded(tool, Folded::with_paths(paths[0].1, &paths))
            })
            .collect();
        serde_json::json!({ "comparators": outcomes })
    }

    fn requirement(summary: &serde_json::Value, requested: &[&str]) -> GateOutcome {
        comparator_requirement_outcome(summary, &tools(requested), &[]).unwrap()
    }

    fn set_path_rows(summary: &mut serde_json::Value, outcome: &str, path: &str, rows: usize) {
        let c = summary["comparators"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|c| c["tool"] == outcome)
            .unwrap();
        let p = c["paths"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|p| p["path"] == path)
            .unwrap();
        p["rows"] = serde_json::json!(rows);
    }

    #[test]
    fn a_full_run_with_every_comparator_and_every_path_nonzero_passes() {
        let out = requirement(&full_summary(7), &FULL_RUN_TOOLS);
        assert!(out.failures.is_empty(), "{:?}", out.failures);
        assert!(out.notes.is_empty());
    }

    #[test]
    fn a_requested_comparator_absent_from_the_summary_fails_naming_it_and_its_paths() {
        let mut s = full_summary(7);
        s["comparators"]
            .as_array_mut()
            .unwrap()
            .retain(|c| c["tool"] != "findorb");
        let out = requirement(&s, &FULL_RUN_TOOLS);
        // find_orb's three paths, each named; findorb-radar (the other
        // comparator of the same tool id) is still there.
        assert_eq!(out.failures.len(), 3, "{:?}", out.failures);
        for path in ["od", "propagation", "ephemeris"] {
            assert!(
                out.failures
                    .iter()
                    .any(|f| f.contains("comparator findorb (findorb)")
                        && f.contains(&format!("merge path {path}"))
                        && f.contains("ABSENT")),
                "{path}: {:?}",
                out.failures
            );
        }
    }

    #[test]
    fn a_requested_comparator_that_failed_fails_with_its_error() {
        let mut s = full_summary(7);
        let arr = s["comparators"].as_array_mut().unwrap();
        arr.retain(|c| c["tool"] != "findorb");
        arr.push(serde_json::to_value(ComparatorOutcome::failed(
            "findorb",
            "merge --findorb: engine context for Earth SSB state: Missing data files: de440.bsp",
        ))
        .unwrap());
        let out = requirement(&s, &FULL_RUN_TOOLS);
        assert_eq!(out.failures.len(), 3, "{:?}", out.failures);
        assert!(
            out.failures
                .iter()
                .all(|f| f.contains("FAILED: merge --findorb: engine context")
                    && f.contains("Missing data files: de440.bsp"))
        );
    }

    #[test]
    fn a_path_at_zero_fails_naming_the_comparator_and_the_path() {
        for (_, outcome_tool, path) in COMPARATOR_MERGE_PATHS {
            let mut s = full_summary(7);
            set_path_rows(&mut s, outcome_tool, path, 0);
            let out = requirement(&s, &FULL_RUN_TOOLS);
            assert_eq!(
                out.failures.len(),
                1,
                "{outcome_tool}/{path}: {:?}",
                out.failures
            );
            assert!(
                out.failures[0].contains(&format!(
                    "({outcome_tool}), merge path {path}: merged 0 rows"
                )),
                "{:?}",
                out.failures
            );
        }
    }

    #[test]
    fn a_path_excused_by_name_is_noted_not_failed_and_only_that_path() {
        let mut s = full_summary(7);
        set_path_rows(&mut s, "findorb", "propagation", 0);
        set_path_rows(&mut s, "kete", "timing", 0);
        let excused = [(
            "findorb",
            "propagation",
            "the leg writes no propagation rows",
        )];
        let out = comparator_requirement_outcome(&s, &tools(&FULL_RUN_TOOLS), &excused).unwrap();
        assert_eq!(out.failures.len(), 1, "{:?}", out.failures);
        assert!(out.failures[0].contains("kete"));
        assert_eq!(out.notes.len(), 1);
        assert!(
            out.notes[0].contains("findorb")
                && out.notes[0].contains("excused by name: the leg writes no propagation rows")
        );
        // The shipped table excuses nothing: every path is required.
        assert!(LEGITIMATELY_EMPTY_PATHS.is_empty());
    }

    #[test]
    fn a_summary_without_the_counts_is_refused_not_passed() {
        // A merged comparator with no per-path counts (a harness that predates them).
        let mut s = serde_json::json!({ "comparators": [ComparatorOutcome::merged("layup", 354)] });
        let out = requirement(&s, &["layup"]);
        assert_eq!(out.failures.len(), 1, "{:?}", out.failures);
        assert!(
            out.failures[0].contains("no row count for this path"),
            "{:?}",
            out.failures
        );
        // A comparator whose paths lack the one the table requires.
        s["comparators"][0]["paths"] = serde_json::json!([{ "path": "other", "rows": 3 }]);
        assert_eq!(requirement(&s, &["layup"]).failures.len(), 1);
        // A summary with no comparators array at all.
        let none = serde_json::json!({ "channels": [] });
        let out = requirement(&none, &["layup", "grss"]);
        assert_eq!(
            out.failures.len(),
            3,
            "layup + grss + grss-radar: {:?}",
            out.failures
        );
        assert!(
            out.failures
                .iter()
                .all(|f| f.contains("no `comparators` array"))
        );
    }

    #[test]
    fn the_tool_id_mapping_covers_every_comparator_and_radar_path() {
        let paths_of = |id: &str| -> Vec<(&str, &str)> {
            COMPARATOR_MERGE_PATHS
                .iter()
                .filter(|(t, _, _)| *t == id)
                .map(|(_, o, p)| (*o, *p))
                .collect()
        };
        assert_eq!(
            paths_of("findorb"),
            [
                ("findorb", "od"),
                ("findorb", "propagation"),
                ("findorb", "ephemeris"),
                ("findorb-radar", "radar"),
            ]
        );
        assert_eq!(
            paths_of("grss"),
            [("grss", "rows"), ("grss-radar", "radar")]
        );
        assert_eq!(
            paths_of("assist"),
            [("assist", "folded"), ("assist", "standalone")]
        );
        for id in ["oorb", "orbfit", "layup", "adam-core", "adam-core-rust"] {
            assert_eq!(paths_of(id), [(id, "rows")], "{id}");
        }
        assert_eq!(paths_of("kete"), [("kete", "timing")]);
        assert_eq!(paths_of("jorbit"), [("jorbit", "timing")]);
        assert_eq!(paths_of("jpl-sbdb"), [("jpl-sbdb", "od-reference")]);
        // Every tool the run requests is mapped, and the radar passes ride their tool id.
        for id in FULL_RUN_TOOLS {
            assert!(!paths_of(id).is_empty(), "{id} is unmapped");
        }
        // The radar rows of find_orb and GRSS are required when their tool is requested.
        let mut s = full_summary(7);
        set_path_rows(&mut s, "findorb-radar", "radar", 0);
        assert_eq!(requirement(&s, &["findorb"]).failures.len(), 1);
        let mut s = full_summary(7);
        set_path_rows(&mut s, "grss-radar", "radar", 0);
        assert_eq!(requirement(&s, &["grss"]).failures.len(), 1);
        // A tool that was not requested is not required.
        let mut s = full_summary(7);
        s["comparators"]
            .as_array_mut()
            .unwrap()
            .retain(|c| c["tool"] != "kete");
        assert!(requirement(&s, &["assist", "findorb"]).failures.is_empty());
    }

    #[test]
    fn an_unknown_or_empty_request_is_a_usage_error_or_nothing() {
        let err =
            comparator_requirement_outcome(&full_summary(1), &tools(&["findorb", "findorbb"]), &[])
                .unwrap_err();
        assert!(
            err.contains("`findorbb`") && err.contains("known:"),
            "{err}"
        );
        // Blank entries (a trailing comma in EXTERNAL_TOOLS) require nothing.
        assert!(
            requirement(&full_summary(1), &["", " "])
                .failures
                .is_empty()
        );
        // A subset run passes no flag and so requires nothing, whatever the summary holds.
        assert!(requirement(&serde_json::json!({}), &[]).failures.is_empty());
    }

    /// The table and the merge agree: feed every comparator flag an empty
    /// per-row file and the sidecar must carry every (outcome, path) the table
    /// requires, so a path renamed in `merge-external` cannot leave the gate
    /// requiring a name nothing records; every path the merge records is either
    /// in the table or one of the two STM paths that are not comparators.
    #[test]
    fn the_required_paths_are_exactly_the_paths_merge_external_records() {
        let dir = tempfile::tempdir().unwrap();
        let empty = dir.path().join("empty.json");
        std::fs::write(&empty, "[]").unwrap();
        let sbdb = dir.path().join("sbdb");
        std::fs::create_dir(&sbdb).unwrap();
        let mut args = merge_args(
            dir.path(),
            &[
                ("core-stm", empty.as_path()),
                ("core-fd-stm", empty.as_path()),
                ("assist", empty.as_path()),
                ("findorb", empty.as_path()),
                ("findorb-radar", empty.as_path()),
                ("oorb", empty.as_path()),
                ("orbfit", empty.as_path()),
                ("layup", empty.as_path()),
                ("adam-core", empty.as_path()),
                ("adam-core-rust", empty.as_path()),
                ("kete", empty.as_path()),
                ("jorbit", empty.as_path()),
                ("grss", empty.as_path()),
                ("grss-radar", empty.as_path()),
            ],
        );
        args.jpl_sbdb_cache = Some(sbdb);
        // No OD row, so the SBDB merge reads no cache file and lands 0 rows.
        let mut prop = ValidationResult::empty();
        prop.object = "Eros".into();
        prop.channel = "rust".into();
        prop.test_type = "propagation".into();
        args.input = write_results(dir.path(), "base-prop.json", &[prop]);
        merge_external(args).unwrap();
        let outcomes = comparators::read_sidecar(&dir.path().join("merged.json"))
            .unwrap()
            .unwrap();
        let mut recorded: Vec<(String, String)> = Vec::new();
        for o in &outcomes {
            assert!(!o.is_failed(), "{o:?}");
            assert!(!o.paths.is_empty(), "{} records no merge path", o.tool);
            for p in &o.paths {
                recorded.push((o.tool.clone(), p.path.clone()));
            }
        }
        for (_, outcome_tool, path) in COMPARATOR_MERGE_PATHS {
            assert!(
                recorded.contains(&(outcome_tool.to_string(), path.to_string())),
                "the table requires {outcome_tool}/{path}, which merge-external never records: {recorded:?}"
            );
        }
        for (tool, path) in &recorded {
            let required = COMPARATOR_MERGE_PATHS
                .iter()
                .any(|(_, o, p)| o == tool && p == path);
            let stm = matches!(
                (tool.as_str(), path.as_str()),
                ("core-stm", "stm") | ("core-fd-stm", "fd-stm")
            );
            assert!(
                required || stm,
                "{tool}/{path} is recorded but neither required nor an STM path"
            );
        }
    }

    #[test]
    fn the_summary_carries_every_merge_path_count_next_to_the_outcome() {
        let dir = tempfile::tempdir().unwrap();
        let mut prop = ValidationResult::empty();
        prop.object = "Eros".into();
        prop.channel = "rust".into();
        prop.test_type = "propagation".into();
        let results = write_results(dir.path(), "validation_core_merged.json", &[prop]);
        comparators::write_sidecar(
            &results,
            &[ComparatorOutcome::folded(
                "findorb",
                Folded::with_paths(
                    354,
                    &[("od", 354), ("propagation", 800), ("ephemeris", 4005)],
                ),
            )],
        )
        .unwrap();
        let summary = dir.path().join("summary.json");
        report(ReportArgs {
            results: vec![results],
            output: dir.path().join("r.html"),
            summary: Some(summary.clone()),
            predict_agg: vec![],
            predict_run: vec![],
            sbdb_dir: None,
            archive_timestamp: None,
        })
        .unwrap();
        let sum: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&summary).unwrap()).unwrap();
        let fo = &sum["comparators"][0];
        assert_eq!(fo["tool"], "findorb");
        assert_eq!(fo["rows"], 354);
        assert_eq!(
            fo["paths"],
            serde_json::json!([
                { "path": "od", "rows": 354 },
                { "path": "propagation", "rows": 800 },
                { "path": "ephemeris", "rows": 4005 },
            ])
        );
        // The gate reads exactly that summary.
        assert!(
            requirement(&sum, &["findorb"])
                .failures
                .iter()
                .all(|f| f.contains("findorb-radar") || !f.contains("findorb (findorb)"))
        );
    }
}
