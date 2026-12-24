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
    comparators::{
        self, ComparatorOutcome, Folded, ToolRecord, array_of, bool_of, f64_of, f64s_of, i32_of,
        i32s_of, map_of, matrix6_of, read_tool_records, string_of, strings_of, u32_of,
    },
    inputs::{InputProduct, cache_file_name, missing_input},
    plan::{PlanConfig, build_plan},
    report::{
        FLOOR_EXCEPTIONS, FloorExceptionVerdict, SUMMARY_TEST_TYPES, floor_exception_verdict,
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
    /// Measure kete's IOD distance from JPL's orbit for every OD catalog object, with the engine:
    /// writes `fixtures/od-start-scale.json` (run `scripts/measure_od_start_scale.py`, which calls
    /// this after running kete). Offline.
    OdStartScale(OdStartScaleArgs),
    /// Prepare every observation time of the PSV fixtures in UTC and TDB with the engine, for
    /// the runners that are handed observation times (GRSS).
    ObsTimes(ObsTimesArgs),
    /// Cut every orbit-determination fixture to JPL's solution arc (the SBDB `first_obs` to
    /// `last_obs` days), optical and radar, once for every tool, and write the arc ledger.
    TrimPsv(TrimPsvArgs),
    /// Write the exact Horizons queries a mint must make for the catalog at each object's
    /// catalog epoch (the SBDB covariance epoch), and which the pinned snapshot already holds.
    /// Queries nothing.
    MintList(MintListArgs),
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
    /// `<slug>\t<name>` for shell consumption; `designations` emits
    /// `<slug>\t<name>\t<MPC designation>\t<radar 0|1>` for the mint's MPC pull.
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
    /// Fetch the SBDB records only and write no plan (the mint legs: Horizons references come
    /// from the suite's own client, never from the engine's).
    #[arg(long)]
    sbdb_only: bool,
}

#[derive(Parser, Debug)]
struct MintListArgs {
    /// The pinned snapshot's `sbdb/` directory (the covariance block gives each object's catalog epoch).
    #[arg(long, default_value = "fixtures/sbdb")]
    sbdb_dir: PathBuf,
    /// The pinned snapshot's `horizons/` directory (to say which queries it already holds).
    #[arg(long, default_value = "fixtures/horizons")]
    horizons_dir: PathBuf,
    /// Output JSON path.
    #[arg(short, long)]
    output: PathBuf,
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
    /// Output path of the tool-inputs sidecar: each tool's input prepared from the catalog
    /// state by the engine (see `convert`), keyed by row identity. It stays out of the plan
    /// because the empyrean-core replay reads the plan through a pinned schema.
    #[arg(long, default_value = "results/validation_tool_inputs.json")]
    tool_inputs_output: PathBuf,
    /// The pinned SBDB snapshot directory: the NAMES of the terms JPL estimated per object are
    /// read raw from it into the sidecar's orbit-determination records.
    #[arg(long, default_value = "fixtures/sbdb")]
    sbdb_dir: PathBuf,
    /// The sealed fixture of kete's measured IOD error (`scripts/measure_od_start_scale.py`):
    /// the size of the start GRSS and OrbFit are given, which cannot start from observations alone.
    #[arg(long, default_value = empyrean_validation::od_start::FIXTURE_PATH)]
    od_start_scale: PathBuf,
    /// The pinned snapshot's manifest, which the fixture's provenance must match.
    #[arg(long, default_value = "fixtures/snapshot-manifest.json")]
    snapshot_manifest: PathBuf,
}

#[derive(Parser, Debug)]
struct OdStartScaleArgs {
    /// The JSON `scripts/measure_od_start_scale.py` wrote from kete's initial orbit determination
    /// (`kete_version` and `objects`, keyed by catalog name).
    #[arg(long)]
    kete_iod: PathBuf,
    /// The pinned snapshot's SBDB directory.
    #[arg(long, default_value = "fixtures/sbdb")]
    sbdb_dir: PathBuf,
    /// The optical PSV directory: an object is measured when its fixture is there.
    #[arg(long, default_value = "fixtures/psv")]
    psv_dir: PathBuf,
    /// The pinned snapshot's manifest (its id goes into the fixture).
    #[arg(long, default_value = "fixtures/snapshot-manifest.json")]
    snapshot_manifest: PathBuf,
    /// Output fixture.
    #[arg(short, long, default_value = empyrean_validation::od_start::FIXTURE_PATH)]
    output: PathBuf,
}

#[derive(Parser, Debug)]
struct TrimPsvArgs {
    /// The pinned optical fixtures (`fixtures/psv`).
    #[arg(long, default_value = "fixtures/psv")]
    psv_dir: PathBuf,
    /// Where the cut optical fixtures go; every tool reads these.
    #[arg(long)]
    out_dir: PathBuf,
    /// The pinned radar-augmented fixtures (`fixtures/psv-radar`).
    #[arg(long, default_value = "fixtures/psv-radar")]
    psv_radar_dir: PathBuf,
    /// Where the cut radar fixtures go.
    #[arg(long)]
    out_radar_dir: PathBuf,
    /// The pinned SBDB records (`fixtures/sbdb`), which hold JPL's arc.
    #[arg(long, default_value = "fixtures/sbdb")]
    sbdb_dir: PathBuf,
    /// The arc ledger: per object and file kind, JPL's arc, the pinned span, the counts before
    /// and after, and whether the pinned file reaches JPL's arc.
    #[arg(long, default_value = "results/od-arcs.json")]
    ledger: PathBuf,
    /// The kernel directory whose historical Earth-orientation file sets the observation floor.
    /// Absent: the engine's own resolution (`EMPYREAN_DATA_DIR`). Never a default day.
    #[arg(long)]
    data_dir: Option<PathBuf>,
}

#[derive(Parser, Debug)]
struct ObsTimesArgs {
    /// Fixture directories holding `*.psv` ADES files (repeat for the radar directory).
    #[arg(long, required = true)]
    fixtures_dir: Vec<PathBuf>,
    /// Output JSON path: `obsTime` (no trailing Z) -> {mjd_utc, mjd_tdb}.
    #[arg(short, long, default_value = "results/validation_obs_times.json")]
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
    /// empyrean's captured fit orbits (`validation_rust_od_orbits.jsonl`, the
    /// `empyrean_od` records). With `--jpl-sbdb-cache`, every tool's fitted orbit,
    /// empyrean's included, is carried to JPL's covariance epoch and compared with
    /// JPL's solution there; the result is written to the OD rows as `fit_vs_jpl`
    /// (see `jpl_fit`).
    #[arg(long, requires_all = ["jpl_sbdb_cache", "od_fit_rows"])]
    od_orbits: Option<PathBuf>,
    /// The rust channel's results (`validation_rust.json`), read for empyrean's plain
    /// orbit-determination row of each object: whether the fit converged, what it
    /// solved for and the fitted A terms. Needed beside `--od-orbits`: a fit is
    /// carried to the common epoch under the model it was made with.
    #[arg(long)]
    od_fit_rows: Option<PathBuf>,
    /// Write empyrean's comparison against JPL's solution, at the fit epoch, as
    /// `OrbitComparison` records (the file `report` reads beside the rust results
    /// as `*_od_compare.jsonl`). Replaces the comparison that read JPL through the
    /// engine's SBDB query.
    #[arg(long, requires = "od_orbits")]
    od_compare_out: Option<PathBuf>,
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
    /// The date (`YYYY-MM-DD`) a published report is being corrected. The page then
    /// carries one correction line in the masthead area, dated so, with what changed
    /// behind a disclosure; the run id and everything else stay as published.
    #[arg(long)]
    correction_date: Option<String>,
    /// A text file holding the errata a superseding page carries (the owner's words, shown on the
    /// page beside the correction line). Requires `--correction-date`; the file must exist and be
    /// non-empty.
    #[arg(long, requires = "correction_date")]
    errata_file: Option<PathBuf>,
    /// The orbit comparisons the report's covariance panels read: empyrean's fit
    /// against JPL's solution at JPL's covariance epoch, the file
    /// `merge-external --od-compare-out` writes. It is the ONLY source: the rust
    /// runner's own comparison (through the engine's SBDB query, at another epoch)
    /// is never read. With OD rows and no file the report fails; a file with no
    /// records renders the panels as "none computed".
    #[arg(long)]
    od_compare: Option<PathBuf>,
    /// The arc ledger `trim-psv` writes (`results/od-arcs.json`): per object and file kind, JPL's
    /// arc and the pinned observations' span. The orbit-determination details name each object
    /// whose pinned file does not reach JPL's arc, once, with the two date ranges. With OD rows
    /// and no file the report fails (a shorter arc is never left unsaid).
    #[arg(long)]
    od_arcs: Option<PathBuf>,
    /// The rust reference's dropped-row files (`validation_rust_dropped.json` and
    /// `validation_rust_heavy_dropped.json` in a reduce, the runner's `<output>.dropped.json` in a
    /// local run; repeat the flag or comma-separate). REQUIRED, and each file must exist: a report
    /// rendered without them could not name the rows with no JPL reference, and they would leave
    /// the page silently. Every entry whose reason starts `no JPL reference: ` (Horizons has no
    /// ephemeris at that horizon, sealed in the snapshot) is a row no tool was asked to run: the
    /// report names it and counts it against no tool, and the summary lists it for `ci-check`. The
    /// other dropped rows are the engine's own refusals and are not read here.
    #[arg(long, value_delimiter = ',', required = true)]
    dropped: Vec<PathBuf>,
}

#[derive(Parser, Debug)]
struct CiCheckArgs {
    /// CI summary JSON written by `report --summary`.
    #[arg(short, long)]
    summary: PathBuf,
    /// The invariant measurements `merge-external` wrote beside the merged results
    /// (`<merged>_invariants.json`): zero propagation, the catalog state against Horizons,
    /// every native epoch. Required: a run is not checked without them.
    #[arg(long)]
    invariants: PathBuf,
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
        Command::ObsTimes(args) => obs_times(args),
        Command::TrimPsv(args) => trim_psv(args),
        Command::OdStartScale(args) => od_start_scale(args),
        Command::MintList(args) => mint_list(args),
        Command::ArmPlan(args) => arm_plan(args),
        Command::MergeExternal(args) => merge_external(*args),
        Command::Report(args) => report(args),
        Command::CiCheck(args) => ci_check(args),
        Command::ListObjects(args) => list_objects(args),
        Command::Windows(args) => {
            let ctx = offline_context()?;
            let floor = empyrean_validation::jpl_arc::obs_floor_day(None)?;
            eprintln!(
                "windows: observation floor {} (from {})",
                floor.day, floor.kernel
            );
            empyrean_validation::windows::run(
                &args.fixtures_dir,
                &args.output,
                &empyrean_validation::windows::WindowsOptions {
                    bundle_nights: args.bundle_nights,
                    debias_dir: args.debias_dir.clone(),
                    no_debias: args.no_debias,
                    obs_floor: floor.day,
                },
                &empyrean_validation::adapter::ContextEngine(&ctx),
            )
            .map_err(Into::into)
        }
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
        // The mint's MPC pull: slug, name, the MPC designation the observations are asked for
        // under, and whether the object has a radar fixture (1) or not (0), tab separated.
        "designations" => {
            for o in &selected {
                println!(
                    "{}\t{}\t{}\t{}",
                    object_slug(o.name),
                    o.name,
                    o.mpc_designation,
                    u8::from(empyrean_validation::catalog::has_radar_fixture(o.name))
                );
            }
        }
        other => {
            return Err(format!(
                "unknown --format {other:?} (expected `json`, `lines` or `designations`)"
            )
            .into());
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
    if args.sbdb_only {
        let n = empyrean_validation::plan::fetch_sbdb_only(&selected, &sbdb_cache_dir)?;
        eprintln!(
            "Fetched {n} SBDB records into {} (no Horizons, no plan)",
            sbdb_cache_dir.display()
        );
        return Ok(());
    }

    let config = PlanConfig {
        tiers: args.tiers,
        uncertainty_axis: args.uncertainty_axis,
    };

    // The engine converts time (the TT instant an observer table was requested at, contract
    // rule 2) and the catalog state; it reads no Horizons reference.
    let ctx = offline_context()?;
    let (mut plan, no_reference) = build_plan(
        &selected,
        &config,
        &sbdb_cache_dir,
        &horizons_cache_dir,
        &empyrean_validation::adapter::ContextEngine(&ctx),
    )?;

    // Every row starts from the catalog: JPL's SBDB state at the epoch it publishes
    // it with its covariance, converted by the engine. Horizons is the reference at
    // each horizon, not the start.
    let started =
        empyrean_validation::jpl_fit::apply_catalog_state(&ctx, &mut plan, &sbdb_cache_dir)?;
    eprintln!(
        "Catalog start: {} rows of {} objects set from SBDB's state; not converted (no SBDB covariance): {:?}",
        started.rows_set,
        started.objects.len(),
        started.not_converted
    );

    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.output, serde_json::to_string_pretty(&plan)?)?;
    // The rows dropped for want of a JPL reference, by name, beside the plan (`<plan>.dropped.json`,
    // the dropped-row file's name; an empty list when every reference exists).
    let mut dropped_name = args.output.file_name().unwrap_or_default().to_os_string();
    dropped_name.push(".dropped.json");
    let dropped_path = args.output.with_file_name(dropped_name);
    std::fs::write(&dropped_path, serde_json::to_string_pretty(&no_reference)?)?;
    eprintln!(
        "Wrote {} plan rows to {} ({} rows dropped for want of a JPL reference, named in {})",
        plan.len(),
        args.output.display(),
        no_reference.len(),
        dropped_path.display()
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
/// The Horizons queries a mint must make so every object's references are at its catalog epoch
/// (the SBDB covariance-block epoch) plus each dt. Per object: the vector at every epoch, the
/// observer ephemeris at every (observer, epoch); the Sun vector (command `10`) at every distinct
/// epoch. `held` is whether the pinned snapshot already has the query, by its file name; an object
/// whose SBDB record the snapshot lacks, or has no covariance, is listed by name, not skipped.
fn mint_list(args: MintListArgs) -> Result<(), Box<dyn std::error::Error>> {
    use empyrean_validation::catalog::{DEFAULT_DT_DAYS, OBSERVER_CODES, all_objects};
    use empyrean_validation::inputs::cache_file_name;
    let held_names: std::collections::HashSet<String> = std::fs::read_dir(&args.horizons_dir)
        .map_err(|e| format!("read {}: {e}", args.horizons_dir.display()))?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .collect();
    let vec_held = |cmd: &str, mjd: f64| {
        held_names.contains(&cache_file_name(&empyrean_validation::inputs::vectors_key(
            cmd, mjd,
        )))
    };
    let eph_held = |cmd: &str, obs: &str, mjd: f64| {
        held_names.contains(&empyrean_validation::inputs::ephemeris_file_name(
            cmd, obs, mjd,
        ))
    };
    let mut objects = Vec::new();
    let mut unresolved = Vec::new();
    let (mut n_vec, mut n_eph, mut n_held) = (0usize, 0usize, 0usize);
    let mut sun_epochs: std::collections::BTreeMap<u64, f64> = Default::default();
    for obj in all_objects() {
        let seed = match empyrean_validation::seed::load(obj.sbdb_query, &args.sbdb_dir) {
            Ok(Some(seed)) => seed,
            Ok(None) => {
                unresolved.push(serde_json::json!({"object": obj.name, "why": "its SBDB record has no covariance block: no catalog epoch"}));
                continue;
            }
            Err(e) => {
                unresolved.push(serde_json::json!({"object": obj.name, "why": format!("SBDB record not in the pinned snapshot, or malformed: {e}")}));
                continue;
            }
        };
        let epoch = seed.epoch_mjd_tdb;
        let dts: Vec<f64> = obj.dt_days.unwrap_or(DEFAULT_DT_DAYS).to_vec();
        let mut vectors = Vec::new();
        let mut ephem = Vec::new();
        for &dt in &dts {
            let t = epoch + dt;
            sun_epochs.insert(t.to_bits(), t);
            let held = vec_held(obj.horizons_command, t);
            n_vec += 1;
            n_held += usize::from(held);
            vectors.push(serde_json::json!({"epoch_mjd_tdb": t, "dt_days": dt, "held": held}));
            for &obs in OBSERVER_CODES {
                let held = eph_held(obj.horizons_command, obs, t);
                n_eph += 1;
                n_held += usize::from(held);
                ephem.push(serde_json::json!({"observer": obs, "epoch_mjd_tdb": t, "dt_days": dt, "held": held}));
            }
        }
        objects.push(serde_json::json!({
            "object": obj.name,
            "horizons_command": obj.horizons_command,
            "catalog_epoch_mjd_tdb": epoch,
            "vectors": vectors,
            "ephemeris": ephem,
        }));
    }
    let sun: Vec<serde_json::Value> = sun_epochs
        .values()
        .map(|&t| serde_json::json!({"epoch_mjd_tdb": t, "held": vec_held("10", t)}))
        .collect();
    let n_sun = sun.len();
    let n_sun_held = sun.iter().filter(|v| v["held"] == true).count();
    let doc = serde_json::json!({
        "note": "Queries nothing. `held` is judged by file name in the pinned snapshot (vectors by the suite's `cmd|mjd:.8` key; ephemerides `<cmd>__<observer>_<jd:.10>.json`); a mint should re-check by the engine's own keys.",
        "counts": {
            "objects_listed": objects.len(),
            "objects_unresolved": unresolved.len(),
            "vector_queries": n_vec,
            "ephemeris_queries": n_eph,
            "sun_vector_queries_distinct_epochs": n_sun,
            "total_queries": n_vec + n_eph + n_sun,
            "held_by_the_snapshot": n_held + n_sun_held,
        },
        "unresolved_objects": unresolved,
        "objects": objects,
        "sun_vectors": sun,
    });
    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.output, serde_json::to_string_pretty(&doc)?)?;
    eprintln!("{}", doc["counts"]);
    Ok(())
}

/// Cut the OD fixtures to JPL's arc and write the ledger; the objects whose pinned file does not
/// reach JPL's arc are named on stderr.
fn trim_psv(args: TrimPsvArgs) -> Result<(), Box<dyn std::error::Error>> {
    // The floor is read from the registered kernel set's Earth-orientation file, never written
    // down: `--data-dir`, or the engine's own resolution (EMPYREAN_DATA_DIR).
    let floor = empyrean_validation::jpl_arc::obs_floor_day(args.data_dir.as_deref())?;
    eprintln!(
        "Observation floor {} (first day {} serves: engine mandate floor MJD {} TDB, file starts MJD {})",
        floor.day, floor.kernel, floor.required_floor_mjd_tdb, floor.kernel_start_mjd_tdb
    );
    let ledger = empyrean_validation::jpl_arc::trim_dirs(
        &args.psv_dir,
        &args.out_dir,
        &args.psv_radar_dir,
        &args.out_radar_dir,
        &args.sbdb_dir,
        &floor.day,
    )?;
    if let Some(parent) = args.ledger.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.ledger, serde_json::to_string_pretty(&ledger)?)?;
    let short: Vec<&empyrean_validation::jpl_arc::ArcRow> =
        ledger.iter().filter(|r| !r.covers_jpl_arc).collect();
    eprintln!(
        "Cut {} fixtures to JPL's arc and the observation floor {} ({} observations to {}; the floor removed {}); {} do not cover JPL's arc (a different arc is fit):",
        ledger.len(),
        floor.day,
        ledger.iter().map(|r| r.n_before).sum::<usize>(),
        ledger.iter().map(|r| r.n_after).sum::<usize>(),
        ledger.iter().map(|r| r.n_floored).sum::<usize>(),
        short.len()
    );
    for r in short {
        eprintln!(
            "  {} [{}]: pinned {}..{}, JPL {}..{}, floor removed {}",
            r.object,
            r.kind,
            r.pinned_first.as_deref().unwrap_or("-"),
            r.pinned_last.as_deref().unwrap_or("-"),
            r.jpl_first,
            r.jpl_last,
            r.n_floored
        );
    }
    Ok(())
}

/// Write every PSV observation time in UTC and TDB, converted by the engine.
fn obs_times(args: ObsTimesArgs) -> Result<(), Box<dyn std::error::Error>> {
    let dirs: Vec<&std::path::Path> = args.fixtures_dir.iter().map(PathBuf::as_path).collect();
    let times = empyrean_validation::obs_times::scan_psv_dirs(&dirs)?;
    let ctx = offline_context()?;
    let prepared = empyrean_validation::obs_times::prepare(
        &times,
        &empyrean_validation::adapter::ContextEngine(&ctx),
    )?;
    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.output, serde_json::to_string(&prepared)?)?;
    eprintln!(
        "Wrote {} observation times to {}",
        prepared.len(),
        args.output.display()
    );
    Ok(())
}

fn od_start_scale(args: OdStartScaleArgs) -> Result<(), Box<dyn std::error::Error>> {
    use empyrean_validation::od_start::{ScaleFixture, measure};
    let kete: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&args.kete_iod)?)
        .map_err(|e| format!("parse {}: {e}", args.kete_iod.display()))?;
    let version = kete["kete_version"]
        .as_str()
        .ok_or("the kete IOD file has no kete_version")?
        .to_string();
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&args.snapshot_manifest)?)?;
    let snapshot_id = manifest["snapshot_id"]
        .as_str()
        .ok_or("the snapshot manifest has no snapshot_id")?
        .to_string();
    let ctx = offline_context()?;
    let mut objects = std::collections::BTreeMap::new();
    for obj in all_objects().into_iter().filter(|o| !o.skip_od) {
        let psv = args
            .psv_dir
            .join(format!("{}.psv", obj.name.replace('/', "_")));
        if !psv.is_file() {
            continue;
        }
        let entry = measure(
            &ctx,
            obj,
            &args.sbdb_dir,
            kete["objects"].get(obj.name.replace('/', "_")),
        );
        eprintln!(
            "  {:<16} {}",
            obj.name,
            match (&entry.position_offset_km, &entry.failure) {
                (Some(p), _) => format!("IOD {p:.4e} km from JPL"),
                (_, Some(f)) => format!("FAILED: {f}"),
                _ => String::new(),
            }
        );
        objects.insert(obj.name.to_string(), entry);
    }
    let fixture = ScaleFixture {
        schema: 1,
        kete_version: version,
        snapshot_id,
        measured_utc: chrono::Utc::now().format("%Y-%m-%d").to_string(),
        script: "scripts/measure_od_start_scale.py".to_string(),
        objects,
    };
    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.output, serde_json::to_string_pretty(&fixture)? + "\n")?;
    eprintln!(
        "Wrote {} objects ({} measured) to {}",
        fixture.objects.len(),
        fixture
            .objects
            .values()
            .filter(|e| e.status == "measured")
            .count(),
        args.output.display()
    );
    Ok(())
}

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

    // The catalog state each tool takes in its own basis, prepared here by the engine, so no
    // runner converts anything (see `convert`). One record per distinct row identity.
    let ctx = offline_context()?;
    let mut preparer = empyrean_validation::convert::InputPreparer::new(&ctx);
    let mut records: Vec<empyrean_validation::convert::ToolInputsRecord> = Vec::new();
    let mut seen: std::collections::HashSet<(String, String, u64, Option<String>)> =
        Default::default();
    for row in &plan {
        if !matches!(
            row["test_type"].as_str(),
            Some("propagation") | Some("ephemeris")
        ) {
            continue;
        }
        let parsed: ValidationResult = serde_json::from_value(row.clone())
            .map_err(|e| format!("plan row does not parse: {e}"))?;
        let key = (
            parsed.object.clone(),
            parsed.test_type.clone(),
            parsed.dt_days.to_bits(),
            parsed.observer.clone(),
        );
        if !seen.insert(key) {
            continue;
        }
        if let Some(inputs) = preparer.inputs(&parsed)? {
            records.push(empyrean_validation::convert::ToolInputsRecord {
                object: parsed.object,
                test_type: parsed.test_type,
                dt_days: parsed.dt_days,
                observer: parsed.observer,
                tool_inputs: inputs,
                od_start: None,
                od_start_error: None,
            });
        }
    }
    // One orbit-determination record per object of the plan: its start. No non-gravitational term
    // is in it, not even a name: no fitter is told which terms JPL estimated.
    let mut od_objects: std::collections::BTreeSet<String> = Default::default();
    for row in &plan {
        if row["test_type"].as_str() == Some(test_types::ORBIT_DETERMINATION)
            && let Some(o) = row["object"].as_str()
        {
            od_objects.insert(o.to_string());
        }
    }
    // The start of the two tools that cannot start from observations alone: an IOD-sized random
    // offset of JPL's orbit, the same for both, from the sealed fixture of kete's measured IOD
    // error. An object with no measured scale has no start, named on its record.
    let scale = empyrean_validation::od_start::ScaleFixture::load(&args.od_start_scale)?;
    scale.check_provenance(&args.snapshot_manifest)?;
    let query_of: std::collections::HashMap<&str, &str> = all_objects()
        .into_iter()
        .map(|o| (o.name, o.sbdb_query))
        .collect();
    for object in od_objects {
        let start = match query_of.get(object.as_str()) {
            None => Err("not a catalog object: no start".to_string()),
            Some(q) => match empyrean_validation::seed::load(q, &args.sbdb_dir) {
                Ok(Some(seed)) => {
                    empyrean_validation::od_start::start_record(&ctx, &object, &seed, &scale)
                }
                Ok(None) => Err("JPL's SBDB record publishes no covariance, so there is no \
                     covariance to draw the start from"
                    .to_string()),
                Err(e) => Err(format!("JPL's SBDB covariance: {e}")),
            },
        };
        let (od_start, od_start_error) = match start {
            Ok(s) => (Some(s), None),
            Err(e) => {
                eprintln!("  no start for GRSS and OrbFit: {object}: {e}");
                (None, Some(e))
            }
        };
        records.push(empyrean_validation::convert::ToolInputsRecord {
            object,
            test_type: test_types::ORBIT_DETERMINATION.to_string(),
            dt_days: 0.0,
            observer: None,
            tool_inputs: Default::default(),
            od_start,
            od_start_error,
        });
    }
    if let Some(parent) = args.tool_inputs_output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.tool_inputs_output, serde_json::to_string(&records)?)?;
    eprintln!(
        "Wrote tool inputs for {} plan rows to {}",
        records.len(),
        args.tool_inputs_output.display()
    );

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
    let result = fold(rows);
    // Every runner field the fold did not read is recorded here, and the merge
    // fails on them all before it writes anything (see `merge_external`).
    comparators::settle_ledgers(tool, result.is_ok());
    match result {
        Ok(folded) => outcomes.push(ComparatorOutcome::folded(tool, folded)),
        Err(e) => {
            *rows = snapshot;
            let _ = comparators::take_refusals();
            let _ = comparators::take_unmatched();
            let outcome = ComparatorOutcome::failed(tool, e.to_string());
            eprintln!(
                "  COMPARATOR FAILED --{tool}: {} -- skipped; the merge, the report and ci-check go on.",
                outcome.reason.as_deref().unwrap_or_default()
            );
            outcomes.push(outcome);
        }
    }
}

/// The engine context every command builds, strictly offline. It refuses to start
/// unless `EMPYREAN_OFFLINE=1` is set in the environment, so a missing flag fails
/// before anything runs, and it never reaches the network even then: the context
/// resolves its kernels from the data directory alone.
fn offline_context() -> Result<empyrean::Context, Box<dyn std::error::Error>> {
    // The tripwire has no exemption, tests included: a run that builds a context
    // without the variable fails before it starts. The context is also built
    // strictly offline, so the variable is a second guard, not the only one.
    if std::env::var("EMPYREAN_OFFLINE").as_deref() != Ok("1") {
        return Err(
            "EMPYREAN_OFFLINE=1 is not set: this command builds an engine context, which \
             would reach JPL, NAIF and the MPC. Set it and run again."
                .into(),
        );
    }
    Ok(empyrean::Context::from_data_dir_with(
        None,
        empyrean::DataDirOptions {
            refresh: false,
            ..empyrean::DataDirOptions::default()
        },
    )?)
}

/// empyrean's plain fit of each object as the rust channel's plain orbit-determination
/// row records it: convergence, what the fit solved for, and the fitted A terms.
fn read_empyrean_fit_rows(
    path: &std::path::Path,
) -> Result<
    std::collections::HashMap<String, empyrean_validation::jpl_fit::EmpyreanFitRow>,
    Box<dyn std::error::Error>,
> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let v: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
    let list = match &v {
        serde_json::Value::Array(a) => a,
        serde_json::Value::Object(m) => m
            .get("results")
            .and_then(|r| r.as_array())
            .ok_or_else(|| format!("{}: no `results` array", path.display()))?,
        _ => return Err(format!("{}: not a results file", path.display()).into()),
    };
    let mut out = std::collections::HashMap::new();
    for r in list {
        if r["channel"].as_str() != Some("rust")
            || r["test_type"].as_str() != Some("orbit_determination")
            || !r["propagation_uncertainty"].is_null()
        {
            continue;
        }
        let Some(obj) = r["object"].as_str() else {
            continue;
        };
        out.insert(
            obj.to_string(),
            empyrean_validation::jpl_fit::EmpyreanFitRow {
                converged: bool_of(&r["od_converged"], "od_converged"),
                solve_for_used: string_of(&r["od_solve_for_used"], "od_solve_for_used"),
                a: [
                    f64_of(&r["od_a1"], "od_a1"),
                    f64_of(&r["od_a2"], "od_a2"),
                    f64_of(&r["od_a3"], "od_a3"),
                ],
                g: [
                    f64_of(&r["od_g_alpha"], "od_g_alpha"),
                    f64_of(&r["od_g_r0"], "od_g_r0"),
                    f64_of(&r["od_g_m"], "od_g_m"),
                    f64_of(&r["od_g_n"], "od_g_n"),
                    f64_of(&r["od_g_k"], "od_g_k"),
                ],
                dt: f64_of(&r["od_fit_dt"], "od_fit_dt"),
            },
        );
    }
    Ok(out)
}

/// Compare every tool's fitted orbit with JPL's solution at ONE common epoch per
/// object, JPL's covariance epoch (see `jpl_fit`), and fold the results onto each
/// object's plain orbit-determination row of the reference channel as
/// `fit_vs_jpl`. A fit that cannot be compared is a row with no offset and the
/// reason named in its `note`; one failure never drops another object's or tool's
/// scores. Returns the number of compared fits and empyrean's comparisons as
/// `OrbitComparison` records.
fn merge_fit_vs_jpl(
    rows: &mut [ValidationResult],
    orbits_path: &std::path::Path,
    emp_rows_path: &std::path::Path,
    sbdb_dir: &std::path::Path,
) -> Result<(usize, Vec<empyrean_validation::schema::OrbitComparison>), Box<dyn std::error::Error>>
{
    use empyrean_validation::jpl_fit::{self, FitFrame, FitOrigin, NonGrav, Outcome, ToolFit};
    use empyrean_validation::schema::FitVsJpl;
    let ctx = offline_context()?;
    let query_of: std::collections::HashMap<&str, &str> = all_objects()
        .into_iter()
        .map(|o| (o.name, o.sbdb_query))
        .collect();
    // empyrean's own fits: the captured orbit at its fit epoch.
    let raw = std::fs::read_to_string(orbits_path)
        .map_err(|e| format!("read {}: {e}", orbits_path.display()))?;
    let mut emp: std::collections::HashMap<String, ToolFit> = Default::default();
    for line in raw.lines().filter(|l| !l.trim().is_empty()) {
        let c: empyrean_validation::schema::CapturedOrbit = serde_json::from_str(line)
            .map_err(|e| format!("parse {}: {e}", orbits_path.display()))?;
        if c.source != empyrean_validation::schema::orbit_sources::EMPYREAN_OD {
            continue;
        }
        let frame = match c.native_frame.as_str() {
            "icrf" => FitFrame::Icrf,
            "ecliptic_j2000" => FitFrame::Ecliptic,
            other => return Err(format!("{}: unknown native frame `{other}`", c.object).into()),
        };
        let origin = match c.native_origin_naif {
            0 => FitOrigin::Ssb,
            10 => FitOrigin::Sun,
            other => return Err(format!("{}: unknown origin NAIF {other}", c.object).into()),
        };
        if c.native_repr != "cartesian" {
            return Err(format!("{}: native representation is {}", c.object, c.native_repr).into());
        }
        emp.insert(
            c.object.clone(),
            ToolFit {
                tool: "empyrean",
                epoch_mjd_tdb: c.epoch_mjd_tdb,
                state: c.native_state,
                frame,
                origin,
                cov: c.native_cov_6x6,
                cov_frame: frame,
                position_only: false,
                nongrav: NonGrav::GravityOnly,
                note: None,
            },
        );
    }
    let emp_rows = read_empyrean_fit_rows(emp_rows_path)?;
    // The plan row of each object (JPL's non-gravitational terms and the object's
    // perturber exclusions) and the SBDB solution ids the plan's rows were seeded
    // from, to check against the covariance block's.
    let mut plan_of: std::collections::HashMap<String, ValidationResult> = Default::default();
    let mut plan_ids: std::collections::HashMap<String, std::collections::BTreeSet<String>> =
        Default::default();
    for r in rows.iter() {
        if r.channel == "core" && r.test_type == "propagation" {
            plan_of.entry(r.object.clone()).or_insert_with(|| r.clone());
        }
        if let Some(ic) = &r.input_cov {
            plan_ids
                .entry(r.object.clone())
                .or_default()
                .insert(ic.orbit_id.clone());
        }
    }
    let mut cmps = Vec::new();
    let mut n = 0;
    for r in rows.iter_mut() {
        if r.channel != "core"
            || r.test_type != "orbit_determination"
            || r.propagation_uncertainty.is_some()
        {
            continue;
        }
        // Every tool's outcome for the object, in the order the card lists them.
        let mut outcomes: Vec<(&'static str, Outcome)> = Vec::new();
        outcomes.push((
            "empyrean",
            match (emp.get(&r.object), emp_rows.get(&r.object)) {
                (Some(orbit), Some(row)) => jpl_fit::empyrean_fit(orbit.clone(), row),
                (Some(_), None) => Outcome::Refused(
                    "the rust channel has no plain orbit-determination row for it".to_string(),
                ),
                (None, _) => Outcome::Absent,
            },
        ));
        for tool in [
            "findorb",
            "orbfit",
            "grss",
            "adam-core-rust",
            "layup",
            "kete",
        ] {
            outcomes.push((
                tool,
                jpl_fit::tool_fit(tool, r, &empyrean_validation::adapter::ContextEngine(&ctx)),
            ));
        }
        // What stops the object being compared at all, named on every tool's row.
        let plan = plan_of.get(&r.object);
        let seed = match query_of.get(r.object.as_str()) {
            None => Err("the object is not in the catalog".to_string()),
            Some(q) => match empyrean_validation::seed::load(q, sbdb_dir) {
                Ok(Some(s)) => Ok(s),
                Ok(None) => Err("JPL's SBDB record publishes no covariance".to_string()),
                Err(e) => Err(format!("JPL's SBDB covariance could not be read: {e}")),
            },
        };
        let blocked: Option<String> = match (&seed, plan) {
            (Err(e), _) => Some(e.clone()),
            (_, None) => Some("the plan carries no propagation row for the object".to_string()),
            (Ok(s), Some(_)) => match plan_ids.get(&r.object) {
                Some(ids) if ids.len() == 1 && ids.contains(&s.orbit_id) => None,
                Some(ids) => Some(format!(
                    "the plan's non-grav terms belong to SBDB solution {:?}, the covariance block is {}",
                    ids, s.orbit_id
                )),
                None => Some(
                    "the plan carries no solution id to check its non-grav terms against"
                        .to_string(),
                ),
            },
        };
        let mut out: std::collections::BTreeMap<String, FitVsJpl> = Default::default();
        let (Some(plan), Ok(seed), None) = (plan, &seed, &blocked) else {
            let why = blocked.unwrap_or_default();
            for (tool, outcome) in outcomes {
                let fit = match &outcome {
                    Outcome::Fit(f) => Some(f.as_ref()),
                    _ => None,
                };
                if matches!(outcome, Outcome::Absent) {
                    continue;
                }
                out.insert(
                    tool.to_string(),
                    jpl_fit::refusal(
                        f64::NAN,
                        fit,
                        fit.map_or(f64::NAN, |f| f.epoch_mjd_tdb),
                        format!("not compared: {why}"),
                        false,
                    ),
                );
            }
            if !out.is_empty() {
                r.fit_vs_jpl = Some(out);
            }
            continue;
        };
        let jpl = jpl_fit::jpl_orbit(seed, plan);
        let cfg = jpl_fit::jpl_config(&plan.excluded_perturbers_naif);
        // The one comparison epoch of the object: JPL's covariance epoch, the same
        // for every tool. JPL's solution is read there as it stands.
        let common = seed.epoch_mjd_tdb;
        let jpl_nongrav = [plan.ic_a1, plan.ic_a2, plan.ic_a3]
            .iter()
            .any(|a| a.is_some_and(|v| v != 0.0));
        let emp_fit: Option<ToolFit> = match outcomes.first() {
            Some((_, Outcome::Fit(f))) => Some(f.as_ref().clone()),
            _ => None,
        };
        for (tool, outcome) in &outcomes {
            let fit = match outcome {
                Outcome::Absent => continue,
                Outcome::Refused(why) => {
                    out.insert(
                        tool.to_string(),
                        jpl_fit::refusal(common, None, f64::NAN, why.clone(), jpl_nongrav),
                    );
                    continue;
                }
                Outcome::Fit(f) => f.as_ref(),
            };
            let compared = (|| -> Result<(FitVsJpl, Option<empyrean_validation::schema::OrbitComparison>), String> {
                let err = |what: &str, e: empyrean::Error| format!("{what}: {e}");
                let (at, jpl_at, epoch) = if fit.position_only {
                    // A position alone cannot be carried: it is compared with JPL
                    // propagated to the epoch the position is at.
                    (
                        jpl_fit::fit_orbit(&ctx, fit).map_err(|e| err("fit orbit", e))?,
                        jpl_fit::propagate_orbit(&ctx, &jpl, fit.epoch_mjd_tdb, &cfg)
                            .map_err(|e| err("JPL propagation", e))?,
                        fit.epoch_mjd_tdb,
                    )
                } else {
                    (
                        jpl_fit::carry(&ctx, fit, common, &cfg)
                            .map_err(|e| err("carrying the fit to the common epoch", e))?,
                        jpl.clone(),
                        common,
                    )
                };
                let (mut score, cmp) =
                    jpl_fit::score(&ctx, &r.object, fit, epoch, &at, &jpl_at, jpl_nongrav)
                        .map_err(|e| err("score", e))?;
                if fit.position_only {
                    // empyrean's own offset at the same plan epoch, so the band is
                    // like for like with this row.
                    if let Some(ef) = &emp_fit {
                        let at_plan = jpl_fit::carry(&ctx, ef, epoch, &cfg)
                            .map_err(|e| err("carrying empyrean's fit to the plan epoch", e))?;
                        score.empyrean_offset_km = Some(
                            jpl_fit::offset_km(&ctx, &at_plan, &jpl_at)
                                .map_err(|e| err("empyrean's offset at the plan epoch", e))?,
                        );
                    }
                }
                Ok((score, cmp))
            })();
            match compared {
                Ok((score, cmp)) => {
                    if *tool == "empyrean"
                        && let Some(mut c) = cmp
                    {
                        // The report's readers take the JPL direction as `sbdb`.
                        c.common_epoch_source = "sbdb".to_string();
                        cmps.push(c);
                    }
                    out.insert(tool.to_string(), score);
                    n += 1;
                }
                Err(why) => {
                    out.insert(
                        tool.to_string(),
                        jpl_fit::refusal(
                            common,
                            Some(fit),
                            fit.epoch_mjd_tdb,
                            format!("could not be compared: {why}"),
                            jpl_nongrav,
                        ),
                    );
                }
            }
        }
        r.fit_vs_jpl = Some(out);
    }
    Ok((n, cmps))
}

fn merge_external(args: MergeExternalArgs) -> Result<(), Box<dyn std::error::Error>> {
    let r = merge_external_inner(args);
    // The terms belong to this merge alone.
    JPL_TERMS.with(|t| *t.borrow_mut() = None);
    r
}

fn merge_external_inner(args: MergeExternalArgs) -> Result<(), Box<dyn std::error::Error>> {
    let raw = std::fs::read_to_string(&args.input)
        .map_err(|e| format!("read {}: {e}", args.input.display()))?;
    let mut rows: Vec<ValidationResult> = serde_json::from_str(&raw)?;
    let mut outcomes: Vec<ComparatorOutcome> = Vec::new();
    for r in &mut rows {
        empyrean_validation::convert::fill_empyrean_comparisons(r);
    }
    comparators::set_plan_rows(&rows);
    if let Some(dir) = &args.jpl_sbdb_cache {
        // An unreadable snapshot fails the SBDB comparators by name (they are isolated merges);
        // it is not a reason to stop the other tools' merges here.
        match empyrean_validation::seed::terms_by_object(dir) {
            Ok(terms) => {
                let n = mark_reference_exclusions(&mut rows, &terms);
                if n > 0 {
                    eprintln!(
                        "{n} empyrean propagation/ephemeris rows excluded: JPL's model has a term the engine channels cannot hold"
                    );
                }
                JPL_TERMS.with(|t| *t.borrow_mut() = Some(terms));
            }
            Err(e) => {
                eprintln!("  JPL's model terms could not be read ({e}); the SBDB merges name it")
            }
        }
    }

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
            let n = merge_tool_times(
                rows,
                path,
                "kete",
                "kete_time_ms",
                |r, v| r.kete_time_ms = v,
                fold_kete,
            )?;
            eprintln!("Merged {n} kete timing rows");
            Ok(Folded::single("timing", n))
        });
    }
    if let Some(path) = &args.jorbit {
        isolated_merge("jorbit", &mut rows, &mut outcomes, |rows| {
            let n = merge_tool_times(
                rows,
                path,
                "jorbit",
                "jorbit_time_ms",
                |r, v| r.jorbit_time_ms = v,
                fold_jorbit_fields,
            )?;
            eprintln!("Merged {n} jorbit timing rows");
            let n_skipped = merge_jorbit_not_attempted(rows, path)?;
            eprintln!("Named {n_skipped} jorbit ground-observer ephemeris rows as not attempted");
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

    if let (Some(orbits), Some(dir), Some(fit_rows)) =
        (&args.od_orbits, &args.jpl_sbdb_cache, &args.od_fit_rows)
    {
        let mut comparisons: Vec<empyrean_validation::schema::OrbitComparison> = Vec::new();
        isolated_merge("fit-vs-jpl", &mut rows, &mut outcomes, |rows| {
            let (n, cmps) = merge_fit_vs_jpl(rows, orbits, fit_rows, dir)?;
            comparisons = cmps;
            eprintln!("Compared {n} fitted orbits with JPL's solution at its covariance epoch");
            Ok(Folded::single("fits", n))
        });
        if let Some(out) = &args.od_compare_out {
            let mut text = String::new();
            for c in &comparisons {
                text.push_str(&serde_json::to_string(c)?);
                text.push('\n');
            }
            std::fs::write(out, text)?;
        }
    }

    // A runner field no merge read would be measured and then discarded. That
    // is a hard error, never an isolated comparator failure, and nothing is
    // written: the schema and the merge must carry the field first.
    let dropped = comparators::take_dropped();
    if !dropped.is_empty() {
        return Err(comparators::dropped_fields_error(&dropped).into());
    }

    let out_path = args.output.unwrap_or(args.input);
    std::fs::write(&out_path, serde_json::to_string_pretty(&rows)?)?;
    comparators::write_sidecar(&out_path, &outcomes)?;
    // The invariant gates' measurements, beside the merged output; `ci-check` reads them.
    empyrean_validation::invariants::measure_rows(&rows);
    let measured = empyrean_validation::invariants::take_recorded();
    empyrean_validation::invariants::write_sidecar(&out_path, &measured)?;
    eprintln!("Wrote merged results to {}", out_path.display());
    for o in &outcomes {
        for u in &o.unmatched {
            eprintln!("  UNMATCHED {u}");
        }
        for r in &o.refused {
            eprintln!("  REFUSED {r}");
        }
    }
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

thread_local! {
    /// JPL's model terms of every catalog object, set by `merge-external` from the SBDB snapshot.
    static JPL_TERMS: std::cell::RefCell<Option<std::collections::BTreeMap<String, Vec<empyrean_validation::adapter::NgTerm>>>> =
        const { std::cell::RefCell::new(None) };
}

/// empyrean's own propagation and ephemeris rows of an object whose JPL model has a term the
/// engine channels cannot hold (RHO, for Bennu) are excluded like any tool's: the object leaves
/// the cards for every tool, empyrean included, and the row says why under `empyrean`.
fn mark_reference_exclusions(
    rows: &mut [ValidationResult],
    terms: &std::collections::BTreeMap<String, Vec<empyrean_validation::adapter::NgTerm>>,
) -> usize {
    let Some(rust) = empyrean_validation::adapter::adapter("rust") else {
        return 0;
    };
    let mut n = 0;
    for r in rows.iter_mut() {
        if !matches!(r.test_type.as_str(), "propagation" | "ephemeris") {
            continue;
        }
        let Some(t) = terms.get(&r.object) else {
            continue;
        };
        if let Some(why) = empyrean_validation::adapter::force_model_exclusion(rust.contract, t) {
            r.tool_unsupported
                .get_or_insert_with(Default::default)
                .insert("empyrean".to_string(), why);
            n += 1;
        }
    }
    n
}

/// Name a record excluded from the comparison: its `<prefix>_unsupported` is the harness's reason,
/// and a reason the runner already wrote rides along in brackets. No comparison is derived.
fn exclude_record(rec: &mut ToolRecord, unsupported_key: &str, why: String) {
    let theirs = rec[unsupported_key].as_str().map(str::to_string);
    let full = match theirs {
        Some(t)
            if !t.starts_with(empyrean_validation::adapter::FORCE_MODEL_NOT_SUPPORTED)
                && !t.contains(&why) =>
        {
            format!("{why} (runner: {t})")
        }
        _ => why,
    };
    rec.exclude(unsupported_key, serde_json::json!(full));
}

/// Convert every record's native result and compute its comparison with Horizons, in the
/// harness. A runner writes `<prefix>_native` (a labelled position, propagation rows) or
/// `<prefix>_native_sky` (a labelled sky position, ephemeris rows) and no difference. This
/// converts the position to ICRF about the SSB in au with the engine
/// ([`NativeState::to_icrf_ssb_au`]), and derives, under the names the merge reads, the
/// converted position (`<prefix>_pos_au`) and the offsets from the reference rows
/// (`<prefix>_vs_horizons_km`, `<prefix>_separation_arcsec`, `<prefix>_d_ra_arcsec`,
/// `<prefix>_d_dec_arcsec`, `<prefix>_d_rho_km`). A native record that does not parse is an
/// error that names it, never a skipped row. The engine context is built only when a
/// position is in some basis other than ICRF about the SSB.
fn convert_native_results(
    prefix: &str,
    rows: &[ValidationResult],
    recs: &mut [ToolRecord],
) -> Result<(), Box<dyn std::error::Error>> {
    use empyrean_validation::convert::{
        NativeSky, NativeState, light_time_offset_s, position_offset_km, range_offset_km,
        sky_offsets,
    };
    type SkyRef = (f64, f64, Option<f64>, Option<f64>);
    let mut prop_ref: std::collections::HashMap<(String, i64), [f64; 3]> = Default::default();
    let mut prop_t: std::collections::HashMap<(String, i64), f64> = Default::default();
    // The catalog state each (object, dt) row starts from, for the zero-propagation gate.
    let mut prop_ic: std::collections::HashMap<(String, i64), [f64; 3]> = Default::default();
    let mut eph_ref: std::collections::HashMap<(String, i64, String), SkyRef> = Default::default();
    // The reference instant of each ephemeris row, for the sky-epoch check.
    let mut eph_t: std::collections::HashMap<(String, i64, String), f64> = Default::default();
    for r in rows {
        match r.test_type.as_str() {
            "propagation" => {
                prop_t
                    .entry((r.object.clone(), r.dt_days as i64))
                    .or_insert(r.t_mjd_tdb);
                if let Some(p) = r.ref_pos_au {
                    prop_ref
                        .entry((r.object.clone(), r.dt_days as i64))
                        .or_insert(p);
                }
                if let Some(p) = r.ic_pos_au {
                    prop_ic
                        .entry((r.object.clone(), r.dt_days as i64))
                        .or_insert(p);
                }
            }
            "ephemeris" => {
                if let (Some(ra), Some(dec), Some(obs)) =
                    (r.ref_ra_rad, r.ref_dec_rad, r.observer.clone())
                {
                    eph_t
                        .entry((r.object.clone(), r.dt_days as i64, obs.clone()))
                        .or_insert(r.t_mjd_tdb);
                    eph_ref
                        .entry((r.object.clone(), r.dt_days as i64, obs))
                        .or_insert((ra, dec, r.ref_rho_au, r.ref_light_time_d));
                }
            }
            _ => {}
        }
    }
    let state_key = format!("{prefix}_native");
    let sky_key = format!("{prefix}_native_sky");
    // The tool's adapter: a result from a tool with none is refused by name.
    let adapter = empyrean_validation::adapter::adapter_for(prefix)?;
    // The JPL non-gravitational terms each object needs, from the plan rows' `ic_*` (read raw
    // from SBDB), and the reasons this tool's cells are not compared: the terms it cannot hold
    // (per object) and a sky convention that is not Horizons' astrometric one (the whole tool).
    // JPL's raw model of every catalog object (every `model_pars` name, `AMRAT` and `RHO`
    // included) when the merge was given the SBDB snapshot; else what the plan rows' `ic_*` carry.
    let jpl_terms = JPL_TERMS.with(|t| t.borrow().clone());
    let required: std::collections::HashMap<String, Vec<empyrean_validation::adapter::NgTerm>> =
        rows.iter()
            .filter(|r| r.ic_a1.is_some())
            .map(|r| {
                (
                    r.object.clone(),
                    empyrean_validation::seed::required_terms(
                        [
                            r.ic_a1.unwrap_or(0.0),
                            r.ic_a2.unwrap_or(0.0),
                            r.ic_a3.unwrap_or(0.0),
                        ],
                        r.ic_non_grav_dt,
                        [
                            r.ic_g_alpha.unwrap_or(f64::NAN),
                            r.ic_g_r0.unwrap_or(f64::NAN),
                            r.ic_g_m.unwrap_or(f64::NAN),
                            r.ic_g_n.unwrap_or(f64::NAN),
                            r.ic_g_k.unwrap_or(f64::NAN),
                        ],
                    ),
                )
            })
            .chain(jpl_terms.into_iter().flatten())
            .collect();
    let unsupported_key = format!("{prefix}_unsupported");
    let sky_reason = empyrean_validation::adapter::sky_exclusion(adapter.contract);
    let force_reason = |object: &str| -> Option<String> {
        empyrean_validation::adapter::force_model_exclusion(
            adapter.contract,
            required.get(object).map(Vec::as_slice).unwrap_or(&[]),
        )
    };
    let mut ctx: Option<empyrean::Context> = None;
    // The names the harness derives. A runner file that carries one computed its own comparison
    // with Horizons, which is the harness's alone to make: the merge refuses it by name.
    let derived: Vec<String> = [
        "vs_horizons_km",
        "separation_arcsec",
        "d_ra_arcsec",
        "d_dec_arcsec",
        "d_rho_km",
        "d_light_time_s",
    ]
    .iter()
    .map(|w| format!("{prefix}_{w}"))
    .collect();
    // A runner's own position goes through the labelled conversion, never raw: a propagation
    // record carrying `<prefix>_pos_au` bypassed it. (OD records legitimately carry a fitted
    // position of that name; it is read by the fit comparison with its own labels.)
    let raw_pos = format!("{prefix}_pos_au");
    let mut seen_keys: std::collections::HashSet<String> = Default::default();
    for rec in recs.iter() {
        let tt = rec["test_type"].as_str().unwrap_or("");
        if matches!(tt, "propagation" | "assist") && rec.file_has(&raw_pos) {
            return Err(format!(
                "{prefix}: the runner wrote `{raw_pos}` on a {tt} record; a position is written as \
                 its labelled native result (`{state_key}`) and converted by the harness"
            )
            .into());
        }
        // Two records for one row would be a silent last-wins: refuse by name.
        if matches!(tt, "propagation" | "ephemeris" | "assist") {
            let id = format!(
                "{tt}|{}|{}|{}|{}",
                rec["object"].as_str().unwrap_or(""),
                f64_of(&rec["dt_days"], "dt_days").unwrap_or(0.0),
                rec["observer"].as_str().unwrap_or(""),
                rec["propagation_uncertainty"].as_str().unwrap_or("")
            );
            if !seen_keys.insert(id.clone()) {
                return Err(format!("{prefix}: two runner records for one row ({id})").into());
            }
        }
        if let Some(k) = derived.iter().find(|k| rec.file_has(k)) {
            return Err(format!(
                "{prefix}: the runner wrote `{k}`, a comparison with Horizons; runners write their \
                 native result with labels (`{state_key}` / `{sky_key}`) and the harness derives the comparison"
            )
            .into());
        }
    }
    for rec in recs.iter_mut() {
        let (Some(object), Some(test_type)) = (
            string_of(&rec["object"], "object"),
            string_of(&rec["test_type"], "test_type"),
        ) else {
            continue;
        };
        // A propagation or ephemeris record names its horizon: a missing `dt_days` is not zero.
        let dt = match f64_of(&rec["dt_days"], "dt_days") {
            Some(d) => d as i64,
            None if matches!(test_type.as_str(), "propagation" | "ephemeris" | "assist")
                && (rec.file_has(&state_key) || rec.file_has(&sky_key)) =>
            {
                return Err(format!(
                    "{prefix}: a {test_type} record for {object} has no `dt_days`; refusing to read it as 0"
                )
                .into());
            }
            None => 0,
        };
        let key = |what: &str| format!("{prefix}_{what}");
        // ASSIST's per-arm records are typed `assist`; every arm is a propagation.
        let test_type = if prefix == "assist" && test_type == "assist" {
            "propagation".to_string()
        } else {
            test_type
        };
        match test_type.as_str() {
            // An OD row carries the fit's position at the row epoch the same way, and is
            // converted the same way; it has no Horizons reference to compare with.
            "propagation" | "orbit_determination" => {
                let reference = prop_ref
                    .get(&(object.clone(), dt))
                    .copied()
                    .filter(|_| test_type == "propagation");
                if prefix == "assist" {
                    // ASSIST's standalone arm rows echo the reference they were measured
                    // against; the echo is the row's own, not a lookup of the runner's.
                    if let Some(rf) = reference {
                        rec.derive("horizons_pos_au", serde_json::json!(rf));
                    }
                }
                let native = rec.get_conv(&state_key).filter(|v| !v.is_null()).cloned();
                // The object's JPL force model needs a term this tool cannot hold: its row is
                // excluded by name whether or not the tool ran it, never compared and never
                // silently run under another model. The runner's own words, if any, ride along.
                if test_type == "propagation"
                    && let Some(why) = force_reason(&object)
                {
                    exclude_record(rec, &unsupported_key, why);
                    continue;
                }
                let Some(native) = native else { continue };
                let state = NativeState::from_json(&native)
                    .map_err(|e| format!("{prefix}: {object} dt={dt}: {e}"))?;
                // This tool ran propagation: its epoch (when it reports one) and, at dt = 0 for a
                // tool that starts from a state, its zero-propagation position must be measured.
                if test_type == "propagation" {
                    if adapter.contract.epoch.independent {
                        empyrean_validation::invariants::expect(
                            empyrean_validation::invariants::NATIVE_EPOCH,
                            adapter.contract.id,
                            &object,
                        );
                    }
                    if dt == 0 && adapter.contract.starts_from_state {
                        empyrean_validation::invariants::expect(
                            empyrean_validation::invariants::ZERO_PROPAGATION,
                            adapter.contract.id,
                            &object,
                        );
                    }
                }
                // A fit's position is checked against the contract's fit convention, a
                // propagated one against its propagated-state convention.
                let mut contract = *adapter.contract;
                if test_type == "orbit_determination" {
                    let f = contract.fit_out.ok_or_else(|| {
                        format!("{prefix}: {object}: the tool declares no fitted orbit")
                    })?;
                    contract.state_out = Some(empyrean_validation::adapter::Basis {
                        frame: f.frame,
                        origin: f.origin,
                        scale: f.epoch_scale,
                        dist: empyrean_validation::convert::Dist::Au,
                    });
                }
                // The labels must be the contract's: a missing or different one refuses the
                // result by name (the whole tool, not one row: a label is a property of the runner).
                empyrean_validation::adapter::check_state_labels(&contract, &state)
                    .map_err(|e| format!("{object} dt={dt}: {e}"))?;
                // The epoch the tool reports must be the epoch asked for, to the larger of 50 us
                // and the tool's declared resolution: a result at another time is not a comparison
                // with Horizons at the reference time. The offending row is refused by name; the
                // tool's other rows go on.
                // A TT or UTC epoch, or a basis that is not the catalog's, needs the engine.
                if ctx.is_none()
                    && ((state.frame, state.origin)
                        != (
                            empyrean_validation::jpl_fit::FitFrame::Icrf,
                            empyrean_validation::jpl_fit::FitOrigin::Ssb,
                        )
                        || state.scale != empyrean_validation::convert::Scale::Tdb)
                {
                    ctx = Some(offline_context()?);
                }
                let ce;
                let engine: &dyn empyrean_validation::adapter::Engine = match ctx.as_ref() {
                    Some(c) => {
                        ce = empyrean_validation::adapter::ContextEngine(c);
                        &ce
                    }
                    None => &empyrean_validation::adapter::NoEngine,
                };
                if test_type == "propagation"
                    && let Some(&t) = prop_t.get(&(object.clone(), dt))
                {
                    let off_us = (state
                        .epoch_mjd_tdb(engine)
                        .map_err(|e| format!("{prefix}: {object} dt={dt}: {e}"))?
                        - t)
                        .abs()
                        * 86_400.0
                        * 1e6;
                    let limit = empyrean_validation::adapter::epoch_tolerance_us(&contract);
                    empyrean_validation::invariants::record(
                        empyrean_validation::invariants::Measurement {
                            gate: empyrean_validation::invariants::NATIVE_EPOCH.into(),
                            tool: contract.id.to_string(),
                            object: object.clone(),
                            dt_days: dt as f64,
                            value: off_us,
                            limit,
                            unchecked: !contract.epoch.independent,
                            expected: false,
                        },
                    );
                    if off_us > limit {
                        comparators::refuse(format!(
                            "{prefix}: {object} dt={dt}: the tool's own epoch is {off_us:.1} us from the \
                             reference epoch (limit {limit} us); refusing to compare this row"
                        ));
                        continue;
                    }
                }
                let comparable = empyrean_validation::adapter::engine_outputs(
                    &contract,
                    &empyrean_validation::adapter::NativeResult::State(state),
                    engine,
                )
                .map_err(|e| format!("{prefix}: {object} dt={dt}: {e}"))?;
                let empyrean_validation::adapter::ComparableResult::State { pos_au: pos, .. } =
                    comparable
                else {
                    return Err(format!("{prefix}: {object} dt={dt}: not a state").into());
                };
                rec.derive(&key("pos_au"), serde_json::json!(pos));
                // Zero propagation: at dt = 0 the tool's converted position is the catalog
                // state, to conversion precision. A tool that cannot start from a state is
                // not asked.
                if test_type == "propagation"
                    && dt == 0
                    && contract.starts_from_state
                    && let Some(ic) = prop_ic.get(&(object.clone(), dt))
                {
                    empyrean_validation::invariants::record(
                        empyrean_validation::invariants::Measurement {
                            gate: empyrean_validation::invariants::ZERO_PROPAGATION.into(),
                            tool: contract.id.to_string(),
                            object: object.clone(),
                            dt_days: 0.0,
                            value: position_offset_km(&pos, ic),
                            limit: empyrean_validation::invariants::ZERO_PROPAGATION_LIMIT_KM,
                            unchecked: false,
                            expected: false,
                        },
                    );
                }
                if let Some(rf) = reference {
                    rec.derive(&key("vs_horizons_km"), position_offset_km(&pos, &rf).into());
                }
            }
            "ephemeris" => {
                let native = rec.get_conv(&sky_key).filter(|v| !v.is_null()).cloned();
                if let Some(why) = force_reason(&object) {
                    exclude_record(rec, &unsupported_key, why);
                    continue;
                }
                let Some(native) = native else { continue };
                let obs = rec["observer"].as_str().unwrap_or("").to_string();
                let sky = NativeSky::from_json(&native)
                    .map_err(|e| format!("{prefix}: {object} dt={dt} {obs}: {e}"))?;
                empyrean_validation::adapter::check_sky_labels(adapter.contract, &sky)
                    .map_err(|e| format!("{object} dt={dt} {obs}: {e}"))?;
                // The range and the light time a tool reports for one ray must agree to what the
                // Shapiro delay allows: a range that is the instantaneous one, or taken against
                // the wrong origin, is refused by name here (the tool's other rows go on).
                if let Err(e) = empyrean_validation::adapter::sky_outputs(adapter.contract, &sky) {
                    comparators::refuse(format!(
                        "{prefix}: {object} dt={dt} {obs}: {e}; refusing to compare this row"
                    ));
                    continue;
                }
                let Some(&(rra, rdec, rrho, rlt)) = eph_ref.get(&(object.clone(), dt, obs.clone()))
                else {
                    continue;
                };
                // This tool ran an ephemeris row of this object that has a reference: when it
                // reports a sky epoch of its own, that epoch is measured for the object.
                if adapter.contract.epoch.sky_independent {
                    empyrean_validation::invariants::expect(
                        empyrean_validation::invariants::NATIVE_EPOCH,
                        &format!("{}:sky", adapter.contract.id),
                        &object,
                    );
                }
                // The epoch the tool reports for the sky position (OpenOrb prints its UTC) must be
                // the instant asked for, to the larger of 50 us and half its printed step; the
                // offending row is refused by name and the tool's other rows go on. A tool whose
                // contract says it reports a sky epoch and whose record carries none is refused.
                {
                    let contract = adapter.contract;
                    let t_ref = eph_t.get(&(object.clone(), dt, obs.clone())).copied();
                    match (sky.epoch, contract.epoch.sky_independent, t_ref) {
                        (Some((mjd, scale)), _, Some(t)) => {
                            if ctx.is_none() && scale != empyrean_validation::convert::Scale::Tdb {
                                ctx = Some(offline_context()?);
                            }
                            let ce;
                            let engine: &dyn empyrean_validation::adapter::Engine =
                                match ctx.as_ref() {
                                    Some(c) => {
                                        ce = empyrean_validation::adapter::ContextEngine(c);
                                        &ce
                                    }
                                    None => &empyrean_validation::adapter::NoEngine,
                                };
                            let tdb = scale
                                .to_tdb(mjd, engine)
                                .map_err(|e| format!("{prefix}: {object} dt={dt} {obs}: {e}"))?;
                            let off_us = (tdb - t).abs() * 86_400.0 * 1e6;
                            let limit =
                                empyrean_validation::adapter::sky_epoch_tolerance_us(contract);
                            empyrean_validation::invariants::record(
                                empyrean_validation::invariants::Measurement {
                                    gate: empyrean_validation::invariants::NATIVE_EPOCH.into(),
                                    tool: format!("{}:sky", contract.id),
                                    object: object.clone(),
                                    dt_days: dt as f64,
                                    value: off_us,
                                    limit,
                                    unchecked: !contract.epoch.sky_independent,
                                    expected: false,
                                },
                            );
                            if off_us > limit {
                                comparators::refuse(format!(
                                    "{prefix}: {object} dt={dt} {obs}: the tool's own sky epoch is \
                                     {off_us:.1} us from the reference epoch (limit {limit} us); \
                                     refusing to compare this row"
                                ));
                                continue;
                            }
                        }
                        (None, true, _) => {
                            return Err(format!(
                                "{prefix}: {object} dt={dt} {obs}: the contract declares a sky epoch \
                                 but the record carries none"
                            )
                            .into());
                        }
                        _ => {}
                    }
                }
                // A sky position that differs from Horizons' astrometric one in what it applies
                // (deflection, a Shapiro delay, aberration), or whose object needs a force-model
                // term the tool cannot hold, is not compared: its cells leave the sky card and
                // the row says why.
                if let Some(why) = sky_reason.clone() {
                    exclude_record(rec, &unsupported_key, why);
                    continue;
                }
                let o = sky_offsets(sky.ra_rad(), sky.dec_rad(), rra, rdec);
                rec.derive(&key("separation_arcsec"), o.separation_arcsec.into());
                rec.derive(&key("d_ra_arcsec"), o.d_ra_arcsec.into());
                rec.derive(&key("d_dec_arcsec"), o.d_dec_arcsec.into());
                if let (Some(rho), Some(rr)) = (sky.range_au(), rrho) {
                    rec.derive(&key("d_rho_km"), range_offset_km(rho, rr).into());
                }
                if let (Some(lt), Some(rl)) = (sky.comparable_light_time_d(), rlt) {
                    rec.derive(&key("d_light_time_s"), light_time_offset_s(lt, rl).into());
                }
            }
            _ => {}
        }
    }
    Ok(())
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
    let mut idx: std::collections::HashMap<(String, i64, Option<String>), &ToolRecord> =
        Default::default();
    for a in &recs {
        if let (Some(o), Some(d)) = (a["object"].as_str(), f64_of(&a["dt_days"], "dt_days")) {
            let unc = string_of(&a["propagation_uncertainty"], "propagation_uncertainty");
            put_unique(
                &mut idx,
                (o.to_string(), d as i64, unc),
                a,
                "merge_core_stm",
            )?;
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
    let mut idx: std::collections::HashMap<(String, i64, Option<String>), &ToolRecord> =
        Default::default();
    for a in &recs {
        if let (Some(o), Some(d)) = (a["object"].as_str(), f64_of(&a["dt_days"], "dt_days")) {
            let unc = string_of(&a["propagation_uncertainty"], "propagation_uncertainty");
            put_unique(
                &mut idx,
                (o.to_string(), d as i64, unc),
                a,
                "merge_core_fd_stm",
            )?;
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

/// The ASSIST configuration whose numbers the report's ASSIST panels read: ASSIST's own default
/// (epsilon 1e-9, min_dt 0, initial dt 0.001 d, adaptive mode 1), which is what attaching ASSIST
/// to a REBOUND simulation leaves. It is not adam-assist's looser constructor setting
/// (`assist_asteroid_institute`, epsilon 1e-6), which stays a standalone arm row. Its two arms fold
/// onto the matching core rows so every empyrean-vs-ASSIST panel reads it; the other five arms
/// live only as standalone rows.
const ASSIST_BACKCOMPAT_CONFIG: &str = "assist_default";

/// Read `assist_pos_au` off a raw ASSIST JSON row.
fn assist_pos3(a: &ToolRecord) -> Option<[f64; 3]> {
    array_of::<3>(&a["assist_pos_au"], "assist_pos_au")
}

/// One-line resolved-settings string for a standalone ASSIST arm row's `notes`,
/// built from the runner's `assist_config_settings` (read back off the sim after
/// attach + config). The report reads this to render the per-configuration
/// provenance without a schema field for it.
fn assist_settings_note(a: &ToolRecord) -> String {
    let s = &a["assist_config_settings"];
    if !s.is_object() {
        return String::new();
    }
    format!(
        "config={} integrator={} epsilon={} min_dt={} adaptive_mode={} initial_dt={} (assist {} rebound {})",
        s["config"].as_str().unwrap_or("?"),
        s["integrator"].as_str().unwrap_or("?"),
        f64_of(&s["ias15_epsilon"], "ias15_epsilon").unwrap_or(f64::NAN),
        f64_of(&s["ias15_min_dt"], "ias15_min_dt").unwrap_or(f64::NAN),
        s["ias15_adaptive_mode"].as_str().unwrap_or("?"),
        f64_of(&s["initial_dt"], "initial_dt").unwrap_or(f64::NAN),
        s["assist_version"].as_str().unwrap_or("?"),
        s["rebound_version"].as_str().unwrap_or("?"),
    )
}

/// Snapshot of a core empyrean f64 propagation row, folded onto the standalone
/// ASSIST arm rows: propagated position (AU), wall-clock (ms), and population.
type CoreF64Snapshot = ([f64; 3], Option<f64>, String);

/// The keys `runners/assist/run_assist.py` (`unsupported_rows`) writes on a record it declined
/// itself. A runner-declined record is taken with these keys only; a record the harness excluded
/// itself ([`exclude_record`]) is taken whole ([`ToolRecord::fold_declined`]). A test in
/// `runners/assist/tests` keeps this list equal to the runner's.
const ASSIST_DECLINED_KEYS: &[&str] = &[
    "object",
    "population",
    "epoch_mjd_tdb",
    "dt_days",
    "t_mjd_tdb",
    "force_model",
    "test_type",
    "propagation_uncertainty",
    "assist_config",
    "variational",
    "assist_unsupported",
    "timestamp",
    "notes",
    "source_version",
    "assist_version",
    "rebound_version",
    "assist_config_settings",
];

/// Fold the ASSIST channel onto the core reference and append the standalone
/// per-arm rows. Two things happen:
///
/// 1. **Backward-compatible fold.** The `assist_default` arms (ASSIST's own default, the
///    configuration the report's ASSIST panels read) fold onto the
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
/// A record ASSIST did not run (`assist_unsupported`: its own reason, a self-perturber or a
/// DT term, or the harness's force-model exclusion, Bennu's AMRAT and RHO) is a named non-run
/// whatever arm it names: step 1b folds its reason, release and run stamps into
/// `tool_unsupported` and `tool_run` on EVERY reference row of its object and horizon, through
/// [`record_tool_config`], and takes it ([`ToolRecord::fold_declined`]: what ASSIST computed for
/// an excluded row stays in its file). Step 2 appends no arm row for it, since an arm row without
/// a time reads as a capped FAIL.
///
/// Returns the number of rows folded onto the core reference (the backward-compat
/// count) and the number of standalone per-arm rows appended; the outcome
/// records both as merge paths.
fn merge_assist(
    rows: &mut Vec<ValidationResult>,
    path: &std::path::Path,
) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let mut assist = read_tool_records(path)?;
    convert_native_results("assist", rows, &mut assist)?;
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

    // 1. Backward-compatible fold onto core rows (the `assist_default` config only).
    let mut idx: std::collections::HashMap<(String, i64, String), &ToolRecord> = Default::default();
    for a in &assist {
        // A named non-run is folded by step 1b, onto every reference row; none of its numbers
        // (ASSIST ran Bennu) is paired here.
        if a["assist_unsupported"].is_string() {
            continue;
        }
        if let (Some(o), Some(d), Some(arm)) = (
            a["object"].as_str(),
            f64_of(&a["dt_days"], "dt_days"),
            a["propagation_uncertainty"].as_str(),
        ) {
            put_unique(
                &mut idx,
                (o.to_string(), d as i64, arm.to_string()),
                a,
                "merge_assist",
            )?;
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
        r.assist_vs_horizons_km = f64_of(&a["assist_vs_horizons_km"], "assist_vs_horizons_km");
        r.assist_time_ms = f64_of(&a["assist_time_ms"], "assist_time_ms");
        r.assist_call_time_ms = f64_of(&a["assist_call_time_ms"], "assist_call_time_ms");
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

    // 1b. Named non-runs: each record's reason, release and run stamps onto every reference row
    // of its object and horizon (each uncertainty method, not only the arms step 1 pairs). Hosted
    // run 4: only the back-compat config's reason reached the rows, on 51 of Bennu's 119, and no
    // record was taken, so ci-check named all 918 UNMATCHED. A record whose object and horizon
    // has no reference row is not taken, and is named.
    let mut declined: std::collections::HashMap<(String, i64), Vec<&ToolRecord>> =
        Default::default();
    for a in &assist {
        if !a["assist_unsupported"].is_string() {
            continue;
        }
        if let (Some(o), Some(d)) = (a["object"].as_str(), f64_of(&a["dt_days"], "dt_days")) {
            declined
                .entry((o.to_string(), d as i64))
                .or_default()
                .push(a);
        }
    }
    let mut landed: std::collections::HashSet<(String, i64)> = Default::default();
    for r in rows.iter_mut() {
        if r.test_type != "propagation" || r.channel == "assist" {
            continue;
        }
        let key = (r.object.clone(), r.dt_days as i64);
        let Some(recs) = declined.get(&key) else {
            continue;
        };
        for a in recs {
            record_tool_config(r, "assist", a, "assist");
        }
        landed.insert(key);
        n_folded += 1;
    }
    for (key, recs) in &declined {
        if landed.contains(key) {
            for a in recs {
                a.fold_declined("assist_unsupported", ASSIST_DECLINED_KEYS)?;
            }
        }
    }

    // 2. Standalone per-arm rows (all six arms), appended as channel="assist".
    let mut appended: Vec<ValidationResult> = Vec::new();
    for a in &assist {
        let (Some(object), Some(dt), Some(arm)) = (
            a["object"].as_str(),
            f64_of(&a["dt_days"], "dt_days"),
            a["propagation_uncertainty"].as_str(),
        ) else {
            continue;
        };
        if a["assist_unsupported"].is_string() {
            // Not run: its reason is on the reference rows (step 1b), not an arm row.
            continue;
        }
        let key = (object.to_string(), dt as i64);
        let variational = bool_of(&a["variational"], "variational").unwrap_or(arm.ends_with("_on"));
        let mut row = ValidationResult::empty();
        row.object = object.to_string();
        row.channel = "assist".to_string();
        row.test_type = "propagation".to_string();
        row.propagation_uncertainty = Some(arm.to_string());
        row.force_model = a["force_model"].as_str().unwrap_or("full").to_string();
        row.epoch_mjd_tdb = f64_of(&a["epoch_mjd_tdb"], "epoch_mjd_tdb").unwrap_or(0.0);
        row.dt_days = dt;
        row.t_mjd_tdb = f64_of(&a["t_mjd_tdb"], "t_mjd_tdb").unwrap_or(0.0);
        row.population = string_of(&a["population"], "population")
            .or_else(|| core_f64.get(&key).map(|(_, _, p)| p.clone()))
            .unwrap_or_default();
        row.assist_vs_horizons_km = f64_of(&a["assist_vs_horizons_km"], "assist_vs_horizons_km");
        row.assist_time_ms = f64_of(&a["assist_time_ms"], "assist_time_ms");
        row.assist_call_time_ms = f64_of(&a["assist_call_time_ms"], "assist_call_time_ms");
        if let Some(stm) = parse_stm_6x6(&a["assist_stm"]) {
            row.assist_stm = Some(stm);
        }
        fold_assist_fields(&mut row, a);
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
    check_fit_labels("findorb", "fo_state_frame", &fo)?;
    // Key on (object, test_type) so the optical find_orb fit attaches to the
    // `orbit_determination` row and the radar-augmented fit (find_orb run over
    // the fixtures/psv-radar/ files, which carry the ADES <radar> table)
    // attaches to the `orbit_determination_radar` row — same object, distinct
    // fit. Older single-pass find_orb files omit `test_type`; default those to
    // the optical OD for backward compatibility.
    let mut idx: std::collections::HashMap<(String, String), &ToolRecord> = Default::default();
    for f in &fo {
        if let Some(o) = f["object"].as_str() {
            let tt = f["test_type"]
                .as_str()
                .unwrap_or("orbit_determination")
                .to_string();
            // find_orb's propagation and ephemeris records belong to `merge_findorb_ephem`; keyed
            // here by (object, test type) they would collapse every horizon onto the last.
            if !empyrean_validation::schema::test_types::is_orbit_determination(&tt) {
                continue;
            }
            put_unique(&mut idx, (o.to_string(), tt), f, "merge_findorb")?;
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
        r.findorb_rms_residual = f64_of(&f["fo_rms_residual"], "fo_rms_residual");
        r.findorb_n_obs_used = u32_of(&f["fo_n_obs_used"], "fo_n_obs_used");
        r.findorb_time_ms = f64_of(&f["fo_time_ms"], "fo_time_ms");
        r.findorb_n_obs_rejected = u32_of(&f["fo_n_obs_rejected"], "fo_n_obs_rejected");
        record_tool_config(r, "findorb", f, "fo");
        fold_findorb_fields(r, f);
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
    let mut oo = read_tool_records(path)?;
    convert_native_results("oorb", rows, &mut oo)?;
    let mut prop_idx: std::collections::HashMap<(String, i64), &ToolRecord> = Default::default();
    let mut eph_idx: std::collections::HashMap<(String, i64, String), &ToolRecord> =
        Default::default();
    // Every other test type, by (object, test_type, uncertainty tag): version / settings / reason
    // only. The plan carries an object's OD row plain and method-tagged; each record lands on
    // exactly one of them.
    let mut other_idx: std::collections::HashMap<(String, String, String), &ToolRecord> =
        Default::default();
    for o in &oo {
        let Some(name) = o["object"].as_str() else {
            continue;
        };
        let dt = f64_of(&o["dt_days"], "dt_days").unwrap_or(0.0);
        match o["test_type"].as_str() {
            Some("propagation") => {
                put_unique(
                    &mut prop_idx,
                    (name.to_string(), dt as i64),
                    o,
                    "merge_oorb",
                )?;
            }
            Some("ephemeris") => {
                if let Some(obs) = o["observer"].as_str() {
                    put_unique(
                        &mut eph_idx,
                        (name.to_string(), dt as i64, obs.to_string()),
                        o,
                        "merge_oorb",
                    )?;
                }
            }
            Some(tt) => {
                put_unique(
                    &mut other_idx,
                    (
                        name.to_string(),
                        tt.to_string(),
                        o["propagation_uncertainty"]
                            .as_str()
                            .unwrap_or("")
                            .to_string(),
                    ),
                    o,
                    "merge_oorb",
                )?;
            }
            None => {}
        }
    }
    let mut n = 0;
    for r in rows.iter_mut() {
        match r.test_type.as_str() {
            "propagation" => {
                let Some(o) = prop_idx.get(&(r.object.clone(), r.dt_days as i64)) else {
                    continue;
                };
                r.oorb_vs_horizons_km = f64_of(&o["oorb_vs_horizons_km"], "oorb_vs_horizons_km");
                r.oorb_time_ms = f64_of(&o["oorb_time_ms"], "oorb_time_ms");
                if let (Some(emp), Some(oo_pos)) = (
                    &r.emp_pos_au,
                    array_of::<3>(&o["oorb_pos_au"], "oorb_pos_au"),
                ) {
                    let dx = emp[0] - oo_pos[0];
                    let dy = emp[1] - oo_pos[1];
                    let dz = emp[2] - oo_pos[2];
                    r.emp_vs_oorb_km = Some(
                        (dx * dx + dy * dy + dz * dz).sqrt() * empyrean_validation::compare::AU_KM,
                    );
                }
                record_tool_config(r, "oorb", o, "oorb");
                fold_oorb_fields(r, o);
                n += 1;
            }
            "ephemeris" => {
                let Some(obs) = r.observer.as_deref() else {
                    continue;
                };
                let key = (r.object.clone(), r.dt_days as i64, obs.to_string());
                let Some(o) = eph_idx.get(&key) else { continue };
                r.oorb_separation_arcsec =
                    f64_of(&o["oorb_separation_arcsec"], "oorb_separation_arcsec");
                r.oorb_d_ra_arcsec = f64_of(&o["oorb_d_ra_arcsec"], "oorb_d_ra_arcsec");
                r.oorb_d_dec_arcsec = f64_of(&o["oorb_d_dec_arcsec"], "oorb_d_dec_arcsec");
                r.oorb_d_rho_km = f64_of(&o["oorb_d_rho_km"], "oorb_d_rho_km");
                r.oorb_time_ms = f64_of(&o["oorb_time_ms"], "oorb_time_ms");
                record_tool_config(r, "oorb", o, "oorb");
                fold_oorb_fields(r, o);
                n += 1;
            }
            tt => {
                // OpenOrb runs no orbit determination: its record for such a row
                // carries only its version, settings and the named reason it did
                // not run, folded like every other tool's. Not counted as a
                // measured row.
                if let Some(o) = other_idx.get(&(
                    r.object.clone(),
                    tt.to_string(),
                    r.propagation_uncertainty.clone().unwrap_or_default(),
                )) {
                    record_tool_config(r, "oorb", o, "oorb");
                    fold_oorb_fields(r, o);
                }
            }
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
    let mut idx: std::collections::HashMap<String, &ToolRecord> = Default::default();
    for f in &of {
        if let Some(o) = f["object"].as_str() {
            put_unique(&mut idx, o.to_string(), f, "merge_orbfit")?;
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
        r.orbfit_rms_arcsec = f64_of(&f["orbfit_rms_arcsec"], "orbfit_rms_arcsec");
        r.orbfit_n_obs_used = u32_of(&f["orbfit_n_obs_used"], "orbfit_n_obs_used");
        r.orbfit_n_obs_rejected = u32_of(&f["orbfit_n_obs_rejected"], "orbfit_n_obs_rejected");
        r.orbfit_time_ms = f64_of(&f["orbfit_time_ms"], "orbfit_time_ms");
        r.orbfit_error = string_of(&f["orbfit_error"], "orbfit_error");
        r.orbfit_error_kind = string_of(&f["orbfit_error_kind"], "orbfit_error_kind");
        record_tool_config(r, "orbfit", f, "orbfit");
        fold_orbfit_fields(r, f);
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
/// Refuse, by name, a fitted-state label (`<key>`, `<frame>/<origin>`) that is not the tool's
/// contract's. Every record carrying one is checked.
fn check_fit_labels(
    tool: &str,
    key: &str,
    recs: &[ToolRecord],
) -> Result<(), Box<dyn std::error::Error>> {
    let contract = empyrean_validation::adapter::adapter_for(tool)?.contract;
    for f in recs {
        if let Some(label) = f[key].as_str() {
            empyrean_validation::adapter::check_fit_state_label(contract, label)
                .map_err(|e| format!("{}: {e}", f["object"].as_str().unwrap_or("?")))?;
        }
    }
    Ok(())
}

/// Insert a runner record under its key; a second record for the same key is refused by name
/// instead of silently replacing the first (last wins).
fn put_unique<K: std::hash::Hash + Eq + std::fmt::Debug, V>(
    map: &mut std::collections::HashMap<K, V>,
    key: K,
    val: V,
    merge: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    if map.contains_key(&key) {
        return Err(format!(
            "{merge}: two runner records for one key {key:?}; refusing to let one overwrite the other"
        )
        .into());
    }
    map.insert(key, val);
    Ok(())
}

fn merge_layup(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    let lu = read_tool_records(path)?;
    check_fit_labels("layup", "layup_state_frame", &lu)?;
    let mut idx: std::collections::HashMap<String, &ToolRecord> = Default::default();
    for f in &lu {
        if let Some(o) = f["object"].as_str() {
            put_unique(&mut idx, o.to_string(), f, "merge_layup")?;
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
        r.layup_chi2 = f64_of(&f["layup_chi2"], "layup_chi2");
        r.layup_reduced_chi2 = f64_of(&f["layup_reduced_chi2"], "layup_reduced_chi2");
        r.layup_n_obs_used = u32_of(&f["layup_n_obs_used"], "layup_n_obs_used");
        r.layup_converged = bool_of(&f["layup_converged"], "layup_converged");
        r.layup_flag = i32_of(&f["layup_flag"], "layup_flag");
        r.layup_flag_name = string_of(&f["layup_flag_name"], "layup_flag_name");
        r.layup_flag_meaning = string_of(&f["layup_flag_meaning"], "layup_flag_meaning");
        r.layup_time_ms = f64_of(&f["layup_time_ms"], "layup_time_ms");
        record_tool_config(r, "layup", f, "layup");
        fold_layup_fields(r, f);
        n += 1;
    }
    Ok(n)
}

/// Fold the adam-core (Python package) runner fields the schema carries onto a row (generated from the
/// runner-field table; every key is read, null or not, so the ledger sees it).
fn fold_adam_core_fields(r: &mut ValidationResult, o: &ToolRecord) {
    o.mark_folded();
    carry_run_stamps(r, "adam-core", o);
    r.adam_core_pos_au = array_of::<3>(&o["adam_core_pos_au"], "adam_core_pos_au");
    r.adam_core_force_model = string_of(&o["adam_core_force_model"], "adam_core_force_model");
    r.adam_core_propagator = string_of(&o["adam_core_propagator"], "adam_core_propagator");
    r.adam_core_epsilon = f64_of(&o["adam_core_epsilon"], "adam_core_epsilon");
    r.adam_core_adaptive_mode = u32_of(&o["adam_core_adaptive_mode"], "adam_core_adaptive_mode");
    r.adam_core_models = strings_of(&o["adam_core_models"], "adam_core_models");
    r.adam_core_profile = string_of(&o["adam_core_profile"], "adam_core_profile");
    r.adam_core_sigma_fill = string_of(&o["adam_core_sigma_fill"], "adam_core_sigma_fill");
    r.adam_core_n_obs_dropped_spacebased = u32_of(
        &o["adam_core_n_obs_dropped_spacebased"],
        "adam_core_n_obs_dropped_spacebased",
    );
    r.adam_core_dropped_stations = strings_of(
        &o["adam_core_dropped_stations"],
        "adam_core_dropped_stations",
    );
    r.adam_core_status_code = string_of(&o["adam_core_status_code"], "adam_core_status_code");
    r.adam_core_iterations = u32_of(&o["adam_core_iterations"], "adam_core_iterations");
    r.adam_core_arc_length_days =
        f64_of(&o["adam_core_arc_length_days"], "adam_core_arc_length_days");
    r.adam_core_state_bcart_eq =
        array_of::<6>(&o["adam_core_state_bcart_eq"], "adam_core_state_bcart_eq");
    r.adam_core_epoch_mjd_tdb = f64_of(&o["adam_core_epoch_mjd_tdb"], "adam_core_epoch_mjd_tdb");
    r.adam_core_cov = matrix6_of(&o["adam_core_cov"], "adam_core_cov");
    r.adam_core_timed_out = bool_of(&o["adam_core_timed_out"], "adam_core_timed_out");
    r.adam_core_wall_s = f64_of(&o["adam_core_wall_s"], "adam_core_wall_s");
}

/// Fold the adam-core (Rust API) runner fields the schema carries onto a row (generated from the
/// runner-field table; every key is read, null or not, so the ledger sees it).
fn fold_adam_core_rust_fields(r: &mut ValidationResult, o: &ToolRecord) {
    o.mark_folded();
    carry_run_stamps(r, "adam-core-rust", o);
    r.adam_core_rust_pos_au = array_of::<3>(&o["adam_core_rust_pos_au"], "adam_core_rust_pos_au");
    r.adam_core_rust_force_model = string_of(
        &o["adam_core_rust_force_model"],
        "adam_core_rust_force_model",
    );
    r.adam_core_rust_propagator =
        string_of(&o["adam_core_rust_propagator"], "adam_core_rust_propagator");
    r.adam_core_rust_n_obs_parsed = u32_of(
        &o["adam_core_rust_n_obs_parsed"],
        "adam_core_rust_n_obs_parsed",
    );
    r.adam_core_rust_profile = string_of(&o["adam_core_rust_profile"], "adam_core_rust_profile");
    r.adam_core_rust_sigma_fill =
        string_of(&o["adam_core_rust_sigma_fill"], "adam_core_rust_sigma_fill");
    r.adam_core_rust_n_obs_dropped_spacebased = u32_of(
        &o["adam_core_rust_n_obs_dropped_spacebased"],
        "adam_core_rust_n_obs_dropped_spacebased",
    );
    r.adam_core_rust_dropped_stations = strings_of(
        &o["adam_core_rust_dropped_stations"],
        "adam_core_rust_dropped_stations",
    );
    r.adam_core_rust_status_code = string_of(
        &o["adam_core_rust_status_code"],
        "adam_core_rust_status_code",
    );
    r.adam_core_rust_iterations =
        u32_of(&o["adam_core_rust_iterations"], "adam_core_rust_iterations");
    r.adam_core_rust_arc_length_days = f64_of(
        &o["adam_core_rust_arc_length_days"],
        "adam_core_rust_arc_length_days",
    );
    r.adam_core_rust_state_bcart_eq = array_of::<6>(
        &o["adam_core_rust_state_bcart_eq"],
        "adam_core_rust_state_bcart_eq",
    );
    r.adam_core_rust_epoch_mjd_tdb = f64_of(
        &o["adam_core_rust_epoch_mjd_tdb"],
        "adam_core_rust_epoch_mjd_tdb",
    );
    r.adam_core_rust_cov = matrix6_of(&o["adam_core_rust_cov"], "adam_core_rust_cov");
    r.adam_core_rust_timed_out =
        bool_of(&o["adam_core_rust_timed_out"], "adam_core_rust_timed_out");
    r.adam_core_rust_wall_s = f64_of(&o["adam_core_rust_wall_s"], "adam_core_rust_wall_s");
}

/// Fold the ASSIST standalone arm rows runner fields the schema carries onto a row (generated from the
/// runner-field table; every key is read, null or not, so the ledger sees it).
fn fold_assist_fields(r: &mut ValidationResult, o: &ToolRecord) {
    o.mark_folded();
    // The arm row carries the release it ran, like the reference rows step 1 folds onto
    // (`assist_version` into `tool_versions`): every arm, not only the back-compat config's.
    record_tool_config(r, "assist", o, "assist");
    r.assist_a1 = f64_of(&o["a1"], "a1");
    r.assist_a2 = f64_of(&o["a2"], "a2");
    r.assist_a3 = f64_of(&o["a3"], "a3");
    r.assist_has_nongrav = bool_of(&o["has_nongrav"], "has_nongrav");
    r.assist_horizons_pos_au = array_of::<3>(&o["horizons_pos_au"], "horizons_pos_au");
    r.assist_config = string_of(&o["assist_config"], "assist_config");
    r.assist_rebound_version = string_of(&o["rebound_version"], "rebound_version");
    r.assist_status = string_of(&o["status"], "status");
    r.assist_fail_reason = string_of(&o["assist_fail_reason"], "assist_fail_reason");
    r.assist_fail_elapsed_s = f64_of(&o["assist_fail_elapsed_s"], "assist_fail_elapsed_s");
    r.assist_fail_cap_s = f64_of(&o["assist_fail_cap_s"], "assist_fail_cap_s");
}

/// Fold the find_orb OD fit runner fields the schema carries onto a row (generated from the
/// runner-field table; every key is read, null or not, so the ledger sees it).
fn fold_findorb_fields(r: &mut ValidationResult, o: &ToolRecord) {
    o.mark_folded();
    carry_run_stamps(r, "findorb", o);
    r.findorb_state_frame = string_of(&o["fo_state_frame"], "fo_state_frame");
    r.findorb_elements = map_of(&o["fo_elements"], "fo_elements", |v| Some(v.clone()));
    r.findorb_state_vector = array_of::<6>(&o["fo_state_vector"], "fo_state_vector");
    r.findorb_covariance_6x6 = matrix6_of(&o["fo_covariance_6x6"], "fo_covariance_6x6");
    r.findorb_epoch_jd_tt = f64_of(&o["fo_epoch_jd_tt"], "fo_epoch_jd_tt");
    r.findorb_n_obs_total = u32_of(&o["fo_n_obs_total"], "fo_n_obs_total");
    r.findorb_weighted_rms_residual =
        f64_of(&o["fo_weighted_rms_residual"], "fo_weighted_rms_residual");
    r.findorb_error = string_of(&o["fo_error"], "fo_error");
}

/// Fold the find_orb propagation rows runner fields the schema carries onto a row (generated from the
/// runner-field table; every key is read, null or not, so the ledger sees it).
fn fold_findorb_geo_fields(r: &mut ValidationResult, o: &ToolRecord) {
    o.mark_folded();
    carry_run_stamps(r, "findorb", o);
    r.findorb_geo_vel_au_d = array_of::<3>(&o["fo_geo_vel_au_d"], "fo_geo_vel_au_d");
}

/// Fold the GRSS runner fields the schema carries onto a row (generated from the
/// runner-field table; every key is read, null or not, so the ledger sees it).
fn fold_grss_fields(r: &mut ValidationResult, o: &ToolRecord) {
    o.mark_folded();
    carry_run_stamps(r, "grss", o);
    r.grss_state_frame = string_of(&o["grss_state_frame"], "grss_state_frame");
    r.grss_cov = matrix6_of(&o["grss_cov"], "grss_cov");
    r.grss_od_nongrav_gravity_only = bool_of(
        &o["grss_od_nongrav_gravity_only"],
        "grss_od_nongrav_gravity_only",
    );
    r.grss_od_nongrav_a = array_of::<3>(&o["grss_od_nongrav_a"], "grss_od_nongrav_a");
    r.grss_od_nongrav_g = array_of::<5>(&o["grss_od_nongrav_g"], "grss_od_nongrav_g");
    r.grss_od_nongrav_dt_modelled = bool_of(
        &o["grss_od_nongrav_dt_modelled"],
        "grss_od_nongrav_dt_modelled",
    );
    r.grss_od_start = comparators::record_of(&o["grss_od_start"], "grss_od_start");
    r.grss_pos_au = array_of::<3>(&o["grss_pos_au"], "grss_pos_au");
    r.grss_vel_au_d = array_of::<3>(&o["grss_vel_au_d"], "grss_vel_au_d");
    r.grss_epoch_mjd_tdb = f64_of(&o["grss_epoch_mjd_tdb"], "grss_epoch_mjd_tdb");
    r.grss_iterations = u32_of(&o["grss_iterations"], "grss_iterations");
    r.grss_weighted_rms = f64_of(&o["grss_weighted_rms"], "grss_weighted_rms");
    r.grss_rms_ra_arcsec = f64_of(&o["grss_rms_ra_arcsec"], "grss_rms_ra_arcsec");
    r.grss_rms_dec_arcsec = f64_of(&o["grss_rms_dec_arcsec"], "grss_rms_dec_arcsec");
}

/// Fold the kete runner fields the schema carries onto a row (generated from the
/// runner-field table; every key is read, null or not, so the ledger sees it).
fn fold_kete_fields(r: &mut ValidationResult, o: &ToolRecord) {
    o.mark_folded();
    carry_run_stamps(r, "kete", o);
    r.kete_od_fit_cov = matrix6_of(&o["kete_od_fit_cov"], "kete_od_fit_cov");
    r.kete_od_nongrav_gravity_only = bool_of(
        &o["kete_od_nongrav_gravity_only"],
        "kete_od_nongrav_gravity_only",
    );
    r.kete_od_nongrav_a = array_of::<3>(&o["kete_od_nongrav_a"], "kete_od_nongrav_a");
    r.kete_od_nongrav_g = array_of::<5>(&o["kete_od_nongrav_g"], "kete_od_nongrav_g");
    r.kete_od_nongrav_dt_modelled = bool_of(
        &o["kete_od_nongrav_dt_modelled"],
        "kete_od_nongrav_dt_modelled",
    );
    r.kete_od_fit_vel_au_d = array_of::<3>(&o["kete_od_fit_vel_au_d"], "kete_od_fit_vel_au_d");
    r.kete_od_fit_pos_au = array_of::<3>(&o["kete_od_fit_pos_au"], "kete_od_fit_pos_au");
    r.kete_od_fit_frame = string_of(&o["kete_od_fit_frame"], "kete_od_fit_frame");
    r.kete_od_fit_origin = string_of(&o["kete_od_fit_origin"], "kete_od_fit_origin");
    r.kete_pos_au = array_of::<3>(&o["kete_pos_au"], "kete_pos_au");
    r.kete_vs_horizons_km = f64_of(&o["kete_vs_horizons_km"], "kete_vs_horizons_km");
    r.kete_separation_arcsec = f64_of(&o["kete_separation_arcsec"], "kete_separation_arcsec");
    r.kete_d_ra_arcsec = f64_of(&o["kete_d_ra_arcsec"], "kete_d_ra_arcsec");
    r.kete_d_dec_arcsec = f64_of(&o["kete_d_dec_arcsec"], "kete_d_dec_arcsec");
    r.kete_d_rho_km = f64_of(&o["kete_d_rho_km"], "kete_d_rho_km");
    r.kete_od_converged = bool_of(&o["kete_od_converged"], "kete_od_converged");
    r.kete_od_rms_ra_arcsec = f64_of(&o["kete_od_rms_ra_arcsec"], "kete_od_rms_ra_arcsec");
    r.kete_od_rms_dec_arcsec = f64_of(&o["kete_od_rms_dec_arcsec"], "kete_od_rms_dec_arcsec");
    r.kete_od_rms_weighted = f64_of(&o["kete_od_rms_weighted"], "kete_od_rms_weighted");
    r.kete_od_n_records = u32_of(&o["kete_od_n_records"], "kete_od_n_records");
    r.kete_od_n_obs_ingested = u32_of(&o["kete_od_n_obs_ingested"], "kete_od_n_obs_ingested");
    r.kete_od_dropped = map_of(&o["kete_od_dropped"], "kete_od_dropped", |v| {
        v.as_u64().and_then(|n| u32::try_from(n).ok())
    });
    r.kete_od_n_obs_used = u32_of(&o["kete_od_n_obs_used"], "kete_od_n_obs_used");
    r.kete_od_fit_epoch_mjd_tdb =
        f64_of(&o["kete_od_fit_epoch_mjd_tdb"], "kete_od_fit_epoch_mjd_tdb");
    r.kete_od_error = string_of(&o["kete_od_error"], "kete_od_error");
}

/// Fold the jorbit runner fields the schema carries onto a row (generated from the
/// runner-field table; every key is read, null or not, so the ledger sees it).
fn fold_jorbit_fields(r: &mut ValidationResult, o: &ToolRecord) {
    o.mark_folded();
    carry_run_stamps(r, "jorbit", o);
    r.jorbit_pos_au = array_of::<3>(&o["jorbit_pos_au"], "jorbit_pos_au");
    r.jorbit_vs_horizons_km = f64_of(&o["jorbit_vs_horizons_km"], "jorbit_vs_horizons_km");
    r.jorbit_separation_arcsec = f64_of(&o["jorbit_separation_arcsec"], "jorbit_separation_arcsec");
    r.jorbit_d_ra_arcsec = f64_of(&o["jorbit_d_ra_arcsec"], "jorbit_d_ra_arcsec");
    r.jorbit_d_dec_arcsec = f64_of(&o["jorbit_d_dec_arcsec"], "jorbit_d_dec_arcsec");
}

/// Fold the layup runner fields the schema carries onto a row (generated from the
/// runner-field table; every key is read, null or not, so the ledger sees it).
fn fold_layup_fields(r: &mut ValidationResult, o: &ToolRecord) {
    o.mark_folded();
    carry_run_stamps(r, "layup", o);
    r.layup_state_frame = string_of(&o["layup_state_frame"], "layup_state_frame");
    r.layup_cov_bcart_eq = matrix6_of(&o["layup_cov_bcart_eq"], "layup_cov_bcart_eq");
    r.layup_state_bcart_eq = array_of::<6>(&o["layup_state_bcart_eq"], "layup_state_bcart_eq");
    r.layup_epoch_mjd_tdb = f64_of(&o["layup_epoch_mjd_tdb"], "layup_epoch_mjd_tdb");
    r.layup_niter = u32_of(&o["layup_niter"], "layup_niter");
    r.layup_method = string_of(&o["layup_method"], "layup_method");
    r.layup_nongrav_adopted = map_of(&o["layup_nongrav_adopted"], "layup_nongrav_adopted", |v| {
        v.as_f64()
    });
    r.layup_sigma_source = map_of(&o["layup_sigma_source"], "layup_sigma_source", |v| {
        Some(v.clone())
    });
    r.layup_error = string_of(&o["layup_error"], "layup_error");
}

/// Fold the OpenOrb runner fields the schema carries onto a row (generated from the
/// runner-field table; every key is read, null or not, so the ledger sees it).
fn fold_oorb_fields(r: &mut ValidationResult, o: &ToolRecord) {
    o.mark_folded();
    carry_run_stamps(r, "oorb", o);
    r.oorb_model_note = string_of(&o["oorb_model_note"], "oorb_model_note");
}

/// Fold the OrbFit runner fields the schema carries onto a row (generated from the
/// runner-field table; every key is read, null or not, so the ledger sees it).
fn fold_orbfit_fields(r: &mut ValidationResult, o: &ToolRecord) {
    o.mark_folded();
    carry_run_stamps(r, "orbfit", o);
    r.orbfit_covariance_frame = string_of(&o["orbfit_covariance_frame"], "orbfit_covariance_frame");
    r.orbfit_epoch_scale = string_of(&o["orbfit_epoch_scale"], "orbfit_epoch_scale");
    r.orbfit_epoch_mjd_tt = f64_of(&o["orbfit_epoch_mjd_tt"], "orbfit_epoch_mjd_tt");
    r.orbfit_orbit_pos_au = array_of::<3>(&o["orbfit_orbit_pos_au"], "orbfit_orbit_pos_au");
    r.orbfit_orbit_vel_au_d = array_of::<3>(&o["orbfit_orbit_vel_au_d"], "orbfit_orbit_vel_au_d");
    r.orbfit_epoch_mjd_tdb = f64_of(&o["orbfit_epoch_mjd_tdb"], "orbfit_epoch_mjd_tdb");
    r.orbfit_covariance_6x6 = matrix6_of(&o["orbfit_covariance_6x6"], "orbfit_covariance_6x6");
    r.orbfit_n_obs_total = u32_of(&o["orbfit_n_obs_total"], "orbfit_n_obs_total");
    r.orbfit_is_nongrav = bool_of(&o["orbfit_is_nongrav"], "orbfit_is_nongrav");
    r.orbfit_nongrav_a = f64s_of(&o["orbfit_nongrav_a"], "orbfit_nongrav_a");
    r.orbfit_error_model = string_of(&o["orbfit_error_model"], "orbfit_error_model");
    r.orbfit_left_out_naif = i32s_of(&o["orbfit_left_out_naif"], "orbfit_left_out_naif");
    r.orbfit_seed_origin = string_of(&o["orbfit_seed_origin"], "orbfit_seed_origin");
    r.orbfit_od_start = comparators::record_of(&o["orbfit_od_start"], "orbfit_od_start");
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
/// A runner's own fields (`timestamp`, `source_version`, `notes`, `force_model`, `epoch_mjd_tdb`,
/// `t_mjd_tdb`) carried on the row under the tool's name: they are the tool's, not the plan's, so
/// they are read, never exempted.
fn carry_run_stamps(r: &mut ValidationResult, tool: &str, o: &ToolRecord) {
    for key in comparators::RUNNER_OWNED_KEYS {
        let text = match &o[*key] {
            serde_json::Value::Null => continue,
            serde_json::Value::String(s) => s.clone(),
            v => v.to_string(),
        };
        r.tool_run
            .get_or_insert_with(Default::default)
            .entry(tool.to_string())
            .or_default()
            .insert((*key).to_string(), text);
    }
}

fn record_tool_config(r: &mut ValidationResult, tool: &str, o: &ToolRecord, prefix: &str) {
    carry_run_stamps(r, tool, o);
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

/// A tool's fitted epoch is written as the tool holds it (`<prefix>_epoch_mjd` in the scale
/// `<prefix>_epoch_scale`); the harness moves it to TDB with the engine and derives
/// `<prefix>_epoch_mjd_tdb`. A record that carries an epoch without its scale, or with a scale
/// the harness does not know, is refused by name.
fn convert_native_epochs(
    prefix: &str,
    recs: &mut [ToolRecord],
) -> Result<(), Box<dyn std::error::Error>> {
    let (mjd_key, scale_key, out_key) = (
        format!("{prefix}_epoch_mjd"),
        format!("{prefix}_epoch_scale"),
        format!("{prefix}_epoch_mjd_tdb"),
    );
    let mut ctx: Option<empyrean::Context> = None;
    for rec in recs.iter_mut() {
        let mjd = rec.get(&mjd_key).and_then(serde_json::Value::as_f64);
        let scale = rec
            .get(&scale_key)
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let object = rec["object"].as_str().unwrap_or("?").to_string();
        let (Some(mjd), Some(scale)) = (mjd, scale) else {
            if rec.file_has(&mjd_key) {
                return Err(format!(
                    "{prefix}: {object}: `{mjd_key}` has no `{scale_key}` label; refusing to guess its time scale"
                )
                .into());
            }
            continue;
        };
        let tdb = if scale.eq_ignore_ascii_case("utc") {
            if ctx.is_none() {
                ctx = Some(offline_context()?);
            }
            let engine = empyrean_validation::adapter::ContextEngine(ctx.as_ref().unwrap());
            empyrean_validation::adapter::epoch_to_mjd_tdb(mjd, &scale, &engine)
        } else {
            empyrean_validation::adapter::epoch_to_mjd_tdb(
                mjd,
                &scale,
                &empyrean_validation::adapter::NoEngine,
            )
        }
        .map_err(|e| format!("{prefix}: {object}: {e}"))?;
        rec.derive(&out_key, serde_json::json!(tdb));
    }
    Ok(())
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
    let mut ac = read_tool_records(path)?;
    convert_native_results(prefix, rows, &mut ac)?;
    convert_native_epochs(prefix, &mut ac)?;
    let mut prop_idx: std::collections::HashMap<(String, i64), &ToolRecord> = Default::default();
    let mut eph_idx: std::collections::HashMap<(String, i64, String), &ToolRecord> =
        Default::default();
    let mut od_idx: std::collections::HashMap<String, &ToolRecord> = Default::default();
    for o in &ac {
        let Some(name) = o["object"].as_str() else {
            continue;
        };
        match o["test_type"].as_str() {
            Some("propagation") => {
                if let Some(dt) = f64_of(&o["dt_days"], "dt_days") {
                    put_unique(
                        &mut prop_idx,
                        (name.to_string(), dt as i64),
                        o,
                        "merge_adam_core_channel",
                    )?;
                }
            }
            Some("ephemeris") => {
                if let (Some(dt), Some(obs)) =
                    (f64_of(&o["dt_days"], "dt_days"), o["observer"].as_str())
                {
                    put_unique(
                        &mut eph_idx,
                        (name.to_string(), dt as i64, obs.to_string()),
                        o,
                        "merge_adam_core_channel",
                    )?;
                }
            }
            Some("orbit_determination") => {
                put_unique(&mut od_idx, name.to_string(), o, "merge_adam_core_channel")?;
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
        match tool {
            "adam-core" => fold_adam_core_fields(r, o),
            _ => fold_adam_core_rust_fields(r, o),
        }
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
    let mut gr = read_tool_records(path)?;
    convert_native_results("grss", rows, &mut gr)?;
    check_fit_labels("grss", "grss_state_frame", &gr)?;
    let mut prop_idx: std::collections::HashMap<(String, i64), &ToolRecord> = Default::default();
    let mut eph_idx: std::collections::HashMap<(String, i64, String), &ToolRecord> =
        Default::default();
    // Keyed by the plan row's uncertainty tag too: the plan carries an object's OD row twice (the
    // plain row and the method-tagged one), and each runner record lands on exactly one of them.
    let mut od_idx: std::collections::HashMap<(String, String, String), &ToolRecord> =
        Default::default();
    for g in &gr {
        let Some(name) = g["object"].as_str() else {
            continue;
        };
        let dt = f64_of(&g["dt_days"], "dt_days").unwrap_or(0.0) as i64;
        match g["test_type"].as_str() {
            Some("propagation") => {
                put_unique(&mut prop_idx, (name.to_string(), dt), g, "merge_grss")?;
            }
            Some("ephemeris") => {
                if let Some(obs) = g["observer"].as_str() {
                    put_unique(
                        &mut eph_idx,
                        (name.to_string(), dt, obs.to_string()),
                        g,
                        "merge_grss",
                    )?;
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
                put_unique(
                    &mut od_idx,
                    (
                        name.to_string(),
                        tt.to_string(),
                        g["propagation_uncertainty"]
                            .as_str()
                            .unwrap_or("")
                            .to_string(),
                    ),
                    g,
                    "merge_grss",
                )?;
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
                od_idx.get(&(
                    r.object.clone(),
                    r.test_type.clone(),
                    r.propagation_uncertainty.clone().unwrap_or_default(),
                ))
            }
            _ => continue,
        };
        let Some(g) = g else { continue };
        // Timing and the failure reason are axis-independent: a row that
        // failed carries `grss_error` and no numbers, which is how the report
        // tells "GRSS tried and could not" from "GRSS was never asked".
        r.grss_time_ms = f64_of(&g["grss_time_ms"], "grss_time_ms");
        r.grss_error = string_of(&g["grss_error"], "grss_error");
        r.grss_error_kind = string_of(&g["grss_error_kind"], "grss_error_kind");
        // A named force-model difference travels on every axis, because it
        // applies to the number on the row rather than to one kind of number.
        r.grss_model_note = string_of(&g["grss_model_note"], "grss_model_note");
        record_tool_config(r, "grss", g, "grss");
        fold_grss_fields(r, g);
        match r.test_type.as_str() {
            "propagation" => {
                r.grss_vs_horizons_km = f64_of(&g["grss_vs_horizons_km"], "grss_vs_horizons_km");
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
                r.grss_separation_arcsec =
                    f64_of(&g["grss_separation_arcsec"], "grss_separation_arcsec");
                r.grss_d_ra_arcsec = f64_of(&g["grss_d_ra_arcsec"], "grss_d_ra_arcsec");
                r.grss_d_dec_arcsec = f64_of(&g["grss_d_dec_arcsec"], "grss_d_dec_arcsec");
                r.grss_d_rho_km = f64_of(&g["grss_d_rho_km"], "grss_d_rho_km");
            }
            _ => {
                r.grss_rms_arcsec = f64_of(&g["grss_rms_arcsec"], "grss_rms_arcsec");
                r.grss_chi2 = f64_of(&g["grss_chi2"], "grss_chi2");
                r.grss_reduced_chi2 = f64_of(&g["grss_reduced_chi2"], "grss_reduced_chi2");
                r.grss_converged = bool_of(&g["grss_converged"], "grss_converged");
                r.grss_n_obs_used = u32_of(&g["grss_n_obs_used"], "grss_n_obs_used");
                r.grss_n_obs_rejected = u32_of(&g["grss_n_obs_rejected"], "grss_n_obs_rejected");
                r.grss_n_obs_unsupported =
                    u32_of(&g["grss_n_obs_unsupported"], "grss_n_obs_unsupported");
                r.grss_rms_delay_us = f64_of(&g["grss_rms_delay_us"], "grss_rms_delay_us");
                r.grss_rms_doppler_hz = f64_of(&g["grss_rms_doppler_hz"], "grss_rms_doppler_hz");
                r.grss_n_delay_used = u32_of(&g["grss_n_delay_used"], "grss_n_delay_used");
                r.grss_n_doppler_used = g["grss_n_doppler_used"].as_u64().map(|v| v as u32);
                r.grss_sigma_pos_km = g["grss_sigma_pos_au"]
                    .as_f64()
                    .map(|au| au * empyrean_validation::compare::AU_KM);
            }
        }
        n += 1;
    }
    Ok(n)
}

/// One tool's records by (object, test_type, dt, observer): each with its timing,
/// whether the tool measured the row (a timing or a named unsupported reason), and
/// the record itself. A key can carry several records (kete writes two optical OD
/// records per object); every one is folded, the ones that measured something last.
/// The uncertainty tag that keys an orbit-determination record to its plan row: the plan carries
/// an object's OD row twice (plain and method-tagged), and each record lands on exactly one. Other
/// test types are keyed without it (a tool's value is copied onto every arm of its object).
fn od_tag(test_type: &str, tag: Option<&str>) -> String {
    if test_type.starts_with("orbit_determination") {
        tag.unwrap_or("").to_string()
    } else {
        String::new()
    }
}

type ToolRecordIndex<'a> = std::collections::HashMap<
    (String, String, i64, String, String),
    Vec<(Option<f64>, bool, &'a ToolRecord)>,
>;

/// Fold one external tool's records onto matching rows, keyed by (object,
/// test_type, dt, observer?): the per-row wall-clock (`field`, via `set`), the
/// tool's accuracy and fit fields (`fold`, see the generated `fold_<tool>_fields`),
/// and its version, settings and unsupported reason (see [`record_tool_config`]).
/// A record the tool did not run carries no timing but its `<prefix>_unsupported`
/// reason; a record that only names the tool's version and settings (a test type
/// the tool has no runner for) is folded too, and none of them is counted as a
/// measured row. Used for the kete / jorbit runners.
fn merge_tool_times(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
    tool: &str,
    field: &str,
    set: impl Fn(&mut ValidationResult, Option<f64>),
    fold: impl Fn(&mut ValidationResult, &ToolRecord),
) -> Result<usize, Box<dyn std::error::Error>> {
    let mut ext = read_tool_records(path)?;
    convert_native_results(tool, rows, &mut ext)?;
    let prefix = tool.replace('-', "_");
    let unsupported_key = format!("{prefix}_unsupported");
    let mut idx: ToolRecordIndex = Default::default();
    for o in &ext {
        let (Some(name), Some(tt)) = (o["object"].as_str(), o["test_type"].as_str()) else {
            continue;
        };
        let t = o[field].as_f64();
        let measured = t.is_some() || o[unsupported_key.as_str()].as_str().is_some();
        let dt = o["dt_days"].as_f64().unwrap_or(0.0) as i64;
        let obs = o["observer"].as_str().unwrap_or("").to_string();
        let tag = od_tag(tt, o["propagation_uncertainty"].as_str());
        idx.entry((name.to_string(), tt.to_string(), dt, obs, tag))
            .or_default()
            .push((t, measured, o));
    }
    for records in idx.values_mut() {
        records.sort_by_key(|(_, measured, _)| *measured);
    }
    let mut n = 0;
    for r in rows.iter_mut() {
        let key = (
            r.object.clone(),
            r.test_type.clone(),
            r.dt_days as i64,
            r.observer.clone().unwrap_or_default(),
            od_tag(&r.test_type, r.propagation_uncertainty.as_deref()),
        );
        let Some(records) = idx.get(&key) else {
            continue;
        };
        let mut counted = false;
        for &(t, measured, o) in records {
            if t.is_some() {
                set(r, t);
            }
            record_tool_config(r, tool, o, &prefix);
            fold(r, o);
            counted |= measured;
        }
        if counted {
            n += 1;
        }
    }
    Ok(n)
}

/// kete's runner fields, plus the combined post-fit RMS derived from its RA and
/// Dec RMS (see `kete_od_rms_arcsec`).
fn fold_kete(r: &mut ValidationResult, o: &ToolRecord) {
    o.mark_folded();
    fold_kete_fields(r, o);
    r.kete_od_rms_arcsec = match (r.kete_od_rms_ra_arcsec, r.kete_od_rms_dec_arcsec) {
        (Some(ra), Some(dec)) => Some(((ra * ra + dec * dec) / 2.0).sqrt()),
        _ => None,
    };
}

/// Fold jorbit's per-object "not attempted" records onto the ephemeris rows they
/// name. jorbit's only ground-site observer model is a live JPL Horizons query,
/// which the suite's seal forbids, so it runs the geocentric observer only and
/// writes ONE record per object naming the observers it skipped and why. Each
/// reference ephemeris row of that object at one of those observers receives the
/// reason in `tool_unsupported`, like any tool's named non-run. A record is taken only
/// when a row took it (an unmatched one is reported UNMATCHED). Returns the rows
/// folded; a count that disagrees with the runner's own `jorbit_not_attempted_rows`
/// is said out loud, never adjusted.
fn merge_jorbit_not_attempted(
    rows: &mut [ValidationResult],
    path: &std::path::Path,
) -> Result<usize, Box<dyn std::error::Error>> {
    let recs = read_tool_records(path)?;
    let mut n_total = 0;
    for o in &recs {
        let (Some(object), Some(reason)) = (
            o["object"].as_str(),
            string_of(&o["jorbit_not_attempted"], "jorbit_not_attempted"),
        ) else {
            continue;
        };
        let observers = strings_of(
            &o["jorbit_not_attempted_observers"],
            "jorbit_not_attempted_observers",
        )
        .unwrap_or_default();
        let declared = u32_of(&o["jorbit_not_attempted_rows"], "jorbit_not_attempted_rows");
        // The runner counts (horizon, observer) pairs; the reference repeats each on
        // every uncertainty-method row, so count the distinct pairs, fold every row.
        let mut pairs: std::collections::BTreeSet<(i64, String)> = Default::default();
        let mut n = 0usize;
        for r in rows.iter_mut() {
            if r.test_type == "ephemeris"
                && r.object == object
                && let Some(obs) = r.observer.as_ref().filter(|ob| observers.contains(ob))
            {
                pairs.insert((r.dt_days as i64, obs.clone()));
                r.tool_unsupported
                    .get_or_insert_with(Default::default)
                    .insert("jorbit".to_string(), reason.clone());
                // The record's run stamps (timestamp, release, epoch) travel with its reason,
                // as on every other tool's named non-run.
                carry_run_stamps(r, "jorbit", o);
                n += 1;
            }
        }
        if declared.is_some_and(|d| d as usize != pairs.len()) {
            eprintln!(
                "  NOTE: jorbit named {} ephemeris rows of {object} as not attempted; the reference carries {}.",
                declared.unwrap_or_default(),
                pairs.len()
            );
        }
        // Taken only when a row took it: a record that matched no reference row stays unmatched,
        // and the ledger names it, never counts it folded.
        if n > 0 {
            o.mark_folded();
        }
        n_total += n;
    }
    Ok(n_total)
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
    let mut prop_idx: std::collections::HashMap<(String, i64), ([f64; 3], &ToolRecord)> =
        Default::default();
    type EphIdx<'a> =
        std::collections::HashMap<(String, i64, String), ((f64, f64, f64), &'a ToolRecord)>;
    let mut eph_idx: EphIdx = Default::default();
    for o in &fo {
        let (Some(name), Some(dt)) = (o["object"].as_str(), o["dt_days"].as_f64()) else {
            continue;
        };
        match o["test_type"].as_str() {
            Some("propagation") => {
                if let Some(p) = vec3(&o["fo_geo_pos_au"]) {
                    put_unique(
                        &mut prop_idx,
                        (name.to_string(), dt as i64),
                        (p, o),
                        "merge_findorb_ephem",
                    )?;
                }
            }
            Some("ephemeris") => {
                if let (Some(obs), Some(ra), Some(dec), Some(delta)) = (
                    o["observer"].as_str(),
                    o["fo_ra_deg"].as_f64(),
                    o["fo_dec_deg"].as_f64(),
                    o["fo_delta_au"].as_f64(),
                ) {
                    put_unique(
                        &mut eph_idx,
                        (name.to_string(), dt as i64, obs.to_string()),
                        ((ra, dec, delta), o),
                        "merge_findorb_ephem",
                    )?;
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
            let ctx = offline_context()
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
                let Some((geo, rec)) = prop_idx.get(&(r.object.clone(), r.dt_days as i64)) else {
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
                record_tool_config(r, "findorb", rec, "fo");
                fold_findorb_geo_fields(r, rec);
                n_prop += 1;
            }
            "ephemeris" => {
                let Some(obs) = r.observer.as_deref() else {
                    continue;
                };
                let key = (r.object.clone(), r.dt_days as i64, obs.to_string());
                let Some(&((ra_deg, dec_deg, delta_au), rec)) = eph_idx.get(&key) else {
                    continue;
                };
                let (Some(ref_ra), Some(ref_dec)) = (r.ref_ra_rad, r.ref_dec_rad) else {
                    continue;
                };
                rec.mark_folded();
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
                record_tool_config(r, "findorb", rec, "fo");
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
        let mut rows: Vec<ValidationResult> =
            serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
        for r in &mut rows {
            empyrean_validation::convert::fill_empyrean_comparisons(r);
        }
        eprintln!(
            "Loaded {} rows from {} (channels: {})",
            rows.len(),
            path.display(),
            distinct_channels(&rows).join(", ")
        );
        all.extend(rows);
    }
    // find_orb's propagations and ephemerides of its placeholder orbits are not a fit's: clear
    // them once, here, so no grid, card or client table reads them.
    let n_withheld =
        empyrean_validation::schema::withhold_findorb_placeholder_propagations(&mut all);
    if n_withheld > 0 {
        eprintln!(
            "{n_withheld} find_orb propagation and ephemeris rows of placeholder orbits are not compared"
        );
    }
    // Every card reads the reference channel's rows; without them the report would render cards
    // with no tools. Refuse by name.
    if !all.iter().any(|r| r.channel == "core") {
        return Err(
            "the report needs the reference channel (`core`): none of the loaded rows is a core \
             row, so every tool card would be empty. Build with WITH_CORE=1 and pass the merged core results."
                .into(),
        );
    }
    // The orbit comparisons come from ONE place: the catalog-epoch comparison
    // `merge-external --od-compare-out` wrote. The rust runner's own sidecar
    // (`*_od_compare.jsonl`, made through the engine's SBDB query at another epoch)
    // is never read, so no panel can fall back to it.
    if let Some(cmp_path) = &args.od_compare {
        if !cmp_path.exists() {
            return Err(format!(
                "--od-compare {} does not exist; `merge-external --od-compare-out` writes it",
                cmp_path.display()
            )
            .into());
        }
        let raw = std::fs::read_to_string(cmp_path)
            .map_err(|e| format!("read {}: {e}", cmp_path.display()))?;
        for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let c: OrbitComparison = serde_json::from_str(line)
                .map_err(|e| format!("parse {}: {e}", cmp_path.display()))?;
            orbit_comparisons.push(c);
        }
        eprintln!(
            "Loaded {} catalog-epoch orbit comparisons from {}",
            orbit_comparisons.len(),
            cmp_path.display()
        );
        if orbit_comparisons.is_empty() {
            eprintln!(
                "  WARNING: {} holds no comparison: the covariance panels will say none was computed.",
                cmp_path.display()
            );
        }
        sidecar_found = Some(cmp_path.clone());
    } else {
        sidecars_tried.push(PathBuf::from(
            "--od-compare <merge-external --od-compare-out file>",
        ));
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
             sidecar was given. §12 of the report would render empty with no explanation. \
             Needed: {}. The report reads only the catalog-epoch comparison, never the \
             rust runner's own sidecar.",
            od_channels.join(", "),
            sidecars_tried
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
        .into());
    }
    let od_arcs: Vec<empyrean_validation::jpl_arc::ArcRow> = match &args.od_arcs {
        Some(p) => {
            let raw = std::fs::read_to_string(p)
                .map_err(|e| format!("--od-arcs {}: {e}; `trim-psv` writes it", p.display()))?;
            serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", p.display()))?
        }
        None if all.iter().any(is_od_row) => {
            return Err(
                "orbit-determination rows are present but no --od-arcs ledger was given; \
                        the report names every object whose pinned observations do not reach \
                        JPL's arc, and `trim-psv` writes the ledger it reads"
                    .into(),
            );
        }
        None => Vec::new(),
    };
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

    // The like-for-like cards read every tool's value off the reference channel's rows; without
    // it the report fails by name rather than rendering cards with no tools.
    empyrean_validation::report::cards::require_reference_channel(&all)?;
    empyrean_validation::report::cards::require_timing_arm(&all)?;
    // Every row the reference engine dropped, by kind, from its dropped-row files: the rows with no
    // JPL reference (named on the cards, counted against no tool) and the rows the engine itself
    // refused (named on the cards, counted against empyrean's coverage only).
    let dropped = empyrean_validation::schema::dropped_rows_in(&args.dropped)?;
    if !dropped.no_reference.is_empty() {
        eprintln!(
            "{} rows have no JPL reference (Horizons gives no ephemeris there); named on the cards and in the summary, counted against no tool",
            dropped.no_reference.len()
        );
    }
    if !dropped.engine_refused.is_empty() {
        eprintln!(
            "{} rows were REFUSED by empyrean's engine; named on the cards and in the summary, counted against empyrean's coverage only",
            dropped.engine_refused.len()
        );
    }
    if !dropped.snapshot_gaps.is_empty() {
        eprintln!(
            "{} rows have no reference in the pinned snapshot (a gap in the inputs); named in the summary, which ci-check fails",
            dropped.snapshot_gaps.len()
        );
    }
    if let Some(d) = &args.correction_date {
        validate_correction_date(d)?;
    }
    let errata = match &args.errata_file {
        Some(f) => {
            let t = std::fs::read_to_string(f)
                .map_err(|e| format!("--errata-file {}: {e}", f.display()))?;
            if t.trim().is_empty() {
                return Err(format!("--errata-file {} is empty", f.display()).into());
            }
            Some(t)
        }
        None => None,
    };
    empyrean_validation::report::generate_report_corrected(
        &all,
        &orbit_comparisons,
        &args.output,
        args.summary.as_deref(),
        predict_agg.as_ref(),
        &predict_runs,
        &comparator_outcomes,
        args.archive_timestamp.as_deref(),
        args.correction_date.as_deref(),
        errata.as_deref(),
        &dropped,
        &od_arcs,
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
        // The fitted-orbit comparison with JPL: how many OD fits there are and how
        // many were scored against JPL's solution, so `ci-check` can refuse an
        // empty card by name.
        let fit_row = |r: &&ValidationResult| {
            r.channel == "rust" && r.test_type == test_types::ORBIT_DETERMINATION
        };
        summary["n_od_fit_rows"] = serde_json::json!(all.iter().filter(fit_row).count());
        summary["n_fits_scored"] = serde_json::json!(
            all.iter()
                .filter(|r| r
                    .fit_vs_jpl
                    .as_ref()
                    .is_some_and(|m| m.values().any(|f| f.offset_km.is_some())))
                .count()
        );
        summary["n_orbit_comparisons"] = serde_json::json!(orbit_comparisons.len());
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

/// A `--correction-date` is `YYYY-MM-DD`: the page prints it, and the workflow's post-publish check
/// looks for `Corrected <date>` on the served page, so a malformed one must stop the render by name.
fn validate_correction_date(d: &str) -> Result<(), String> {
    let b = d.as_bytes();
    let ok = b.len() == 10
        && b.iter().enumerate().all(|(i, c)| match i {
            4 | 7 => *c == b'-',
            _ => c.is_ascii_digit(),
        })
        && (1..=12).contains(&d[5..7].parse::<u32>().unwrap_or(0))
        && (1..=31).contains(&d[8..10].parse::<u32>().unwrap_or(0));
    if ok {
        Ok(())
    } else {
        Err(format!("--correction-date must be YYYY-MM-DD, got {d:?}"))
    }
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
/// every reduce merges the pinned SBDB OD reference. `fit-vs-jpl` is not a tool either: it is the
/// comparison of every fitted orbit with JPL's solution at JPL's covariance epoch, the data of the
/// orbit-determination card's accuracy and uncertainty panels, and a full-catalog run requires it
/// non-empty and without an isolated error (review E4: it used to fail or come back empty with the
/// gate green, because only the tools were required).
const COMPARATOR_MERGE_PATHS: [(&str, &str, &str); 17] = [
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
    ("fit-vs-jpl", "fit-vs-jpl", "fits"),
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

/// The rows no tool ran because JPL Horizons has no ephemeris there (`n_no_reference`,
/// `no_reference_rows`), counted and named as a NOTE: they are not invariant failures (the plan
/// holds none of them, for any tool, so every tool is measured over the same rows). A summary
/// that predates the count has nothing to name.
fn no_reference_outcome(summary: &serde_json::Value) -> GateOutcome {
    let n = summary["n_no_reference"].as_u64().unwrap_or(0);
    if n == 0 {
        return GateOutcome::default();
    }
    let named: Vec<String> = summary["no_reference_rows"]
        .as_array()
        .map(|rows| {
            rows.iter()
                .map(|r| {
                    format!(
                        "{} {} dt={}{}",
                        r["object"].as_str().unwrap_or("?"),
                        r["test_type"].as_str().unwrap_or("?"),
                        r["dt_days"],
                        r["observer"]
                            .as_str()
                            .map(|o| format!(" {o}"))
                            .unwrap_or_default()
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    GateOutcome {
        failures: Vec::new(),
        notes: vec![format!(
            "ci-check: NOTE {n} row(s) have no JPL reference (Horizons gives no ephemeris there) and \
             were dropped from the plan for every tool alike: counted against no tool, not an \
             invariant failure [{}]",
            named.join(", ")
        )],
    }
}

/// How many names a one-line gate message lists before it counts the rest.
const GATE_NAMES_SHOWN: usize = 12;

/// `a, b, c and N more`, naming at most [`GATE_NAMES_SHOWN`].
fn name_list(names: &[String]) -> String {
    if names.len() <= GATE_NAMES_SHOWN {
        names.join(", ")
    } else {
        format!(
            "{} and {} more",
            names[..GATE_NAMES_SHOWN].join(", "),
            names.len() - GATE_NAMES_SHOWN
        )
    }
}

fn dropped_row_name(r: &serde_json::Value) -> String {
    format!(
        "{} {} {} dt={}{}: {}",
        r["object"].as_str().unwrap_or("?"),
        r["test_type"].as_str().unwrap_or("?"),
        r["propagation_uncertainty"].as_str().unwrap_or("?"),
        r["dt_days"],
        r["observer"]
            .as_str()
            .map(|o| format!(" {o}"))
            .unwrap_or_default(),
        r["reason"].as_str().unwrap_or("no reason recorded")
    )
}

/// The rows the reference engine refused (`n_engine_refused`, `engine_refused_rows`), named in the
/// gate's output as a NOTE: they are empyrean's own failures, counted against empyrean's coverage
/// and against no other tool, and not an invariant failure (the other tools were never asked to
/// run them). The rows the pinned snapshot has no reference for (`n_snapshot_gaps`) FAIL by name:
/// a gap in the inputs makes the run something other than the validation of record. A summary that
/// predates the counts has nothing to name.
fn dropped_rows_outcome(summary: &serde_json::Value) -> GateOutcome {
    let mut out = GateOutcome::default();
    let names = |key: &str| -> Vec<String> {
        summary[key]
            .as_array()
            .map(|rows| rows.iter().map(dropped_row_name).collect())
            .unwrap_or_default()
    };
    let n_refused = summary["n_engine_refused"].as_u64().unwrap_or(0);
    if n_refused > 0 {
        out.notes.push(format!(
            "ci-check: NOTE {n_refused} row(s) were REFUSED by empyrean's engine and dropped from the plan for every tool alike: \
             empyrean's own failures, counted against empyrean's coverage and no other tool's [{}]",
            name_list(&names("engine_refused_rows"))
        ));
    }
    let n_gaps = summary["n_snapshot_gaps"].as_u64().unwrap_or(0);
    if n_gaps > 0 {
        out.failures.push(format!(
            "{n_gaps} row(s) have no Horizons reference in the pinned inputs snapshot and no sealed Horizons refusal behind it, \
             so they were silently absent from the run: a gap in the snapshot [{}]",
            name_list(&names("snapshot_gap_rows"))
        ));
    }
    out
}

/// The comparator records that no row took (`comparators[].unmatched`) FAIL by name: a runner
/// record that carried values and landed on nothing was measured and then discarded, which is the
/// silent drop this suite exists to refuse. The rows the harness refused
/// (`comparators[].refused`) are named as a NOTE (the tool's other rows still merged) and are
/// listed on the page.
fn unmatched_outcome(summary: &serde_json::Value) -> GateOutcome {
    let mut out = GateOutcome::default();
    let Some(comparators) = summary["comparators"].as_array() else {
        return out;
    };
    for c in comparators {
        let tool = c["tool"].as_str().unwrap_or("?");
        let lines = |key: &str| -> Vec<String> {
            c[key]
                .as_array()
                .map(|a| {
                    a.iter()
                        .map(|v| v.as_str().unwrap_or("?").to_string())
                        .collect()
                })
                .unwrap_or_default()
        };
        let unmatched = lines("unmatched");
        if !unmatched.is_empty() {
            out.failures.push(format!(
                "comparator {tool}: {} runner record(s) carried values and no row took them (UNMATCHED) [{}]",
                unmatched.len(),
                name_list(&unmatched)
            ));
        }
        let refused = lines("refused");
        if !refused.is_empty() {
            out.notes.push(format!(
                "ci-check: NOTE comparator {tool}: {} row(s) REFUSED by the harness and left out of its merge [{}]",
                refused.len(),
                name_list(&refused)
            ));
        }
    }
    out
}

/// The summary-level checks `ci-check` makes beyond the per-channel ones: the
/// declined reference radar rows, the rows with no JPL reference, and the input-covariance gate.
fn summary_level_outcome(summary: &serde_json::Value) -> GateOutcome {
    let declined = reference_declined_outcome(summary);
    let no_reference = no_reference_outcome(summary);
    let dropped = dropped_rows_outcome(summary);
    let unmatched = unmatched_outcome(summary);
    let input_cov = input_cov_outcome(summary);
    let fits = fits_scored_outcome(summary);
    GateOutcome {
        failures: declined
            .failures
            .into_iter()
            .chain(dropped.failures)
            .chain(unmatched.failures)
            .chain(input_cov.failures)
            .chain(fits.failures)
            .collect(),
        notes: declined
            .notes
            .into_iter()
            .chain(no_reference.notes)
            .chain(dropped.notes)
            .chain(unmatched.notes)
            .chain(input_cov.notes)
            .collect(),
    }
}

/// The fitted-orbit gate: when the run has orbit-determination fits, at least one
/// must have been scored against JPL's solution (`fit_vs_jpl`), and the
/// catalog-epoch comparison the covariance panels read must hold records. An empty
/// Orbit determination card or an empty Uncertainty card is a failure by name,
/// never a card that renders "no fitted orbit scored in this run". A summary
/// without the counts predates the rule and is refused.
fn fits_scored_outcome(summary: &serde_json::Value) -> GateOutcome {
    let (Some(fits), Some(scored), Some(cmps)) = (
        summary["n_od_fit_rows"].as_u64(),
        summary["n_fits_scored"].as_u64(),
        summary["n_orbit_comparisons"].as_u64(),
    ) else {
        return GateOutcome {
            failures: vec![
                "the summary carries no n_od_fit_rows / n_fits_scored / n_orbit_comparisons; \
                 it predates the fitted-orbit gate, so regenerate it with this build of `report`"
                    .to_string(),
            ],
            notes: Vec::new(),
        };
    };
    let mut failures = Vec::new();
    if fits > 0 && scored == 0 {
        failures.push(format!(
            "{fits} orbit-determination fit row(s) exist but no fitted orbit was scored against \
             JPL (fit_vs_jpl is on 0 rows): the Orbit determination card would read \"no fitted \
             orbit scored in this run\". Pass --od-orbits and --od-fit-rows to merge-external"
        ));
    }
    if fits > 0 && cmps == 0 {
        failures.push(format!(
            "{fits} orbit-determination fit row(s) exist but the catalog-epoch comparison holds \
             0 records: the Uncertainty card has nothing to read. Pass --od-compare to report \
             from merge-external --od-compare-out"
        ));
    }
    GateOutcome {
        failures,
        notes: Vec::new(),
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
    let mut notes = excused.notes;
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
        // A flagged fit (the core runner's acceptance verdict on a listed ref) counts as a fit,
        // and is named here so a run of flagged fits never passes unseen.
        if let Some(k) = entry["n_flagged"].as_u64().filter(|&k| k > 0) {
            notes.push(format!(
                "ci-check: {channel}: NOTE {k} of the {} converged {tt} fits are flagged: the \
                 engine's acceptance check did not pass them; they count as fits (CONTRACT.md, \
                 core runner refs)",
                entry["n_converged"].as_u64().unwrap_or(0)
            ));
        }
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
        notes,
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
    let measured = empyrean_validation::invariants::read_sidecar(&args.invariants)?;
    failures.extend(empyrean_validation::invariants::failures(&measured));
    for line in empyrean_validation::invariants::summary_lines(&measured) {
        eprintln!("{line}");
    }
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
    #[test]
    fn the_report_command_requires_the_dropped_row_files() {
        use clap::Parser;
        let base = ["empyrean-validation", "report", "--results", "r.json"];
        let err = Cli::try_parse_from(base).expect_err("a report without --dropped must not parse");
        assert!(err.to_string().contains("--dropped"), "{err}");
        let with: Vec<&str> = base
            .iter()
            .copied()
            .chain(["--dropped", "d.json"])
            .collect();
        assert!(Cli::try_parse_from(with).is_ok());
    }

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
                write_results_raw(
                    dir.path(),
                    "validation_rust.json",
                    &[row("rust", "propagation", 30.0)],
                ),
                write_results_raw(
                    dir.path(),
                    "validation_core.json",
                    &[
                        row("core", "propagation", 30.0),
                        row("core", "propagation", 90.0),
                        row("core", test_types::ORBIT_DETERMINATION_TRANSPORT, 0.0),
                    ],
                ),
                write_results_raw(dir.path(), "validation_python.json", python),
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
                correction_date: None,
                errata_file: None,
                od_compare: None,
                od_arcs: None,
                dropped: Vec::new(),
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

    /// Flagged core fits count toward the convergence floor and are named in a NOTE; a channel
    /// with none prints no NOTE. Mutation: drop the NOTE and the first assert on notes fails.
    #[test]
    fn flagged_core_fits_pass_the_floor_and_are_named() {
        let core = |flagged: u64| {
            serde_json::json!({
                "channel": "core",
                "by_test_type": {
                    "orbit_determination": {
                        "n_rows": 354, "n_converged": 200, "n_flagged": flagged,
                        "n_compared": 354, "fit_rows": [],
                    }
                },
            })
        };
        let floors = parse_min_rows(&strict(&["core:orbit_determination=50"])).expect("parses");
        let path = std::path::Path::new("results/validation_summary.json");
        let o = ci_check_outcome(&[core(40)], &[], &floors, path);
        assert!(o.failures.is_empty(), "{:?}", o.failures);
        assert_eq!(
            o.notes,
            vec![
                "ci-check: core: NOTE 40 of the 200 converged orbit_determination fits are \
                 flagged: the engine's acceptance check did not pass them; they count as fits \
                 (CONTRACT.md, core runner refs)"
                    .to_string()
            ]
        );
        let o = ci_check_outcome(&[core(0)], &[], &floors, path);
        assert!(o.failures.is_empty() && o.notes.is_empty(), "{:?}", o.notes);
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

    /// The rows with no JPL reference are a NOTE that counts and names them, never a failure; a
    /// summary with none (or one that predates the count) says nothing.
    #[test]
    fn rows_with_no_jpl_reference_are_a_note_naming_them_and_never_a_failure() {
        let summary = serde_json::json!({
            "n_no_reference": 2,
            "no_reference_rows": [
                {"object": "2020 CD3", "test_type": "propagation", "dt_days": -5475.0, "observer": null},
                {"object": "2020 CD3", "test_type": "ephemeris", "dt_days": -5475.0, "observer": "W84"},
            ],
        });
        let o = no_reference_outcome(&summary);
        assert!(o.failures.is_empty(), "{:?}", o.failures);
        assert_eq!(o.notes.len(), 1);
        assert!(
            o.notes[0].contains("NOTE 2 row(s) have no JPL reference")
                && o.notes[0].contains("2020 CD3 propagation dt=-5475.0")
                && o.notes[0].contains("2020 CD3 ephemeris dt=-5475.0 W84")
                && o.notes[0].contains("not an invariant failure"),
            "{:?}",
            o.notes
        );
        let none = no_reference_outcome(&serde_json::json!({"n_no_reference": 0}));
        assert!(none.failures.is_empty() && none.notes.is_empty());
        let old = no_reference_outcome(&serde_json::json!({}));
        assert!(old.failures.is_empty() && old.notes.is_empty());
        // And it travels through the summary-level outcome beside the others.
        let mut whole = serde_json::json!({"n_reference_declined": 0});
        whole["n_no_reference"] = summary["n_no_reference"].clone();
        whole["no_reference_rows"] = summary["no_reference_rows"].clone();
        assert!(
            summary_level_outcome(&whole)
                .notes
                .iter()
                .any(|n| n.contains("no JPL reference"))
        );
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
            "n_od_fit_rows": 0, "n_fits_scored": 0, "n_orbit_comparisons": 0,
        });
        assert!(summary_level_outcome(&clean).failures.is_empty());

        let failing = serde_json::json!({
            "n_reference_declined": 0,
            "n_od_fit_rows": 0, "n_fits_scored": 0, "n_orbit_comparisons": 0,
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
            "n_od_fit_rows": 0, "n_fits_scored": 0, "n_orbit_comparisons": 0,
            "n_input_cov_failures": 40,
            "input_cov_failures": many,
        });
        let f = summary_level_outcome(&big).failures;
        assert_eq!(f.len(), 26, "25 named rows and the count: {f:?}");
        assert!(f[25].contains("40 uncertainty row(s)"), "{f:?}");

        // A summary from before the gate is refused, not read as clean.
        let old = summary_level_outcome(&serde_json::json!({"n_reference_declined": 0}));
        assert!(
            old.failures
                .iter()
                .any(|f| f.contains("predates the input-covariance gate")),
            "{:?}",
            old.failures
        );
    }

    /// `ci-check` fails by name when OD fits exist but none was scored against JPL
    /// (the Orbit determination card would be empty) or the catalog-epoch comparison
    /// holds no record (the Uncertainty card has nothing to read), and refuses a
    /// summary that predates the counts. Mutation: drop `fits_scored_outcome` from
    /// `summary_level_outcome` and the first two assertions go red.
    /// Review E3: the rows the reference engine refused are named in the gate's output (a NOTE,
    /// empyrean's own failure counted against no other tool), and the rows the snapshot has no
    /// reference for fail by name.
    #[test]
    fn ci_check_names_the_rows_the_engine_refused_and_fails_a_snapshot_gap() {
        let row = |object: &str, reason: &str| {
            serde_json::json!({
                "object": object, "test_type": "propagation", "propagation_uncertainty": "none",
                "dt_days": 365.0, "observer": null, "force_model": "standard", "reason": reason,
            })
        };
        let clean = dropped_rows_outcome(&serde_json::json!({}));
        assert!(clean.failures.is_empty() && clean.notes.is_empty());
        let refused = dropped_rows_outcome(&serde_json::json!({
            "n_engine_refused": 1,
            "engine_refused_rows": [row("2020 CD3", "empyrean FAIL (step size underflow)")],
        }));
        assert!(refused.failures.is_empty(), "{:?}", refused.failures);
        assert!(
            refused.notes[0].contains("2020 CD3")
                && refused.notes[0].contains("step size underflow"),
            "{:?}",
            refused.notes
        );
        let gap = dropped_rows_outcome(&serde_json::json!({
            "n_snapshot_gaps": 1,
            "snapshot_gap_rows": [row("Bennu", empyrean_validation::schema::SNAPSHOT_GAP_VECTOR)],
        }));
        assert!(
            gap.failures.len() == 1
                && gap.failures[0].contains("Bennu")
                && gap.failures[0].contains("pinned"),
            "{:?}",
            gap.failures
        );
        // ... and through the whole summary-level gate.
        let whole = summary_level_outcome(&serde_json::json!({
            "n_engine_refused": 1,
            "engine_refused_rows": [row("2020 CD3", "empyrean FAIL (x)")],
        }));
        assert!(
            whole
                .notes
                .iter()
                .any(|n| n.contains("REFUSED by empyrean's engine"))
        );
    }

    /// Review E7: an unmatched runner record fails the gate by name; a refused row is a NOTE.
    #[test]
    fn ci_check_fails_by_name_on_an_unmatched_record_and_notes_a_refused_row() {
        let none = unmatched_outcome(&serde_json::json!({"comparators": [
            {"tool": "kete", "status": "merged", "rows": 3}]}));
        assert!(none.failures.is_empty() && none.notes.is_empty());
        let o = unmatched_outcome(&serde_json::json!({"comparators": [
            {"tool": "kete", "status": "merged", "rows": 3,
             "unmatched": ["propagation Eros dt=365 (kete_time_ms)"],
             "refused": ["orbfit 2008 TC3 native epoch off the reference"]},
            {"tool": "assist", "status": "merged", "rows": 9}]}));
        assert_eq!(o.failures.len(), 1, "{:?}", o.failures);
        assert!(o.failures[0].contains("comparator kete") && o.failures[0].contains("Eros"));
        assert!(
            o.notes.len() == 1 && o.notes[0].contains("REFUSED by the harness"),
            "{:?}",
            o.notes
        );
        // The whole gate carries it: a summary with an unmatched record is not green.
        let whole = summary_level_outcome(&serde_json::json!({"comparators": [
            {"tool": "kete", "status": "merged", "rows": 3, "unmatched": ["x"]}]}));
        assert!(whole.failures.iter().any(|f| f.contains("UNMATCHED")));
    }

    #[test]
    fn ci_check_fails_by_name_when_fits_exist_but_none_was_scored() {
        let s = |fits: u64, scored: u64, cmps: u64| {
            serde_json::json!({"n_od_fit_rows": fits, "n_fits_scored": scored,
                "n_orbit_comparisons": cmps})
        };
        let none_scored = fits_scored_outcome(&s(11, 0, 9)).failures;
        assert_eq!(none_scored.len(), 1, "{none_scored:?}");
        assert!(
            none_scored[0].contains("no fitted orbit was scored"),
            "{none_scored:?}"
        );
        let none_cmp = fits_scored_outcome(&s(11, 9, 0)).failures;
        assert_eq!(none_cmp.len(), 1, "{none_cmp:?}");
        assert!(none_cmp[0].contains("Uncertainty card"), "{none_cmp:?}");
        let mut whole = s(11, 0, 0);
        whole["n_reference_declined"] = serde_json::json!(0);
        whole["n_input_cov_failures"] = serde_json::json!(0);
        whole["input_cov_failures"] = serde_json::json!([]);
        assert_eq!(
            summary_level_outcome(&whole).failures.len(),
            2,
            "both gates fire through ci-check"
        );
        assert!(fits_scored_outcome(&s(11, 9, 9)).failures.is_empty());
        assert!(
            fits_scored_outcome(&s(0, 0, 0)).failures.is_empty(),
            "no fits, nothing to score"
        );
        let old = fits_scored_outcome(&serde_json::json!({}));
        assert!(old.failures[0].contains("predates the fitted-orbit gate"));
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
            write_results_raw(
                dir.path(),
                "validation_rust.json",
                &[row("rust", "Bennu"), row("rust", "Eris")],
            ),
            write_results_raw(
                dir.path(),
                "validation_python.json",
                &[row("python", "Bennu"), row("python", "Eris")],
            ),
            write_results_raw(dir.path(), "validation_core.json", &[row("core", "Bennu")]),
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
            correction_date: None,
            errata_file: None,
            od_compare: None,
            od_arcs: None,
            dropped: Vec::new(),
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
    /// The rows exactly as given (the gate tests count them).
    fn write_results_raw(dir: &std::path::Path, name: &str, rows: &[ValidationResult]) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, serde_json::to_string(rows).unwrap()).unwrap();
        p
    }

    fn write_results(dir: &std::path::Path, name: &str, rows: &[ValidationResult]) -> PathBuf {
        let p = dir.join(name);
        // The report needs the reference channel's rows beside the rust ones.
        let mut all = rows.to_vec();
        if !all.iter().any(|r| r.channel == "core") {
            let mut core = ValidationResult::empty();
            core.object = "Core".into();
            core.channel = "core".into();
            core.test_type = "propagation".into();
            all.push(core);
        }
        std::fs::write(&p, serde_json::to_string(&all).unwrap()).unwrap();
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
    fn a_report_without_the_reference_channel_fails_by_name_instead_of_rendering_empty_cards() {
        let dir = tempfile::tempdir().unwrap();
        let mut prop = ValidationResult::empty();
        prop.object = "Eros".into();
        prop.channel = "rust".into();
        prop.test_type = "propagation".into();
        let results = write_results_raw(dir.path(), "validation_rust.json", &[prop]);
        let err = report(ReportArgs {
            results: vec![results],
            output: dir.path().join("r.html"),
            summary: None,
            predict_agg: vec![],
            predict_run: vec![],
            sbdb_dir: None,
            archive_timestamp: None,
            correction_date: None,
            errata_file: None,
            od_compare: None,
            od_arcs: None,
            dropped: Vec::new(),
        })
        .expect_err("no core rows");
        assert!(
            err.to_string().contains("reference channel (`core`)"),
            "{err}"
        );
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
            correction_date: None,
            errata_file: None,
            od_compare: None,
            od_arcs: None,
            dropped: Vec::new(),
        })
        .expect_err("absent sidecar must fail");
        let msg = err.to_string();
        assert!(msg.contains("no orbit-comparison sidecar"), "{msg}");
        // Names the flag that supplies it, so the fix is obvious.
        assert!(msg.contains("--od-compare"), "{msg}");
    }

    /// The rust runner's own comparison sidecar sits beside the results and is NOT
    /// read: without `--od-compare` the report fails rather than fall back to it.
    /// Mutation: restore the sidecar discovery and this passes silently.
    #[test]
    fn report_never_falls_back_to_the_runners_own_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let results = write_results(dir.path(), "validation_rust.json", &rust_od_rows());
        std::fs::write(dir.path().join("validation_rust_od_compare.jsonl"), "").unwrap();
        let err = report(ReportArgs {
            results: vec![results],
            output: dir.path().join("report.html"),
            summary: None,
            predict_agg: vec![],
            predict_run: vec![],
            sbdb_dir: None,
            archive_timestamp: None,
            correction_date: None,
            errata_file: None,
            od_compare: None,
            od_arcs: None,
            dropped: Vec::new(),
        })
        .expect_err("a runner sidecar must not stand in for the catalog comparison");
        assert!(err.to_string().contains("--od-compare"), "{err}");
    }

    #[test]
    fn report_accepts_an_od_run_whose_sidecar_is_staged() {
        let dir = tempfile::tempdir().unwrap();
        let results = write_results(dir.path(), "validation_rust.json", &rust_od_rows());
        // Present but empty is a warning, not a failure: `validate od` writes
        // the file unconditionally, and a fit that produced no comparison is a
        // different problem from a file that never travelled.
        let cmp = dir.path().join("catalog_od_compare.jsonl");
        std::fs::write(&cmp, "").unwrap();
        let arcs = dir.path().join("od-arcs.json");
        std::fs::write(&arcs, "[]").unwrap();
        report(ReportArgs {
            results: vec![results],
            output: dir.path().join("report.html"),
            summary: None,
            predict_agg: vec![],
            predict_run: vec![],
            sbdb_dir: None,
            archive_timestamp: None,
            correction_date: None,
            errata_file: None,
            od_compare: Some(cmp),
            od_arcs: Some(arcs),
            dropped: Vec::new(),
        })
        .expect("staged sidecar");
    }

    /// An OD run with no arc ledger is refused by name: a shorter arc than JPL's is never left
    /// unsaid. Mutation: drop the `None if all.iter().any(is_od_row)` arm and this passes.
    #[test]
    fn report_refuses_an_od_run_without_the_arc_ledger() {
        let dir = tempfile::tempdir().unwrap();
        let results = write_results(dir.path(), "validation_rust.json", &rust_od_rows());
        let cmp = dir.path().join("catalog_od_compare.jsonl");
        std::fs::write(&cmp, "").unwrap();
        let err = report(ReportArgs {
            results: vec![results],
            output: dir.path().join("report.html"),
            summary: None,
            predict_agg: vec![],
            predict_run: vec![],
            sbdb_dir: None,
            archive_timestamp: None,
            correction_date: None,
            errata_file: None,
            od_compare: Some(cmp),
            od_arcs: None,
            dropped: Vec::new(),
        })
        .expect_err("no ledger");
        assert!(err.to_string().contains("--od-arcs"), "{err}");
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
            correction_date: None,
            errata_file: None,
            od_compare: None,
            od_arcs: None,
            dropped: Vec::new(),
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
                r#""test_type":"propagation","dt_days":30.0,"oorb_time_ms":1.0"#,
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
                fold_kete,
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
            merge_tool_times(rows, p, "kete", "kete_time_ms", kete_time, fold_kete)
        }
        fn jorbit(
            rows: &mut [ValidationResult],
            p: &std::path::Path,
        ) -> Result<usize, Box<dyn std::error::Error>> {
            merge_tool_times(
                rows,
                p,
                "jorbit",
                "jorbit_time_ms",
                jorbit_time,
                fold_jorbit_fields,
            )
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
        // Bennu: excluded by the harness (JPL's AMRAT and RHO), though ASSIST ran it: its
        // records carry numbers as well as the reason (hosted run 4).
        let excluded = "force model not supported: AMRAT, RHO";
        let mut rows = Vec::new();
        for (object, population) in [
            ("Vesta", "Self-Perturber"),
            ("Eros", "NEO"),
            ("Bennu", "NEO"),
        ] {
            for channel in ["rust", "core"] {
                // Every uncertainty method's row, not only the two arms step 1 pairs.
                for arm in [
                    "none_detection_on",
                    "first_order_detection_on",
                    "monte_carlo_detection_on",
                ] {
                    let mut r = ValidationResult::empty();
                    r.object = object.into();
                    r.population = population.into();
                    r.channel = channel.into();
                    r.test_type = "propagation".into();
                    r.dt_days = 30.0;
                    r.t_mjd_tdb = 60030.0;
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
                "object": "Bennu", "population": "NEO", "dt_days": 30.0,
                "test_type": "assist", "propagation_uncertainty": arm,
                "variational": variational, "assist_unsupported": excluded,
                "assist_time_ms": 3.0, "a1": 0.0, "has_nongrav": false,
                "assist_version": "1.2.3",
            }));
            records.push(serde_json::json!({
                "object": "Eros", "population": "NEO", "dt_days": 30.0,
                "test_type": "assist", "propagation_uncertainty": arm,
                "variational": variational,
                "assist_time_ms": 2.0,
                "assist_native": {"frame": "icrf", "origin": "ssb", "time_scale": "tdb",
                                  "distance_unit": "au", "epoch_mjd": 60030.0,
                                  "pos": [1.0, 0.0, 0.0]},
                "assist_version": "1.2.3",
            }));
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("validation_assist.json");
        std::fs::write(&path, serde_json::to_string(&records).unwrap()).unwrap();

        // The harness excludes Bennu by JPL's own model (AMRAT, RHO), as a full run does with the
        // SBDB snapshot: that exclusion, not the record's words, takes the record whole.
        let snapshot = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/sbdb");
        let terms = empyrean_validation::seed::terms_by_object(&snapshot).unwrap();
        JPL_TERMS.with(|t| *t.borrow_mut() = Some(terms));
        let merged = merge_assist(&mut rows, &path);
        JPL_TERMS.with(|t| *t.borrow_mut() = None);
        assert_eq!(
            merged.unwrap().0,
            16,
            "Eros's four paired rows, and all six rows each of Vesta and Bennu"
        );
        for r in rows.iter().filter(|r| r.channel != "assist") {
            if r.object == "Vesta" || r.object == "Bennu" {
                // Vesta keeps the runner's words; Bennu carries the harness's reason, which
                // begins with the same words.
                let reason = r.unsupported_by("assist").unwrap_or_default();
                let ok = if r.object == "Vesta" {
                    reason == why
                } else {
                    reason.starts_with(excluded)
                };
                assert!(
                    ok,
                    "{} {} {:?}: {reason}",
                    r.object, r.channel, r.propagation_uncertainty
                );
                assert!(r.assist_time_ms.is_none() && r.emp_vs_assist_km.is_none());
                assert!(r.speed_ratio.is_none(), "an excluded row is never compared");
            } else if r.propagation_uncertainty.as_deref() == Some("monte_carlo_detection_on") {
                assert!(r.tool_unsupported.is_none() && r.assist_time_ms.is_none());
            } else {
                assert!(r.tool_unsupported.is_none());
                assert_eq!(r.assist_time_ms, Some(2.0));
            }
        }
        let arm_rows: Vec<&ValidationResult> =
            rows.iter().filter(|r| r.channel == "assist").collect();
        assert_eq!(arm_rows.len(), 6, "the six arms of Eros only");
        assert!(arm_rows.iter().all(|r| r.object == "Eros"));
        // Every arm row carries the release it ran, and the merge read every field it was
        // handed: hosted run 4 dropped `assist_version` on the arms outside the back-compat
        // config, which only the reference-row fold read.
        for r in &arm_rows {
            let version = r.tool_versions.as_ref().and_then(|v| v.get("assist"));
            assert_eq!(
                version.map(String::as_str),
                Some("1.2.3"),
                "{:?}",
                r.propagation_uncertainty
            );
        }
        comparators::settle_ledgers("assist", true);
        let dropped = comparators::take_dropped();
        assert!(
            dropped.is_empty(),
            "{}",
            comparators::dropped_fields_error(&dropped)
        );
        // Every record was taken: hosted run 4's ci-check named all 918 declined ones UNMATCHED.
        let unmatched = comparators::take_unmatched();
        assert!(unmatched.is_empty(), "{unmatched:#?}");

        // The run's reference also times the plain flight with detection off, which the
        // propagation timing card reads for empyrean (the report refuses a run without it).
        let off: Vec<ValidationResult> = rows
            .iter()
            .filter(|r| {
                r.channel == "rust"
                    && r.test_type == "propagation"
                    && r.propagation_uncertainty.as_deref() == Some("none_detection_on")
            })
            .cloned()
            .map(|mut r| {
                r.propagation_uncertainty = Some("none_detection_off".to_string());
                r
            })
            .collect();
        assert!(
            !off.is_empty(),
            "the fixture carries rust none_detection_on rows"
        );
        rows.extend(off);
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
            correction_date: None,
            errata_file: None,
            od_compare: None,
            od_arcs: None,
            dropped: Vec::new(),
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

    /// A record ASSIST's runner declined itself is taken with the keys the runner writes on one,
    /// and no more: a number on it (`assist_time_ms`) is a runner field nobody read, which fails
    /// the merge as a dropped field. That holds when the runner words its reason like the
    /// harness's ("force model not supported: DT", as `run_assist.py` does): who excluded the
    /// record decides, never its words. A record the harness's force-model rule excluded (the
    /// object's JPL model needs DT, which ASSIST cannot hold) is taken whole, since ASSIST may
    /// have run it. Mutations: `fold_declined` marking every key again fails the first two
    /// cases; deciding by the reason's prefix fails the second; `exclude_record` not marking
    /// the record fails the third.
    #[test]
    fn a_runner_declined_record_with_an_unexpected_key_fails_the_merge() {
        let record = |object: &str, why: &str| {
            serde_json::json!({
                "object": object, "population": "NEO", "dt_days": 30.0,
                "test_type": "assist",
                "propagation_uncertainty": "assist_default_variational_off",
                "variational": false, "assist_unsupported": why,
                "assist_time_ms": 3.0, "assist_version": "1.2.3",
            })
        };
        // `needs_dt`: the object's JPL model carries A2 and a DT (inverse-square law), which the
        // harness's force-model rule excludes for ASSIST.
        let merged = |why: &str, needs_dt: bool| {
            let mut r = ValidationResult::empty();
            r.object = "Eros".into();
            r.population = "NEO".into();
            r.channel = "core".into();
            r.test_type = "propagation".into();
            r.dt_days = 30.0;
            r.t_mjd_tdb = 60030.0;
            r.propagation_uncertainty = Some("none_detection_on".into());
            if needs_dt {
                r.ic_a1 = Some(0.0);
                r.ic_a2 = Some(-2.9e-14);
                r.ic_a3 = Some(0.0);
                r.ic_non_grav_dt = Some(5.0);
                (r.ic_g_alpha, r.ic_g_r0, r.ic_g_m, r.ic_g_n, r.ic_g_k) =
                    (Some(1.0), Some(1.0), Some(2.0), Some(1.0), Some(0.0));
            }
            let mut rows = vec![r];
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("validation_assist.json");
            std::fs::write(&path, serde_json::json!([record("Eros", why)]).to_string()).unwrap();
            merge_assist(&mut rows, &path).unwrap();
            comparators::settle_ledgers("assist", true);
            comparators::take_dropped()
        };
        let only_the_time = |dropped: &[comparators::DroppedField]| {
            assert!(
                dropped.iter().any(|d| d.field == "assist_time_ms"),
                "{}",
                comparators::dropped_fields_error(dropped)
            );
            assert!(
                dropped.iter().all(|d| d.field == "assist_time_ms"),
                "only the key the runner never writes on a declined record: {dropped:?}"
            );
        };
        // The runner's own reason (a self-perturber): its `assist_time_ms` is a dropped field.
        only_the_time(&merged(
            "self-perturber: ASSIST has no per-body exclusion",
            false,
        ));
        // The runner's reason in the harness's words, on an object the harness does not exclude:
        // still the runner's decline, so the same field is dropped.
        only_the_time(&merged(
            "force model not supported: DT: ASSIST has no delay term",
            false,
        ));
        // The harness's exclusion (the object needs DT): the same record is taken whole.
        let dropped = merged(
            "force model not supported: DT: ASSIST has no delay term",
            true,
        );
        assert!(dropped.is_empty(), "{dropped:?}");
    }

    /// The Rust-API channel folds into its own fields and its own tool id, and
    /// leaves the Python package's untouched (and the reverse): the two channels
    /// of one release sit side by side on the same reference row.
    #[test]
    fn merge_adam_core_rust_folds_into_its_own_fields_beside_the_python_channel() {
        let prop = prop_ref(30.0, [1.0, 0.0, 0.0]);
        let mut eph = eph_ref(30.0, "W84", 0.5, 0.25, 2.0);
        eph.t_mjd_tdb = 60030.0;
        let mut rows = vec![prop, eph, od_row("Eros")];
        let mut py = tempfile::NamedTempFile::new().unwrap();
        write!(
            py,
            r#"[{{"object":"Eros","test_type":"propagation","dt_days":30.0,
                "adam_core_native":{},"adam_core_version":"0.8.0",
                "adam_core_settings":{{"obscodes_source":"mpc-obscodes 2026.11.7"}}}}]"#,
            native_pos([1.0, 0.0, 1e-7], 60030.0)
        )
        .unwrap();
        let mut rs = tempfile::NamedTempFile::new().unwrap();
        write!(
            rs,
            r#"[{{"object":"Eros","test_type":"propagation","dt_days":30.0,
                "adam_core_rust_native":{},"adam_core_rust_time_ms":2.0,
                "adam_core_rust_version":"0.8.0",
                "adam_core_rust_settings":{{"obscodes":"mpc-obscodes 2026.4.23"}}}},
              {{"object":"Eros","test_type":"ephemeris","dt_days":30.0,"observer":"W84",
                "adam_core_rust_native_sky":{}}},
              {{"object":"Eros","test_type":"orbit_determination",
                "adam_core_rust_converged":true,"adam_core_rust_reduced_chi2":0.4,
                "adam_core_rust_n_obs_used":100,"adam_core_rust_n_obs_rejected":2,
                "adam_core_rust_sigma_source":{{"reported":3,"filled":97}},
                "adam_core_converged":false}}]"#,
            native_pos([1.0, 0.0, 2e-7], 60030.0),
            native_sky(0.5, 0.25, 2.0 + 1e-6)
        )
        .unwrap();
        assert_eq!(merge_adam_core(&mut rows, py.path()).unwrap(), 1);
        assert_eq!(merge_adam_core_rust(&mut rows, rs.path()).unwrap(), 3);
        // The harness derived each offset from the native results and the row's reference.
        let au = empyrean_validation::compare::AU_KM;
        assert!((rows[0].adam_core_vs_horizons_km.unwrap() - 1e-7 * au).abs() < 1e-6);
        assert!((rows[0].adam_core_rust_vs_horizons_km.unwrap() - 2e-7 * au).abs() < 1e-6);
        assert!((rows[1].adam_core_rust_d_rho_km.unwrap() - 1e-6 * au).abs() < 1e-5);
        assert_eq!(rows[1].adam_core_d_rho_km, None);
        assert_eq!(
            rows[0].adam_core_pos_au,
            Some([1.0, 0.0, 1e-7]),
            "the converted position"
        );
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
        let prop = prop_ref(30.0, [1.0, 0.0, 0.0]);
        let mut eph = eph_ref(30.0, "W84", 0.5, 0.0, 2.0);
        eph.t_mjd_tdb = 60030.0;
        let mut rows = vec![prop, eph, od_row("Eros"), od_row("Vesta"), od_row("Bennu")];
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"[
              {{"object":"Eros","test_type":"propagation","dt_days":30.0,
                "adam_core_native":{},"adam_core_time_ms":3.0,
                "adam_core_version":"0.8.0",
                "adam_core_settings":{{"epsilon":"1e-06","planets_kernel":"de440.bsp (sha256 a4ce)"}}}},
              {{"object":"Eros","test_type":"ephemeris","dt_days":30.0,"observer":"W84",
                "adam_core_native_sky":{}}},
              {{"object":"Eros","test_type":"orbit_determination",
                "adam_core_chi2":10.5,"adam_core_reduced_chi2":0.9,"adam_core_n_obs_used":512,
                "adam_core_n_obs_rejected":3,"adam_core_converged":true,
                "adam_core_sigma_source":{{"reported":10,"filled":2,
                  "filled_by_level":{{"station":1,"catalog":1}}}},
                "adam_core_version":"0.8.0","adam_core_settings":{{"profile":"CORE_OD_V1"}}}},
              {{"object":"Vesta","test_type":"orbit_determination","adam_core_converged":false,
                "adam_core_unsupported":"self-perturber: adam-assist 0.7.0 offers no planets-only force model"}}
            ]"#,
            native_pos([1.0, 0.0, 3e-7], 60030.0),
            // 0.0002 arcsec east of Horizons at the equator, 0.1 km closer.
            native_sky(
                0.5 + 0.0002 * ARCSEC,
                0.0,
                2.0 - 0.1 / empyrean_validation::compare::AU_KM
            )
        )
        .unwrap();
        let n = merge_adam_core(&mut rows, f.path()).unwrap();
        assert_eq!(n, 4, "prop + eph + two OD rows fold; Bennu has no record");
        let au = empyrean_validation::compare::AU_KM;
        assert!((rows[0].adam_core_vs_horizons_km.unwrap() - 3e-7 * au).abs() < 1e-6);
        assert_eq!(
            rows[0].adam_core_separation_arcsec, None,
            "prop row takes no eph field"
        );
        assert!((rows[1].adam_core_separation_arcsec.unwrap() - 0.0002).abs() < 1e-9);
        assert!((rows[1].adam_core_d_ra_arcsec.unwrap() - 0.0002).abs() < 1e-9);
        assert!(rows[1].adam_core_d_dec_arcsec.unwrap().abs() < 1e-12);
        assert!((rows[1].adam_core_d_rho_km.unwrap() + 0.1).abs() < 1e-5);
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
                p.t_mjd_tdb = 60365.0;
                p.emp_pos_au = Some([1.0, 2.0, 3.0]);
                p.ref_pos_au = Some([1.0, 2.0, 3.0]);
                p
            },
            eph_ref(365.0, "500", 1.0, 0.5, 2.0),
            od_row("Eros"),
        ];

        let mut f = tempfile::NamedTempFile::new().unwrap();
        // GRSS reports RA/Dec in arcsec and a light time in days: 1" east and 2" north of
        // Horizons, and a light time 0.001 au / c longer.
        let rad_to_arcsec = 1.0 / ARCSEC;
        write!(
            f,
            r#"[{{"object":"Eros","test_type":"propagation","dt_days":365.0,
                  "grss_native":{},"grss_time_ms":9.5}},
                {{"object":"Eros","test_type":"ephemeris","dt_days":365.0,
                  "observer":"500","grss_native_sky":{{"frame":"icrf","angle_unit":"arcsec",
                  "ra":{},"dec":{},"range":{},"range_unit":"au","light_time_d":{},"light_time_includes":"relativistic_delay"}},"grss_time_ms":11.0}},
                {{"object":"Eros","test_type":"orbit_determination",
                  "grss_rms_arcsec":0.52,"grss_chi2":100.0,
                  "grss_reduced_chi2":0.11,"grss_converged":true,
                  "grss_n_obs_used":13081,"grss_n_obs_rejected":63,
                  "grss_n_obs_unsupported":6,"grss_sigma_pos_au":1.0e-7,
                  "grss_time_ms":6081.0}}]"#,
            native_pos([1.0, 2.0, 3.000001], 60365.0),
            1.0 * rad_to_arcsec + 1.0,
            0.5 * rad_to_arcsec + 2.0,
            2.0 + 0.001,
            (2.0 + 0.001) / empyrean_validation::convert::C_AU_PER_DAY
        )
        .unwrap();

        let n = merge_grss(&mut rows, f.path()).unwrap();
        assert_eq!(n, 3, "one row per axis should merge");

        let (prop, eph, od) = (&rows[0], &rows[1], &rows[2]);
        let au = empyrean_validation::compare::AU_KM;
        // The harness derived every offset: 1e-6 au along z; GRSS's own position kept.
        assert!((prop.grss_vs_horizons_km.unwrap() - 1e-6 * au).abs() < 1e-6);
        assert_eq!(prop.grss_pos_au, Some([1.0, 2.0, 3.000001]));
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

        // GRSS's sky position applies solar light deflection and the Shapiro delay, which JPL's
        // astrometric quantity does not: its sky cells are not compared, and the row says why.
        assert_eq!(eph.grss_d_dec_arcsec, None);
        assert_eq!(eph.grss_d_ra_arcsec, None);
        assert_eq!(eph.grss_separation_arcsec, None);
        assert_eq!(eph.grss_d_rho_km, None);
        assert_eq!(eph.grss_vs_horizons_km, None);
        let why = eph.unsupported_by("grss").expect("the exclusion is named");
        assert!(
            why.contains("includes solar light deflection")
                && why.contains("Horizons astrometric does not"),
            "{why}"
        );
        // The propagation and fit rows are not sky rows: no exclusion on them.
        assert_eq!(prop.unsupported_by("grss"), None);
        assert_eq!(od.unsupported_by("grss"), None);

        assert_eq!(od.grss_rms_arcsec, Some(0.52));
        assert_eq!(od.grss_reduced_chi2, Some(0.11));
        assert_eq!(od.grss_converged, Some(true));
        assert_eq!(od.grss_n_obs_used, Some(13081));
        assert_eq!(od.grss_n_obs_rejected, Some(63));
        assert_eq!(od.grss_n_obs_unsupported, Some(6));
        assert!(
            (od.grss_sigma_pos_km.unwrap() - 1.0e-7 * empyrean_validation::compare::AU_KM).abs()
                < 1e-9,
            "the harness converts the native au sigma to km"
        );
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
                  "grss_n_doppler_used":30,"grss_sigma_pos_au":8.0e-9}}]"#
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
                p.t_mjd_tdb = 65475.0;
                p.ref_pos_au = Some([1.0, 0.0, 0.0]);
                p
            },
            {
                let mut e = eph_ref(5475.0, "500", 1.0, 0.5, 2.0);
                e.object = "67P".into();
                e
            },
            od_row("67P"),
        ];
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"[{{"object":"67P","test_type":"propagation","dt_days":5475.0,
                  "grss_native":{native},"grss_model_note":"{note}"}},
                {{"object":"67P","test_type":"ephemeris","dt_days":5475.0,
                  "observer":"500","grss_native_sky":{sky},
                  "grss_model_note":"{note}"}},
                {{"object":"67P","test_type":"orbit_determination",
                  "grss_rms_arcsec":7.054,"grss_converged":false,
                  "grss_model_note":"{note}"}}]"#,
            native = native_pos([1.0 + 9.2e-6, 0.0, 0.0], 65475.0),
            sky = serde_json::json!({"frame":"icrf","angle_unit":"arcsec",
                "ra": 1.0 / ARCSEC, "dec": 0.5 / ARCSEC}),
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
        assert!(
            (rows[0].grss_vs_horizons_km.unwrap() - 9.2e-6 * empyrean_validation::compare::AU_KM)
                .abs()
                < 1e-6
        );
        // The sky row is excluded by name (deflection), not compared.
        assert_eq!(rows[1].grss_separation_arcsec, None);
        assert!(
            rows[1]
                .unsupported_by("grss")
                .is_some_and(|w| w.contains("solar light deflection")),
        );
        assert_eq!(rows[2].grss_rms_arcsec, Some(7.054));
    }

    /// A plan row of `object` at dt = 365 with the JPL non-gravitational terms of a Jupiter-family
    /// comet (A1..A3, DT, JPL's default water-ice law), or none.
    fn comet_prop_ref(object: &str, with_terms: bool) -> ValidationResult {
        let mut p = prop_ref(365.0, [1.0, 2.0, 3.0]);
        p.object = object.into();
        p.t_mjd_tdb = 60365.0;
        p.ic_a1 = Some(if with_terms { 1.04e-9 } else { 0.0 });
        p.ic_a2 = Some(if with_terms { -6.7e-11 } else { 0.0 });
        p.ic_a3 = Some(if with_terms { 2.96e-10 } else { 0.0 });
        p.ic_g_alpha = Some(0.1112620426);
        p.ic_g_r0 = Some(2.808);
        p.ic_g_m = Some(2.15);
        p.ic_g_n = Some(5.093);
        p.ic_g_k = Some(4.6142);
        p.ic_non_grav_dt = with_terms.then_some(45.67);
        p
    }

    /// A tool is compared only on the force model it can hold and the sky convention Horizons
    /// uses; otherwise its cells are excluded by name. GRSS holds A1..A3 and g(r) but no DT; a
    /// comet with a DT is excluded from its propagation, an object without is compared. GRSS's sky
    /// carries solar light deflection, so none of its sky rows is compared. kete holds DT and
    /// carries light time only: both its rows are compared. Mutation: delete either
    /// `exclude_record` call in `convert_native_results` and the matching assertion fails.
    #[test]
    fn a_tool_that_cannot_hold_the_force_model_or_whose_sky_differs_is_excluded_by_name() {
        use std::io::Write as _;
        let mut eph = eph_ref(365.0, "500", 1.0, 0.5, 2.0);
        eph.t_mjd_tdb = 60365.0;
        let mut comet_eph = eph.clone();
        comet_eph.object = "67P".into();
        let mut rows = vec![
            comet_prop_ref("Eros", false),
            comet_prop_ref("67P", true),
            eph,
            comet_eph,
        ];
        let mut f = tempfile::NamedTempFile::new().unwrap();
        let sky = serde_json::json!({"frame":"icrf","angle_unit":"deg","ra":1.0_f64.to_degrees(),
            "dec":0.5_f64.to_degrees(),"range":2.0,"range_unit":"au","epoch_mjd":60365.0,"time_scale":"tdb"});
        let grss_sky = serde_json::json!({"frame":"icrf","angle_unit":"arcsec","ra":1.0 / ARCSEC,
            "dec":0.5 / ARCSEC,"range":2.0,"range_unit":"au","epoch_mjd":60365.0,"time_scale":"tdb"});
        let recs = |p: &str, sky: &serde_json::Value| {
            let mut v = Vec::new();
            for o in ["Eros", "67P"] {
                v.push(format!(
                    r#"{{"object":"{o}","test_type":"propagation","dt_days":365.0,"{p}_native":{},"{p}_time_ms":3.0}}"#,
                    native_pos([1.0, 2.0, 3.000001], 60365.0)
                ));
                v.push(format!(
                    r#"{{"object":"{o}","test_type":"ephemeris","dt_days":365.0,"observer":"500","{p}_native_sky":{sky},"{p}_time_ms":4.0}}"#
                ));
            }
            format!("[{}]", v.join(","))
        };
        write!(f, "{}", recs("grss", &grss_sky)).unwrap();
        merge_grss(&mut rows, f.path()).unwrap();
        // Propagation: Eros compared; 67P needs DT, which GRSS cannot hold.
        assert!(rows[0].grss_vs_horizons_km.is_some());
        assert_eq!(rows[0].unsupported_by("grss"), None);
        assert_eq!(rows[1].grss_vs_horizons_km, None);
        assert_eq!(
            rows[1].unsupported_by("grss"),
            Some("force model not supported: DT")
        );
        // Sky: every GRSS row is excluded for its deflection, 67P's for the force model as well.
        assert_eq!(rows[2].grss_separation_arcsec, None);
        assert!(
            rows[2].unsupported_by("grss").is_some_and(|w| w.contains(
                "sky convention differs from Horizons astrometric: includes solar light deflection"
            ) && w
                .contains("includes the Shapiro light-time delay")),
            "{:?}",
            rows[2].unsupported_by("grss")
        );
        assert_eq!(rows[3].grss_separation_arcsec, None);
        assert_eq!(
            rows[3].unsupported_by("grss"),
            Some("force model not supported: DT")
        );

        // kete holds every term and its sky is light time only: both objects are compared.
        let mut rows = vec![
            comet_prop_ref("Eros", false),
            comet_prop_ref("67P", true),
            {
                let mut e = eph_ref(365.0, "500", 1.0, 0.5, 2.0);
                e.t_mjd_tdb = 60365.0;
                e
            },
        ];
        let mut f = tempfile::NamedTempFile::new().unwrap();
        let kete_state = serde_json::json!({"frame":"icrf","origin":"ssb","time_scale":"tdb",
            "distance_unit":"au","epoch_mjd":60365.0,"pos":[1.0, 2.0, 3.000001]});
        let _ = kete_state;
        write!(
            f,
            r#"[{{"object":"Eros","test_type":"ephemeris","dt_days":365.0,"observer":"500","kete_native_sky":{sky},"kete_time_ms":4.0}}]"#
        )
        .unwrap();
        merge_tool_times(
            &mut rows,
            f.path(),
            "kete",
            "kete_time_ms",
            |_, _| {},
            |r, o| {
                r.kete_separation_arcsec = o["kete_separation_arcsec"].as_f64();
            },
        )
        .unwrap();
        assert_eq!(rows[2].unsupported_by("kete"), None);
        assert!(
            rows[2].kete_separation_arcsec.is_some(),
            "kete's matching convention is compared"
        );
    }

    /// GRSS's apparent target state is relative to the observer; its range is the vector's length,
    /// and the value the runner once wrote (that vector minus the barycentric observer again,
    /// |r_t - 2 r_o|) is refused by name at the merge by the range-versus-light-time guard, while
    /// the observer-relative vector passes it. Mutation: drop the `sky_outputs` call in
    /// `convert_native_results` and the refusal assertion fails.
    #[test]
    fn the_old_grss_range_is_refused_by_name_and_the_observer_relative_vector_passes_the_guard() {
        use std::io::Write as _;
        let c = empyrean_validation::convert::C_AU_PER_DAY;
        let rel = [0.5_f64, 0.0, 0.0];
        let obs = [0.2_f64, 0.9, 0.1];
        let old =
            ((rel[0] - obs[0]).powi(2) + (rel[1] - obs[1]).powi(2) + (rel[2] - obs[2]).powi(2))
                .sqrt();
        let sky = |range: serde_json::Value| {
            let mut v = serde_json::json!({"frame":"icrf","angle_unit":"arcsec","ra":1.0/ARCSEC,
                "dec":0.5/ARCSEC,"range_unit":"au","light_time_d":0.5/c,
                "light_time_includes":"relativistic_delay"});
            for (k, x) in range.as_object().unwrap() {
                v[k] = x.clone();
            }
            v
        };
        let run = |native: serde_json::Value| {
            let _ = comparators::take_refusals();
            let mut e = eph_ref(30.0, "500", 1.0, 0.5, 0.5);
            e.t_mjd_tdb = 60030.0;
            let mut rows = vec![e];
            let mut f = tempfile::NamedTempFile::new().unwrap();
            write!(
                f,
                "{}",
                serde_json::json!([{"object":"Eros","test_type":"ephemeris","dt_days":30.0,
                    "observer":"500","grss_native_sky":native}])
            )
            .unwrap();
            merge_grss(&mut rows, f.path()).unwrap();
            (rows, comparators::take_refusals())
        };
        // The old value: a scalar range of |xrel - r_obs|.
        let (_, refused) = run(sky(serde_json::json!({"range": old})));
        assert!(
            refused.len() == 1
                && refused[0].contains("grss")
                && refused[0].contains("Eros")
                && refused[0].contains("light-time-corrected")
                && refused[0].contains("refusing to compare this row"),
            "{refused:?}"
        );
        // The observer-relative vector, as the runner writes it now: its length is the range.
        let (rows, refused) = run(sky(
            serde_json::json!({"range_vector": rel, "range_origin": "observer"}),
        ));
        assert!(refused.is_empty(), "{refused:?}");
        // The row then leaves the sky card for GRSS's deflection, not for its range.
        assert!(
            rows[0]
                .unsupported_by("grss")
                .is_some_and(|w| w.contains("solar light deflection")),
            "{:?}",
            rows[0].unsupported_by("grss")
        );
    }

    /// JPL's model of Bennu (AMRAT and RHO, no A term) has terms no tool holds: with the SBDB
    /// snapshot given, every tool's rows are excluded by name, empyrean's own included, and the
    /// words are the owner's. An object with no such term is untouched. Mutation: drop
    /// `mark_reference_exclusions` and empyrean keeps its Bennu rows.
    #[test]
    fn an_object_whose_jpl_model_no_tool_holds_leaves_the_cards_for_every_tool() {
        use std::io::Write as _;
        let snapshot = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/sbdb");
        let terms = empyrean_validation::seed::terms_by_object(&snapshot).unwrap();
        let mk = |obj: &str| {
            let mut p = prop_ref(365.0, [1.0, 2.0, 3.0]);
            p.object = obj.into();
            p.t_mjd_tdb = 60365.0;
            p
        };
        let mut rows = vec![mk("Bennu"), mk("Eros")];
        assert_eq!(mark_reference_exclusions(&mut rows, &terms), 1);
        let why = rows[0].unsupported_by("empyrean").unwrap();
        assert!(
            why.starts_with("force model not supported: AMRAT, RHO")
                && why.contains("solar radiation pressure (AMRAT)")
                && why.contains("a thermophysical Yarkovsky model (RHO)"),
            "{why}"
        );
        assert_eq!(rows[1].unsupported_by("empyrean"), None);
        // An external tool's Bennu row: excluded for the same terms, from the raw model.
        JPL_TERMS.with(|t| *t.borrow_mut() = Some(terms));
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"[{{"object":"Bennu","test_type":"propagation","dt_days":365.0,"grss_native":{}}},
                {{"object":"Eros","test_type":"propagation","dt_days":365.0,"grss_native":{}}}]"#,
            native_pos([1.0, 2.0, 3.000001], 60365.0),
            native_pos([1.0, 2.0, 3.000001], 60365.0)
        )
        .unwrap();
        let mut prows = vec![mk("Bennu"), mk("Eros")];
        let r = merge_grss(&mut prows, f.path());
        JPL_TERMS.with(|t| *t.borrow_mut() = None);
        r.unwrap();
        assert!(
            prows[0]
                .unsupported_by("grss")
                .is_some_and(|w| w.starts_with("force model not supported: AMRAT, RHO")),
            "{:?}",
            prows[0].unsupported_by("grss")
        );
        assert_eq!(prows[0].grss_vs_horizons_km, None);
        assert!(prows[1].grss_vs_horizons_km.is_some());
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
            p.ref_pos_au = Some([1.0, 0.0, 0.0]);
            p
        }];
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"[{{"object":"Eros","test_type":"propagation","dt_days":365.0,
                  "grss_native":{}}}]"#,
            native_pos([1.0, 0.0, 1e-6], 60365.0)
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
            correction_date: None,
            errata_file: None,
            od_compare: None,
            od_arcs: None,
            dropped: Vec::new(),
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
            correction_date: None,
            errata_file: None,
            od_compare: None,
            od_arcs: None,
            dropped: Vec::new(),
        })
        .unwrap();
        let sum: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&summary).unwrap()).unwrap();
        assert_eq!(sum["comparators"].as_array().unwrap().len(), 0);
    }

    // ── the full-catalog comparator requirement (ci-check) ─────────────────

    /// The run's `EXTERNAL_TOOLS` on the full-catalog hosted run 44355534056,
    /// plus `jpl-sbdb`, which the workflow adds.
    const FULL_RUN_TOOLS: [&str; 12] = [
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
        "fit-vs-jpl",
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

    /// Review E4: the fitted-orbit comparison with JPL is required on a full catalog, named like a
    /// tool: absent, failed (an isolated error) and empty each fail by name, and a clean one passes.
    #[test]
    fn fit_vs_jpl_absent_failed_or_empty_fails_by_name() {
        let mut absent = full_summary(7);
        absent["comparators"]
            .as_array_mut()
            .unwrap()
            .retain(|c| c["tool"] != "fit-vs-jpl");
        let out = requirement(&absent, &FULL_RUN_TOOLS);
        assert!(
            out.failures
                .iter()
                .any(|f| f.contains("comparator fit-vs-jpl") && f.contains("ABSENT")),
            "{:?}",
            out.failures
        );

        let mut failed = full_summary(7);
        for c in failed["comparators"].as_array_mut().unwrap() {
            if c["tool"] == "fit-vs-jpl" {
                c["status"] = serde_json::json!("failed");
                c["reason"] = serde_json::json!("SBDB covariance block missing for 2008 TC3");
            }
        }
        let out = requirement(&failed, &FULL_RUN_TOOLS);
        assert!(
            out.failures
                .iter()
                .any(|f| f.contains("comparator fit-vs-jpl")
                    && f.contains("FAILED")
                    && f.contains("2008 TC3")),
            "{:?}",
            out.failures
        );

        let mut empty = full_summary(7);
        set_path_rows(&mut empty, "fit-vs-jpl", "fits", 0);
        let out = requirement(&empty, &FULL_RUN_TOOLS);
        assert!(
            out.failures
                .iter()
                .any(|f| f.contains("comparator fit-vs-jpl") && f.contains("merged 0 rows")),
            "{:?}",
            out.failures
        );
        assert!(
            requirement(&full_summary(7), &FULL_RUN_TOOLS)
                .failures
                .is_empty()
        );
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
    // Runs the fit-vs-jpl comparator, which builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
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
        // The fitted-orbit comparison with JPL runs when its inputs are given (no fits: 0 rows).
        let orbits = dir.path().join("orbits.jsonl");
        std::fs::write(&orbits, "").unwrap();
        args.od_orbits = Some(orbits);
        args.od_fit_rows = Some(empty.clone());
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
            correction_date: None,
            errata_file: None,
            od_compare: None,
            od_arcs: None,
            dropped: Vec::new(),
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

    // ── runner fields: nothing a runner writes is dropped ────────────────
    //
    // `merge-external` reads each runner's rows as JSON and picks fields. A field
    // no merge reads used to vanish without a word (kete's and jorbit's accuracy,
    // every tool's fitted orbit). Reads now go through the comparators' ledger, and
    // the merge fails on any non-null runner field nobody read.

    /// (group, runner key, schema field, sample JSON): every runner field the schema
    /// gained when the merge started refusing to drop them. Generated from the
    /// runner-field table the schema block was generated from.
    const RUNNER_FIELDS: &[(&str, &str, &str, &str)] = &[
        (
            "findorb",
            "fo_state_frame",
            "findorb_state_frame",
            r#""ecliptic_j2000/sun""#,
        ),
        (
            "kete",
            "kete_od_fit_cov",
            "kete_od_fit_cov",
            r#"[[1.0,0.0,0.0,0.0,0.0,0.0],[0.0,2.0,0.0,0.0,0.0,0.0],[0.0,0.0,3.0,0.0,0.0,0.0],[0.0,0.0,0.0,4.0,0.0,0.0],[0.0,0.0,0.0,0.0,5.0,0.0],[0.0,0.0,0.0,0.0,0.0,6.0]]"#,
        ),
        (
            "kete",
            "kete_od_fit_vel_au_d",
            "kete_od_fit_vel_au_d",
            r#"[1.0,2.0,3.0]"#,
        ),
        (
            "kete",
            "kete_od_fit_pos_au",
            "kete_od_fit_pos_au",
            r#"[1.0,2.0,3.0]"#,
        ),
        (
            "grss",
            "grss_error_kind",
            "grss_error_kind",
            r#""exception""#,
        ),
        (
            "grss",
            "grss_od_nongrav_gravity_only",
            "grss_od_nongrav_gravity_only",
            r#"false"#,
        ),
        (
            "grss",
            "grss_od_nongrav_a",
            "grss_od_nongrav_a",
            r#"[1.0e-9,2.0e-9,0.0]"#,
        ),
        (
            "grss",
            "grss_od_nongrav_g",
            "grss_od_nongrav_g",
            r#"[0.1112620426,2.808,2.15,5.093,4.6142]"#,
        ),
        (
            "grss",
            "grss_od_nongrav_dt_modelled",
            "grss_od_nongrav_dt_modelled",
            r#"false"#,
        ),
        (
            "kete",
            "kete_od_nongrav_gravity_only",
            "kete_od_nongrav_gravity_only",
            r#"false"#,
        ),
        (
            "kete",
            "kete_od_nongrav_a",
            "kete_od_nongrav_a",
            r#"[1.0e-9,2.0e-9,0.0]"#,
        ),
        (
            "kete",
            "kete_od_nongrav_g",
            "kete_od_nongrav_g",
            r#"[0.1112620426,2.808,2.15,5.093,4.6142]"#,
        ),
        (
            "kete",
            "kete_od_nongrav_dt_modelled",
            "kete_od_nongrav_dt_modelled",
            r#"false"#,
        ),
        (
            "grss",
            "grss_cov",
            "grss_cov",
            r#"[[1.0,0.0,0.0,0.0,0.0,0.0],[0.0,2.0,0.0,0.0,0.0,0.0],[0.0,0.0,3.0,0.0,0.0,0.0],[0.0,0.0,0.0,4.0,0.0,0.0],[0.0,0.0,0.0,0.0,5.0,0.0],[0.0,0.0,0.0,0.0,0.0,6.0]]"#,
        ),
        (
            "layup",
            "layup_cov_bcart_eq",
            "layup_cov_bcart_eq",
            r#"[[1.0,0.0,0.0,0.0,0.0,0.0],[0.0,2.0,0.0,0.0,0.0,0.0],[0.0,0.0,3.0,0.0,0.0,0.0],[0.0,0.0,0.0,4.0,0.0,0.0],[0.0,0.0,0.0,0.0,5.0,0.0],[0.0,0.0,0.0,0.0,0.0,6.0]]"#,
        ),
        (
            "orbfit",
            "orbfit_covariance_frame",
            "orbfit_covariance_frame",
            r#""s""#,
        ),
        (
            "orbfit",
            "orbfit_epoch_scale",
            "orbfit_epoch_scale",
            r#""s""#,
        ),
        (
            "orbfit",
            "orbfit_epoch_mjd_tt",
            "orbfit_epoch_mjd_tt",
            r#"1.5"#,
        ),
        (
            "adam_core",
            "adam_core_force_model",
            "adam_core_force_model",
            r#""s""#,
        ),
        (
            "adam_core",
            "adam_core_propagator",
            "adam_core_propagator",
            r#""s""#,
        ),
        (
            "adam_core",
            "adam_core_epsilon",
            "adam_core_epsilon",
            r#"1.5"#,
        ),
        (
            "adam_core",
            "adam_core_adaptive_mode",
            "adam_core_adaptive_mode",
            r#"7"#,
        ),
        (
            "adam_core",
            "adam_core_models",
            "adam_core_models",
            r#"["C51","C53"]"#,
        ),
        (
            "adam_core",
            "adam_core_profile",
            "adam_core_profile",
            r#""s""#,
        ),
        (
            "adam_core",
            "adam_core_sigma_fill",
            "adam_core_sigma_fill",
            r#""s""#,
        ),
        (
            "adam_core",
            "adam_core_n_obs_dropped_spacebased",
            "adam_core_n_obs_dropped_spacebased",
            r#"7"#,
        ),
        (
            "adam_core",
            "adam_core_dropped_stations",
            "adam_core_dropped_stations",
            r#"["C51","C53"]"#,
        ),
        (
            "adam_core",
            "adam_core_status_code",
            "adam_core_status_code",
            r#""s""#,
        ),
        (
            "adam_core",
            "adam_core_iterations",
            "adam_core_iterations",
            r#"7"#,
        ),
        (
            "adam_core",
            "adam_core_arc_length_days",
            "adam_core_arc_length_days",
            r#"1.5"#,
        ),
        (
            "adam_core",
            "adam_core_state_bcart_eq",
            "adam_core_state_bcart_eq",
            r#"[1.0,2.0,3.0,4.0,5.0,6.0]"#,
        ),
        (
            "adam_core",
            "adam_core_epoch_mjd_tdb",
            "adam_core_epoch_mjd_tdb",
            r#"1.5"#,
        ),
        (
            "adam_core",
            "adam_core_cov",
            "adam_core_cov",
            r#"[[1.0,0.0,0.0,0.0,0.0,0.0],[0.0,2.0,0.0,0.0,0.0,0.0],[0.0,0.0,3.0,0.0,0.0,0.0],[0.0,0.0,0.0,4.0,0.0,0.0],[0.0,0.0,0.0,0.0,5.0,0.0],[0.0,0.0,0.0,0.0,0.0,6.0]]"#,
        ),
        (
            "adam_core",
            "adam_core_timed_out",
            "adam_core_timed_out",
            r#"true"#,
        ),
        (
            "adam_core",
            "adam_core_wall_s",
            "adam_core_wall_s",
            r#"1.5"#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_force_model",
            "adam_core_rust_force_model",
            r#""s""#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_propagator",
            "adam_core_rust_propagator",
            r#""s""#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_n_obs_parsed",
            "adam_core_rust_n_obs_parsed",
            r#"7"#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_profile",
            "adam_core_rust_profile",
            r#""s""#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_sigma_fill",
            "adam_core_rust_sigma_fill",
            r#""s""#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_n_obs_dropped_spacebased",
            "adam_core_rust_n_obs_dropped_spacebased",
            r#"7"#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_dropped_stations",
            "adam_core_rust_dropped_stations",
            r#"["C51","C53"]"#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_status_code",
            "adam_core_rust_status_code",
            r#""s""#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_iterations",
            "adam_core_rust_iterations",
            r#"7"#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_arc_length_days",
            "adam_core_rust_arc_length_days",
            r#"1.5"#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_state_bcart_eq",
            "adam_core_rust_state_bcart_eq",
            r#"[1.0,2.0,3.0,4.0,5.0,6.0]"#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_epoch_mjd_tdb",
            "adam_core_rust_epoch_mjd_tdb",
            r#"1.5"#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_cov",
            "adam_core_rust_cov",
            r#"[[1.0,0.0,0.0,0.0,0.0,0.0],[0.0,2.0,0.0,0.0,0.0,0.0],[0.0,0.0,3.0,0.0,0.0,0.0],[0.0,0.0,0.0,4.0,0.0,0.0],[0.0,0.0,0.0,0.0,5.0,0.0],[0.0,0.0,0.0,0.0,0.0,6.0]]"#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_timed_out",
            "adam_core_rust_timed_out",
            r#"true"#,
        ),
        (
            "adam_core_rust",
            "adam_core_rust_wall_s",
            "adam_core_rust_wall_s",
            r#"1.5"#,
        ),
        ("assist", "a1", "assist_a1", r#"1.5"#),
        ("assist", "a2", "assist_a2", r#"1.5"#),
        ("assist", "a3", "assist_a3", r#"1.5"#),
        ("assist", "has_nongrav", "assist_has_nongrav", r#"true"#),
        ("assist", "assist_config", "assist_config", r#""s""#),
        (
            "assist",
            "rebound_version",
            "assist_rebound_version",
            r#""s""#,
        ),
        ("assist", "status", "assist_status", r#""s""#),
        (
            "assist",
            "assist_fail_reason",
            "assist_fail_reason",
            r#""s""#,
        ),
        (
            "assist",
            "assist_fail_elapsed_s",
            "assist_fail_elapsed_s",
            r#"1.5"#,
        ),
        ("assist", "assist_fail_cap_s", "assist_fail_cap_s", r#"1.5"#),
        (
            "findorb",
            "fo_elements",
            "findorb_elements",
            r#"{"model":"m","n":2}"#,
        ),
        (
            "findorb",
            "fo_state_vector",
            "findorb_state_vector",
            r#"[1.0,2.0,3.0,4.0,5.0,6.0]"#,
        ),
        (
            "findorb",
            "fo_covariance_6x6",
            "findorb_covariance_6x6",
            r#"[[1.0,0.0,0.0,0.0,0.0,0.0],[0.0,2.0,0.0,0.0,0.0,0.0],[0.0,0.0,3.0,0.0,0.0,0.0],[0.0,0.0,0.0,4.0,0.0,0.0],[0.0,0.0,0.0,0.0,5.0,0.0],[0.0,0.0,0.0,0.0,0.0,6.0]]"#,
        ),
        ("findorb", "fo_epoch_jd_tt", "findorb_epoch_jd_tt", r#"1.5"#),
        ("findorb", "fo_n_obs_total", "findorb_n_obs_total", r#"7"#),
        (
            "findorb",
            "fo_weighted_rms_residual",
            "findorb_weighted_rms_residual",
            r#"1.5"#,
        ),
        ("findorb", "fo_error", "findorb_error", r#""s""#),
        (
            "findorb_geo",
            "fo_geo_vel_au_d",
            "findorb_geo_vel_au_d",
            r#"[1.0,2.0,3.0]"#,
        ),
        (
            "grss",
            "grss_state_frame",
            "grss_state_frame",
            r#""icrf/ssb""#,
        ),
        (
            "layup",
            "layup_state_frame",
            "layup_state_frame",
            r#""icrf/ssb""#,
        ),
        ("grss", "grss_pos_au", "grss_pos_au", r#"[1.0,2.0,3.0]"#),
        ("grss", "grss_vel_au_d", "grss_vel_au_d", r#"[1.0,2.0,3.0]"#),
        ("grss", "grss_epoch_mjd_tdb", "grss_epoch_mjd_tdb", r#"1.5"#),
        ("grss", "grss_iterations", "grss_iterations", r#"7"#),
        ("grss", "grss_weighted_rms", "grss_weighted_rms", r#"1.5"#),
        ("grss", "grss_rms_ra_arcsec", "grss_rms_ra_arcsec", r#"1.5"#),
        (
            "grss",
            "grss_rms_dec_arcsec",
            "grss_rms_dec_arcsec",
            r#"1.5"#,
        ),
        ("kete", "kete_od_converged", "kete_od_converged", r#"true"#),
        (
            "kete",
            "kete_od_rms_ra_arcsec",
            "kete_od_rms_ra_arcsec",
            r#"1.5"#,
        ),
        (
            "kete",
            "kete_od_rms_dec_arcsec",
            "kete_od_rms_dec_arcsec",
            r#"1.5"#,
        ),
        (
            "kete",
            "kete_od_rms_weighted",
            "kete_od_rms_weighted",
            r#"1.5"#,
        ),
        ("kete", "kete_od_n_records", "kete_od_n_records", r#"7"#),
        (
            "kete",
            "kete_od_n_obs_ingested",
            "kete_od_n_obs_ingested",
            r#"7"#,
        ),
        ("kete", "kete_od_dropped", "kete_od_dropped", r#"{"why":3}"#),
        ("kete", "kete_od_n_obs_used", "kete_od_n_obs_used", r#"7"#),
        (
            "kete",
            "kete_od_fit_epoch_mjd_tdb",
            "kete_od_fit_epoch_mjd_tdb",
            r#"1.5"#,
        ),
        ("kete", "kete_od_error", "kete_od_error", r#""s""#),
        (
            "layup",
            "layup_state_bcart_eq",
            "layup_state_bcart_eq",
            r#"[1.0,2.0,3.0,4.0,5.0,6.0]"#,
        ),
        (
            "layup",
            "layup_epoch_mjd_tdb",
            "layup_epoch_mjd_tdb",
            r#"1.5"#,
        ),
        ("layup", "layup_niter", "layup_niter", r#"7"#),
        ("layup", "layup_method", "layup_method", r#""s""#),
        (
            "layup",
            "layup_nongrav_adopted",
            "layup_nongrav_adopted",
            r#"{"A1":1e-9}"#,
        ),
        (
            "layup",
            "layup_sigma_source",
            "layup_sigma_source",
            r#"{"model":"m","n":2}"#,
        ),
        ("layup", "layup_error", "layup_error", r#""s""#),
        ("oorb", "oorb_model_note", "oorb_model_note", r#""s""#),
        (
            "orbfit",
            "orbfit_orbit_pos_au",
            "orbfit_orbit_pos_au",
            r#"[1.0,2.0,3.0]"#,
        ),
        (
            "orbfit",
            "orbfit_orbit_vel_au_d",
            "orbfit_orbit_vel_au_d",
            r#"[1.0,2.0,3.0]"#,
        ),
        (
            "orbfit",
            "orbfit_epoch_mjd_tdb",
            "orbfit_epoch_mjd_tdb",
            r#"1.5"#,
        ),
        (
            "orbfit",
            "orbfit_covariance_6x6",
            "orbfit_covariance_6x6",
            r#"[[1.0,0.0,0.0,0.0,0.0,0.0],[0.0,2.0,0.0,0.0,0.0,0.0],[0.0,0.0,3.0,0.0,0.0,0.0],[0.0,0.0,0.0,4.0,0.0,0.0],[0.0,0.0,0.0,0.0,5.0,0.0],[0.0,0.0,0.0,0.0,0.0,6.0]]"#,
        ),
        ("orbfit", "orbfit_n_obs_total", "orbfit_n_obs_total", r#"7"#),
        (
            "orbfit",
            "orbfit_is_nongrav",
            "orbfit_is_nongrav",
            r#"true"#,
        ),
        (
            "orbfit",
            "orbfit_nongrav_a",
            "orbfit_nongrav_a",
            r#"[0.5,0.25]"#,
        ),
        (
            "orbfit",
            "orbfit_error_model",
            "orbfit_error_model",
            r#""s""#,
        ),
        (
            "orbfit",
            "orbfit_error_kind",
            "orbfit_error_kind",
            r#""no_start""#,
        ),
        (
            "orbfit",
            "orbfit_left_out_naif",
            "orbfit_left_out_naif",
            r#"[2000007]"#,
        ),
        (
            "orbfit",
            "orbfit_seed_origin",
            "orbfit_seed_origin",
            r#""s""#,
        ),
        (
            "orbfit",
            "orbfit_od_start",
            "orbfit_od_start",
            r#"{"seed":7,"draw_index":1,"n_rejected":1,"position_offset_km":1234.5,"velocity_offset_km_s":0.001,"target_position_offset_km":1234.5}"#,
        ),
        (
            "grss",
            "grss_od_start",
            "grss_od_start",
            r#"{"seed":7,"draw_index":1,"n_rejected":1,"position_offset_km":1234.5,"velocity_offset_km_s":0.001,"target_position_offset_km":1234.5}"#,
        ),
    ];

    /// A tool's native propagated position, ICRF about the SSB in au at `epoch`.
    fn native_pos(pos: [f64; 3], epoch: f64) -> String {
        serde_json::json!({"frame":"icrf","origin":"ssb","time_scale":"tdb",
            "distance_unit":"au","epoch_mjd":epoch,"pos":pos})
        .to_string()
    }

    /// A tool's native sky position, ICRF, radians, with a range in au.
    fn native_sky(ra_rad: f64, dec_rad: f64, range_au: f64) -> String {
        serde_json::json!({"frame":"icrf","angle_unit":"deg","ra":ra_rad.to_degrees(),
            "dec":dec_rad.to_degrees(),"range":range_au,"range_unit":"au",
            "epoch_mjd":60030.0,"time_scale":"tdb"})
        .to_string()
    }

    /// A tool's native propagated position labelled as its contract declares (frame, origin, time
    /// scale, unit), the position as given.
    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn native_pos_for(tool: &str, pos: [f64; 3], epoch: f64) -> String {
        let a = empyrean_validation::adapter::adapter(tool).expect("a registered tool");
        let b = a
            .contract
            .state_out
            .expect("a tool with a propagated state");
        let lab = |l: &str| l.to_string();
        let _ = lab;
        serde_json::json!({
            "frame": empyrean_validation::convert::frame_label(b.frame),
            "origin": empyrean_validation::convert::origin_label(b.origin),
            "time_scale": b.scale,
            "distance_unit": b.dist,
            "epoch_mjd": match b.scale {
                empyrean_validation::convert::Scale::Tdb => epoch,
                other => {
                    // The epoch in the tool's own scale, from the engine.
                    let ctx = offline_context().unwrap();
                    other
                        .from_tdb(epoch, &empyrean_validation::adapter::ContextEngine(&ctx))
                        .unwrap()
                }
            },
            "pos": pos,
        })
        .to_string()
    }

    /// A propagation reference row at (`Eros`, `dt`) carrying Horizons' position.
    fn prop_ref(dt: f64, reference: [f64; 3]) -> ValidationResult {
        let mut p = ValidationResult::empty();
        p.object = "Eros".into();
        p.test_type = "propagation".into();
        p.dt_days = dt;
        p.t_mjd_tdb = 60000.0 + dt;
        p.ref_pos_au = Some(reference);
        p
    }

    /// An ephemeris reference row at (`Eros`, `dt`, `obs`) carrying Horizons' RA, Dec and range.
    fn eph_ref(dt: f64, obs: &str, ra: f64, dec: f64, rho: f64) -> ValidationResult {
        let mut e = ValidationResult::empty();
        e.object = "Eros".into();
        e.test_type = "ephemeris".into();
        e.dt_days = dt;
        e.observer = Some(obs.into());
        e.ref_ra_rad = Some(ra);
        e.ref_dec_rad = Some(dec);
        e.ref_rho_au = Some(rho);
        e
    }

    const ARCSEC: f64 = std::f64::consts::PI / 180.0 / 3600.0;

    /// Each merge that converts native results, called directly on a one-row plan and a runner
    /// file `body`, returning the merge's error text (or "ok").
    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn merge_direct(tool: &str, body: &str) -> String {
        use std::io::Write as _;
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(body.as_bytes()).unwrap();
        let mut rows = vec![{
            let mut p = prop_ref(30.0, [1.0, 0.0, 0.0]);
            p.t_mjd_tdb = 60030.0;
            p
        }];
        let r: Result<(), String> = match tool {
            "oorb" => merge_oorb(&mut rows, f.path())
                .map(|_| ())
                .map_err(|e| e.to_string()),
            "grss" => merge_grss(&mut rows, f.path())
                .map(|_| ())
                .map_err(|e| e.to_string()),
            "assist" => merge_assist(&mut rows, f.path())
                .map(|_| ())
                .map_err(|e| e.to_string()),
            "adam-core" => merge_adam_core(&mut rows, f.path())
                .map(|_| ())
                .map_err(|e| e.to_string()),
            "adam-core-rust" => merge_adam_core_rust(&mut rows, f.path())
                .map(|_| ())
                .map_err(|e| e.to_string()),
            t @ ("kete" | "jorbit") => {
                merge_tool_times(&mut rows, f.path(), t, "x", |_, _| {}, |_, _| {})
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            }
            other => panic!("{other}"),
        };
        r.err().unwrap_or_else(|| "ok".into())
    }

    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    const PROP_TOOLS: [(&str, &str); 7] = [
        ("oorb", "oorb"),
        ("grss", "grss"),
        ("assist", "assist"),
        ("adam-core", "adam_core"),
        ("adam-core-rust", "adam_core_rust"),
        ("kete", "kete"),
        ("jorbit", "jorbit"),
    ];

    /// Every merge that converts a tool's native result refuses a runner that wrote its own
    /// comparison with Horizons, or its own raw position, and a result whose own epoch is not the
    /// reference epoch, and two records for one row. Mutation: drop the guard in
    /// `convert_native_results` and these fail.
    // Builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn every_converting_merge_refuses_runner_made_comparisons_raw_positions_wrong_epochs_and_duplicates()
     {
        for (tool, p) in PROP_TOOLS {
            let tt = if tool == "assist" {
                "assist"
            } else {
                "propagation"
            };
            let rec = |extra: &str| {
                format!(
                    r#"[{{"object":"Eros","test_type":"{tt}","dt_days":30.0,"propagation_uncertainty":"a",{extra}}}]"#
                )
            };
            let e = merge_direct(tool, &rec(&format!(r#""{p}_vs_horizons_km":1.0"#)));
            assert!(e.contains(&format!("{p}_vs_horizons_km")), "{tool}: {e}");
            let e = merge_direct(tool, &rec(&format!(r#""{p}_pos_au":[1.0,0.0,0.0]"#)));
            assert!(e.contains(&format!("{p}_pos_au")), "{tool}: {e}");
            // A native result a second off the reference epoch is refused by name.
            let late = format!(
                r#""{p}_native":{}"#,
                native_pos_for(tool, [1.0, 0.0, 0.0], 60030.0 + 1.0 / 86_400.0)
            );
            let _ = empyrean_validation::comparators::take_refusals();
            assert_eq!(merge_direct(tool, &rec(&late)), "ok", "{tool}");
            let refused = empyrean_validation::comparators::take_refusals();
            assert!(
                refused.len() == 1
                    && refused[0].contains("own epoch")
                    && refused[0].contains(tool.replace('-', "_").as_str())
                    && refused[0].contains("refusing to compare this row"),
                "{tool}: {refused:?}"
            );
            // On time (and 10 us off, inside the 50 us limit) it merges.
            let ok = format!(
                r#""{p}_native":{}"#,
                native_pos_for(tool, [1.0, 0.0, 0.0], 60030.0 + 10e-6 / 86_400.0)
            );
            assert_eq!(merge_direct(tool, &rec(&ok)), "ok", "{tool}");
            assert!(
                empyrean_validation::comparators::take_refusals().is_empty(),
                "{tool}: 10 us is inside the limit"
            );
            // Two records for one row.
            let one = rec(&ok);
            let two = format!("[{},{}]", &one[1..one.len() - 1], &one[1..one.len() - 1]);
            let e = merge_direct(tool, &two);
            assert!(e.contains("both for one row"), "{tool}: {e}");
        }
    }

    /// Plant a violation of each invariant gate and show it fires, by tool, object and value; and
    /// show the same rows, unplanted, pass. Mutation: drop a `record` call in
    /// `convert_native_results` and the matching assertion fails.
    // Builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn a_planted_violation_of_each_invariant_gate_fires_by_tool_object_and_value() {
        use empyrean_validation::invariants as inv;
        let au = empyrean_validation::compare::AU_KM;
        for (tool, p) in PROP_TOOLS {
            if tool == "assist" {
                continue; // an ASSIST record is typed `assist`; the same code path, below.
            }
            let run = |offset_km: f64, epoch_off_s: f64| {
                use std::io::Write as _;
                let _ = inv::take_recorded();
                let _ = empyrean_validation::comparators::take_refusals();
                let mut f = tempfile::NamedTempFile::new().unwrap();
                let pos = [1.0 + offset_km / au, 0.0, 0.0];
                write!(
                    f,
                    r#"[{{"object":"Eros","test_type":"propagation","dt_days":0.0,"{p}_native":{}}}]"#,
                    native_pos_for(tool, pos, 60000.0 + epoch_off_s / 86_400.0)
                )
                .unwrap();
                let mut rows = vec![{
                    let mut r = prop_ref(0.0, [1.0, 0.0, 0.0]);
                    r.t_mjd_tdb = 60000.0;
                    r.ic_pos_au = Some([1.0, 0.0, 0.0]);
                    r
                }];
                match tool {
                    "oorb" => merge_oorb(&mut rows, f.path()).map(|_| ()),
                    "grss" => merge_grss(&mut rows, f.path()).map(|_| ()),
                    "adam-core" => merge_adam_core(&mut rows, f.path()).map(|_| ()),
                    "adam-core-rust" => merge_adam_core_rust(&mut rows, f.path()).map(|_| ()),
                    t => merge_tool_times(&mut rows, f.path(), t, "x", |_, _| {}, |_, _| {})
                        .map(|_| ()),
                }
                .unwrap();
                inv::take_recorded()
            };
            // Clean: on time, on the catalog state. (oorb's ecliptic heliocentric label moves
            // a barycentric (1, 0, 0) by the Sun's offset, so its clean offset is the move.)
            if tool != "oorb" && tool != "kete" {
                let ms = run(0.0, 0.0);
                assert!(ms.iter().all(|m| !m.violated()), "{tool}: {ms:?}");
                assert!(
                    ms.iter().any(|m| m.gate == inv::ZERO_PROPAGATION)
                        && ms.iter().any(|m| m.gate == inv::NATIVE_EPOCH),
                    "{tool}: both gates measured: {ms:?}"
                );
                // Planted: a tool 5 m from the catalog state at dt = 0.
                let ms = run(5.0e-3, 0.0);
                let zp = ms
                    .iter()
                    .find(|m| m.gate == inv::ZERO_PROPAGATION && !m.expected)
                    .unwrap();
                assert!(
                    zp.violated() && (zp.value - 5.0e-3).abs() < 1e-6,
                    "{tool}: {zp:?}"
                );
                let f = inv::failures(&ms);
                assert!(
                    f.iter().any(|l| l.contains(tool)
                        && l.contains("Eros")
                        && l.contains("zero_propagation")),
                    "{tool}: {f:?}"
                );
            }
            // Planted: an epoch two seconds off the reference.
            let ms = run(0.0, 2.0);
            let ep = ms
                .iter()
                .find(|m| m.gate == inv::NATIVE_EPOCH && !m.expected)
                .unwrap();
            if tool == "jorbit" {
                // jorbit reports no epoch of its own: flagged unchecked, never a pass or a
                // violation.
                assert!(ep.unchecked && !ep.violated(), "{ep:?}");
                continue;
            }
            assert!(
                ep.violated() && (ep.value - 2.0e6).abs() < 1e3,
                "{tool}: {ep:?}"
            );
            assert!(
                inv::failures(&ms)
                    .iter()
                    .any(|l| l.contains("native_epoch") && l.contains("Eros")),
                "{tool}"
            );
        }
    }

    /// A temp dir holding a base file with one OD row and a runner file `body`, and the
    /// merge result of `flag`.
    fn merge_one(flag: &str, body: &str) -> (tempfile::TempDir, Result<(), String>) {
        let dir = tempfile::tempdir().unwrap();
        let runner = dir.path().join("runner.json");
        std::fs::write(&runner, body).unwrap();
        let args = merge_args(dir.path(), &[(flag, runner.as_path())]);
        let r = merge_external(args).map_err(|e| e.to_string());
        (dir, r)
    }

    fn merged_rows(dir: &std::path::Path) -> Vec<serde_json::Value> {
        serde_json::from_str(&std::fs::read_to_string(dir.join("merged.json")).unwrap()).unwrap()
    }

    #[test]
    fn a_runner_field_no_merge_reads_fails_the_merge_naming_tool_field_and_rows() {
        let (dir, r) = merge_one(
            "kete",
            r#"[{"object":"Eros","test_type":"orbit_determination","kete_time_ms":3.0,
                 "kete_not_in_the_schema":5.0},
                {"object":"Bennu","test_type":"orbit_determination","kete_not_in_the_schema":6.0}]"#,
        );
        let e = r.expect_err("a field the schema does not carry must fail the merge");
        assert!(
            e.contains("kete: field `kete_not_in_the_schema` on 2 orbit_determination row(s)"),
            "{e}"
        );
        assert!(
            !dir.path().join("merged.json").exists(),
            "a failed merge writes nothing"
        );
    }

    /// Review E5: a runner value of the wrong type (a string where a float or count is expected) was
    /// `.as_f64()` -> `None` and dropped without a word in layup, OrbFit, find_orb and the rest. It is
    /// now a merge error that names the field, for every merge the review named.
    #[test]
    fn a_wrong_typed_runner_value_fails_the_merge_naming_the_field() {
        for (flag, key, body) in [
            ("layup", "layup_chi2", r#""10.5""#),
            ("layup", "layup_n_obs_used", r#""12""#),
            ("orbfit", "orbfit_rms_arcsec", r#""0.4""#),
            ("orbfit", "orbfit_n_obs_used", r#""55""#),
            ("findorb", "fo_rms_residual", r#""0.3""#),
            ("findorb", "fo_n_obs_used", r#""80""#),
        ] {
            let json = format!(
                r#"[{{"object":"Eros","test_type":"orbit_determination","{key}":{body}}}]"#
            );
            let (_dir, r) = merge_one(flag, &json);
            let text = match r {
                Err(e) => e,
                Ok(()) => comparators::read_sidecar(&_dir.path().join("merged.json"))
                    .unwrap()
                    .unwrap()
                    .iter()
                    .filter_map(|o| o.reason.clone())
                    .collect::<Vec<_>>()
                    .join("; "),
            };
            assert!(
                text.contains(key) && text.contains("not of the schema's type"),
                "{flag}: a string in `{key}` must fail by name: {text:?}"
            );
        }
        // The right type merges.
        let (dir, r) = merge_one(
            "layup",
            r#"[{"object":"Eros","test_type":"orbit_determination","layup_chi2":10.5,"layup_n_obs_used":12}]"#,
        );
        r.unwrap();
        assert_eq!(merged_rows(dir.path())[0]["layup_chi2"], 10.5);
    }

    #[test]
    fn every_tool_with_a_dropped_field_is_named_in_one_error() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("kete.json");
        std::fs::write(
            &a,
            r#"[{"object":"Eros","test_type":"orbit_determination","kete_extra":1.0}]"#,
        )
        .unwrap();
        let b = dir.path().join("layup.json");
        std::fs::write(
            &b,
            r#"[{"object":"Eros","test_type":"orbit_determination","layup_extra":"x"}]"#,
        )
        .unwrap();
        let e = merge_external(merge_args(dir.path(), &[("kete", &a), ("layup", &b)]))
            .unwrap_err()
            .to_string();
        assert!(e.contains("kete: field `kete_extra`"), "{e}");
        assert!(e.contains("layup: field `layup_extra`"), "{e}");
        assert!(e.contains("2 runner field(s)"), "{e}");
    }

    #[test]
    fn a_runner_field_of_the_wrong_type_fails_the_merge_instead_of_vanishing() {
        let (dir, r) = merge_one(
            "layup",
            r#"[{"object":"Eros","test_type":"orbit_determination","layup_niter":"three"}]"#,
        );
        let e = r.expect_err("a wrong-typed value is a dropped value");
        assert!(e.contains("layup_niter"), "{e}");
        assert!(!dir.path().join("merged.json").exists());
    }

    #[test]
    fn runner_owned_fields_are_carried_under_the_tools_name_and_plan_echoes_only_when_equal() {
        // C9: the runner's own stamps and labels (timestamp, notes, force_model, the epochs of its
        // pass, source_version) are carried on the row under `tool_run[tool]`, not exempted.
        let (dir, r) = merge_one(
            "kete",
            r#"[{"object":"Eros","test_type":"orbit_determination",
                 "epoch_mjd_tdb":60000.0,"dt_days":0.0,"t_mjd_tdb":60001.0,
                 "force_model":"standard","channel":"kete","observer":null,
                 "propagation_uncertainty":null,"timestamp":"t","notes":"n",
                 "source_version":"kete 3.3.0","kete_time_ms":3.0}]"#,
        );
        r.unwrap();
        let rows = merged_rows(dir.path());
        assert_eq!(rows[0]["kete_time_ms"], 3.0);
        let run = &rows[0]["tool_run"]["kete"];
        assert_eq!(run["timestamp"], "t");
        assert_eq!(run["notes"], "n");
        assert_eq!(run["force_model"], "standard");
        assert_eq!(run["source_version"], "kete 3.3.0");
        assert_eq!(run["epoch_mjd_tdb"], "60000.0");
        assert_eq!(run["t_mjd_tdb"], "60001.0");
        // An echo of the plan (`ic_*`, `ref_*`, ...) that is not the plan's value is refused by
        // name; here the plan row carries none, so any value differs.
        for (key, val) in [
            ("ic_pos_au", "[1.0,2.0,3.0]"),
            ("ref_pos_au", "[1.0,2.0,3.0]"),
            ("input_cov_source", "\"sbdb\""),
        ] {
            let body = format!(
                r#"[{{"object":"Eros","test_type":"orbit_determination","dt_days":0.0,"{key}":{val},"kete_time_ms":3.0}}]"#
            );
            let (dir, r) = merge_one("kete", &body);
            r.unwrap();
            let outcomes = comparators::read_sidecar(&dir.path().join("merged.json"))
                .unwrap()
                .unwrap();
            let why = outcomes
                .iter()
                .find(|o| o.tool == "kete")
                .and_then(|o| o.reason.clone())
                .unwrap_or_default();
            assert!(
                why.contains(key) && why.contains("equals the plan"),
                "{key}: {why}"
            );
        }
    }

    #[test]
    fn a_null_runner_field_is_not_a_dropped_field() {
        let (_dir, r) = merge_one(
            "kete",
            r#"[{"object":"Eros","test_type":"orbit_determination","kete_time_ms":3.0,
                 "kete_od_error":null,"kete_whatever":null}]"#,
        );
        r.unwrap();
    }

    #[test]
    fn find_orbs_per_observation_residual_table_is_the_one_named_exception() {
        assert_eq!(comparators::PER_OBSERVATION_PAYLOADS, ["fo_residuals"]);
        let (_dir, r) = merge_one(
            "findorb",
            r#"[{"object":"Eros","test_type":"orbit_determination","fo_rms_residual":0.5,
                 "fo_residuals":[{"JD":2450000.5}]}]"#,
        );
        r.unwrap();
    }

    /// A runner record that carries values no row takes is named unmatched (tool, test type,
    /// object, dt, fields) in the comparator's outcome, never dropped silently. Mutation: stop
    /// setting `folded` in `ToolRecord::mark` and the matched record is named too.
    #[test]
    fn a_record_no_row_takes_is_named_unmatched_and_a_matched_one_is_not() {
        let (dir, r) = merge_one(
            "kete",
            r#"[{"object":"Eros","test_type":"orbit_determination","kete_time_ms":3.0},
                {"object":"Nobody","test_type":"orbit_determination","kete_time_ms":4.0}]"#,
        );
        r.unwrap();
        let outcomes = comparators::read_sidecar(&dir.path().join("merged.json"))
            .unwrap()
            .unwrap();
        let o = outcomes.iter().find(|o| o.tool == "kete").unwrap();
        // Eros has an OD row in the merge_args base file; Nobody has none.
        assert!(
            o.unmatched
                .iter()
                .any(|u| u.contains("Nobody") && u.contains("kete_time_ms")),
            "{:?}",
            o.unmatched
        );
        assert!(
            !o.unmatched.iter().any(|u| u.contains("Eros")),
            "{:?}",
            o.unmatched
        );
    }

    /// Every merge refuses a runner that wrote its own comparison with Horizons or its own raw
    /// position, by field name: the converting merges through `convert_native_results`, every
    /// other (find_orb included) through the dropped-field guard, which fails the merge on a field
    /// no merge reads. A runner's `<prefix>_pos_au` on a propagation record is refused by the
    /// converting merges (never read raw).
    #[test]
    fn every_merge_refuses_a_runner_made_comparison_by_field_name() {
        let flags_and_prefixes = [
            ("findorb", "fo"),
            ("orbfit", "orbfit"),
            ("layup", "layup"),
            ("kete", "kete"),
            ("jorbit", "jorbit"),
            ("oorb", "oorb"),
            ("grss", "grss"),
            ("assist", "assist"),
            ("adam-core", "adam_core"),
            ("adam-core-rust", "adam_core_rust"),
        ];
        for (flag, p) in flags_and_prefixes {
            for derived in ["vs_horizons_km", "separation_arcsec"] {
                let key = format!("{p}_{derived}");
                let body = format!(
                    r#"[{{"object":"Eros","test_type":"propagation","dt_days":30.0,"{key}":1.0}}]"#
                );
                let (dir, r) = merge_one(flag, &body);
                let text = match r {
                    Err(e) => e,
                    Ok(()) => comparators::read_sidecar(&dir.path().join("merged.json"))
                        .unwrap()
                        .unwrap()
                        .iter()
                        .filter_map(|o| o.reason.clone())
                        .collect::<Vec<_>>()
                        .join("; "),
                };
                assert!(
                    text.contains(&key),
                    "{flag}: a runner-written `{key}` must be refused by name: {text:?}"
                );
            }
        }
        // And a raw position on a converting merge's propagation record.
        for (flag, p) in [
            ("oorb", "oorb"),
            ("grss", "grss"),
            ("adam-core", "adam_core"),
        ] {
            let key = format!("{p}_pos_au");
            let body = format!(
                r#"[{{"object":"Eros","test_type":"propagation","dt_days":30.0,"{key}":[1.0,0.0,0.0]}}]"#
            );
            let (dir, r) = merge_one(flag, &body);
            let text = r.err().unwrap_or_else(|| {
                comparators::read_sidecar(&dir.path().join("merged.json"))
                    .unwrap()
                    .unwrap()
                    .iter()
                    .filter_map(|o| o.reason.clone())
                    .collect::<Vec<_>>()
                    .join("; ")
            });
            assert!(text.contains(&key), "{flag}: raw `{key}`: {text:?}");
        }
    }

    /// GRSS's and layup's fitted-state labels are read through their adapters too: the contract's
    /// label merges and lands, another fails the comparator by name.
    #[test]
    fn grss_and_layup_fit_frame_labels_must_be_their_contracts() {
        for (flag, key, field) in [
            ("grss", "grss_state_frame", "grss_state_frame"),
            ("layup", "layup_state_frame", "layup_state_frame"),
        ] {
            let rec = |label: &str| {
                format!(
                    r#"[{{"object":"Eros","test_type":"orbit_determination","{key}":"{label}"}}]"#
                )
            };
            let (dir, r) = merge_one(flag, &rec("icrf/ssb"));
            r.unwrap();
            assert!(
                merged_rows(dir.path())
                    .iter()
                    .any(|row| row[field] == "icrf/ssb"),
                "{flag}: the label landed"
            );
            let (dir, r) = merge_one(flag, &rec("ecliptic_j2000/sun"));
            r.unwrap();
            let outcomes = comparators::read_sidecar(&dir.path().join("merged.json"))
                .unwrap()
                .unwrap();
            let o = outcomes.iter().find(|o| o.tool == flag).unwrap();
            let why = o.reason.clone().unwrap_or_default();
            assert!(
                o.is_failed() && why.contains(flag) && why.contains("icrf/ssb"),
                "{flag}: {why}"
            );
        }
    }

    /// C9: every merge, converting or not, refuses two runner records for one row by name, where
    /// last-wins used to pick one silently. Mutation: drop the identity check in
    /// `read_tool_records` and the non-converting merges overwrite.
    #[test]
    fn every_merge_refuses_two_records_for_one_row_by_name() {
        for flag in [
            "findorb",
            "orbfit",
            "layup",
            "kete",
            "jorbit",
            "oorb",
            "grss",
            "assist",
            "adam-core",
            "adam-core-rust",
        ] {
            let rec = r#"{"object":"Eros","test_type":"orbit_determination","propagation_uncertainty":"none_detection_on"}"#;
            let body = format!("[{rec},{rec}]");
            let (dir, r) = merge_one(flag, &body);
            let text = match r {
                Err(e) => e,
                Ok(()) => comparators::read_sidecar(&dir.path().join("merged.json"))
                    .unwrap()
                    .unwrap()
                    .iter()
                    .filter_map(|o| o.reason.clone())
                    .collect::<Vec<_>>()
                    .join("; "),
            };
            assert!(
                text.contains("both for one row") && text.contains("Eros"),
                "{flag}: {text:?}"
            );
        }
    }

    /// C9: the plan carries an object's OD row twice (the plain one and the method-tagged one) and
    /// GRSS writes one record per row. Each record lands on exactly one row, not both and not the
    /// last on each. Mutation: key the OD index without the tag and the plain row takes the
    /// tagged record's value.
    #[test]
    fn grss_od_records_for_a_plain_and_a_tagged_row_each_land_on_exactly_one_row() {
        use std::io::Write as _;
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"[{{"object":"Eros","test_type":"orbit_determination","grss_rms_arcsec":0.5}},
                {{"object":"Eros","test_type":"orbit_determination",
                  "propagation_uncertainty":"none_detection_on","grss_rms_arcsec":0.9}}]"#
        )
        .unwrap();
        let mut plain = od_row("Eros");
        plain.propagation_uncertainty = None;
        let mut tagged = od_row("Eros");
        tagged.propagation_uncertainty = Some("none_detection_on".into());
        let mut rows = vec![plain, tagged];
        merge_grss(&mut rows, f.path()).unwrap();
        assert_eq!(rows[0].grss_rms_arcsec, Some(0.5));
        assert_eq!(rows[1].grss_rms_arcsec, Some(0.9));
    }

    /// Sky epochs are checked too: OpenOrb prints the MJD UTC of its ephemeris row, and the
    /// harness moves it to TDB with the engine and compares it with the reference instant, to the
    /// larger of 50 us and half its printed step. A row 3 ms off is refused by name and the tool's
    /// on-time row goes on; a tool whose contract declares a sky epoch and whose record has none is
    /// refused; a missing `dt_days` on a native result is refused, not read as 0.
    // Builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn sky_epochs_are_checked_a_wrong_one_refused_by_name_and_a_missing_dt_refused() {
        use empyrean_validation::adapter::Engine as _;
        use empyrean_validation::invariants as inv;
        let ctx = offline_context().unwrap();
        let t_tdb = 60030.0;
        let utc_of = |mjd_tdb: f64| {
            empyrean_validation::adapter::ContextEngine(&ctx)
                .mjd_utc_of_tdb(mjd_tdb)
                .unwrap()
        };
        let sky = |mjd_utc: f64| {
            serde_json::json!({"frame":"icrf","angle_unit":"deg","ra":10.0,"dec":5.0,"range":2.0,
                "range_unit":"au","epoch_mjd":mjd_utc,"time_scale":"utc"})
            .to_string()
        };
        let run = |body: &str| {
            use std::io::Write as _;
            let _ = inv::take_recorded();
            let _ = comparators::take_refusals();
            let mut f = tempfile::NamedTempFile::new().unwrap();
            f.write_all(body.as_bytes()).unwrap();
            let mut e = eph_ref(30.0, "W84", 0.17, 0.087, 2.0);
            e.t_mjd_tdb = t_tdb;
            let mut rows = vec![e];
            let r = merge_oorb(&mut rows, f.path())
                .map(|_| ())
                .map_err(|e| e.to_string());
            (r, inv::take_recorded(), comparators::take_refusals())
        };
        // On time (and 20 us off, inside the 50 us floor): measured, not refused.
        for off_us in [0.0, 20.0] {
            let body = format!(
                r#"[{{"object":"Eros","test_type":"ephemeris","dt_days":30.0,"observer":"W84","oorb_native_sky":{}}}]"#,
                sky(utc_of(t_tdb) + off_us / 86_400e6)
            );
            let (r, ms, refused) = run(&body);
            r.unwrap();
            assert!(refused.is_empty(), "{refused:?}");
            let m = ms
                .iter()
                .find(|m| m.gate == inv::NATIVE_EPOCH && !m.expected)
                .unwrap();
            assert_eq!(m.tool, "oorb:sky");
            assert!(!m.violated() && (m.value - off_us).abs() < 2.0, "{m:?}");
        }
        // 3 ms off: refused by name.
        let body = format!(
            r#"[{{"object":"Eros","test_type":"ephemeris","dt_days":30.0,"observer":"W84","oorb_native_sky":{}}}]"#,
            sky(utc_of(t_tdb) + 3_000.0 / 86_400e6)
        );
        let (r, ms, refused) = run(&body);
        r.unwrap();
        assert!(
            refused.len() == 1
                && refused[0].contains("oorb")
                && refused[0].contains("Eros")
                && refused[0].contains("sky epoch")
                && refused[0].contains("refusing to compare this row"),
            "{refused:?}"
        );
        // OpenOrb's sky epoch is a round trip, recorded as unchecked: it is listed, never passed,
        // and a printed epoch off the reference is still refused (above).
        assert!(
            ms.iter()
                .any(|m| m.gate == inv::NATIVE_EPOCH && m.tool == "oorb:sky" && m.unchecked)
        );
        // OpenOrb's sky epoch is a round trip (not independent), so a record without one is no
        // refusal; a tool whose contract declares an independent sky epoch and whose record has
        // none is still refused (adam-core: `sky_independent` is true).
        let none = r#"[{"object":"Eros","test_type":"ephemeris","dt_days":30.0,"observer":"W84",
            "oorb_native_sky":{"frame":"icrf","angle_unit":"deg","ra":10.0,"dec":5.0,"range":2.0,"range_unit":"au"}}]"#;
        let (r, _, _) = run(none);
        r.unwrap();
        // A native result with no dt_days is refused, not read as 0.
        let nodt = format!(
            r#"[{{"object":"Eros","test_type":"ephemeris","observer":"W84","oorb_native_sky":{}}}]"#,
            sky(utc_of(t_tdb))
        );
        let (r, _, _) = run(&nodt);
        let why = r.err().unwrap_or_default();
        assert!(
            why.contains("no `dt_days`") && why.contains("Eros"),
            "{why}"
        );
    }

    /// A runner echo of the plan is checked for ASSIST's `assist`-typed records too, against the
    /// plan row they fold onto: a changed `ic_pos_au` is refused by name. Mutation: drop the
    /// `assist` mapping in `plan_echo_mismatch` and the echo is silently skipped.
    #[test]
    fn an_assist_typed_record_that_echoes_the_plan_wrongly_is_refused() {
        let mut plan_row = prop_ref(30.0, [1.0, 0.0, 0.0]);
        plan_row.propagation_uncertainty = Some("none_detection_on".into());
        plan_row.ic_pos_au = Some([0.25, -0.5, 0.125]);
        comparators::set_plan_rows(&[plan_row.clone()]);
        let rec = |ic: &str| {
            format!(
                r#"[{{"object":"Eros","test_type":"assist","dt_days":30.0,
                    "propagation_uncertainty":"assist_default_variational_off","assist_config":"assist_default",
                    "ic_pos_au":{ic},"assist_time_ms":1.0}}]"#
            )
        };
        let mut f = tempfile::NamedTempFile::new().unwrap();
        use std::io::Write as _;
        f.write_all(rec("[0.25,-0.5,0.125]").as_bytes()).unwrap();
        assert!(comparators::read_tool_records(f.path()).is_ok());
        let mut g = tempfile::NamedTempFile::new().unwrap();
        g.write_all(rec("[9.0,-0.5,0.125]").as_bytes()).unwrap();
        let e = comparators::read_tool_records(g.path()).unwrap_err();
        assert!(
            e.contains("ic_pos_au") && e.contains("equals the plan"),
            "{e}"
        );
        // The plan rows are per merge run: clear them so other tests are unaffected.
        comparators::set_plan_rows(&[]);
    }

    /// find_orb's fitted-state label is read through its adapter: the contract's label merges and
    /// lands on the row; any other (the retired free text, another frame) fails the merge by name.
    #[test]
    fn find_orbs_state_frame_label_must_be_the_contracts() {
        let rec = |label: &str| {
            format!(
                r#"[{{"object":"Eros","test_type":"orbit_determination","fo_rms_residual":0.5,
                    "fo_state_frame":"{label}"}}]"#
            )
        };
        let (dir, r) = merge_one("findorb", &rec("ecliptic_j2000/sun"));
        r.unwrap();
        let rows = merged_rows(dir.path());
        assert!(
            rows.iter()
                .any(|row| row["findorb_state_frame"] == "ecliptic_j2000/sun"),
            "the label landed on the OD row"
        );
        // The comparator is isolated: the merge goes on and the sidecar names the failure.
        let (dir, r) = merge_one(
            "findorb",
            &rec("heliocentric ecliptic J2000, au and au/day"),
        );
        r.unwrap();
        let outcomes = comparators::read_sidecar(&dir.path().join("merged.json"))
            .unwrap()
            .unwrap();
        let o = outcomes.iter().find(|o| o.tool == "findorb").unwrap();
        let why = o
            .reason
            .clone()
            .expect("a label that is not the contract's fails the comparator");
        assert!(
            o.is_failed()
                && why.contains("findorb")
                && why.contains("Eros")
                && why.contains("ecliptic_j2000/sun"),
            "{why}"
        );
    }

    /// The runner record for `group`: identity plus every table field of the group.
    fn group_record(group: &str, test_type: &str) -> String {
        let mut rec = serde_json::json!({
            "object": "Eros", "test_type": test_type, "dt_days": 0.0,
        });
        for (g, key, _schema, sample) in RUNNER_FIELDS {
            if *g == group {
                rec[*key] = serde_json::from_str(sample).unwrap();
            }
        }
        format!("[{rec}]")
    }

    /// Every field of `group` lands on `row` under its schema name with its value.
    fn assert_group_landed(group: &str, row: &serde_json::Value) {
        for (g, key, schema, sample) in RUNNER_FIELDS {
            if *g == group {
                let want: serde_json::Value = serde_json::from_str(sample).unwrap();
                assert_eq!(
                    row[*schema], want,
                    "{group}: runner field `{key}` did not land as `{schema}`"
                );
            }
        }
    }

    #[test]
    fn every_field_each_merge_used_to_drop_lands_on_the_row_under_its_schema_name() {
        // (group, merge flag): the merge each group's fields ride. A merge that
        // reads a key but stores it nowhere, or under another name, fails the
        // equality; a merge that never reads it fails the guard.
        for (group, flag) in [
            ("adam_core", "adam-core"),
            ("adam_core_rust", "adam-core-rust"),
            ("findorb", "findorb"),
            ("grss", "grss"),
            ("kete", "kete"),
            ("jorbit", "jorbit"),
            ("layup", "layup"),
            ("orbfit", "orbfit"),
            ("oorb", "oorb"),
        ] {
            let (dir, r) = merge_one(flag, &group_record(group, "orbit_determination"));
            r.unwrap_or_else(|e| panic!("{group}: {e}"));
            assert_group_landed(group, &merged_rows(dir.path())[0]);
        }
    }

    #[test]
    fn assists_arm_row_fields_land_on_the_standalone_arm_row() {
        let mut rec: serde_json::Value =
            serde_json::from_str(&group_record("assist", "assist")).unwrap();
        rec[0]["propagation_uncertainty"] = "assist_default_variational_off".into();
        rec[0]["variational"] = false.into();
        let (dir, r) = merge_one("assist", &rec.to_string());
        r.unwrap();
        let rows = merged_rows(dir.path());
        let arm = rows
            .iter()
            .find(|r| r["channel"] == "assist")
            .expect("the standalone arm row");
        assert_group_landed("assist", arm);
    }

    #[test]
    fn find_orbs_propagation_velocity_lands_through_its_fold() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("fo.json");
        std::fs::write(&p, group_record("findorb_geo", "propagation")).unwrap();
        let recs = read_tool_records(&p).unwrap();
        let mut row = ValidationResult::empty();
        fold_findorb_geo_fields(&mut row, &recs[0]);
        assert_group_landed("findorb_geo", &serde_json::to_value(&row).unwrap());
        comparators::settle_ledgers("findorb", true);
        assert!(comparators::take_dropped().is_empty());
    }

    #[test]
    fn jorbits_not_attempted_observers_get_the_reason_on_their_ephemeris_rows() {
        let dir = tempfile::tempdir().unwrap();
        let mk = |obs: &str| {
            let mut r = ValidationResult::empty();
            r.object = "Eros".into();
            r.test_type = "ephemeris".into();
            r.observer = Some(obs.into());
            r
        };
        let base = write_results_raw(dir.path(), "base.json", &[mk("500"), mk("F51"), mk("W84")]);
        let jb = dir.path().join("jorbit.json");
        std::fs::write(
            &jb,
            // The record as run_jorbit.py writes it, run stamps included (hosted run 4 dropped them).
            r#"[{"object":"Eros","test_type":"ephemeris","epoch_mjd_tdb":60000.0,
                 "timestamp":"2026-12-18T00:00:00Z","source_version":"jorbit 1.2.3",
                 "jorbit_not_attempted":"no live Horizons",
                 "jorbit_not_attempted_observers":["F51","W84"],
                 "jorbit_not_attempted_rows":2}]"#,
        )
        .unwrap();
        let mut argv: Vec<String> = vec!["merge-external".into(), "-i".into()];
        argv.push(base.display().to_string());
        argv.extend([
            "-o".into(),
            dir.path().join("merged.json").display().to_string(),
            "--jorbit".into(),
            jb.display().to_string(),
        ]);
        merge_external(MergeExternalArgs::parse_from(argv)).unwrap();
        let rows = merged_rows(dir.path());
        assert!(rows[0]["tool_unsupported"].is_null(), "observer 500 ran");
        for r in &rows[1..] {
            assert_eq!(r["tool_unsupported"]["jorbit"], "no live Horizons");
            assert_eq!(r["tool_run"]["jorbit"]["source_version"], "jorbit 1.2.3");
            assert_eq!(r["tool_run"]["jorbit"]["timestamp"], "2026-12-18T00:00:00Z");
        }
    }

    /// A jorbit "not attempted" record is folded only when a reference ephemeris row took it. One
    /// that names an object, or observers, no row carries is reported UNMATCHED, never counted
    /// folded. Mutation: `mark_folded` before the loop (as it was) and the unmatched list is empty.
    #[test]
    fn a_jorbit_not_attempted_record_no_row_took_is_reported_unmatched() {
        let mk = |object: &str, obs: &str| {
            let mut r = ValidationResult::empty();
            r.object = object.into();
            r.test_type = "ephemeris".into();
            r.observer = Some(obs.into());
            r
        };
        let record = |object: &str, observers: &str| {
            format!(
                r#"[{{"object":"{object}","test_type":"ephemeris","epoch_mjd_tdb":60000.0,
                     "jorbit_not_attempted":"no live Horizons",
                     "jorbit_not_attempted_observers":{observers},
                     "jorbit_not_attempted_rows":1}}]"#
            )
        };
        let run = |object: &str, observers: &str| {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("jorbit.json");
            std::fs::write(&path, record(object, observers)).unwrap();
            let mut rows = vec![mk("Eros", "F51")];
            let n = merge_jorbit_not_attempted(&mut rows, &path).unwrap();
            comparators::settle_ledgers("jorbit", true);
            (n, comparators::take_unmatched())
        };
        // A record a row took is folded, and nothing is unmatched.
        let (n, unmatched) = run("Eros", r#"["F51"]"#);
        assert_eq!((n, unmatched.len()), (1, 0), "{unmatched:?}");
        // The object has no reference row, or no row at a named observer: UNMATCHED.
        for (object, observers) in [("Bennu", r#"["F51"]"#), ("Eros", r#"["W84"]"#)] {
            let (n, unmatched) = run(object, observers);
            assert_eq!(n, 0);
            assert_eq!(unmatched.len(), 1, "{object} {observers}: {unmatched:?}");
        }
    }

    #[test]
    fn ketes_combined_rms_is_derived_from_its_ra_and_dec_rms() {
        let (dir, r) = merge_one(
            "kete",
            r#"[{"object":"Eros","test_type":"orbit_determination",
                 "kete_od_rms_ra_arcsec":0.3,"kete_od_rms_dec_arcsec":0.4}]"#,
        );
        r.unwrap();
        let got = merged_rows(dir.path())[0]["kete_od_rms_arcsec"]
            .as_f64()
            .unwrap();
        assert!((got - (0.125f64).sqrt()).abs() < 1e-15, "{got}");
    }

    #[test]
    fn a_failed_fold_does_not_leave_a_ledger_behind_to_fail_the_next_comparator() {
        // A comparator that fails (an unusable file) must not make the NEXT one's
        // clean fold look as if it dropped fields.
        let dir = tempfile::tempdir().unwrap();
        let bad = dir.path().join("kete.json");
        std::fs::write(&bad, "").unwrap();
        let good = good_layup(dir.path());
        merge_external(merge_args(dir.path(), &[("kete", &bad), ("layup", &good)])).unwrap();
    }

    // ── fitted orbits against JPL: one common epoch ─────────────────────

    use empyrean_validation::jpl_fit;
    use empyrean_validation::schema::FitVsJpl;
    #[cfg(feature = "kernel-tests")]
    use empyrean_validation::schema::{CapturedOrbit, InputCovariance};

    /// Apophis's plan row: JPL fits A1 and A2 for it (Yarkovsky), g(r) inverse-square,
    /// seeded from `seed`'s SBDB solution.
    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn apophis_plan(seed: &InputCovariance) -> ValidationResult {
        let mut plan = ValidationResult::empty();
        plan.object = "Apophis".into();
        plan.channel = "core".into();
        plan.test_type = "propagation".into();
        plan.ic_a1 = Some(5e-13);
        plan.ic_a2 = Some(-2.901766637153165e-14);
        plan.ic_a3 = Some(0.0);
        plan.ic_g_alpha = Some(1.0);
        plan.ic_g_r0 = Some(1.0);
        plan.ic_g_m = Some(2.0);
        plan.ic_g_n = Some(0.0);
        plan.ic_g_k = Some(0.0);
        plan.input_cov = Some(seed.clone());
        plan
    }

    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn sbdb_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/sbdb")
    }

    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn seed_of(name: &str) -> InputCovariance {
        let query = all_objects()
            .into_iter()
            .find(|o| o.name == name)
            .unwrap()
            .sbdb_query;
        empyrean_validation::seed::load(query, &sbdb_dir())
            .unwrap()
            .unwrap_or_else(|| panic!("{name} carries an SBDB covariance"))
    }

    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn ctx() -> empyrean::Context {
        offline_context().expect("EMPYREAN_OFFLINE=1 and the registered kernel set")
    }

    /// SSB ICRF Cartesian state of an engine orbit.
    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn ssb_state(ctx: &empyrean::Context, o: &empyrean::Orbit) -> [f64; 6] {
        jpl_fit::cart_view(ctx, o).unwrap().0
    }

    /// JPL's Apophis orbit propagated to `epoch` under `tweak`'s model: SSB ICRF state.
    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn jpl_state_at(
        ctx: &empyrean::Context,
        seed: &InputCovariance,
        plan: &ValidationResult,
        tweak: impl FnOnce(empyrean::Orbit) -> empyrean::Orbit,
        epoch: f64,
    ) -> [f64; 6] {
        let jpl = tweak(jpl_fit::jpl_orbit(seed, plan));
        let cfg = jpl_fit::jpl_config(&plan.excluded_perturbers_naif);
        ssb_state(
            ctx,
            &jpl_fit::propagate_orbit(ctx, &jpl, epoch, &cfg).unwrap(),
        )
    }

    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn fit_od_row(set: impl FnOnce(&mut ValidationResult)) -> ValidationResult {
        let mut od = ValidationResult::empty();
        od.object = "Apophis".into();
        od.channel = "core".into();
        od.test_type = "orbit_determination".into();
        od.t_mjd_tdb = 61_200.0;
        set(&mut od);
        od
    }

    /// empyrean's captured orbit (SSB ICRF, `state` at `epoch`) as the line the OD
    /// runner writes.
    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn captured_line(state: [f64; 6], epoch: f64) -> String {
        serde_json::to_string(&CapturedOrbit {
            object: "Apophis".into(),
            source: "empyrean_od".into(),
            source_version: None,
            epoch_mjd_tdb: epoch,
            native_repr: "cartesian".into(),
            native_frame: "icrf".into(),
            native_origin_naif: 0,
            native_state: state,
            native_cov_6x6: None,
            state_cart_icrf_sun: [0.0; 6],
            cov_cart_icrf_sun_6x6: None,
            state_kep_ecliptic_sun: [0.0; 6],
            cov_kep_ecliptic_sun_6x6: None,
        })
        .unwrap()
            + "\n"
    }

    /// The rust channel's plain OD row for Apophis, with the g(r) it was fitted under
    /// (JPL's inverse-square for Apophis) when it solved for A-terms.
    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn fit_rows_json(solve_for: &str, a: [Option<f64>; 3], converged: bool) -> String {
        let g = a[0].map(|_| [1.0, 1.0, 2.0, 0.0, 0.0]);
        fit_rows_json_for("Apophis", solve_for, a, g, converged)
    }

    /// The same for any object, with the recorded g(r) constants explicit (`None` is
    /// a row that does not record them, the 0.11.0 data).
    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn fit_rows_json_for(
        object: &str,
        solve_for: &str,
        a: [Option<f64>; 3],
        g: Option<[f64; 5]>,
        converged: bool,
    ) -> String {
        let gv = |i: usize| g.map(|g| g[i]);
        serde_json::json!([{
            "object": object, "channel": "rust", "test_type": "orbit_determination",
            "propagation_uncertainty": null, "od_converged": converged,
            "od_solve_for_used": solve_for,
            "od_a1": a[0], "od_a2": a[1], "od_a3": a[2],
            "od_g_alpha": gv(0), "od_g_r0": gv(1), "od_g_m": gv(2),
            "od_g_n": gv(3), "od_g_k": gv(4),
        }])
        .to_string()
    }

    /// One merge over `rows`, with empyrean's captured orbit and plain-row text.
    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn merge_with(
        mut rows: Vec<ValidationResult>,
        orbits: &str,
        fit_rows: &str,
        sbdb: &std::path::Path,
    ) -> (Vec<ValidationResult>, usize) {
        let dir = tempfile::tempdir().unwrap();
        let (o, f) = (
            dir.path().join("orbits.jsonl"),
            dir.path().join("rust.json"),
        );
        std::fs::write(&o, orbits).unwrap();
        std::fs::write(&f, fit_rows).unwrap();
        let (n, _) = merge_fit_vs_jpl(&mut rows, &o, &f, sbdb).unwrap();
        (rows, n)
    }

    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn scores(rows: &[ValidationResult]) -> std::collections::BTreeMap<String, FitVsJpl> {
        rows.iter()
            .find(|r| r.test_type == "orbit_determination")
            .unwrap()
            .fit_vs_jpl
            .clone()
            .unwrap_or_default()
    }

    /// One tool's fit, nothing else: compared, with empyrean absent.
    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    fn one_tool(plan: ValidationResult, set: impl FnOnce(&mut ValidationResult)) -> FitVsJpl {
        let (rows, _) = merge_with(vec![plan, fit_od_row(set)], "", "[]", &sbdb_dir());
        let s = scores(&rows);
        assert_eq!(s.len(), 1, "{s:?}");
        s.into_values().next().unwrap()
    }

    #[cfg(feature = "kernel-tests")] // used only by kernel tests
    const FAR_KM: f64 = 1.0e6;

    /// A fit carried to the common epoch under its own model. GRSS's runner records the model
    /// its fit ended with; here it records JPL's own A terms and law (a fit that happened to
    /// end on them), so a fit that is JPL's solution propagated (with its A terms) to some
    /// epoch E comes back to JPL's own state at the common epoch and scores zero, while the
    /// fit's own position at E is a very long way from JPL's.
    // Builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn a_fit_is_carried_to_the_common_epoch_under_its_own_model() {
        let (seed, ctx) = (seed_of("Apophis"), ctx());
        let plan = apophis_plan(&seed);
        let epoch = seed.epoch_mjd_tdb + 400.0;
        let s = jpl_state_at(&ctx, &seed, &plan, |o| o, epoch);
        let jpl_now = ssb_state(&ctx, &jpl_fit::jpl_orbit(&seed, &plan));
        let far = ((s[0] - jpl_now[0]).powi(2)
            + (s[1] - jpl_now[1]).powi(2)
            + (s[2] - jpl_now[2]).powi(2))
        .sqrt()
            * empyrean_validation::compare::AU_KM;
        assert!(
            far > FAR_KM,
            "the fit's own position at E is far from JPL's: {far} km"
        );
        let score = one_tool(plan, |od| {
            od.grss_pos_au = Some([s[0], s[1], s[2]]);
            od.grss_vel_au_d = Some([s[3], s[4], s[5]]);
            od.grss_epoch_mjd_tdb = Some(epoch);
            od.grss_converged = Some(true);
            od.grss_od_nongrav_gravity_only = Some(false);
            od.grss_od_nongrav_a = Some([5e-13, -2.901766637153165e-14, 0.0]);
            od.grss_od_nongrav_g = Some([1.0, 1.0, 2.0, 0.0, 0.0]);
            od.grss_od_nongrav_dt_modelled = Some(false);
        });
        assert_eq!(
            score.epoch_mjd_tdb, seed.epoch_mjd_tdb,
            "the common epoch is JPL's covariance epoch"
        );
        assert_eq!(score.fit_epoch_mjd_tdb, epoch);
        assert_eq!(score.treatment, "fitted A-terms");
        assert!(score.offset_km.unwrap() < 5.0, "carried back: {score:?}");
        assert!(score.sigma_jpl.unwrap() < 0.5, "{score:?}");
    }

    /// A gravity-only fit of an object whose JPL solution fits non-gravitational
    /// terms, scored at the common epoch, under gravity alone.
    // Builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn a_gravity_only_fit_of_an_object_with_jpl_nongrav_terms_is_scored_at_the_common_epoch() {
        let (seed, ctx) = (seed_of("Apophis"), ctx());
        let plan = apophis_plan(&seed);
        let epoch = seed.epoch_mjd_tdb - 700.0;
        let s = jpl_state_at(&ctx, &seed, &plan, |o| o.with_nongrav(0.0, 0.0, 0.0), epoch);
        let score = one_tool(plan, |od| {
            od.adam_core_rust_state_bcart_eq = Some(s);
            od.adam_core_rust_epoch_mjd_tdb = Some(epoch);
            od.adam_core_rust_converged = Some(true);
        });
        assert_eq!(score.treatment, "gravity only");
        assert!(score.jpl_nongrav, "JPL fits A terms for Apophis");
        assert_eq!(score.epoch_mjd_tdb, seed.epoch_mjd_tdb);
        assert!(score.offset_km.unwrap() < 5.0, "{score:?}");
    }

    /// empyrean's captured-orbit path: a plain fit that solved for A terms is carried
    /// under the recorded terms; with the terms not recorded (the 0.11.0 data) it is
    /// refused by name and the other tools are still compared.
    // Builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn empyreans_plain_fit_is_carried_under_the_terms_it_fitted_or_refused_by_name() {
        let (seed, ctx) = (seed_of("Apophis"), ctx());
        let plan = apophis_plan(&seed);
        let epoch = seed.epoch_mjd_tdb + 300.0;
        // A fit made with JPL's A terms, recorded.
        let s = jpl_state_at(&ctx, &seed, &plan, |o| o, epoch);
        let a = [plan.ic_a1, plan.ic_a2, plan.ic_a3];
        let (rows, n) = merge_with(
            vec![plan.clone(), fit_od_row(|_| {})],
            &captured_line(s, epoch),
            &fit_rows_json("state_and_nongrav", a, true),
            &sbdb_dir(),
        );
        assert_eq!(n, 1);
        let e = &scores(&rows)["empyrean"];
        assert_eq!(e.treatment, "fitted A-terms");
        assert!(e.offset_km.unwrap() < 5.0, "{e:?}");
        // The terms not recorded: refused, named, and a second tool is unaffected.
        let g = jpl_state_at(&ctx, &seed, &plan, |o| o, epoch);
        let (rows, n) = merge_with(
            vec![
                plan.clone(),
                fit_od_row(|od| {
                    od.grss_pos_au = Some([g[0], g[1], g[2]]);
                    od.grss_vel_au_d = Some([g[3], g[4], g[5]]);
                    od.grss_epoch_mjd_tdb = Some(epoch);
                    od.grss_converged = Some(true);
                    // GRSS records the model it ended with (JPL's terms and law here).
                    od.grss_od_nongrav_gravity_only = Some(false);
                    od.grss_od_nongrav_a = Some([
                        plan.ic_a1.unwrap_or(0.0),
                        plan.ic_a2.unwrap_or(0.0),
                        plan.ic_a3.unwrap_or(0.0),
                    ]);
                    od.grss_od_nongrav_g = Some([
                        plan.ic_g_alpha.unwrap(),
                        plan.ic_g_r0.unwrap(),
                        plan.ic_g_m.unwrap(),
                        plan.ic_g_n.unwrap(),
                        plan.ic_g_k.unwrap(),
                    ]);
                    od.grss_od_nongrav_dt_modelled = Some(false);
                }),
            ],
            &captured_line(s, epoch),
            &fit_rows_json("state_and_nongrav", [None; 3], true),
            &sbdb_dir(),
        );
        assert_eq!(n, 1, "only grss was compared");
        let sc = scores(&rows);
        assert_eq!(sc["empyrean"].offset_km, None);
        assert_eq!(
            sc["empyrean"].note.as_deref(),
            Some("fitted non-grav terms not recorded in this data")
        );
        assert!(sc["grss"].offset_km.is_some());
        // A state-only fit is gravity only; one that did not converge is refused.
        let (rows, _) = merge_with(
            vec![plan.clone(), fit_od_row(|_| {})],
            &captured_line(s, epoch),
            &fit_rows_json("state_only", [None; 3], false),
            &sbdb_dir(),
        );
        assert!(
            scores(&rows)["empyrean"]
                .note
                .as_deref()
                .unwrap()
                .contains("did not converge")
        );
    }

    /// A comet whose plan g(r) is Marsden's, not inverse-square: empyrean's fit made
    /// under the engine's inverse-square default is carried under the g(r) the row
    /// records, never under the plan's. (Apophis, whose g(r) is inverse-square, cannot
    /// tell the two apart.)
    // Builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn a_fit_is_carried_under_the_g_of_r_the_row_records_not_the_plans() {
        let (seed, ctx) = (seed_of("2P/Encke"), ctx());
        let marsden = [0.1113, 2.808, 2.15, 5.093, 4.6142];
        let mut plan = apophis_plan(&seed);
        plan.object = "2P/Encke".into();
        plan.ic_a1 = Some(1.0e-9);
        plan.ic_a2 = Some(-1.0e-10);
        plan.ic_a3 = Some(0.0);
        (
            plan.ic_g_alpha,
            plan.ic_g_r0,
            plan.ic_g_m,
            plan.ic_g_n,
            plan.ic_g_k,
        ) = (
            Some(marsden[0]),
            Some(marsden[1]),
            Some(marsden[2]),
            Some(marsden[3]),
            Some(marsden[4]),
        );
        let epoch = seed.epoch_mjd_tdb + 600.0;
        let a = [Some(2.0e-9), Some(-1.0e-10), Some(0.0)];
        // The fit as the engine makes it: A terms under the all-zero (inverse-square)
        // g(r), from JPL's orbit.
        let cfg = jpl_fit::jpl_config(&plan.excluded_perturbers_naif);
        let made = jpl_fit::jpl_orbit(&seed, &plan)
            .with_nongrav(2.0e-9, -1.0e-10, 0.0)
            .with_g_function(0.0, 0.0, 0.0, 0.0, 0.0);
        let s = ssb_state(
            &ctx,
            &jpl_fit::propagate_orbit(&ctx, &made, epoch, &cfg).unwrap(),
        );
        let run = |g: Option<[f64; 5]>| {
            let fit_rows = fit_rows_json_for("2P/Encke", "state_and_nongrav", a, g, true);
            let (rows, n) = merge_with(
                vec![plan.clone(), fit_od_row(|od| od.object = "2P/Encke".into())],
                &captured_line(s, epoch).replace("Apophis", "2P/Encke"),
                &fit_rows,
                &sbdb_dir(),
            );
            let _ = n; // only other tools count; empyrean alone is scored, not counted
            scores(&rows)["empyrean"].clone()
        };
        let own = run(Some([0.0; 5]));
        assert_eq!(own.treatment, "fitted A-terms");
        assert!(
            own.offset_km.unwrap() < 5.0,
            "carried back under its own g(r): {own:?}"
        );
        // The same state with Marsden's g(r) recorded is carried under Marsden: not back
        // to JPL, far off. Were the plan's g(r) used regardless, the two would agree.
        let other = run(Some(marsden));
        assert!(
            other.offset_km.unwrap() > 50.0,
            "the row's g(r) decides: {other:?}"
        );
        // A row that does not record the constants is refused by name.
        let none = run(None);
        assert_eq!(none.offset_km, None);
        assert_eq!(
            none.note.as_deref(),
            Some("the fit's g(r) constants and DT not recorded in this data")
        );
    }

    /// Every row starts from the catalog: SBDB's state at the catalog epoch, converted
    /// by the engine, and for real objects it agrees with Horizons at that epoch to
    /// conversion precision (the zero-propagation check).
    // Builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn plan_rows_start_from_the_catalog_state_and_agree_with_horizons_at_the_epoch() {
        let ctx = ctx();
        let horizons = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/horizons");
        for name in ["Bennu", "2P/Encke", "2008 TC3"] {
            let obj = all_objects().into_iter().find(|o| o.name == name).unwrap();
            let seed = seed_of(name);
            let mut row = ValidationResult::empty();
            row.object = name.into();
            row.test_type = "propagation".into();
            row.epoch_mjd_tdb = seed.epoch_mjd_tdb;
            row.ic_pos_au = Some([9.0, 9.0, 9.0]); // a stale start, to be replaced
            row.ic_vel_au_d = Some([9.0, 9.0, 9.0]);
            let mut plan = vec![row];
            let done = jpl_fit::apply_catalog_state(&ctx, &mut plan, &sbdb_dir()).unwrap();
            assert_eq!(done.rows_set, 1);
            assert_eq!(done.objects[name], seed.epoch_mjd_tdb);
            let h = empyrean_validation::horizons_ref::read_vectors(
                &horizons,
                obj.horizons_command,
                seed.epoch_mjd_tdb,
            )
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .pos_au;
            let ic = plan[0].ic_pos_au.unwrap();
            let km = ((ic[0] - h[0]).powi(2) + (ic[1] - h[1]).powi(2) + (ic[2] - h[2]).powi(2))
                .sqrt()
                * empyrean_validation::compare::AU_KM;
            assert!(
                km < 0.01,
                "{name}: catalog state vs Horizons at the epoch: {km} km"
            );
        }
    }

    /// A row not at the catalog epoch cannot start from the catalog state: the
    /// references were built at the plan's epoch. The refusal names the object.
    // Builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn a_row_off_the_catalog_epoch_is_refused_by_name() {
        let ctx = ctx();
        let seed = seed_of("Bennu");
        let mut row = ValidationResult::empty();
        row.object = "Bennu".into();
        row.test_type = "propagation".into();
        row.epoch_mjd_tdb = seed.epoch_mjd_tdb + 1.0;
        row.ic_pos_au = Some([1.0; 3]);
        row.ic_vel_au_d = Some([0.0; 3]);
        let err = jpl_fit::apply_catalog_state(&ctx, &mut [row], &sbdb_dir()).unwrap_err();
        assert!(err.starts_with("Bennu: the catalog epoch is MJD"), "{err}");
    }

    /// kete's 0.11.0 row is a position at the plan epoch: compared with JPL
    /// propagated there, position only, and empyrean is scored at that same epoch.
    // Builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn ketes_position_only_row_is_compared_at_the_plan_epoch_beside_empyrean_there() {
        let (seed, ctx) = (seed_of("Apophis"), ctx());
        let plan = apophis_plan(&seed);
        let plan_epoch = seed.epoch_mjd_tdb + 500.0;
        // kete fits under JPL's terms (and DT, none for Apophis): JPL's own orbit.
        let k = jpl_state_at(&ctx, &seed, &plan, |o| o, plan_epoch);
        // empyrean's fit sits at the plan epoch too (a fit of JPL's model).
        let (rows, _) = merge_with(
            vec![
                plan.clone(),
                fit_od_row(|od| {
                    od.kete_pos_au = Some([k[0], k[1], k[2]]);
                    od.t_mjd_tdb = plan_epoch;
                    od.kete_od_converged = Some(true);
                    od.kete_od_nongrav_gravity_only = Some(false);
                    od.kete_od_nongrav_a = Some([
                        plan.ic_a1.unwrap_or(0.0),
                        plan.ic_a2.unwrap_or(0.0),
                        plan.ic_a3.unwrap_or(0.0),
                    ]);
                    od.kete_od_nongrav_g = Some([
                        plan.ic_g_alpha.unwrap(),
                        plan.ic_g_r0.unwrap(),
                        plan.ic_g_m.unwrap(),
                        plan.ic_g_n.unwrap(),
                        plan.ic_g_k.unwrap(),
                    ]);
                    od.kete_od_nongrav_dt_modelled = Some(false);
                }),
            ],
            &captured_line(k, plan_epoch),
            &fit_rows_json(
                "state_and_nongrav",
                [plan.ic_a1, plan.ic_a2, plan.ic_a3],
                true,
            ),
            &sbdb_dir(),
        );
        let sc = scores(&rows);
        let kete = &sc["kete"];
        assert!(kete.position_only);
        assert_eq!(kete.k, 3);
        assert_eq!(kete.epoch_mjd_tdb, plan_epoch, "compared at the plan epoch");
        assert_ne!(kete.epoch_mjd_tdb, seed.epoch_mjd_tdb);
        assert!(kete.offset_km.unwrap() < 5.0, "{kete:?}");
        assert!(
            kete.empyrean_offset_km.unwrap() < 5.0,
            "empyrean at the same epoch: {kete:?}"
        );
    }

    /// OrbFit's fitted A2 (1e-10 au/day squared, A1 at zero, inverse-square) carries
    /// the fit to the common epoch; layup's adopted A terms likewise.
    // Builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn orbfits_a2_and_layups_adopted_terms_carry_their_fits() {
        let (seed, ctx) = (seed_of("Apophis"), ctx());
        let plan = apophis_plan(&seed);
        let epoch = seed.epoch_mjd_tdb + 250.0;
        let a2_orbfit = -3.0e-4; // x 1e-10 au/day squared
        let s = jpl_state_at(
            &ctx,
            &seed,
            &plan,
            |o| {
                o.with_nongrav(0.0, a2_orbfit * jpl_fit::ORBFIT_NONGRAV_UNIT_AU_PER_D2, 0.0)
                    .with_g_function(1.0, 1.0, 2.0, 0.0, 0.0)
            },
            epoch,
        );
        let sc = one_tool(plan.clone(), |od| {
            // OrbFit's state is heliocentric ICRF: Sun-centred from the SSB state.
            let sun = ctx
                .transform_orbits(
                    std::slice::from_ref(&empyrean::Orbit::new(empyrean::CoordinateState {
                        epoch: empyrean::Epoch::from_mjd_tdb(epoch),
                        elements: s,
                        covariance: None,
                        representation: empyrean::Representation::Cartesian,
                        frame: empyrean::Frame::ICRF,
                        origin: empyrean::Origin::SSB,
                    })),
                    empyrean::Representation::Cartesian,
                    empyrean::Frame::ICRF,
                    empyrean::Origin::SUN,
                )
                .unwrap()
                .orbits[0]
                .state
                .elements;
            od.orbfit_orbit_pos_au = Some([sun[0], sun[1], sun[2]]);
            od.orbfit_orbit_vel_au_d = Some([sun[3], sun[4], sun[5]]);
            od.orbfit_epoch_mjd_tdb = Some(epoch);
            od.orbfit_epoch_scale = Some("TDB".into());
            od.orbfit_nongrav_a = Some(vec![0.0, a2_orbfit]);
        });
        assert_eq!(sc.treatment, "fits A2");
        assert!(
            sc.offset_km.unwrap() < 5.0,
            "OrbFit carried under its A2: {sc:?}"
        );
        // layup: adopted A1 and A3 under the inverse-square law.
        let adopted = [("A1", 4e-10), ("A3", -2e-11)];
        let l = jpl_state_at(
            &ctx,
            &seed,
            &plan,
            |o| {
                o.with_nongrav(4e-10, 0.0, -2e-11)
                    .with_g_function(1.0, 1.0, 2.0, 0.0, 0.0)
            },
            epoch,
        );
        let sc = one_tool(plan, |od| {
            od.layup_state_bcart_eq = Some(l);
            od.layup_epoch_mjd_tdb = Some(epoch);
            od.layup_flag = Some(0);
            od.layup_nongrav_adopted =
                Some(adopted.iter().map(|(k, v)| (k.to_string(), *v)).collect());
        });
        assert_eq!(sc.treatment, "adopted A-terms");
        assert!(
            sc.offset_km.unwrap() < 5.0,
            "layup carried under its terms: {sc:?}"
        );
    }

    /// An unconverged fit and an object the comparison cannot be made for are named
    /// rows; neither stops another tool's or object's score.
    // Builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn a_refusal_is_a_named_row_and_never_drops_another_score() {
        let (seed, ctx) = (seed_of("Apophis"), ctx());
        let plan = apophis_plan(&seed);
        let s = jpl_state_at(&ctx, &seed, &plan, |o| o, seed.epoch_mjd_tdb + 100.0);
        let rows = vec![
            plan.clone(),
            fit_od_row(|od| {
                od.adam_core_rust_state_bcart_eq = Some(s);
                od.adam_core_rust_epoch_mjd_tdb = Some(seed.epoch_mjd_tdb + 100.0);
                od.adam_core_rust_converged = Some(false);
                od.layup_state_bcart_eq = Some(s);
                od.layup_epoch_mjd_tdb = Some(seed.epoch_mjd_tdb + 100.0);
                od.layup_flag = Some(0);
            }),
        ];
        let (rows, n) = merge_with(rows, "", "[]", &sbdb_dir());
        assert_eq!(n, 1);
        let sc = scores(&rows);
        assert!(sc["layup"].offset_km.is_some());
        assert_eq!(sc["adam-core-rust"].offset_km, None);
        assert!(
            sc["adam-core-rust"]
                .note
                .as_deref()
                .unwrap()
                .contains("did not converge")
        );
        // No SBDB snapshot file for the object: every tool's row names why.
        let empty = tempfile::tempdir().unwrap();
        let (rows, _) = merge_with(
            vec![
                plan.clone(),
                fit_od_row(|od| {
                    od.layup_state_bcart_eq = Some(s);
                    od.layup_epoch_mjd_tdb = Some(seed.epoch_mjd_tdb);
                    od.layup_flag = Some(0);
                }),
            ],
            "",
            "[]",
            empty.path(),
        );
        let note = scores(&rows)["layup"].note.clone().unwrap();
        assert!(note.contains("SBDB covariance could not be read"), "{note}");
        // A plan whose non-grav terms belong to another solution than the covariance.
        let mut other = plan.clone();
        let mut wrong = seed.clone();
        wrong.orbit_id = "other-solution".into();
        other.input_cov = Some(wrong);
        let (rows, _) = merge_with(
            vec![
                other,
                fit_od_row(|od| {
                    od.layup_state_bcart_eq = Some(s);
                    od.layup_epoch_mjd_tdb = Some(seed.epoch_mjd_tdb);
                    od.layup_flag = Some(0);
                }),
            ],
            "",
            "[]",
            &sbdb_dir(),
        );
        let note = scores(&rows)["layup"].note.clone().unwrap();
        assert!(note.contains("belong to SBDB solution"), "{note}");
        // No plan row at all.
        let (rows, _) = merge_with(
            vec![fit_od_row(|od| {
                od.layup_state_bcart_eq = Some(s);
                od.layup_epoch_mjd_tdb = Some(seed.epoch_mjd_tdb);
                od.layup_flag = Some(0);
            })],
            "",
            "[]",
            &sbdb_dir(),
        );
        let note = scores(&rows)["layup"].note.clone().unwrap();
        assert!(note.contains("no propagation row"), "{note}");
    }

    /// A fit that is JPL's own state plus the first column of the Cholesky factor of
    /// JPL's Cartesian covariance is exactly one unit of d^2 away: sigma_JPL is
    /// 1/sqrt(6) in the Cartesian basis, for a low-e object and for a comet near e = 1
    /// alike. In a Keplerian basis the comet's score is not regular.
    // Builds an engine context (the registered kernels): `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn the_sigma_is_computed_in_a_basis_that_is_regular_near_e_equal_one() {
        let ctx = ctx();
        for name in ["Apophis", "C/2023 A3"] {
            let seed = seed_of(name);
            let mut plan = ValidationResult::empty();
            plan.object = name.into();
            plan.channel = "core".into();
            plan.test_type = "propagation".into();
            let jpl = jpl_fit::jpl_orbit(&seed, &plan);
            let (cart, cov) = jpl_fit::cart_view(&ctx, &jpl).unwrap();
            let l =
                hyperjet::linalg::mat_cholesky(&cov.expect("JPL carries a covariance")).unwrap();
            let state: [f64; 6] = std::array::from_fn(|i| cart[i] + l[i][0]);
            let fit = jpl_fit::ToolFit {
                tool: "grss",
                epoch_mjd_tdb: seed.epoch_mjd_tdb,
                state,
                frame: jpl_fit::FitFrame::Icrf,
                origin: jpl_fit::FitOrigin::Ssb,
                cov: None,
                cov_frame: jpl_fit::FitFrame::Icrf,
                position_only: false,
                nongrav: jpl_fit::NonGrav::GravityOnly,
                note: None,
            };
            let at = jpl_fit::fit_orbit(&ctx, &fit).unwrap();
            let (score, _) =
                jpl_fit::score(&ctx, name, &fit, seed.epoch_mjd_tdb, &at, &jpl, false).unwrap();
            let sigma = score.sigma_jpl.unwrap();
            assert!((sigma - 1.0 / 6f64.sqrt()).abs() < 1e-6, "{name}: {sigma}");
            if name == "Apophis" {
                // Low e: the Keplerian answer agrees to a few percent.
                let kep = empyrean_validation::orbit_compare::compare_kep(
                    name,
                    "sbdb",
                    seed.epoch_mjd_tdb,
                    jpl_fit::kep_view(&ctx, &at).unwrap(),
                    jpl_fit::kep_view(&ctx, &jpl).unwrap(),
                );
                let kep_sigma = (kep.mahalanobis_d2_ref_metric / 6.0).sqrt();
                assert!(
                    (kep_sigma / sigma - 1.0).abs() < 0.05,
                    "Keplerian {kep_sigma} vs Cartesian {sigma}"
                );
            }
        }
    }

    /// OrbFit's A2 unit is checked on JPL's own A2 for the objects OrbFit fit with it.
    #[test]
    fn orbfits_a2_unit_matches_jpls_a2_for_the_same_objects() {
        for (orbfit_a2, jpl_a2) in [
            (-0.000301001279092336, -2.901766637153165e-14),
            (-5.28902725088186e-05, -6.310705913215774e-15),
        ] {
            let ratio = orbfit_a2 * jpl_fit::ORBFIT_NONGRAV_UNIT_AU_PER_D2 / jpl_a2;
            assert!(ratio > 0.8 && ratio < 1.3, "ratio {ratio}");
        }
    }

    /// A refusal is a row that serializes and reads back (JSON has no NaN).
    #[test]
    fn a_refused_fit_row_round_trips_through_json() {
        let r = jpl_fit::refusal(f64::NAN, None, f64::NAN, "did not converge".into(), false);
        let text = serde_json::to_string(&r).unwrap();
        let back: FitVsJpl = serde_json::from_str(&text).unwrap();
        assert_eq!(back, r);
        assert_eq!(
            (back.offset_km, back.note.as_deref()),
            (None, Some("did not converge"))
        );
    }

    /// The ASSIST panels fold ASSIST's own default (epsilon 1e-9) onto the core rows, not
    /// adam-assist's looser constructor setting (1e-6). Mutation: set the constant back to
    /// `assist_asteroid_institute` and the folded arm names, hence the numbers, change.
    #[test]
    fn the_assist_panels_read_assists_own_default() {
        assert_eq!(ASSIST_BACKCOMPAT_CONFIG, "assist_default");
        assert_eq!(
            format!("{ASSIST_BACKCOMPAT_CONFIG}_variational_off"),
            "assist_default_variational_off"
        );
    }
}
