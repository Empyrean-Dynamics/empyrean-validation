//! Per-comparator isolation for `merge-external`.
//!
//! Each external tool's file is loaded and folded independently. A file that is
//! empty, truncated or not the shape the merge reads fails **that tool only**:
//! the tool is named with its reason, recorded in a sidecar beside the merged
//! output, and the merge, the report and `ci-check` go on. Nothing disappears
//! silently: the sidecar is read by `report`, which prints every failed
//! comparator in the Configurations appendix and the CI summary.
//!
//! The same shape rule is mirrored in `scripts/validate_external.py`, which each
//! external leg runs before upload (the legs carry no harness binary), so a
//! malformed file fails its own leg instead of reaching `reduce`.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use serde::{Deserialize, Serialize};

/// Whether a comparator's file was folded in or skipped.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ComparatorStatus {
    /// The file was loaded and folded (possibly onto zero rows).
    Merged,
    /// The file was absent, unreadable, malformed, or its merge failed; the
    /// comparator was skipped and `reason` says why.
    Failed,
}

/// One merge path of a comparator and the rows it landed on.
///
/// A comparator can fold onto the report along several paths that fail
/// independently: find_orb's OD fits, its propagation and ephemeris references
/// (the one that needs an engine context), ASSIST's folded reference rows and
/// its standalone per-arm rows. The outcome's headline `rows` cannot say which
/// of them is empty, so each path's count is recorded by name and carried into
/// the CI summary, where `ci-check` can require it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct MergePath {
    /// The path's name (`od`, `propagation`, `ephemeris`, `radar`, `rows`,
    /// `folded`, `standalone`, `timing`, `od-reference`, ...).
    pub path: String,
    /// Rows the path landed on or appended.
    pub rows: usize,
}

/// What one comparator's fold produced: the headline row count (unchanged
/// from before per-path counts) and every merge path's count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Folded {
    pub rows: usize,
    pub paths: Vec<MergePath>,
}

impl Folded {
    /// A comparator with one merge path: its headline count is the path's.
    pub fn single(path: &str, rows: usize) -> Self {
        Self::with_paths(rows, &[(path, rows)])
    }

    /// A headline count and its paths, in the order the merge ran them.
    pub fn with_paths(rows: usize, paths: &[(&str, usize)]) -> Self {
        Self {
            rows,
            paths: paths
                .iter()
                .map(|(path, rows)| MergePath {
                    path: (*path).to_string(),
                    rows: *rows,
                })
                .collect(),
        }
    }
}

thread_local! {
    static REFUSALS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Record a row the harness refused, by name; the comparator's outcome carries it.
pub fn refuse(message: String) {
    eprintln!("  REFUSED {message}");
    REFUSALS.with(|r| r.borrow_mut().push(message));
}

/// The refusals recorded since the last call.
pub fn take_refusals() -> Vec<String> {
    REFUSALS.with(|r| std::mem::take(&mut *r.borrow_mut()))
}

/// One comparator's outcome in a `merge-external` run.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ComparatorOutcome {
    /// The merge flag the comparator arrived on, without the dashes
    /// (`assist`, `findorb-radar`, `grss`, ...).
    pub tool: String,
    pub status: ComparatorStatus,
    /// Rows the comparator was folded onto (0 for a failed comparator).
    pub rows: usize,
    /// Why it failed; `None` when merged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Every merge path's row count, by name (empty for a failed comparator,
    /// and for a sidecar written before per-path counts existed).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paths: Vec<MergePath>,
    /// Rows the harness refused, each named by tool, object and value (a native epoch off the
    /// reference by more than the tool's tolerance, ...). The tool's other rows still merged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refused: Vec<String>,
    /// Runner records that carried values and that no row took, each named by test type, object,
    /// dt and fields: named as unmatched, never dropped silently.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unmatched: Vec<String>,
}

impl ComparatorOutcome {
    /// A comparator that merged with only its headline count (no per-path
    /// counts); the production merges use [`ComparatorOutcome::folded`].
    pub fn merged(tool: &str, rows: usize) -> Self {
        Self {
            tool: tool.to_string(),
            status: ComparatorStatus::Merged,
            rows,
            reason: None,
            paths: Vec::new(),
            refused: Vec::new(),
            unmatched: Vec::new(),
        }
    }

    /// A comparator that merged, with every merge path's count.
    pub fn folded(tool: &str, folded: Folded) -> Self {
        Self {
            tool: tool.to_string(),
            status: ComparatorStatus::Merged,
            rows: folded.rows,
            reason: None,
            paths: folded.paths,
            refused: take_refusals(),
            unmatched: take_unmatched()
                .into_iter()
                .map(|u| format!("{tool}: {u}"))
                .collect(),
        }
    }

    pub fn failed(tool: &str, reason: impl Into<String>) -> Self {
        Self {
            tool: tool.to_string(),
            status: ComparatorStatus::Failed,
            rows: 0,
            reason: Some(reason.into()),
            paths: Vec::new(),
            refused: Vec::new(),
            unmatched: Vec::new(),
        }
    }

    pub fn is_failed(&self) -> bool {
        self.status == ComparatorStatus::Failed
    }

    /// `failed: <reason>`, the one spelling the log, the report and the summary
    /// share.
    pub fn failure_line(&self) -> Option<String> {
        self.reason.as_ref().map(|r| format!("failed: {r}"))
    }
}

/// The sidecar `merge-external` writes beside its merged output and `report`
/// reads beside each results file: `<stem>_comparators.json`.
pub fn sidecar_path(results: &Path) -> PathBuf {
    let stem = results
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    results.with_file_name(format!("{stem}_comparators.json"))
}

/// Write the outcomes (always, even when every comparator merged, so a stale
/// sidecar from an earlier run can never describe this one).
pub fn write_sidecar(results: &Path, outcomes: &[ComparatorOutcome]) -> Result<(), String> {
    let path = sidecar_path(results);
    let text = serde_json::to_string_pretty(outcomes).map_err(|e| e.to_string())?;
    std::fs::write(&path, text).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Read the sidecar beside `results`, if one exists. A sidecar that is present
/// but unreadable is an error: it is this suite's own file, so damage to it is a
/// defect to name, not a comparator to skip.
pub fn read_sidecar(results: &Path) -> Result<Option<Vec<ComparatorOutcome>>, String> {
    let path = sidecar_path(results);
    if !path.exists() {
        return Ok(None);
    }
    let raw =
        std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut outcomes: Vec<ComparatorOutcome> =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
    // A sidecar written while the adam-core Python channel existed names it; it is gone.
    let before = outcomes.len();
    outcomes.retain(|o| o.tool != crate::schema::REMOVED_ADAM_CORE_TOOL);
    if outcomes.len() < before {
        eprintln!("  dropped the removed adam-core (Python package) channel's comparator outcome");
    }
    Ok(Some(outcomes))
}

/// One runner record, with every read of it written to the file's ledger.
///
/// The merges read a runner's rows as JSON and pick the fields they carry.
/// A field nobody reads is silently dropped, which is how kete's and jorbit's
/// accuracy, and every tool's fitted orbit, were measured and then discarded.
/// Every merge now reads through this type: indexing it (`rec["key"]`) marks
/// `(test_type, key)` as read in the file's ledger, and [`settle_ledgers`]
/// turns any non-null key that no read ever reached into a [`DroppedField`]
/// naming the tool, the test type, the field and the row count, which
/// `merge-external` raises as a hard error. It deliberately has no `Deref` to
/// the inner value, so a read cannot bypass the ledger.
#[derive(Debug)]
pub struct ToolRecord {
    value: serde_json::Value,
    test_type: String,
    ledger: Rc<Ledger>,
    /// Whether any merge read a field of this record beyond the row identity: a record no merge
    /// folded onto a row is unmatched, and is named when it is dropped.
    folded: std::cell::Cell<bool>,
    /// This record's position in its file, so a second read of the same file shares the fold.
    index: usize,
    /// The runner's own non-null fields of this record (not identity, not a plan echo).
    payload: Vec<String>,
    /// Whether the harness excluded this record from the comparison ([`ToolRecord::exclude`]):
    /// set only by the harness's own exclusion, never read off the record's text, so a runner
    /// that words its own reason like the harness's is still a runner-declined record.
    harness_excluded: bool,
}

thread_local! {
    /// The plan rows by identity (test type, object, horizon, observer, uncertainty arm), as JSON:
    /// what a runner's echo of the plan must equal. Set by `merge-external` before it reads any
    /// runner file; absent (tests that read a runner file alone) the echoes are not compared.
    static PLAN_ROWS: RefCell<Option<BTreeMap<String, serde_json::Value>>> = const { RefCell::new(None) };
}

/// The plan values a runner echoes onto its record. Beyond the `ic_*`/`ref_*` families
/// ([`is_plan_echo`]), these identity-adjacent keys are exempt from the dropped-field guard only
/// while they equal the plan's value.
const PLAN_ECHO_KEYS: &[&str] = &["population"];

/// The identity of a plan row as the string a record's identity is built from.
fn row_identity(v: &serde_json::Value) -> String {
    let part = |k: &str| match &v[k] {
        serde_json::Value::Null => String::new(),
        serde_json::Value::String(s) => s.clone(),
        x => x.to_string(),
    };
    format!(
        "{}|{}|{}|{}|{}",
        part("test_type"),
        part("object"),
        part("dt_days"),
        part("observer"),
        part("propagation_uncertainty"),
    )
}

/// Make the plan rows the reference every runner echo is checked against.
pub fn set_plan_rows(rows: &[crate::schema::ValidationResult]) {
    let mut by_id = BTreeMap::new();
    for r in rows {
        if let Ok(v) = serde_json::to_value(r) {
            by_id.entry(row_identity(&v)).or_insert(v);
        }
    }
    PLAN_ROWS.with(|p| *p.borrow_mut() = Some(by_id));
}

/// A runner's echo of the plan that differs from the plan's value, by name.
fn plan_echo_mismatch(rec: &serde_json::Value) -> Option<String> {
    PLAN_ROWS.with(|p| {
        let p = p.borrow();
        // ASSIST's per-arm records are typed `assist` and carry ASSIST's own arm names; each echoes
        // the plan's propagation row it folds onto (the `none_detection_on` arm), so it is checked
        // against that row rather than skipped.
        let key = if rec["test_type"] == "assist" {
            let mut v = rec.clone();
            v["test_type"] = serde_json::json!("propagation");
            v["propagation_uncertainty"] = serde_json::json!("none_detection_on");
            row_identity(&v)
        } else {
            row_identity(rec)
        };
        let row = p.as_ref()?.get(&key)?;
        let obj = rec.as_object()?;
        for (k, v) in obj {
            if v.is_null() || !(is_plan_echo(k) || PLAN_ECHO_KEYS.contains(&k.as_str())) {
                continue;
            }
            if k == "tool_inputs" {
                continue;
            }
            let want = &row[k.as_str()];
            if want != v {
                return Some(format!(
                    "{} {} dt={}: the runner's `{k}` is {v} but the plan's is {want}",
                    rec["test_type"].as_str().unwrap_or("?"),
                    rec["object"].as_str().unwrap_or("?"),
                    rec["dt_days"],
                ));
            }
        }
        None
    })
}

thread_local! {
    /// Records that carried values and that no merge folded onto a row, since the last take.
    static UNMATCHED: RefCell<Vec<(Rc<Ledger>, usize, String)>> = const { RefCell::new(Vec::new()) };
}

/// The records named unmatched since the last call, cleared.
pub fn take_unmatched() -> Vec<String> {
    // A record some later read of the same file folded is not unmatched.
    UNMATCHED
        .with(|u| std::mem::take(&mut *u.borrow_mut()))
        .into_iter()
        .filter(|(ledger, index, _)| !ledger.folded.borrow().contains(index))
        .map(|(_, _, line)| line)
        .collect()
}

impl Drop for ToolRecord {
    fn drop(&mut self) {
        if self.folded.get() || self.payload.is_empty() {
            return;
        }
        let s = |k: &str| match self.value.get(k) {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(v) if !v.is_null() => v.to_string(),
            _ => "-".to_string(),
        };
        let line = format!(
            "{} {} dt={} observer={}: no row took its values [{}]",
            self.test_type,
            s("object"),
            s("dt_days"),
            s("observer"),
            self.payload.join(", ")
        );
        UNMATCHED.with(|u| u.borrow_mut().push((self.ledger.clone(), self.index, line)));
    }
}

impl ToolRecord {
    fn mark(&self, key: &str) {
        self.mark_ledger(key);
    }

    /// The record was folded onto a row.
    pub fn mark_folded(&self) {
        self.folded.set(true);
        self.ledger.folded.borrow_mut().insert(self.index);
    }

    /// A read for the conversion step: the ledger sees the key read, but the record is not yet
    /// folded onto a row (a native result is converted whether or not a row takes it).
    pub fn get_conv(&self, key: &str) -> Option<&serde_json::Value> {
        self.mark_ledger(key);
        self.value.get(key)
    }

    fn mark_ledger(&self, key: &str) {
        self.ledger
            .read
            .borrow_mut()
            .entry(self.index)
            .or_default()
            .insert(key.to_string());
    }

    /// Whether the runner's own file carried `key` (a non-null value), without recording a read.
    /// The guard uses it to refuse a runner that computed a comparison itself.
    pub fn file_has(&self, key: &str) -> bool {
        self.value.get(key).is_some_and(|v| !v.is_null())
    }

    /// Set a field the harness derived from the record's native result (a converted
    /// position, a comparison with Horizons). It is not a runner field, so the ledger
    /// neither expects a read of it nor reports it dropped.
    pub fn derive(&mut self, key: &str, value: serde_json::Value) {
        if let Some(m) = self.value.as_object_mut() {
            m.insert(key.to_string(), value);
        }
    }

    /// Exclude the record from the comparison by the harness's own rule: `reason` is derived
    /// under `key` (the record's `<prefix>_unsupported`), and the record is marked as one the
    /// harness excluded, which is what [`ToolRecord::fold_declined`] reads.
    pub fn exclude(&mut self, key: &str, reason: serde_json::Value) {
        self.derive(key, reason);
        self.harness_excluded = true;
    }

    /// The field's value, if present (recorded as read).
    pub fn get(&self, key: &str) -> Option<&serde_json::Value> {
        self.mark(key);
        self.value.get(key)
    }

    /// Take a record of a named non-run. Its `unsupported_key` reason is already on every row it
    /// names, so the record is folded; what is read of it depends on who declined it.
    ///
    /// - A **harness exclusion** (the harness excluded the record itself, [`ToolRecord::exclude`];
    ///   decided by who excluded it, never by the reason's words, which a runner may share): the
    ///   tool may have run the row anyway (ASSIST runs Bennu, whose JPL model
    ///   AMRAT and RHO excludes it for every tool), and the values it computed stay in the
    ///   runner's own file, a published artifact of the run, and are put on no row. Every key of
    ///   the record is marked read. This is the one reviewed exception, besides
    ///   [`PER_OBSERVATION_PAYLOADS`], to "every field of a folded record is read" (owner,
    ///   2026-12-18).
    /// - A **runner-declined** record (one the harness did not exclude: the runner's own reason,
    ///   a self-perturber, or a term the runner names in the harness's words): only `runner_keys`, the keys that runner writes on a declined record, are
    ///   marked read. Any other non-null key falls to the ledger's "would DROP" error, so a
    ///   declined record that grows a number is a failure, never a silent drop.
    ///
    /// Only a record that carries its reason may be taken.
    pub fn fold_declined(&self, unsupported_key: &str, runner_keys: &[&str]) -> Result<(), String> {
        if !self
            .value
            .get(unsupported_key)
            .is_some_and(serde_json::Value::is_string)
        {
            return Err(format!(
                "{} {}: folded as a named non-run without a `{unsupported_key}` reason",
                self.test_type,
                self.value
                    .get("object")
                    .and_then(|v| v.as_str())
                    .unwrap_or("-")
            ));
        };
        if let Some(m) = self.value.as_object() {
            for k in m.keys() {
                if self.harness_excluded || runner_keys.contains(&k.as_str()) {
                    self.mark(k);
                }
            }
        }
        self.mark_folded();
        Ok(())
    }
}

static NULL: serde_json::Value = serde_json::Value::Null;

impl<'k> std::ops::Index<&'k str> for ToolRecord {
    type Output = serde_json::Value;

    fn index(&self, key: &'k str) -> &serde_json::Value {
        self.mark(key);
        self.value.get(key).unwrap_or(&NULL)
    }
}

/// The keys every runner record repeats from the row it was planned from. The
/// reference row owns them (the merge matches on them), so the runner's copy
/// carries nothing new and is not a dropped field. Every other key is.
const ROW_IDENTITY_KEYS: &[&str] = &[
    "object",
    "population",
    "dt_days",
    "test_type",
    "channel",
    "observer",
    "propagation_uncertainty",
];

/// The fields a runner owns that are not the plan's: its provenance stamps and the epoch and
/// force-model labels of its own pass. They are carried on the row under the tool's name
/// (`ValidationResult::tool_run`), never exempted.
pub const RUNNER_OWNED_KEYS: &[&str] = &[
    "timestamp",
    "source_version",
    "notes",
    "force_model",
    "epoch_mjd_tdb",
    "t_mjd_tdb",
];

/// Per-observation payloads a runner writes to its own file that the merge
/// deliberately does not copy onto rows. `fo_residuals` is find_orb's residual
/// table, one entry per observation (about 120 MB for the 49 fits of the 0.11.0
/// run); a copy on each of an object's method rows would multiply that by the
/// method count. The runner file is a published artifact of the run and keeps it.
/// Each entry here is a named, reviewed exception, not a default.
pub const PER_OBSERVATION_PAYLOADS: &[&str] = &["fo_residuals"];

/// Whether a runner key is the plan's own input or reference echoed onto the
/// runner's record: the initial conditions (`ic_*`), the Horizons reference
/// (`ref_*`), the input covariance and the excluded-perturber list. The
/// reference row carries them from the same plan.
fn is_plan_echo(key: &str) -> bool {
    key.starts_with("ic_")
        || key.starts_with("ref_")
        || matches!(
            key,
            "input_cov" | "input_cov_source" | "excluded_perturbers_naif" | "tool_inputs"
        )
}

/// What one runner file carried and what the merges have read of it, PER RECORD.
///
/// A field is dropped when a record carries it and no merge read it OF THAT RECORD. The ledger used
/// to count per (test type, key), so one record's read satisfied the check for every record of its
/// test type: a merge that read a field on 49 of 50 rows left the fiftieth silently dropped
/// (review E5). Reads are now recorded by the record's index in the file, which every merge that
/// reads the file shares.
#[derive(Debug)]
struct Ledger {
    /// Each record's test type, identity line and the non-null payload keys it carries.
    records: Vec<RecordCarried>,
    /// Record index -> the keys a merge read of that record.
    read: RefCell<BTreeMap<usize, BTreeSet<String>>>,
    /// Indices of the file's records some merge folded onto a row.
    folded: RefCell<BTreeSet<usize>>,
}

#[derive(Debug)]
struct RecordCarried {
    test_type: String,
    identity: String,
    owned: BTreeSet<String>,
}

thread_local! {
    /// The ledgers of the files read since the last settle, by path. A file two
    /// merges read (find_orb's OD fits and its ephemeris rows) shares one.
    static LEDGERS: RefCell<BTreeMap<PathBuf, Rc<Ledger>>> = const { RefCell::new(BTreeMap::new()) };
    /// Dropped-field findings, accumulated until `merge-external` fails on them.
    static DROPPED: RefCell<Vec<DroppedField>> = const { RefCell::new(Vec::new()) };
}

// ── typed reads of a runner field ───────────────────────────────────────────
//
// A null or absent field is `None`. A value of the wrong type is also `None`,
// but it is recorded: [`settle_ledgers`] turns each into a dropped field, so a
// runner that changes a field's type fails the merge instead of losing it.

thread_local! {
    /// Wrong-typed values met since the last settle: field -> (rows, what the first one was).
    static UNPARSED: RefCell<BTreeMap<String, (usize, String)>> = const { RefCell::new(BTreeMap::new()) };
}

fn typed<T>(
    v: &serde_json::Value,
    key: &str,
    parse: impl FnOnce(&serde_json::Value) -> Option<T>,
) -> Option<T> {
    if v.is_null() {
        return None;
    }
    let out = parse(v);
    if out.is_none() {
        UNPARSED.with(|u| {
            u.borrow_mut()
                .entry(key.to_string())
                .or_insert_with(|| (0, format!("{}: {v}", json_kind(v))))
                .0 += 1
        });
    }
    out
}

pub fn f64_of(v: &serde_json::Value, key: &str) -> Option<f64> {
    typed(v, key, |v| v.as_f64())
}

pub fn u32_of(v: &serde_json::Value, key: &str) -> Option<u32> {
    typed(v, key, |v| v.as_u64().and_then(|n| u32::try_from(n).ok()))
}

pub fn i32_of(v: &serde_json::Value, key: &str) -> Option<i32> {
    typed(v, key, |v| v.as_i64().and_then(|n| i32::try_from(n).ok()))
}

pub fn bool_of(v: &serde_json::Value, key: &str) -> Option<bool> {
    typed(v, key, |v| v.as_bool())
}

/// A JSON object read into a typed record; a value that does not fit the type is counted as
/// unparsed, like every other typed read.
pub fn record_of<T: serde::de::DeserializeOwned>(v: &serde_json::Value, key: &str) -> Option<T> {
    typed(v, key, |v| serde_json::from_value(v.clone()).ok())
}

pub fn string_of(v: &serde_json::Value, key: &str) -> Option<String> {
    typed(v, key, |v| v.as_str().map(str::to_string))
}

/// A JSON array of exactly `N` finite numbers.
pub fn array_of<const N: usize>(v: &serde_json::Value, key: &str) -> Option<[f64; N]> {
    typed(v, key, |v| {
        let a = v.as_array().filter(|a| a.len() == N)?;
        let mut out = [0.0; N];
        for (o, x) in out.iter_mut().zip(a) {
            *o = x.as_f64().filter(|f| f.is_finite())?;
        }
        Some(out)
    })
}

/// A JSON 6x6 matrix of finite numbers.
pub fn matrix6_of(v: &serde_json::Value, key: &str) -> Option<[[f64; 6]; 6]> {
    typed(v, key, |v| {
        let rows = v.as_array().filter(|a| a.len() == 6)?;
        let mut out = [[0.0; 6]; 6];
        for (o, row) in out.iter_mut().zip(rows) {
            let row = row.as_array().filter(|a| a.len() == 6)?;
            for (c, x) in o.iter_mut().zip(row) {
                *c = x.as_f64().filter(|f| f.is_finite())?;
            }
        }
        Some(out)
    })
}

pub fn strings_of(v: &serde_json::Value, key: &str) -> Option<Vec<String>> {
    typed(v, key, |v| {
        v.as_array()?
            .iter()
            .map(|x| x.as_str().map(str::to_string))
            .collect()
    })
}

pub fn f64s_of(v: &serde_json::Value, key: &str) -> Option<Vec<f64>> {
    typed(v, key, |v| {
        v.as_array()?.iter().map(|x| x.as_f64()).collect()
    })
}

pub fn i32s_of(v: &serde_json::Value, key: &str) -> Option<Vec<i32>> {
    typed(v, key, |v| {
        v.as_array()?
            .iter()
            .map(|x| x.as_i64().and_then(|n| i32::try_from(n).ok()))
            .collect()
    })
}

/// A JSON object with every value read by `f`.
pub fn map_of<T>(
    v: &serde_json::Value,
    key: &str,
    f: impl Fn(&serde_json::Value) -> Option<T>,
) -> Option<BTreeMap<String, T>> {
    typed(v, key, |v| {
        v.as_object()?
            .iter()
            .map(|(k, x)| f(x).map(|t| (k.clone(), t)))
            .collect()
    })
}

/// A runner field the merge never read: dropped on `rows` rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DroppedField {
    pub tool: String,
    pub test_type: String,
    pub field: String,
    pub rows: usize,
    /// What names the first offending record (its identity, or what the wrong-typed value was).
    pub first: String,
}

impl std::fmt::Display for DroppedField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: field `{}` on {} {} row(s), first {}",
            self.tool, self.field, self.rows, self.test_type, self.first
        )
    }
}

/// Close the ledgers of the files read since the last settle. When the fold
/// landed, every key the files carry that no read reached becomes a
/// [`DroppedField`] (collected for [`take_dropped`]); when the fold failed, its
/// files' ledgers are discarded, since a half-read file proves nothing.
pub fn settle_ledgers(tool: &str, folded: bool) {
    let ledgers: Vec<Rc<Ledger>> = LEDGERS
        .with(|l| std::mem::take(&mut *l.borrow_mut()))
        .into_values()
        .collect();
    let unparsed = UNPARSED.with(|u| std::mem::take(&mut *u.borrow_mut()));
    if !folded {
        return;
    }
    DROPPED.with(|d| {
        let mut d = d.borrow_mut();
        for (field, (rows, first)) in unparsed {
            d.push(DroppedField {
                tool: tool.to_string(),
                test_type: "(a value not of the schema's type)".to_string(),
                field,
                rows,
                first,
            });
        }
        for l in ledgers {
            let read = l.read.borrow();
            let folded = l.folded.borrow();
            let none = BTreeSet::new();
            // (test type, key) -> (records that carried it unread, the first of them).
            let mut unread: BTreeMap<(String, String), (usize, String)> = BTreeMap::new();
            // (test type, key) read of ANY record: the rule a record no merge folded is held to.
            let read_anywhere: BTreeSet<(&str, &str)> = l
                .records
                .iter()
                .enumerate()
                .flat_map(|(i, rec)| {
                    read.get(&i)
                        .into_iter()
                        .flatten()
                        .map(move |k| (rec.test_type.as_str(), k.as_str()))
                })
                .collect();
            for (i, rec) in l.records.iter().enumerate() {
                let read_here = read.get(&i).unwrap_or(&none);
                let is_folded = folded.contains(&i);
                for key in rec.owned.difference(read_here) {
                    // A folded record must have had every field read OF IT. A record no merge
                    // folded onto a row is named unmatched (`take_unmatched`, which `ci-check`
                    // fails), so only a field nobody read of any record is dropped for it.
                    if !is_folded && read_anywhere.contains(&(rec.test_type.as_str(), key.as_str()))
                    {
                        continue;
                    }
                    let e = unread
                        .entry((rec.test_type.clone(), key.clone()))
                        .or_insert_with(|| (0, rec.identity.clone()));
                    e.0 += 1;
                }
            }
            for ((tt, key), (rows, first)) in unread {
                d.push(DroppedField {
                    tool: tool.to_string(),
                    test_type: tt,
                    field: key,
                    rows,
                    first,
                });
            }
        }
    });
}

/// Every dropped field found since the last call, cleared.
pub fn take_dropped() -> Vec<DroppedField> {
    DROPPED.with(|d| std::mem::take(&mut *d.borrow_mut()))
}

/// The error that stands for a non-empty [`take_dropped`] list.
pub fn dropped_fields_error(dropped: &[DroppedField]) -> String {
    let mut lines: Vec<String> = dropped.iter().map(|d| format!("  {d}")).collect();
    lines.sort();
    format!(
        "merge-external would DROP {} runner field(s) the schema does not carry. Add each to \
         `ValidationResult` (typed, documented) and read it in its merge:\n{}",
        dropped.len(),
        lines.join("\n")
    )
}

/// Load one external tool's per-row JSON and check the minimal shape every merge
/// reads: a JSON array whose elements are objects carrying a string `object`.
/// The error names the path and what was wrong, so it can stand as the
/// comparator's `failed:` reason unchanged.
///
/// The records come back as [`ToolRecord`]s that write their reads to the file's
/// ledger (see there); the fold's caller settles it with [`settle_ledgers`].
pub fn read_tool_records(path: &Path) -> Result<Vec<ToolRecord>, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if txt.trim().is_empty() {
        return Err(format!("{}: file is empty", path.display()));
    }
    let value: serde_json::Value =
        serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", path.display()))?;
    let serde_json::Value::Array(records) = value else {
        return Err(format!(
            "{}: expected a JSON array of per-row records, found {}",
            path.display(),
            json_kind(&value)
        ));
    };
    for (i, rec) in records.iter().enumerate() {
        if !rec["object"].is_string() {
            return Err(format!(
                "{}: record {i} is not an object with a string `object` field",
                path.display()
            ));
        }
    }
    // Two records with one identity (test type, object, horizon, observer, uncertainty arm, ASSIST
    // configuration) would be a silent last-wins in whichever merge indexed them: refused by name.
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for (i, rec) in records.iter().enumerate() {
        let part = |k: &str| match &rec[k] {
            serde_json::Value::Null => String::new(),
            serde_json::Value::String(s) => s.clone(),
            v => v.to_string(),
        };
        let id = format!(
            "{}|{}|{}|{}|{}|{}|{}",
            part("test_type"),
            part("object"),
            part("dt_days"),
            part("observer"),
            part("propagation_uncertainty"),
            part("assist_config"),
            part("variational"),
        );
        if let Some(first) = seen.insert(id.clone(), i) {
            return Err(format!(
                "{}: records {first} and {i} are both for one row ({}); refusing to let one \
                 overwrite the other",
                path.display(),
                id.replace('|', " | ")
            ));
        }
    }
    for rec in &records {
        if let Some(why) = plan_echo_mismatch(rec) {
            return Err(format!(
                "{}: {why}; a runner echo is exempt only while it equals the plan",
                path.display()
            ));
        }
    }
    let ledger = LEDGERS.with(|l| {
        l.borrow_mut()
            .entry(path.to_path_buf())
            .or_insert_with(|| {
                let carried: Vec<RecordCarried> = records
                    .iter()
                    .map(|rec| {
                        let id = |k: &str| match &rec[k] {
                            serde_json::Value::Null => "-".to_string(),
                            serde_json::Value::String(s) => s.clone(),
                            v => v.to_string(),
                        };
                        RecordCarried {
                            test_type: rec["test_type"].as_str().unwrap_or("").to_string(),
                            identity: format!(
                                "{} dt={} observer={}",
                                id("object"),
                                id("dt_days"),
                                id("observer")
                            ),
                            owned: rec
                                .as_object()
                                .map(|m| {
                                    m.iter()
                                        .filter(|(k, v)| {
                                            !v.is_null()
                                                && !ROW_IDENTITY_KEYS.contains(&k.as_str())
                                                && !is_plan_echo(k)
                                                && !PER_OBSERVATION_PAYLOADS.contains(&k.as_str())
                                        })
                                        .map(|(k, _)| k.clone())
                                        .collect()
                                })
                                .unwrap_or_default(),
                        }
                    })
                    .collect();
                Rc::new(Ledger {
                    records: carried,
                    read: RefCell::new(BTreeMap::new()),
                    folded: RefCell::new(BTreeSet::new()),
                })
            })
            .clone()
    });
    Ok(records
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            let test_type = value["test_type"].as_str().unwrap_or("").to_string();
            let payload: Vec<String> = value
                .as_object()
                .map(|m| {
                    m.iter()
                        .filter(|(k, v)| {
                            !v.is_null()
                                && !ROW_IDENTITY_KEYS.contains(&k.as_str())
                                && !is_plan_echo(k)
                                && !PER_OBSERVATION_PAYLOADS.contains(&k.as_str())
                                // A version or settings stamp is provenance, not a value.
                                && !k.ends_with("_version")
                                && !k.ends_with("_settings")
                        })
                        .map(|(k, _)| k.clone())
                        .collect()
                })
                .unwrap_or_default();
            ToolRecord {
                value,
                test_type,
                ledger: ledger.clone(),
                folded: std::cell::Cell::new(false),
                index,
                payload,
                harness_excluded: false,
            }
        })
        .collect())
}

fn json_kind(v: &serde_json::Value) -> &'static str {
    match v {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "a boolean",
        serde_json::Value::Number(_) => "a number",
        serde_json::Value::String(_) => "a string",
        serde_json::Value::Array(_) => "an array",
        serde_json::Value::Object(_) => "an object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, name: &str, body: &str) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, body).unwrap();
        p
    }

    #[test]
    fn an_empty_file_is_refused_by_name() {
        let d = tempfile::tempdir().unwrap();
        let p = write(d.path(), "assist.json", "");
        let e = read_tool_records(&p).unwrap_err();
        assert!(
            e.contains("file is empty") && e.contains("assist.json"),
            "{e}"
        );
        let p = write(d.path(), "ws.json", " \n\t ");
        assert!(read_tool_records(&p).unwrap_err().contains("file is empty"));
    }

    #[test]
    fn a_truncated_or_non_array_file_is_refused_with_the_parse_error() {
        let d = tempfile::tempdir().unwrap();
        let p = write(d.path(), "t.json", r#"[{"object":"Eros","test_ty"#);
        let e = read_tool_records(&p).unwrap_err();
        assert!(e.starts_with(&format!("parse {}", p.display())), "{e}");
        let p = write(d.path(), "o.json", r#"{"object":"Eros"}"#);
        assert!(
            read_tool_records(&p)
                .unwrap_err()
                .contains("found an object")
        );
    }

    #[test]
    fn a_record_without_an_object_name_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let p = write(
            d.path(),
            "r.json",
            r#"[{"object":"Eros"},{"test_type":"x"}]"#,
        );
        let e = read_tool_records(&p).unwrap_err();
        assert!(e.contains("record 1"), "{e}");
        let p = write(d.path(), "n.json", r#"[1]"#);
        assert!(read_tool_records(&p).unwrap_err().contains("record 0"));
    }

    #[test]
    fn a_well_formed_file_loads_and_an_empty_array_is_allowed() {
        let d = tempfile::tempdir().unwrap();
        let p = write(
            d.path(),
            "ok.json",
            r#"[{"object":"Eros"},{"object":"Bennu"}]"#,
        );
        assert_eq!(read_tool_records(&p).unwrap().len(), 2);
        let p = write(d.path(), "e.json", "[]");
        assert!(read_tool_records(&p).unwrap().is_empty());
    }

    #[test]
    fn the_sidecar_round_trips_and_names_the_failed_reason() {
        let d = tempfile::tempdir().unwrap();
        let merged = d.path().join("validation_core_merged.json");
        assert_eq!(read_sidecar(&merged).unwrap(), None);
        let outcomes = vec![
            ComparatorOutcome::merged("assist", 12),
            ComparatorOutcome::failed("kete", "parse k.json: EOF while parsing a value"),
        ];
        write_sidecar(&merged, &outcomes).unwrap();
        assert_eq!(
            sidecar_path(&merged).file_name().unwrap(),
            "validation_core_merged_comparators.json"
        );
        let back = read_sidecar(&merged).unwrap().unwrap();
        assert_eq!(back, outcomes);
        assert_eq!(
            back[1].failure_line().unwrap(),
            "failed: parse k.json: EOF while parsing a value"
        );
        assert!(!back[0].is_failed() && back[1].is_failed());
    }

    #[test]
    fn a_damaged_sidecar_is_an_error_not_a_skip() {
        let d = tempfile::tempdir().unwrap();
        let merged = d.path().join("m.json");
        std::fs::write(sidecar_path(&merged), "not json").unwrap();
        assert!(read_sidecar(&merged).unwrap_err().contains("parse"));
    }

    #[test]
    fn the_sidecar_carries_every_merge_path_and_reads_an_older_one_without() {
        let d = tempfile::tempdir().unwrap();
        let merged = d.path().join("m.json");
        let outcomes = vec![ComparatorOutcome::folded(
            "findorb",
            Folded::with_paths(354, &[("od", 354), ("propagation", 800), ("ephemeris", 0)]),
        )];
        write_sidecar(&merged, &outcomes).unwrap();
        let back = read_sidecar(&merged).unwrap().unwrap();
        assert_eq!(back, outcomes);
        assert_eq!(back[0].rows, 354);
        assert_eq!(
            back[0].paths,
            vec![
                MergePath {
                    path: "od".into(),
                    rows: 354
                },
                MergePath {
                    path: "propagation".into(),
                    rows: 800
                },
                MergePath {
                    path: "ephemeris".into(),
                    rows: 0
                },
            ]
        );
        // A sidecar from before per-path counts still reads, with none.
        std::fs::write(
            sidecar_path(&merged),
            r#"[{"tool":"layup","status":"merged","rows":354}]"#,
        )
        .unwrap();
        let old = read_sidecar(&merged).unwrap().unwrap();
        assert_eq!(old, vec![ComparatorOutcome::merged("layup", 354)]);
        assert!(old[0].paths.is_empty());
    }

    /// Review E5: the ledger is per record. A field two folded records carry, read of one of them
    /// only, is dropped on the other: the old per-(test type, key) ledger counted the one read for
    /// both and let the second go unnoticed.
    #[test]
    fn a_field_read_of_one_record_only_is_dropped_on_the_other() {
        let d = tempfile::tempdir().unwrap();
        let p = write(
            d.path(),
            "kete.json",
            r#"[{"object":"Eros","test_type":"propagation","dt_days":30.0,"kete_time_ms":1.0,"kete_x":2.0},
                {"object":"Bennu","test_type":"propagation","dt_days":30.0,"kete_time_ms":1.0,"kete_x":3.0}]"#,
        );
        let _ = take_dropped();
        let recs = read_tool_records(&p).unwrap();
        for r in &recs {
            let _ = &r["kete_time_ms"];
            r.mark_folded();
        }
        let _ = &recs[0]["kete_x"]; // read of Eros only
        drop(recs);
        settle_ledgers("kete", true);
        let dropped = take_dropped();
        assert_eq!(dropped.len(), 1, "{dropped:?}");
        assert_eq!(dropped[0].field, "kete_x");
        assert_eq!(dropped[0].rows, 1);
        assert!(dropped[0].first.contains("Bennu"), "{:?}", dropped[0]);
        // Read of both: nothing is dropped.
        let recs = read_tool_records(&p).unwrap();
        for r in &recs {
            let _ = (&r["kete_time_ms"], &r["kete_x"]);
            r.mark_folded();
        }
        drop(recs);
        settle_ledgers("kete", true);
        assert!(take_dropped().is_empty());
    }

    /// Review E5: a value of the wrong type is an error by name, with what it was.
    #[test]
    fn a_string_where_a_float_is_expected_is_an_error_by_name() {
        let _ = take_dropped();
        assert_eq!(f64_of(&serde_json::json!("12.5"), "layup_chi2"), None);
        assert_eq!(u32_of(&serde_json::json!("7"), "layup_n_obs_used"), None);
        assert_eq!(i32_of(&serde_json::json!(1.5), "layup_flag"), None);
        assert_eq!(i32_of(&serde_json::json!(3), "layup_flag"), Some(3));
        assert_eq!(f64_of(&serde_json::Value::Null, "layup_chi2"), None);
        settle_ledgers("layup", true);
        let dropped = take_dropped();
        let fields: Vec<&str> = dropped.iter().map(|d| d.field.as_str()).collect();
        assert_eq!(
            fields,
            ["layup_chi2", "layup_flag", "layup_n_obs_used"],
            "{dropped:?}"
        );
        assert!(dropped[0].first.contains("a string") && dropped[0].first.contains("12.5"));
        assert!(dropped_fields_error(&dropped).contains("layup_chi2"));
    }

    /// `fo_residuals` is the one per-observation payload the merge guard exempts, and
    /// the runners README names it: nothing broader.
    #[test]
    fn fo_residuals_is_the_only_documented_guard_exemption() {
        assert_eq!(PER_OBSERVATION_PAYLOADS, &["fo_residuals"]);
        let readme = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("runners/README.md"),
        )
        .unwrap();
        assert!(readme.contains("`fo_residuals`"));
    }
}
