//! The ci-check invariant gates: three facts that must hold on every run, each failure named by
//! tool, object and value.
//!
//! - **zero propagation** ([`ZERO_PROPAGATION`]): at `dt = 0` every tool's converted position
//!   equals the catalog state within conversion precision ([`ZERO_PROPAGATION_LIMIT_KM`]);
//! - **catalog against Horizons** ([`CATALOG_VS_HORIZONS`]): the catalog state agrees with
//!   Horizons at the catalog epoch within [`CATALOG_VS_HORIZONS_LIMIT_KM`] (10 m);
//! - **native epoch** ([`NATIVE_EPOCH`]): every result's own epoch matches its reference instant
//!   to the larger of 50 us and the tool's declared epoch resolution.
//!
//! The merge records one [`Measurement`] per row and gate (offenders included: a refused row
//! is still measured), writes them beside the merged output ([`sidecar_path`]) and `ci-check`
//! reads them ([`failures`]). A gate with no measurement at all is a failure too: a gate that
//! measured nothing proves nothing.

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const ZERO_PROPAGATION: &str = "zero_propagation";
pub const CATALOG_VS_HORIZONS: &str = "catalog_vs_horizons";
pub const NATIVE_EPOCH: &str = "native_epoch";

/// Every gate, in the order they are reported.
pub const GATES: [&str; 3] = [ZERO_PROPAGATION, CATALOG_VS_HORIZONS, NATIVE_EPOCH];

/// Conversion precision at zero propagation, km (1 m): three orders above the rounding of a
/// ecliptic round trip of a 1 au vector (1.5e-5 km) and a tool printing 12 digits.
pub const ZERO_PROPAGATION_LIMIT_KM: f64 = 1.0e-3;

/// The catalog state against Horizons at the catalog epoch, km (10 m, the bound today).
pub const CATALOG_VS_HORIZONS_LIMIT_KM: f64 = 1.0e-2;

/// One measured value of one gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Measurement {
    pub gate: String,
    /// The tool id, an empyrean channel (`channel:<name>`) or `catalog`.
    pub tool: String,
    pub object: String,
    pub dt_days: f64,
    /// km for the position gates, microseconds for the epoch gate.
    pub value: f64,
    pub limit: f64,
    /// The tool reports no epoch of its own, so the value says nothing: it is listed as not
    /// independently checkable, never passed (and never violated).
    #[serde(default)]
    pub unchecked: bool,
    /// Not a measurement: the merge saw this tool run what the gate checks on `object` and expects
    /// a checked measurement of it. A (gate, tool, object) expected and never measured is a
    /// failure, named by each of its three.
    #[serde(default)]
    pub expected: bool,
}

impl Measurement {
    pub fn violated(&self) -> bool {
        if self.unchecked || self.expected {
            return false;
        }
        // NaN is a violation: only a value that compares at most the limit passes.
        !matches!(
            self.value.partial_cmp(&self.limit),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        )
    }

    /// The failure line, naming the tool, the object and the value.
    pub fn line(&self) -> String {
        let unit = if self.gate == NATIVE_EPOCH {
            "us"
        } else {
            "km"
        };
        format!(
            "invariant {}: {} {} dt={}: {:.6e} {unit} exceeds the limit {:.3e} {unit}",
            self.gate, self.tool, self.object, self.dt_days, self.value, self.limit
        )
    }
}

thread_local! {
    static RECORDED: RefCell<Vec<Measurement>> = const { RefCell::new(Vec::new()) };
}

/// Record that `tool` ran what `gate` checks on `object`, so the gate must measure that object for
/// that tool. One measurement of one object used to satisfy the gate for every object of the tool
/// (review E13): a tool that ran 50 objects and was measured on one passed.
pub fn expect(gate: &str, tool: &str, object: &str) {
    record(Measurement {
        gate: gate.into(),
        tool: tool.into(),
        object: object.into(),
        dt_days: 0.0,
        value: 0.0,
        limit: 0.0,
        unchecked: false,
        expected: true,
    });
}

/// Record a measurement for the sidecar.
pub fn record(m: Measurement) {
    RECORDED.with(|r| r.borrow_mut().push(m));
}

/// The measurements recorded since the last call.
pub fn take_recorded() -> Vec<Measurement> {
    RECORDED.with(|r| std::mem::take(&mut *r.borrow_mut()))
}

/// `<stem>_invariants.json` beside a results file.
pub fn sidecar_path(results: &Path) -> PathBuf {
    let stem = results
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    results.with_file_name(format!("{stem}_invariants.json"))
}

pub fn write_sidecar(results: &Path, ms: &[Measurement]) -> Result<(), String> {
    let path = sidecar_path(results);
    let text = serde_json::to_string(ms).map_err(|e| e.to_string())?;
    std::fs::write(&path, text).map_err(|e| format!("write {}: {e}", path.display()))
}

pub fn read_sidecar(path: &Path) -> Result<Vec<Measurement>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))
}

/// The gate failures: every violated measurement, by name, and every gate that measured nothing.
pub fn failures(ms: &[Measurement]) -> Vec<String> {
    let mut out: Vec<String> = ms
        .iter()
        .filter(|m| m.violated())
        .map(Measurement::line)
        .collect();
    // Per (gate, tool, object): a tool that ran what a gate checks on an object must have a checked
    // measurement of THAT object. Each one missing is named.
    let mut want: Vec<(&str, &str, &str)> = ms
        .iter()
        .filter(|m| m.expected)
        .map(|m| (m.gate.as_str(), m.tool.as_str(), m.object.as_str()))
        .collect();
    want.sort_unstable();
    want.dedup();
    for (g, t, o) in want {
        if !ms
            .iter()
            .any(|m| !m.expected && !m.unchecked && m.gate == g && m.tool == t && m.object == o)
        {
            out.push(format!(
                "invariant {g}: {t} ran {o} but no measurement of it was recorded; a gate that measured nothing proves nothing"
            ));
        }
    }
    for g in GATES {
        // A gate is measured only by values that check something.
        if !ms
            .iter()
            .any(|m| m.gate == g && !m.unchecked && !m.expected)
        {
            out.push(format!(
                "invariant {g}: no measurement was recorded; a gate that measured nothing proves nothing"
            ));
        }
    }
    out
}

/// Per gate and tool, the count and the largest value, for the gate's pass line.
pub fn summary_lines(ms: &[Measurement]) -> Vec<String> {
    let mut lines = Vec::new();
    for g in GATES {
        let mut tools: Vec<&str> = ms
            .iter()
            .filter(|m| m.gate == g && !m.expected)
            .map(|m| m.tool.as_str())
            .collect();
        tools.sort_unstable();
        tools.dedup();
        for t in tools {
            let of: Vec<&Measurement> = ms
                .iter()
                .filter(|m| m.gate == g && m.tool == t && !m.expected)
                .collect();
            if of.iter().all(|m| m.unchecked) {
                let why = crate::adapter::adapter(t)
                    .map(|a| a.contract.epoch.note)
                    .unwrap_or("reports no independent epoch");
                lines.push(format!(
                    "ci-check: invariant {g}: {t}: NOT INDEPENDENTLY CHECKABLE ({} rows): {why}",
                    of.len()
                ));
                continue;
            }
            let max = of.iter().map(|m| m.value).fold(0.0_f64, f64::max);
            lines.push(format!(
                "ci-check: invariant {g}: {t}: {} measured, max {max:.3e} (limit {:.3e})",
                of.len(),
                of[0].limit
            ));
        }
    }
    lines
}

/// The position gates over the merged rows: at `dt = 0` the catalog state against Horizons
/// (the plan rows carry both) and every empyrean channel's own position against the catalog
/// state. A row with no catalog state is not measured (it started from no state).
pub fn measure_rows(rows: &[crate::schema::ValidationResult]) {
    for r in rows
        .iter()
        .filter(|r| r.test_type == "propagation" && r.dt_days == 0.0)
    {
        let Some(ic) = r.ic_pos_au else { continue };
        if let Some(rf) = r.ref_pos_au {
            record(Measurement {
                gate: CATALOG_VS_HORIZONS.into(),
                tool: "catalog".into(),
                object: r.object.clone(),
                dt_days: r.dt_days,
                value: crate::convert::position_offset_km(&ic, &rf),
                limit: CATALOG_VS_HORIZONS_LIMIT_KM,
                unchecked: false,
                expected: false,
            });
        }
        // The channel ran this object at dt = 0 from the catalog state, so it must be measured.
        expect(
            ZERO_PROPAGATION,
            &format!("channel:{}", r.channel),
            &r.object,
        );
        if let Some(p) = r.emp_pos_au {
            record(Measurement {
                gate: ZERO_PROPAGATION.into(),
                tool: format!("channel:{}", r.channel),
                object: r.object.clone(),
                dt_days: r.dt_days,
                value: crate::convert::position_offset_km(&p, &ic),
                limit: ZERO_PROPAGATION_LIMIT_KM,
                unchecked: false,
                expected: false,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::ValidationResult;

    fn m(gate: &str, value: f64, limit: f64) -> Measurement {
        Measurement {
            gate: gate.into(),
            tool: "grss".into(),
            object: "Bennu".into(),
            dt_days: 0.0,
            value,
            limit,
            unchecked: false,
            expected: false,
        }
    }

    fn all_gates_measured(value: f64) -> Vec<Measurement> {
        vec![
            m(ZERO_PROPAGATION, value, ZERO_PROPAGATION_LIMIT_KM),
            m(CATALOG_VS_HORIZONS, value, CATALOG_VS_HORIZONS_LIMIT_KM),
            m(NATIVE_EPOCH, value, 50.0),
        ]
    }

    #[test]
    fn clean_measurements_pass_and_a_planted_violation_of_each_gate_fires_by_name() {
        assert!(failures(&all_gates_measured(0.0)).is_empty());
        for (i, gate) in GATES.iter().enumerate() {
            let mut ms = all_gates_measured(0.0);
            ms[i].value = ms[i].limit * 10.0;
            let f = failures(&ms);
            assert_eq!(f.len(), 1, "{gate}: {f:?}");
            assert!(
                f[0].contains(gate) && f[0].contains("grss") && f[0].contains("Bennu"),
                "{f:?}"
            );
        }
    }

    #[test]
    fn a_nan_value_is_a_violation_not_a_pass() {
        let mut ms = all_gates_measured(0.0);
        ms[0].value = f64::NAN;
        assert_eq!(failures(&ms).len(), 1);
    }

    #[test]
    fn a_tool_with_no_independent_epoch_is_listed_not_independently_checkable_and_never_passes_the_gate()
     {
        let mut ms = all_gates_measured(0.0);
        // The only epoch measurement is jorbit's, which checks nothing: the gate measured nothing.
        ms[2].tool = "jorbit".into();
        ms[2].unchecked = true;
        let f = failures(&ms);
        assert!(
            f.iter()
                .any(|l| l.contains(NATIVE_EPOCH) && l.contains("no measurement")),
            "{f:?}"
        );
        // With a checked tool beside it, jorbit is listed visibly.
        ms.push(m(NATIVE_EPOCH, 0.0, 50.0));
        assert!(failures(&ms).is_empty());
        let lines = summary_lines(&ms);
        assert!(
            lines.iter().any(|l| l.contains("jorbit")
                && l.contains("NOT INDEPENDENTLY CHECKABLE")
                && l.contains("reports no independent epoch")),
            "{lines:?}"
        );
        // An unchecked value is never a violation, however large.
        ms[2].value = 1.0e9;
        assert!(!ms[2].violated());
    }

    /// A tool that ran an object and has no measurement of THAT object fails even while the tool is
    /// measured on other objects and other tools keep the gate alive: the gate is checked per
    /// (gate, tool, object), not per gate or per tool (review E13). Mutation: key the check on
    /// (gate, tool) again and the Eros failure vanishes.
    #[test]
    fn a_tool_that_ran_an_object_but_was_never_measured_on_it_fails_naming_it() {
        let mut ms = all_gates_measured(0.0); // grss measured on Bennu on every gate
        let expected = |gate: &str, tool: &str, object: &str| Measurement {
            gate: gate.into(),
            tool: tool.into(),
            object: object.into(),
            dt_days: 0.0,
            value: 0.0,
            limit: 0.0,
            unchecked: false,
            expected: true,
        };
        // grss ran Bennu and Eros; only Bennu was measured.
        ms.push(expected(ZERO_PROPAGATION, "grss", "Bennu"));
        ms.push(expected(ZERO_PROPAGATION, "grss", "Eros"));
        let f = failures(&ms);
        assert_eq!(f.len(), 1, "{f:?}");
        assert!(
            f[0].contains("zero_propagation")
                && f[0].contains("grss")
                && f[0].contains("Eros")
                && f[0].contains("ran Eros but"),
            "{f:?}"
        );
        // A tool never measured at all is named too, once per object.
        ms.push(expected(ZERO_PROPAGATION, "oorb", "Bennu"));
        ms.push(expected(ZERO_PROPAGATION, "oorb", "Apophis"));
        assert_eq!(failures(&ms).len(), 3);
        // Measuring each missing (tool, object) clears exactly its own line.
        let mut eros = m(ZERO_PROPAGATION, 0.0, ZERO_PROPAGATION_LIMIT_KM);
        eros.object = "Eros".into();
        ms.push(eros);
        assert_eq!(failures(&ms).len(), 2);
        // An unchecked value does not satisfy an expectation.
        let mut unchecked = m(ZERO_PROPAGATION, 0.0, ZERO_PROPAGATION_LIMIT_KM);
        unchecked.tool = "oorb".into();
        unchecked.object = "Bennu".into();
        unchecked.unchecked = true;
        ms.push(unchecked);
        assert_eq!(failures(&ms).len(), 2);
        for object in ["Bennu", "Apophis"] {
            let mut ok = m(ZERO_PROPAGATION, 0.0, ZERO_PROPAGATION_LIMIT_KM);
            ok.tool = "oorb".into();
            ok.object = object.into();
            ms.push(ok);
        }
        assert!(failures(&ms).is_empty(), "{:?}", failures(&ms));
    }

    /// The channel gate: a channel whose dt = 0 propagation row has the catalog state but no
    /// position of its own (the engine failed it) is an expected measurement that is missing.
    #[test]
    fn a_channel_row_with_no_position_is_an_expected_measurement_that_fails() {
        let _ = take_recorded();
        let mut r = row("python", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        r.emp_pos_au = None;
        measure_rows(&[r]);
        let mut got = take_recorded();
        assert!(
            got.iter().any(|x| x.expected
                && x.gate == ZERO_PROPAGATION
                && x.tool == "channel:python"
                && x.object == "Bennu"),
            "{got:?}"
        );
        got.extend(all_gates_measured(0.0));
        let f = failures(&got);
        assert!(
            f.iter()
                .any(|l| l.contains("channel:python") && l.contains("Bennu")),
            "{f:?}"
        );
    }

    #[test]
    fn a_gate_that_measured_nothing_fails() {
        let ms: Vec<Measurement> = all_gates_measured(0.0).into_iter().skip(1).collect();
        let f = failures(&ms);
        assert_eq!(f.len(), 1);
        assert!(
            f[0].contains(ZERO_PROPAGATION) && f[0].contains("no measurement"),
            "{f:?}"
        );
    }

    fn row(channel: &str, ic: [f64; 3], emp: [f64; 3], reference: [f64; 3]) -> ValidationResult {
        let mut r = ValidationResult::empty();
        r.object = "Bennu".into();
        r.channel = channel.into();
        r.test_type = "propagation".into();
        r.dt_days = 0.0;
        r.ic_pos_au = Some(ic);
        r.emp_pos_au = Some(emp);
        r.ref_pos_au = Some(reference);
        r
    }

    #[test]
    fn the_row_gates_measure_catalog_against_horizons_and_each_channel_against_the_catalog() {
        let au = crate::compare::AU_KM;
        let _ = take_recorded();
        // A channel 5 m off the catalog state; the catalog 20 m off Horizons.
        let rows = [row(
            "python",
            [1.0, 0.0, 0.0],
            [1.0 + 5.0e-3 / au, 0.0, 0.0],
            [1.0, 20.0e-3 / au, 0.0],
        )];
        measure_rows(&rows);
        let got = take_recorded();
        // Two measurements, and the expectation that the channel is measured on this object.
        assert_eq!(got.len(), 3, "{got:?}");
        assert_eq!(got.iter().filter(|x| x.expected).count(), 1);
        let got: Vec<Measurement> = got.into_iter().filter(|x| !x.expected).collect();
        let zp = got.iter().find(|x| x.gate == ZERO_PROPAGATION).unwrap();
        assert_eq!(zp.tool, "channel:python");
        assert!((zp.value - 5.0e-3).abs() < 1e-6, "{}", zp.value);
        assert!(zp.violated());
        let ch = got.iter().find(|x| x.gate == CATALOG_VS_HORIZONS).unwrap();
        assert_eq!(ch.tool, "catalog");
        assert!((ch.value - 20.0e-3).abs() < 1e-6, "{}", ch.value);
        assert!(ch.violated());
    }

    #[test]
    fn only_zero_propagation_rows_are_measured() {
        let _ = take_recorded();
        let mut r = row("rust", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        r.dt_days = 30.0;
        measure_rows(&[r]);
        assert!(take_recorded().is_empty());
    }

    #[test]
    fn the_sidecar_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let merged = dir.path().join("merged.json");
        let ms = all_gates_measured(1.5);
        write_sidecar(&merged, &ms).unwrap();
        assert_eq!(read_sidecar(&sidecar_path(&merged)).unwrap(), ms);
        assert!(read_sidecar(&dir.path().join("absent.json")).is_err());
    }
}
