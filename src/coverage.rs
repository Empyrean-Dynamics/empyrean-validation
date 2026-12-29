//! How often empyrean's predictions land outside the ellipse it states.
//!
//! The walk-forward family predicts each later observation from an orbit fitted to the earlier
//! ones and states a covariance with it. `d2_combined` is the squared distance of the observed
//! position from the prediction, in the metric of the stated covariance and the observation's
//! own noise together. Where the statement is right, \\( d^2 \\) follows a chi-square law with two
//! degrees of freedom, and the share of predictions beyond \\( k \\sigma \\) is
//! \\( e^{-k^2/2} \\): 61% outside 1 sigma, 14% outside 2 sigma, 1.1% outside 3 sigma.
//!
//! [`coverage`] reads scored walk files (`*.scored.jsonl`) and writes the numbers the summary's
//! third card draws: per group of objects, the share outside 1, 2 and 3 sigma, the expected
//! share, and a 95% interval from resampling the objects (the predictions of one object are not
//! independent, so the object is the unit). A prediction counts only where
//!
//! - it is not in the sample of the fit that made it,
//! - it carries none of the flags `same_night_continuation`, `d2_invalid_large_separation` and
//!   `behind_tangent_plane`,
//! - the predicted covariance is at least the observation noise: `pred_obs_trace_ratio >= 1`
//!   (below that the test measures the noise, not the statement), and
//! - it belongs to the one configuration arm the report shows.
//!
//! The engine version is read from the aggregate beside each scored file
//! (`<stem>.agg.json`, `engine_versions`) and recorded; files from different versions are
//! refused, never pooled.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::fit_score::{SplitMix64, fnv1a};

/// Version of the `coverage.json` layout.
pub const SCHEMA_VERSION: u32 = 2;
/// The configuration arm the report shows: debiased, adaptive rejection, first-order covariance.
pub const ARM: &str = "efcc.adap.vfc.n";
/// Resamples of the objects behind each interval.
pub const DRAWS: usize = 4000;
/// The probability of the interval.
pub const INTERVAL: f64 = 0.95;
/// The levels, in sigma: a prediction is outside \\( k \\) sigma where \\( d^2 > k^2 \\).
pub const SIGMAS: [u32; 3] = [1, 2, 3];
/// The flags that take a row out.
pub const EXCLUDED_FLAGS: [&str; 3] = [
    "same_night_continuation",
    "d2_invalid_large_separation",
    "behind_tangent_plane",
];
/// Predicted covariance over observation noise, at least.
pub const MIN_TRACE_RATIO: f64 = 1.0;
/// The groups, in the order the card shows them, and the walk classes each holds.
pub const GROUPS: [(&str, &[&str]); 3] = [
    ("asteroids", &["NEA", "MainBelt", "Outer", "Trojan"]),
    ("comets", &["Comet"]),
    ("interstellar", &["ISO"]),
];

/// One scored row, the fields the rule reads.
#[derive(Debug, Deserialize)]
struct Row {
    object: String,
    class: String,
    config_arm: String,
    #[serde(default)]
    in_sample: bool,
    #[serde(default)]
    flags: Option<Vec<String>>,
    #[serde(default)]
    d2_combined: Option<f64>,
    #[serde(default)]
    pred_obs_trace_ratio: Option<f64>,
}

/// One level of one group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Level {
    pub sigma: u32,
    /// The squared distance beyond which a prediction is outside.
    pub d2_over: f64,
    /// The share of predictions outside.
    pub observed: f64,
    /// The 95% interval of the share, from resampling the objects.
    pub lo: f64,
    pub hi: f64,
    /// The share a right statement gives, \\( e^{-d^2/2} \\).
    pub expected: f64,
}

/// One group of objects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Group {
    pub group: String,
    pub objects: usize,
    pub predictions: usize,
    pub levels: Vec<Level>,
}

/// One object: its predictions and the share of them outside each level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectRow {
    pub object: String,
    pub group: String,
    pub predictions: usize,
    /// The share outside 1, 2 and 3 sigma, in that order.
    pub outside: [f64; 3],
}

/// The file `coverage` writes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Coverage {
    pub schema_version: u32,
    /// The engine that made the predictions, as its own version block.
    pub engine_version: String,
    pub arm: String,
    pub draws: usize,
    pub interval: f64,
    pub min_trace_ratio: f64,
    pub groups: Vec<Group>,
    /// Every object that has a prediction counted, by group and name.
    pub objects: Vec<ObjectRow>,
}

/// What the rule kept and dropped, for the command's one-line summary.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Counts {
    pub read: usize,
    pub other_arm: usize,
    pub in_sample: usize,
    pub flagged: usize,
    pub no_d2: usize,
    pub below_noise: usize,
    pub kept: usize,
}

/// The group of a walk class, or an error naming the class.
fn group_of(class: &str) -> Result<usize, String> {
    GROUPS
        .iter()
        .position(|(_, classes)| classes.contains(&class))
        .ok_or_else(|| format!("the walk class {class:?} is in no group of the coverage card"))
}

/// Whether a row counts, and if not, which rule dropped it.
fn keep(r: &Row, arm: &str, c: &mut Counts) -> bool {
    c.read += 1;
    if r.config_arm != arm {
        c.other_arm += 1;
        return false;
    }
    if r.in_sample {
        c.in_sample += 1;
        return false;
    }
    if r.flags
        .iter()
        .flatten()
        .any(|f| EXCLUDED_FLAGS.contains(&f.as_str()))
    {
        c.flagged += 1;
        return false;
    }
    if !r.d2_combined.is_some_and(f64::is_finite) {
        c.no_d2 += 1;
        return false;
    }
    if !r.pred_obs_trace_ratio.is_some_and(|t| t >= MIN_TRACE_RATIO) {
        c.below_noise += 1;
        return false;
    }
    c.kept += 1;
    true
}

/// Predictions and predictions outside each level, per object.
#[derive(Debug, Default, Clone)]
struct Tally {
    n: usize,
    outside: [usize; 3],
}

fn level_d2(sigma: u32) -> f64 {
    f64::from(sigma * sigma)
}

/// A percentile of sorted draws by linear interpolation.
fn percentile(sorted: &[f64], q: f64) -> f64 {
    let x = q * (sorted.len() - 1) as f64;
    let (lo, hi) = (x.floor() as usize, x.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (x - lo as f64)
}

/// The group's levels from its objects' tallies: observed shares over all predictions, and the
/// interval from resampling the objects with replacement `draws` times. The seed is a hash of
/// the group's name, so a group's interval does not depend on the others.
fn levels(group: &str, per_object: &[&Tally], draws: usize) -> Vec<Level> {
    let total: usize = per_object.iter().map(|t| t.n).sum();
    let mut rng = SplitMix64(fnv1a(&["coverage", group]));
    let m = per_object.len();
    let mut shares: [Vec<f64>; 3] = [vec![], vec![], vec![]];
    for _ in 0..draws {
        let (mut n, mut out) = (0usize, [0usize; 3]);
        for _ in 0..m {
            let t = per_object[(rng.next() % m as u64) as usize];
            n += t.n;
            for (o, v) in out.iter_mut().zip(t.outside) {
                *o += v;
            }
        }
        for (s, o) in shares.iter_mut().zip(out) {
            s.push(if n == 0 { 0.0 } else { o as f64 / n as f64 });
        }
    }
    SIGMAS
        .iter()
        .enumerate()
        .map(|(i, &sigma)| {
            let observed =
                per_object.iter().map(|t| t.outside[i]).sum::<usize>() as f64 / total as f64;
            let s = &mut shares[i];
            s.sort_by(f64::total_cmp);
            let tail = (1.0 - INTERVAL) / 2.0;
            Level {
                sigma,
                d2_over: level_d2(sigma),
                observed,
                lo: percentile(s, tail),
                hi: percentile(s, 1.0 - tail),
                expected: (-level_d2(sigma) / 2.0).exp(),
            }
        })
        .collect()
}

/// The numbers of the card from the scored rows (one string of JSON lines per file) and the
/// engine version of the run that made them.
pub fn coverage_of(
    scored: &[&str],
    engine_version: &str,
    arm: &str,
    draws: usize,
) -> Result<(Coverage, Counts), String> {
    let mut counts = Counts::default();
    let mut tallies: Vec<BTreeMap<String, Tally>> = vec![BTreeMap::new(); GROUPS.len()];
    for text in scored {
        for (i, line) in text
            .lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty())
        {
            let row: Row = serde_json::from_str(line)
                .map_err(|e| format!("scored row {} is not a walk row: {e}", i + 1))?;
            if !keep(&row, arm, &mut counts) {
                continue;
            }
            let g = group_of(&row.class)?;
            let d2 = row.d2_combined.unwrap_or(f64::NAN);
            let t = tallies[g].entry(row.object).or_default();
            t.n += 1;
            for (o, &sigma) in t.outside.iter_mut().zip(&SIGMAS) {
                *o += usize::from(d2 > level_d2(sigma));
            }
        }
    }
    let mut groups = Vec::new();
    let mut objects = Vec::new();
    for ((name, _), tally) in GROUPS.iter().zip(&tallies) {
        if tally.is_empty() {
            continue;
        }
        for (object, t) in tally {
            objects.push(ObjectRow {
                object: object.clone(),
                group: (*name).to_string(),
                predictions: t.n,
                outside: t.outside.map(|o| o as f64 / t.n as f64),
            });
        }
        let per_object: Vec<&Tally> = tally.values().collect();
        groups.push(Group {
            group: (*name).to_string(),
            objects: per_object.len(),
            predictions: per_object.iter().map(|t| t.n).sum(),
            levels: levels(name, &per_object, draws),
        });
    }
    if groups.is_empty() {
        return Err(format!(
            "no scored prediction of the arm {arm} passes the rules ({} rows read)",
            counts.read
        ));
    }
    Ok((
        Coverage {
            schema_version: SCHEMA_VERSION,
            engine_version: engine_version.to_string(),
            arm: arm.to_string(),
            draws,
            interval: INTERVAL,
            min_trace_ratio: MIN_TRACE_RATIO,
            groups,
            objects,
        },
        counts,
    ))
}

/// The aggregate beside a scored file: `real.g0.scored.jsonl` is described by `real.g0.agg.json`.
pub fn aggregate_path(scored: &Path) -> Result<PathBuf, String> {
    let name = scored
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_suffix(".scored.jsonl"))
        .ok_or_else(|| format!("{} is not a *.scored.jsonl file", scored.display()))?;
    Ok(scored.with_file_name(format!("{name}.agg.json")))
}

/// The engine versions an aggregate names for the arm (its `engine_versions` entries, every
/// version string of every tool and arm that match).
pub fn engine_versions_of(aggregate: &str, arm: &str) -> Result<BTreeSet<String>, String> {
    let v: serde_json::Value =
        serde_json::from_str(aggregate).map_err(|e| format!("not JSON: {e}"))?;
    let mut out = BTreeSet::new();
    for e in v["engine_versions"].as_array().into_iter().flatten() {
        if e["config_arm"].as_str() != Some(arm) {
            continue;
        }
        for s in e["versions"].as_array().into_iter().flatten() {
            if let Some(s) = s.as_str() {
                out.insert(s.to_string());
            }
        }
    }
    Ok(out)
}

/// The one engine version of a set of aggregates, or the refusal.
pub fn one_engine_version(found: &[(String, BTreeSet<String>)]) -> Result<String, String> {
    let mut all: BTreeSet<&String> = BTreeSet::new();
    for (file, versions) in found {
        if versions.is_empty() {
            return Err(format!(
                "{file} names no engine version for the arm, so the predictions' engine is not known"
            ));
        }
        all.extend(versions);
    }
    match all.len() {
        1 => Ok(all.into_iter().next().cloned().unwrap_or_default()),
        _ => Err(format!(
            "the scored files come from {} engine versions and are not pooled: {}",
            all.len(),
            all.iter()
                .map(|v| v.replace('\n', " / "))
                .collect::<Vec<_>>()
                .join(" | ")
        )),
    }
}

/// Read the scored files and their aggregates and make the card's input.
pub fn coverage(files: &[PathBuf], arm: &str) -> Result<(Coverage, Counts), String> {
    if files.is_empty() {
        return Err("no scored walk file given".to_string());
    }
    let mut texts = Vec::new();
    let mut found = Vec::new();
    for f in files {
        texts.push(std::fs::read_to_string(f).map_err(|e| format!("read {}: {e}", f.display()))?);
        let agg = aggregate_path(f)?;
        let raw = std::fs::read_to_string(&agg).map_err(|e| {
            format!(
                "read {} (the engine version of {}): {e}",
                agg.display(),
                f.display()
            )
        })?;
        found.push((
            agg.display().to_string(),
            engine_versions_of(&raw, arm).map_err(|e| format!("{}: {e}", agg.display()))?,
        ));
    }
    let version = one_engine_version(&found)?;
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    coverage_of(&refs, &version, arm, DRAWS)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One scored row as the walk writes it.
    fn row(object: &str, class: &str, d2: f64) -> String {
        format!(
            r#"{{"object":"{object}","class":"{class}","config_arm":"{ARM}","in_sample":false,"d2_combined":{d2},"pred_obs_trace_ratio":3.0}}"#
        )
    }

    fn run(rows: &[String]) -> Result<(Coverage, Counts), String> {
        coverage_of(&[&rows.join("\n")], "v1", ARM, 400)
    }

    #[test]
    fn the_share_outside_each_level_is_counted_over_the_kept_predictions() {
        // 0.5 is outside none; 2.0 is over 1 only; 5.0 is over 1 and 4; 10.0 is over all three.
        let rows: Vec<String> = [0.5, 2.0, 5.0, 10.0]
            .iter()
            .map(|&d| row("Eros", "NEA", d))
            .collect();
        let (c, n) = run(&rows).unwrap();
        let g = &c.groups[0];
        assert_eq!(
            (g.group.as_str(), g.objects, g.predictions),
            ("asteroids", 1, 4)
        );
        let obs: Vec<f64> = g.levels.iter().map(|l| l.observed).collect();
        assert_eq!(obs, vec![0.75, 0.5, 0.25]);
        assert_eq!(n.kept, 4);
    }

    /// Each object has its own row: its group, its predictions and its share outside each level.
    /// Mutation: drop the per-object rows from `coverage_of` and this fails.
    #[test]
    fn every_object_has_a_row_with_its_own_shares() {
        let mut rows: Vec<String> = [0.5, 2.0, 5.0, 10.0]
            .iter()
            .map(|&d| row("Eros", "NEA", d))
            .collect();
        rows.push(row("Encke", "Comet", 10.0));
        rows.push(row("Encke", "Comet", 10.0));
        let (c, _) = run(&rows).unwrap();
        assert_eq!(c.objects.len(), 2);
        let eros = c.objects.iter().find(|o| o.object == "Eros").unwrap();
        assert_eq!((eros.group.as_str(), eros.predictions), ("asteroids", 4));
        assert_eq!(eros.outside, [0.75, 0.5, 0.25]);
        let encke = c.objects.iter().find(|o| o.object == "Encke").unwrap();
        assert_eq!((encke.group.as_str(), encke.predictions), ("comets", 2));
        assert_eq!(encke.outside, [1.0, 1.0, 1.0]);
        // The rows add up to the groups'.
        let n: usize = c.objects.iter().map(|o| o.predictions).sum();
        assert_eq!(n, c.groups.iter().map(|g| g.predictions).sum::<usize>());
    }

    #[test]
    fn the_expected_share_is_the_chi_square_tail() {
        let (c, _) = run(&[row("Eros", "NEA", 1.0)]).unwrap();
        let e: Vec<f64> = c.groups[0].levels.iter().map(|l| l.expected).collect();
        assert!((e[0] - (-0.5f64).exp()).abs() < 1e-12);
        assert!((e[1] - (-2.0f64).exp()).abs() < 1e-12);
        assert!((e[2] - (-4.5f64).exp()).abs() < 1e-12);
        let d: Vec<f64> = c.groups[0].levels.iter().map(|l| l.d2_over).collect();
        assert_eq!(d, vec![1.0, 4.0, 9.0]);
    }

    #[test]
    fn a_row_in_the_sample_is_not_a_prediction() {
        let mut r = row("Eros", "NEA", 100.0);
        r = r.replace("\"in_sample\":false", "\"in_sample\":true");
        let (c, n) = run(&[r, row("Eros", "NEA", 0.1)]).unwrap();
        assert_eq!(c.groups[0].predictions, 1);
        assert_eq!(n.in_sample, 1);
    }

    #[test]
    fn each_excluded_flag_takes_a_row_out_and_another_flag_does_not() {
        for flag in EXCLUDED_FLAGS {
            let r = row("Eros", "NEA", 100.0).replace(
                "\"in_sample\":false",
                &format!("\"in_sample\":false,\"flags\":[\"{flag}\"]"),
            );
            let (c, n) = run(&[r, row("Eros", "NEA", 0.1)]).unwrap();
            assert_eq!(c.groups[0].predictions, 1, "{flag}");
            assert_eq!(n.flagged, 1, "{flag}");
        }
        let r = row("Eros", "NEA", 100.0).replace(
            "\"in_sample\":false",
            "\"in_sample\":false,\"flags\":[\"unk_catalog_no_debias\"]",
        );
        let (c, _) = run(&[r]).unwrap();
        assert_eq!(
            c.groups[0].predictions, 1,
            "a flag the rule does not name keeps the row"
        );
    }

    #[test]
    fn a_prediction_below_the_observation_noise_does_not_count() {
        let low = row("Eros", "NEA", 100.0).replace(
            "\"pred_obs_trace_ratio\":3.0",
            "\"pred_obs_trace_ratio\":0.99",
        );
        let edge = row("Eros", "NEA", 0.1).replace(
            "\"pred_obs_trace_ratio\":3.0",
            "\"pred_obs_trace_ratio\":1.0",
        );
        let (c, n) = run(&[low, edge]).unwrap();
        assert_eq!(c.groups[0].predictions, 1, "1.0 is kept, 0.99 is not");
        assert_eq!(n.below_noise, 1);
    }

    #[test]
    fn only_the_named_arm_counts() {
        let other = row("Eros", "NEA", 100.0).replace(ARM, "efcc.off.vfc.n");
        let (c, n) = run(&[other, row("Eros", "NEA", 0.1)]).unwrap();
        assert_eq!(c.groups[0].predictions, 1);
        assert_eq!(n.other_arm, 1);
    }

    #[test]
    fn comets_and_interstellar_objects_are_groups_of_their_own() {
        let rows = vec![
            row("Eros", "NEA", 0.1),
            row("Nysa", "MainBelt", 0.1),
            row("67P", "Comet", 0.1),
            row("2I/Borisov", "ISO", 0.1),
        ];
        let (c, _) = run(&rows).unwrap();
        let names: Vec<(&str, usize)> = c
            .groups
            .iter()
            .map(|g| (g.group.as_str(), g.objects))
            .collect();
        assert_eq!(
            names,
            vec![("asteroids", 2), ("comets", 1), ("interstellar", 1)]
        );
    }

    #[test]
    fn a_class_in_no_group_is_refused_by_name() {
        let e = run(&[row("X", "Kuiper", 0.1)]).unwrap_err();
        assert!(e.contains("Kuiper"), "{e}");
    }

    #[test]
    fn the_interval_resamples_objects_and_holds_the_observed_share_and_is_fixed() {
        // Eight objects, each with ten predictions, half of them outside 1 sigma in half the
        // objects: the share is 0.25 and the objects, not the predictions, are the unit.
        let mut rows = Vec::new();
        for i in 0..8 {
            for j in 0..10 {
                let d2 = if i % 2 == 0 && j < 5 { 2.0 } else { 0.1 };
                rows.push(row(&format!("o{i}"), "NEA", d2));
            }
        }
        let (a, _) = run(&rows).unwrap();
        let (b, _) = run(&rows).unwrap();
        assert_eq!(a, b, "a fixed seed gives the same file");
        let l = &a.groups[0].levels[0];
        assert!((l.observed - 0.25).abs() < 1e-12);
        assert!(l.lo < 0.25 && 0.25 < l.hi, "{l:?}");
        // Resampling 8 objects of which 4 are all-or-half: the spread is wide, far beyond what
        // 80 independent predictions would give (about 0.05 either side).
        assert!(l.hi - l.lo > 0.15, "{l:?}");
        // An object's predictions all inside: the interval collapses at zero.
        let (z, _) = run(&[row("a", "NEA", 0.1), row("b", "NEA", 0.1)]).unwrap();
        assert_eq!(
            (z.groups[0].levels[0].lo, z.groups[0].levels[0].hi),
            (0.0, 0.0)
        );
    }

    #[test]
    fn a_group_interval_does_not_depend_on_the_other_groups() {
        let rows_a = vec![
            row("a", "NEA", 2.0),
            row("b", "NEA", 0.1),
            row("c", "NEA", 5.0),
        ];
        let mut rows_b = rows_a.clone();
        rows_b.push(row("67P", "Comet", 3.0));
        let (x, _) = run(&rows_a).unwrap();
        let (y, _) = run(&rows_b).unwrap();
        assert_eq!(x.groups[0], y.groups[0]);
    }

    #[test]
    fn the_engine_version_is_read_from_the_aggregate_and_versions_are_not_mixed() {
        let agg = |v: &str| {
            format!(
                r#"{{"engine_versions":[{{"tool":"rust","config_arm":"{ARM}","versions":["{v}"]}},{{"tool":"rust","config_arm":"other","versions":["zzz"]}}]}}"#
            )
        };
        let a = engine_versions_of(&agg("core 1"), ARM).unwrap();
        assert_eq!(a.iter().collect::<Vec<_>>(), vec!["core 1"]);
        let ok = one_engine_version(&[("a".into(), a.clone()), ("b".into(), a.clone())]).unwrap();
        assert_eq!(ok, "core 1");
        let b = engine_versions_of(&agg("core 2"), ARM).unwrap();
        let e = one_engine_version(&[("a".into(), a.clone()), ("b".into(), b)]).unwrap_err();
        assert!(e.contains("core 1") && e.contains("core 2"), "{e}");
        let none = engine_versions_of(r#"{"engine_versions":[]}"#, ARM).unwrap();
        let e = one_engine_version(&[("a.agg.json".into(), none)]).unwrap_err();
        assert!(e.contains("a.agg.json"), "{e}");
    }

    #[test]
    fn the_aggregate_sits_beside_the_scored_file() {
        let p = aggregate_path(Path::new("/x/real.g3.scored.jsonl")).unwrap();
        assert_eq!(p, PathBuf::from("/x/real.g3.agg.json"));
        assert!(aggregate_path(Path::new("/x/real.g3.jsonl")).is_err());
    }
}
