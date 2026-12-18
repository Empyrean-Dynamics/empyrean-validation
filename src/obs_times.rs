//! The observation times a tool is handed, prepared by the harness with the engine.
//!
//! An ADES file carries each observation's `obsTime` as an ISO UTC string. Tools want it as a
//! UTC MJD and a TDB MJD (GRSS), or as a Julian date in their own scale. The runner converts
//! none of it: [`scan_psv_dir`] reads every `obsTime` of the fixture files and
//! [`prepare`] converts each distinct string once, with the engine
//! ([`crate::adapter::Engine`]), into the sidecar a runner reads and refuses by name when a
//! time is not in it.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::adapter::Engine;

/// One observation instant in the scales a tool takes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreparedTime {
    pub mjd_utc: f64,
    pub mjd_tdb: f64,
}

/// The `obsTime` strings of an ADES PSV text, normalized (a trailing `Z` removed), in every
/// table of the file: a table starts at a header row naming `obsTime`.
pub fn obs_times_of(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut col: Option<usize> = None;
    for line in text.lines() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split('|').map(str::trim).collect();
        if let Some(i) = fields.iter().position(|f| *f == "obsTime") {
            col = Some(i);
            continue;
        }
        if let Some(i) = col
            && let Some(f) = fields.get(i)
            && !f.is_empty()
        {
            out.push(f.trim_end_matches('Z').to_string());
        }
    }
    out
}

/// Every distinct `obsTime` of the `*.psv` files in each directory.
pub fn scan_psv_dirs(dirs: &[&Path]) -> Result<Vec<String>, String> {
    let mut set = std::collections::BTreeSet::new();
    for dir in dirs {
        let rd = std::fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))?;
        for e in rd {
            let p = e.map_err(|e| e.to_string())?.path();
            if p.extension().and_then(|x| x.to_str()) != Some("psv") {
                continue;
            }
            let text =
                std::fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
            set.extend(obs_times_of(&text));
        }
    }
    Ok(set.into_iter().collect())
}

/// Each distinct instant in UTC and TDB, converted by the engine.
pub fn prepare(
    times: &[String],
    engine: &dyn Engine,
) -> Result<BTreeMap<String, PreparedTime>, String> {
    let mut out = BTreeMap::new();
    for s in times {
        let mjd_utc =
            crate::windows::iso_to_mjd_utc(s).map_err(|e| format!("obsTime {s:?}: {e}"))?;
        let mjd_tdb = engine
            .mjd_tdb_of_utc(mjd_utc)
            .map_err(|e| format!("obsTime {s:?}: {e}"))?;
        out.insert(s.clone(), PreparedTime { mjd_utc, mjd_tdb });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PSV: &str = "# version=2017\n\
        permID |provID|trkSub|mode|stn |obsTime\n\
        433    |      |t1    |CCD |F51 |2020-01-01T00:00:00.00Z\n\
        433    |      |t1    |CCD |F51 |2020-01-02T12:30:00.5Z\n\
        permID |provID|mode|trx|rcv|obsTime\n\
        433    |      |RAD |A |A |2021-03-04T05:06:07Z\n";

    #[test]
    fn every_table_of_a_psv_is_read_and_the_z_is_normalized() {
        assert_eq!(
            obs_times_of(PSV),
            [
                "2020-01-01T00:00:00.00",
                "2020-01-02T12:30:00.5",
                "2021-03-04T05:06:07"
            ]
        );
    }

    #[test]
    fn without_an_engine_a_conversion_is_an_error_naming_the_time() {
        let e = prepare(
            &["2020-01-01T00:00:00".to_string()],
            &crate::adapter::NoEngine,
        )
        .unwrap_err();
        assert!(e.contains("2020-01-01T00:00:00"), "{e}");
    }
}
