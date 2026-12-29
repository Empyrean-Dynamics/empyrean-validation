//! Every tool's fitted orbit against JPL's solution, at one common epoch.
//!
//! # The two sides
//!
//! **JPL.** The solution SBDB publishes in its covariance block: the state, the
//! covariance and the non-gravitational terms at the covariance's *own* epoch,
//! read through [`crate::seed`] from the pinned inputs snapshot. It is never read
//! through the engine's `query_sbdb`, which pairs the matrix with the orbit
//! epoch's elements (bead empyrean-enfvd).
//!
//! **The tool.** Its own fitted state at its own fit epoch, converted to one
//! convention by [`ToolFit`]: Cartesian, au and au/day, with the frame, origin
//! and time scale each tool uses named and tested.
//!
//! # The comparison
//!
//! One common epoch per object: JPL's covariance epoch, the same for every tool, at
//! which JPL's solution is read as it stands. Each tool's fitted state, and its
//! covariance where it has one, are carried there from the tool's own fit epoch by
//! the engine's first-order propagation, under the non-gravitational model the tool
//! fitted with ([`NonGrav`]): gravity only for empyrean's plain fit, find_orb and
//! adam-core; the A1 to A3 and the g(r) law GRSS and kete ended their own fits with, as
//! their runners record them (DT is modelled by neither, so it is carried as none);
//! OrbFit's fitted A2 with A1 at zero; layup's adopted A-terms; each of the last two
//! under an inverse-square law. The headline is the distance between the two positions in km.
//! Behind it are \\( \\sigma_\\text{JPL} = \\sqrt{d^2/6} \\) with
//! \\( d^2 = \\Delta^\\top \\Sigma_\\text{JPL}^{-1} \\Delta \\) from the kernel in
//! [`crate::orbit_compare`], and, where the tool supplies a covariance, the combined
//! metric. A position-only check (kete, 0.11.0 data) cannot be carried: it is
//! compared with JPL propagated to the plan epoch the position is at, with
//! \\( k = 3 \\), and is labelled so.

use crate::schema::ValidationResult;

/// Offset between a Julian date and a modified Julian date.
const JD_MINUS_MJD: f64 = 2_400_000.5;

/// The frame a tool writes its state or covariance in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitFrame {
    /// ICRF (equatorial J2000).
    Icrf,
    /// Ecliptic J2000.
    Ecliptic,
}

/// The origin a tool writes its state about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitOrigin {
    /// The solar system barycentre.
    Ssb,
    /// The Sun.
    Sun,
}

/// The non-gravitational model a tool's fit was made under, and so the one its
/// fitted state is carried to the common epoch under.
#[derive(Debug, Clone, PartialEq)]
pub enum NonGrav {
    /// No non-gravitational terms: find_orb, adam-core, empyrean's plain fit of an
    /// object it solved state-only for, and OrbFit or layup on a gravity-only fit.
    GravityOnly,
    /// The A1 to A3 a fit SOLVED for and the row records (empyrean's plain fit, and the
    /// fits of GRSS and kete, whose runners write the model their fit ended with: the
    /// fitted value of a term the fit estimated, 0.0 for one it held), carried under
    /// exactly the g(r) constants `(alpha, r0, m, n, k)` and the DT the fit was made
    /// under, as the row records them (all-zero constants are the engine's inverse-square
    /// law), never the plan's. `dt` is none for GRSS and kete, which model no delay.
    Fitted {
        a: [f64; 3],
        g: [f64; 5],
        dt: Option<f64>,
    },
    /// OrbFit's fitted Yarkovsky A2 in au/day squared, with A1 held at zero and the
    /// inverse-square law of OrbFit's model.
    OrbfitA2(f64),
    /// layup's adopted A1 to A3 in au/day squared (an absent term is one layup did
    /// not adopt), with the inverse-square law.
    LayupAdopted([f64; 3]),
}

impl NonGrav {
    /// The one-line treatment shown on the card.
    pub fn treatment(&self) -> &'static str {
        match self {
            NonGrav::GravityOnly => "gravity only",
            NonGrav::Fitted { .. } => "fitted A-terms",
            NonGrav::OrbfitA2(_) => "fits A2",
            NonGrav::LayupAdopted(_) => "adopted A-terms",
        }
    }

    /// Whether the fit carries fitted terms whose correlation with the state the
    /// state-block covariance does not hold.
    pub fn has_fitted_terms(&self) -> bool {
        matches!(
            self,
            NonGrav::Fitted { .. } | NonGrav::OrbfitA2(_) | NonGrav::LayupAdopted(_)
        )
    }
}

/// The reason a converged GRSS or kete fit that did not record its non-gravitational model is
/// refused with: what the fit ended with is never inferred, and never defaulted.
fn model_not_recorded(tool: &str) -> String {
    format!(
        "the fit's non-grav terms are not recorded: {tool}'s runner wrote no model for this fit"
    )
}

/// The non-gravitational model GRSS's or kete's fit ended with, from the keys its runner wrote:
/// gravity-only when the runner says the fit was told no A term, otherwise the A1 to A3
/// (au/day squared) and the g(r) constants of the model, carried with no DT because neither tool
/// models it. Keys that are absent (data from before the runner wrote them) are never read as
/// gravity-only: the fit is refused by name, as is a record that contradicts itself or says the
/// tool modelled DT.
fn recorded_model(
    tool: &str,
    gravity_only: Option<bool>,
    a: Option<[f64; 3]>,
    g: Option<[f64; 5]>,
    dt_modelled: Option<bool>,
) -> Result<NonGrav, String> {
    if dt_modelled == Some(true) {
        return Err(format!(
            "{tool}'s runner says the fit modelled DT, which this comparison does not carry"
        ));
    }
    match (gravity_only, a, g, dt_modelled) {
        (Some(true), None, None, Some(false)) => Ok(NonGrav::GravityOnly),
        (Some(true), ..) => Err(format!(
            "{tool}'s runner records a gravity-only fit beside A terms or g(r) constants: not understood"
        )),
        (Some(false), Some(a), Some(g), Some(false)) => {
            if a.iter().chain(g.iter()).any(|v| !v.is_finite()) {
                Err(format!("{tool}'s recorded non-grav model is not finite"))
            } else {
                Ok(NonGrav::Fitted { a, g, dt: None })
            }
        }
        _ => Err(model_not_recorded(tool)),
    }
}

/// How a GRSS failure is named, from the runner's `grss_error_kind` and its `grss_error`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrssFailure {
    /// The named reason, beginning with its category.
    pub reason: String,
    /// The category the card groups by: the reason up to what varies from object to object.
    pub category: String,
    /// Whether the fit ran. A fit that was never started (no start, no input) is not attempted.
    pub attempted: bool,
}

/// `s`'s first line shortened to at most `max` characters at a word boundary, ending with `…`
/// when it was shortened: a category or a hover never ends mid-word. A single word longer than
/// `max` is kept whole.
pub fn shorten_at_word(s: &str, max: usize) -> String {
    let line = s.lines().next().unwrap_or("").trim();
    if line.chars().count() <= max {
        return line.to_string();
    }
    let kept: String = line.chars().take(max.saturating_sub(1)).collect();
    // A cut that lands on a space is already between words.
    let at_boundary = line
        .chars()
        .nth(kept.chars().count())
        .is_some_and(char::is_whitespace);
    let cut = if at_boundary {
        kept.as_str()
    } else {
        match kept.rfind(char::is_whitespace) {
            Some(i) => &kept[..i],
            // One long word: keep it whole.
            None => {
                let first = line.split_whitespace().next().unwrap_or(line);
                if first == line {
                    return line.to_string();
                }
                first
            }
        }
    };
    format!("{}\u{2026}", cut.trim_end())
}

/// The category kete's failure is grouped under on the orbit-determination card: its exception,
/// message kept (`fit failed: ValueError: The observations do not constrain the fit
/// parameters ...`), never cut mid-word.
pub fn kete_failure_category(error: &str) -> String {
    shorten_at_word(
        &format!("fit failed: {}", error.lines().next().unwrap_or("").trim()),
        90,
    )
}

/// Name a GRSS failure by its kind. Each kind has its own category (`no start`,
/// `crashed: ...`, `timed out: ...`, `fit failed: <ExceptionType>: ...`, `did not converge`). An
/// error with no kind (data from before the runner wrote it), or one the harness does not know,
/// shows its own first line under that line, and is never relabelled `did not converge`.
pub fn grss_failure(kind: Option<&str>, error: &str) -> GrssFailure {
    let line = error.lines().next().unwrap_or("").trim().to_string();
    let take = |s: &str, n: usize| shorten_at_word(s, n);
    // What a category keeps of a message: up to the first comma or bracket.
    let head = |s: &str| take(s[..s.find([',', '(']).unwrap_or(s.len())].trim(), 70);
    match kind {
        Some("no_start") => GrssFailure {
            reason: format!(
                "no start: {}",
                line.strip_prefix("no start: ").unwrap_or(&line)
            ),
            category: "no start".to_string(),
            attempted: false,
        },
        Some("no_input") => GrssFailure {
            reason: format!("no input: {line}"),
            category: "no input".to_string(),
            attempted: false,
        },
        Some("crashed") => {
            let rest = line.strip_prefix("GRSS crashed: ").unwrap_or(&line);
            GrssFailure {
                reason: format!("crashed: {rest}"),
                category: format!("crashed: {}", head(rest)),
                attempted: true,
            }
        }
        Some("timeout") => {
            let rest = line.strip_prefix("GRSS timed out: ").unwrap_or(&line);
            GrssFailure {
                reason: format!("timed out: {rest}"),
                category: format!("timed out: {}", head(rest)),
                attempted: true,
            }
        }
        Some("exception") => GrssFailure {
            reason: format!("fit failed: {line}"),
            category: take(&format!("fit failed: {line}"), 90),
            attempted: true,
        },
        Some("not_converged") => GrssFailure {
            reason: format!("did not converge: {line}"),
            category: "did not converge".to_string(),
            attempted: true,
        },
        _ => GrssFailure {
            reason: line.clone(),
            category: take(&line, 70),
            attempted: true,
        },
    }
}

/// OrbFit writes its fitted non-gravitational parameters in units of 1e-10 au per
/// day squared. Verified against JPL's own Yarkovsky A2 of the objects OrbFit fit
/// with it: Apophis (-3.01e-4 here, -2.90e-14 au/d^2 at JPL), Phaethon (-5.29e-5
/// against -6.31e-15) and Toutatis (-1.41e-4 against -7.65e-15). Not checked against
/// OrbFit's own documentation, which is not at hand.
pub const ORBFIT_NONGRAV_UNIT_AU_PER_D2: f64 = 1.0e-10;

/// One tool's fitted orbit in the one convention: Cartesian, au and au/day,
/// at an epoch in MJD TDB.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolFit {
    /// The tool's id (`empyrean`, `findorb`, `orbfit`, `grss`, `adam-core-rust`,
    /// `layup`, `kete`).
    pub tool: &'static str,
    /// The fit epoch, MJD TDB (a TT epoch is converted by the engine, see `tool_fit`).
    pub epoch_mjd_tdb: f64,
    /// `[x, y, z, vx, vy, vz]`; for a position-only fit the velocity is zero and
    /// unused.
    pub state: [f64; 6],
    /// The frame of `state`.
    pub frame: FitFrame,
    /// The origin of `state`.
    pub origin: FitOrigin,
    /// The tool's 6 by 6 covariance, where it supplied a usable one.
    pub cov: Option<[[f64; 6]; 6]>,
    /// The frame of `cov` (OrbFit writes its state in ICRF and its covariance in
    /// the ecliptic).
    pub cov_frame: FitFrame,
    /// Position only (`k = 3`).
    pub position_only: bool,
    /// The non-gravitational model the fit was made under.
    pub nongrav: NonGrav,
    /// What the score could not use, in words.
    pub note: Option<String>,
}

/// What a tool's row gives for an object.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// An accepted fit, ready to be carried.
    Fit(Box<ToolFit>),
    /// The tool wrote no fit for the object (it was not run or produced nothing);
    /// the tool's own reason is on its row.
    Absent,
    /// The tool wrote a fit that is not compared, for a reason named here: it did
    /// not converge, or its model or layout is not one this comparison can carry.
    Refused(String),
}

fn six(v: &Option<[f64; 6]>) -> Option<[f64; 6]> {
    v.filter(|a| a.iter().all(|x| x.is_finite()))
}

fn join(pos: Option<[f64; 3]>, vel: Option<[f64; 3]>) -> Option<[f64; 6]> {
    let (p, v) = (pos?, vel?);
    six(&Some([p[0], p[1], p[2], v[0], v[1], v[2]]))
}

/// Whether a covariance is a usable second moment: finite, symmetric (to a relative
/// 1e-6 of the geometric mean of the two variances), with a positive diagonal and
/// positive definite (a Cholesky factor exists). The reason a matrix is refused is
/// returned, so it is named on the row.
#[allow(clippy::needless_range_loop)]
pub fn usable(cov: &[[f64; 6]; 6]) -> Result<(), String> {
    for i in 0..6 {
        if !cov[i].iter().all(|x| x.is_finite()) {
            return Err("it has a non-finite entry".to_string());
        }
        if cov[i][i] <= 0.0 {
            return Err(format!("variance {i} is not positive"));
        }
    }
    for i in 0..6 {
        for j in 0..i {
            let scale = (cov[i][i] * cov[j][j]).sqrt();
            if (cov[i][j] - cov[j][i]).abs() > 1e-6 * scale {
                return Err(format!("it is not symmetric at ({i}, {j})"));
            }
        }
    }
    if hyperjet::linalg::mat_cholesky(cov).is_none() {
        return Err("it is not positive definite".to_string());
    }
    Ok(())
}

/// A covariance as [`usable`] allows, or `None` with the reason to carry on the row.
fn checked_cov(cov: Option<[[f64; 6]; 6]>) -> (Option<[[f64; 6]; 6]>, Option<String>) {
    match cov {
        None => (None, None),
        Some(c) => match usable(&c) {
            Ok(()) => (Some(c), None),
            Err(why) => (None, Some(format!("covariance not used: {why}"))),
        },
    }
}

fn join_notes(notes: impl IntoIterator<Item = Option<String>>) -> Option<String> {
    let v: Vec<String> = notes.into_iter().flatten().collect();
    (!v.is_empty()).then(|| v.join("; "))
}

/// A tool's fitted orbit, read off the reference channel's plain
/// orbit-determination row of an object where the merge folded it.
///
/// Only a converged, accepted fit is compared; a fit that did not converge is
/// [`Outcome::Refused`] by name, whichever tool wrote it.
///
/// Conventions, each tested on a known case (see the tests):
/// - `findorb`: `findorb_state_vector`, heliocentric ecliptic J2000, au and
///   au/day, at `findorb_epoch_jd_tt` (JD TT, the covariance epoch). A row with a
///   state is a fit find_orb accepted (a failure writes `fo_error` and no state).
/// - `orbfit`: `orbfit_orbit_pos_au` / `_vel_au_d`, heliocentric, in the frame
///   `orbfit_covariance_frame` names (`ecliptic_j2000` as OrbFit writes it; `icrf` from the
///   0.11.0 runner), at `orbfit_epoch_mjd_tt` when `orbfit_epoch_scale` is `TT`, at
///   `orbfit_epoch_mjd_tdb` when it is `TDB`, and, with no label, at `orbfit_epoch_mjd_tdb`
///   which is then MJD TT; a 0.11.0 row with no frame label has the state in ICRF and the
///   covariance ecliptic. A
///   0.11.0 fit with non-gravitational terms carries a corrupt (cut) covariance,
///   which is not used. The `NGR` record is `[first, A2]` with the first value 0.0
///   on every row of the data; any other layout, or a non-zero first value, is
///   refused by name rather than read as gravity only.
/// - `grss`: `grss_pos_au` / `_vel_au_d`, SSB ICRF, at `grss_epoch_mjd_tdb` (TDB),
///   converged by `grss_converged`; a row carrying `grss_error` is the last iterate
///   of a fit that did not converge.
/// - `adam-core-rust`: `adam_core_rust_state_bcart_eq`, SSB equatorial (ICRF), at
///   `adam_core_rust_epoch_mjd_tdb` (TDB), with `adam_core_rust_cov`, converged by
///   `adam_core_rust_converged`.
/// - `layup`: `layup_state_bcart_eq` and `layup_cov_bcart_eq` (orbitfit's `BCART_EQ`
///   state and its row-major 6 by 6 covariance), SSB equatorial, at
///   `layup_epoch_mjd_tdb`, accepted when the flag is one of
///   [`crate::schema::LAYUP_WHOLE_ARC_FIT_FLAGS`].
/// - `kete`: `kete_od_fit_pos_au` / `_vel_au_d` at `kete_od_fit_epoch_mjd_tdb`, in the
///   frame and about the origin `kete_od_fit_frame` / `kete_od_fit_origin` name, when
///   the current runner wrote them, otherwise (0.11.0 data) `kete_pos_au` at the
///   row's `t_mjd_tdb`, position only; converged by `kete_od_converged`.
pub fn tool_fit(tool: &str, r: &ValidationResult, engine: &dyn crate::adapter::Engine) -> Outcome {
    // TT epochs (find_orb, OrbFit) are moved to TDB by the engine; an engine failure refuses the fit.
    let tt_to_tdb = |mjd_tt: f64| engine.mjd_tdb_of_tt(mjd_tt);
    let fit = |f: ToolFit| Outcome::Fit(Box::new(f));
    match tool {
        "findorb" => {
            // find_orb's own error, or its placeholder orbit under the coverage floor, is
            // not a fit: the one rule the report's cells and counts read.
            if let Some(why) = r.findorb_no_fit_reason() {
                return Outcome::Refused(why);
            }
            let Some(state) = six(&r.findorb_state_vector) else {
                return Outcome::Absent;
            };
            let Some(jd) = r.findorb_epoch_jd_tt else {
                return Outcome::Absent;
            };
            let (cov, why) = checked_cov(r.findorb_covariance_6x6);
            let epoch_mjd_tdb = match tt_to_tdb(jd - JD_MINUS_MJD) {
                Ok(e) => e,
                Err(why) => return Outcome::Refused(format!("find_orb's TT epoch: {why}")),
            };
            fit(ToolFit {
                tool: "findorb",
                epoch_mjd_tdb,
                state,
                frame: FitFrame::Ecliptic,
                origin: FitOrigin::Sun,
                cov,
                cov_frame: FitFrame::Ecliptic,
                position_only: false,
                nongrav: NonGrav::GravityOnly,
                note: join_notes([why]),
            })
        }
        "orbfit" => {
            let Some(state) = join(r.orbfit_orbit_pos_au, r.orbfit_orbit_vel_au_d) else {
                return Outcome::Absent;
            };
            // The scale OrbFit's epoch is labelled in. A row labelled `TT` carries the epoch
            // exactly as OrbFit wrote it (`orbfit_epoch_mjd_tt`) and the harness moves it to TDB;
            // `TDB` is the 0.11.0 runner's own conversion (`orbfit_epoch_mjd_tdb`); no label is a
            // row before the label existed, whose `orbfit_epoch_mjd_tdb` is TT.
            let (epoch_tdb, modern) = match r.orbfit_epoch_scale.as_deref() {
                Some("TT") => match r.orbfit_epoch_mjd_tt {
                    Some(tt) => match tt_to_tdb(tt) {
                        Ok(e) => (e, true),
                        Err(why) => return Outcome::Refused(format!("OrbFit's TT epoch: {why}")),
                    },
                    None => return Outcome::Absent,
                },
                Some("TDB") => match r.orbfit_epoch_mjd_tdb {
                    Some(e) => (e, true),
                    None => return Outcome::Absent,
                },
                None => match r.orbfit_epoch_mjd_tdb {
                    Some(e) => match tt_to_tdb(e) {
                        Ok(e) => (e, false),
                        Err(why) => return Outcome::Refused(format!("OrbFit's TT epoch: {why}")),
                    },
                    None => return Outcome::Absent,
                },
                Some(other) => {
                    return Outcome::Refused(format!("unknown OrbFit epoch time scale `{other}`"));
                }
            };
            // The frame OrbFit's state and covariance are written in, as the runner labels it:
            // `ecliptic_j2000` (as OrbFit writes both), `icrf` (the 0.11.0 runner rotated both),
            // none (a 0.11.0 row: the state rotated, the covariance ecliptic).
            let (frame, cov_frame) = match r.orbfit_covariance_frame.as_deref() {
                Some("ecliptic_j2000") => (FitFrame::Ecliptic, FitFrame::Ecliptic),
                Some("icrf") => (FitFrame::Icrf, FitFrame::Icrf),
                None => (FitFrame::Icrf, FitFrame::Ecliptic),
                Some(other) => {
                    return Outcome::Refused(format!("unknown OrbFit frame label `{other}`"));
                }
            };
            let nongrav = match orbfit_model(r) {
                Ok(m) => m,
                Err(why) => return Outcome::Refused(why),
            };
            let fitted = matches!(nongrav, NonGrav::OrbfitA2(_));
            // A legacy fit with non-gravitational terms carries a cut covariance.
            let legacy_corrupt = fitted && !modern;
            let (cov, why) = if legacy_corrupt {
                (
                    None,
                    Some("covariance not used: a 0.11.0 fit with non-gravitational terms carries a cut covariance".to_string()),
                )
            } else {
                checked_cov(r.orbfit_covariance_6x6)
            };
            fit(ToolFit {
                tool: "orbfit",
                epoch_mjd_tdb: epoch_tdb,
                state,
                frame,
                origin: FitOrigin::Sun,
                cov,
                cov_frame,
                position_only: false,
                note: join_notes([
                    why,
                    (fitted && cov.is_some()).then(|| STATE_BLOCK_NOTE.to_string()),
                    r.orbfit_od_start.as_ref().map(|s| s.describe()),
                ]),
                nongrav,
            })
        }
        "grss" => {
            let (Some(epoch), Some(state)) =
                (r.grss_epoch_mjd_tdb, join(r.grss_pos_au, r.grss_vel_au_d))
            else {
                return Outcome::Absent;
            };
            // The same rule the convergence grid reads: converged and no error.
            if let Some(e) = &r.grss_error {
                return Outcome::Refused(grss_failure(r.grss_error_kind.as_deref(), e).reason);
            }
            if !r.grss_is_a_fit() {
                return Outcome::Refused("did not converge".to_string());
            }
            let nongrav = match recorded_model(
                "GRSS",
                r.grss_od_nongrav_gravity_only,
                r.grss_od_nongrav_a,
                r.grss_od_nongrav_g,
                r.grss_od_nongrav_dt_modelled,
            ) {
                Ok(m) => m,
                Err(why) => return Outcome::Refused(why),
            };
            let (cov, why) = checked_cov(r.grss_cov);
            fit(ToolFit {
                tool: "grss",
                epoch_mjd_tdb: epoch,
                state,
                frame: FitFrame::Icrf,
                origin: FitOrigin::Ssb,
                cov,
                cov_frame: FitFrame::Icrf,
                position_only: false,
                note: join_notes([
                    r.grss_cov
                        .is_none()
                        .then(|| "GRSS wrote no covariance in this data".to_string()),
                    why,
                    // GRSS writes the 6x6 state block of a fit that may also have solved A
                    // terms (`a[:6, :6]` in the runner).
                    (nongrav.has_fitted_terms() && cov.is_some())
                        .then(|| STATE_BLOCK_NOTE.to_string()),
                    r.grss_od_start.as_ref().map(|s| s.describe()),
                ]),
                nongrav,
            })
        }
        "adam-core-rust" => {
            let (Some(epoch), Some(state)) = (
                r.adam_core_rust_epoch_mjd_tdb,
                six(&r.adam_core_rust_state_bcart_eq),
            ) else {
                return Outcome::Absent;
            };
            if r.adam_core_rust_converged != Some(true) {
                return Outcome::Refused("did not converge".to_string());
            }
            let (cov, why) = checked_cov(r.adam_core_rust_cov);
            fit(ToolFit {
                tool: "adam-core-rust",
                epoch_mjd_tdb: epoch,
                state,
                frame: FitFrame::Icrf,
                origin: FitOrigin::Ssb,
                cov,
                cov_frame: FitFrame::Icrf,
                position_only: false,
                nongrav: NonGrav::GravityOnly,
                note: join_notes([why]),
            })
        }
        "layup" => {
            // An error layup wrote is its reason for no fit, read before its state, as for
            // find_orb and kete; the same text the grid and the card show.
            if let Some(why) = r.layup_error_shown() {
                return Outcome::Refused(why);
            }
            let (Some(epoch), Some(state)) = (r.layup_epoch_mjd_tdb, six(&r.layup_state_bcart_eq))
            else {
                return Outcome::Absent;
            };
            // One rule: only a fit known to be converged and accepted is compared. A row
            // with neither layup's flag nor its `converged` says nothing, and counts
            // as did not converge.
            if r.layup_flag.is_none() && r.layup_converged != Some(true) {
                return Outcome::Refused(
                    "did not converge: layup's convergence status is not recorded".to_string(),
                );
            }
            if !r.layup_chi2_is_a_fit() {
                return Outcome::Refused(format!(
                    "not an accepted fit (flag {})",
                    r.layup_flag_name
                        .clone()
                        .or_else(|| r.layup_flag.map(|f| f.to_string()))
                        .unwrap_or_else(|| "unrecorded".to_string())
                ));
            }
            let nongrav = match layup_model(r) {
                Ok(m) => m,
                Err(why) => return Outcome::Refused(why),
            };
            let (cov, why) = checked_cov(r.layup_cov_bcart_eq);
            fit(ToolFit {
                tool: "layup",
                epoch_mjd_tdb: epoch,
                state,
                frame: FitFrame::Icrf,
                origin: FitOrigin::Ssb,
                cov,
                cov_frame: FitFrame::Icrf,
                position_only: false,
                note: join_notes([
                    r.layup_cov_bcart_eq
                        .is_none()
                        .then(|| "layup wrote no covariance in this data".to_string()),
                    why,
                    (nongrav.has_fitted_terms() && cov.is_some())
                        .then(|| STATE_BLOCK_NOTE.to_string()),
                ]),
                nongrav,
            })
        }
        "kete" => {
            // The same rule the convergence grid reads: an error beside a converged flag is
            // not a fit, and the error is the reason.
            if let Some(e) = &r.kete_od_error {
                return Outcome::Refused(e.clone());
            }
            let Some(_) = r.kete_od_converged else {
                return Outcome::Absent;
            };
            if !r.kete_is_a_fit() {
                return Outcome::Refused("did not converge".to_string());
            }
            // The model kete's fit ended with, as its runner wrote it: the A1 to A3 the fit
            // estimated (0.0 for a held term) and the g(r) constants, with no DT. A converged fit
            // with no model recorded is refused by name, never carried under a default.
            let nongrav = match recorded_model(
                "kete",
                r.kete_od_nongrav_gravity_only,
                r.kete_od_nongrav_a,
                r.kete_od_nongrav_g,
                r.kete_od_nongrav_dt_modelled,
            ) {
                Ok(m) => m,
                Err(why) => return Outcome::Refused(why),
            };
            // The current runner writes the fitted state at kete's own fit epoch;
            // the 0.11.0 data carry only its position propagated to the plan epoch.
            if let (Some(p), Some(v), Some(epoch)) = (
                r.kete_od_fit_pos_au,
                r.kete_od_fit_vel_au_d,
                r.kete_od_fit_epoch_mjd_tdb,
            ) && let Some(state) = join(Some(p), Some(v))
            {
                let (cov, why) = checked_cov(r.kete_od_fit_cov);
                // The labels kete's state carries; a row without them is 0.11.0 data,
                // written ICRF about the SSB. An unknown label is refused by name.
                let frame = match r.kete_od_fit_frame.as_deref() {
                    None | Some("icrf") => FitFrame::Icrf,
                    Some("ecliptic_j2000") => FitFrame::Ecliptic,
                    Some(other) => {
                        return Outcome::Refused(format!("unknown kete state frame `{other}`"));
                    }
                };
                let origin = match r.kete_od_fit_origin.as_deref() {
                    None | Some("ssb") => FitOrigin::Ssb,
                    Some("sun") => FitOrigin::Sun,
                    Some(other) => {
                        return Outcome::Refused(format!("unknown kete state origin `{other}`"));
                    }
                };
                return fit(ToolFit {
                    tool: "kete",
                    epoch_mjd_tdb: epoch,
                    state,
                    frame,
                    origin,
                    cov,
                    cov_frame: frame,
                    position_only: false,
                    note: join_notes([
                        r.kete_od_fit_cov
                            .is_none()
                            .then(|| "kete wrote no covariance".to_string()),
                        why,
                        (nongrav.has_fitted_terms() && cov.is_some())
                            .then(|| STATE_BLOCK_NOTE.to_string()),
                    ]),
                    nongrav,
                });
            }
            let Some(p) = r.kete_pos_au.filter(|p| p.iter().all(|x| x.is_finite())) else {
                return Outcome::Absent;
            };
            fit(ToolFit {
                tool: "kete",
                epoch_mjd_tdb: r.t_mjd_tdb,
                state: [p[0], p[1], p[2], 0.0, 0.0, 0.0],
                frame: FitFrame::Icrf,
                origin: FitOrigin::Ssb,
                cov: None,
                cov_frame: FitFrame::Icrf,
                position_only: true,
                nongrav,
                note: Some(
                    "position only, at the plan epoch: kete wrote no fitted state at its fit epoch in this data"
                        .to_string(),
                ),
            })
        }
        _ => Outcome::Absent,
    }
}

/// The note a score carries when the fitted terms' correlation with the state is
/// not in the covariance used.
const STATE_BLOCK_NOTE: &str = "the covariance is the state block only: its correlation with the fitted non-gravitational terms is not carried";

/// OrbFit's non-gravitational model from its `NGR` record `[first, A2]`: the first
/// value is 0.0 on every fitted row of the data and is read as A1 held at zero
/// (its meaning is not established in OrbFit's documentation, so any other value is
/// refused by name); A2 is in 1e-10 au/day squared. Any other layout is refused.
fn orbfit_model(r: &ValidationResult) -> Result<NonGrav, String> {
    match r.orbfit_nongrav_a.as_deref() {
        None => Ok(NonGrav::GravityOnly),
        Some([first, a2]) if *first == 0.0 && a2.is_finite() => {
            Ok(NonGrav::OrbfitA2(a2 * ORBFIT_NONGRAV_UNIT_AU_PER_D2))
        }
        Some([first, _]) if *first != 0.0 => Err(format!(
            "OrbFit's NGR record has a non-zero first value ({first}) whose meaning is not established"
        )),
        Some(other) => Err(format!(
            "OrbFit's NGR record has {} values; only the two-value [first, A2] layout is understood",
            other.len()
        )),
    }
}

/// layup's non-gravitational model from the terms it adopted (a term it did not
/// adopt is absent from the record): only `A1`, `A2` and `A3` are understood, each
/// finite; anything else is refused by name.
fn layup_model(r: &ValidationResult) -> Result<NonGrav, String> {
    let Some(m) = r.layup_nongrav_adopted.as_ref().filter(|m| !m.is_empty()) else {
        return Ok(NonGrav::GravityOnly);
    };
    let mut a = [0.0; 3];
    for (k, v) in m {
        let i = match k.as_str() {
            "A1" => 0,
            "A2" => 1,
            "A3" => 2,
            other => {
                return Err(format!(
                    "layup adopted a term `{other}` this comparison does not model"
                ));
            }
        };
        if !v.is_finite() {
            return Err(format!("layup's adopted {k} is not finite"));
        }
        a[i] = *v;
    }
    Ok(NonGrav::LayupAdopted(a))
}

/// empyrean's plain fit, from its captured orbit and the plain OD row of the rust
/// channel (`od_converged`, `od_solve_for_used`, `od_a1` to `od_a3`).
///
/// A fit that solved for non-gravitational terms is carried under them when the row
/// records them; when it does not, the fit is refused by name (the 0.11.0 data do
/// not record the fitted terms of 2P, 46P and 103P; the current runner does).
pub fn empyrean_fit(orbit: ToolFit, row: &EmpyreanFitRow) -> Outcome {
    if row.converged != Some(true) {
        return Outcome::Refused("did not converge".to_string());
    }
    let nongrav = match row.solve_for_used.as_deref() {
        Some("state_only") => NonGrav::GravityOnly,
        Some("state_and_nongrav") => match row.a {
            [Some(a1), Some(a2), Some(a3)] => match row.g {
                [Some(g0), Some(g1), Some(g2), Some(g3), Some(g4)] => NonGrav::Fitted {
                    a: [a1, a2, a3],
                    g: [g0, g1, g2, g3, g4],
                    dt: row.dt,
                },
                _ => {
                    return Outcome::Refused(
                        "the fit's g(r) constants and DT not recorded in this data".to_string(),
                    );
                }
            },
            [None, None, None] => {
                return Outcome::Refused(
                    "fitted non-grav terms not recorded in this data".to_string(),
                );
            }
            // A solved set with an absent member is a recorded zero only for a term
            // the fit held; recorded values are all-or-none, so a partial set is not
            // understood.
            _ => {
                return Outcome::Refused(
                    "fitted non-grav terms partly recorded: not understood".to_string(),
                );
            }
        },
        Some(other) => {
            return Outcome::Refused(format!("fit solved for `{other}`, which is not modelled"));
        }
        None => return Outcome::Refused("what the fit solved for is not recorded".to_string()),
    };
    Outcome::Fit(Box::new(ToolFit {
        nongrav,
        note: join_notes([orbit.note.clone()]),
        ..orbit
    }))
}

/// What empyrean's plain OD row of the rust channel says about the fit.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EmpyreanFitRow {
    pub converged: Option<bool>,
    pub solve_for_used: Option<String>,
    pub a: [Option<f64>; 3],
    /// The g(r) constants the fit was made under (`od_g_alpha` to `od_g_k`).
    pub g: [Option<f64>; 5],
    /// The DT the fit was made under (`od_fit_dt`); absent beside recorded g(r) is none.
    pub dt: Option<f64>,
}

/// empyrean's plain fit of each object as the rust channel's plain orbit-determination
/// row records it: convergence, what the fit solved for, and the fitted A terms.
pub fn read_empyrean_fit_rows(
    path: &std::path::Path,
) -> Result<std::collections::HashMap<String, EmpyreanFitRow>, String> {
    use crate::comparators::{bool_of, f64_of, string_of};
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let v: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
    let list = match &v {
        serde_json::Value::Array(a) => a,
        serde_json::Value::Object(m) => m
            .get("results")
            .and_then(|r| r.as_array())
            .ok_or_else(|| format!("{}: no `results` array", path.display()))?,
        _ => return Err(format!("{}: not a results file", path.display())),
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
            EmpyreanFitRow {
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

/// empyrean's own fits from the captured-orbit sidecar: each object's orbit at its fit epoch,
/// in the frame and about the origin it was written in.
pub fn read_empyrean_orbits(
    path: &std::path::Path,
) -> Result<std::collections::HashMap<String, ToolFit>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut emp: std::collections::HashMap<String, ToolFit> = Default::default();
    for line in raw.lines().filter(|l| !l.trim().is_empty()) {
        let c: crate::schema::CapturedOrbit =
            serde_json::from_str(line).map_err(|e| format!("parse {}: {e}", path.display()))?;
        if c.source != crate::schema::orbit_sources::EMPYREAN_OD {
            continue;
        }
        let frame = match c.native_frame.as_str() {
            "icrf" => FitFrame::Icrf,
            "ecliptic_j2000" => FitFrame::Ecliptic,
            other => return Err(format!("{}: unknown native frame `{other}`", c.object)),
        };
        let origin = match c.native_origin_naif {
            0 => FitOrigin::Ssb,
            10 => FitOrigin::Sun,
            other => return Err(format!("{}: unknown origin NAIF {other}", c.object)),
        };
        if c.native_repr != "cartesian" {
            return Err(format!(
                "{}: native representation is {}",
                c.object, c.native_repr
            ));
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
    Ok(emp)
}

/// The tools whose fitted orbit is read off an object's merged orbit-determination row, in the
/// order the card lists them (empyrean's own, read from its sidecar, comes first).
pub const ROW_FIT_TOOLS: [&str; 6] = [
    "findorb",
    "orbfit",
    "grss",
    "adam-core-rust",
    "layup",
    "kete",
];

/// Every tool's outcome for one object, in the order the card lists them: empyrean from its
/// captured orbit and plain row, the others from the merged row `r`. The one reader both the
/// comparison with JPL's orbit and the scoring against the observations go through.
pub fn tool_outcomes(
    r: &ValidationResult,
    emp: Option<&ToolFit>,
    emp_row: Option<&EmpyreanFitRow>,
    engine: &dyn crate::adapter::Engine,
) -> Vec<(&'static str, Outcome)> {
    let mut outcomes: Vec<(&'static str, Outcome)> = Vec::new();
    outcomes.push((
        "empyrean",
        match (emp, emp_row) {
            (Some(orbit), Some(row)) => empyrean_fit(orbit.clone(), row),
            (Some(_), None) => Outcome::Refused(
                "the rust channel has no plain orbit-determination row for it".to_string(),
            ),
            (None, _) => Outcome::Absent,
        },
    ));
    for tool in ROW_FIT_TOOLS {
        outcomes.push((tool, tool_fit(tool, r, engine)));
    }
    outcomes
}

/// `d² = Δᵀ Σ⁻¹ Δ` for a 3 by 3 block by Cholesky; `None` if it is not positive
/// definite.
#[allow(clippy::needless_range_loop)]
pub fn mahalanobis_d2_3(sigma: &[[f64; 3]; 3], delta: &[f64; 3]) -> Option<f64> {
    let mut l = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..=i {
            let mut s = sigma[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if s <= 0.0 || !s.is_finite() {
                    return None;
                }
                l[i][j] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let mut y = *delta;
    for i in 0..3 {
        let mut s = y[i];
        for j in 0..i {
            s -= l[i][j] * y[j];
        }
        y[i] = s / l[i][i];
    }
    Some(y.iter().map(|v| v * v).sum())
}

#[cfg(feature = "distribution")]
pub use engine::*;

/// The engine half: JPL's propagated solution and the tool's fit, each taken to
/// the comparison's elements. Needs the `distribution` feature.
#[cfg(feature = "distribution")]
mod engine {
    use empyrean::{
        AssertedSource, AxisLayout, Context, CoordinateState, CovarianceKind, Epoch, Frame,
        JointFunctional, JointProvenance, JointQuality, Orbit, Origin, PackedJoint,
        PropagationConfig, Representation,
    };

    use super::{FitFrame, FitOrigin, NonGrav, ToolFit, mahalanobis_d2_3};
    use crate::schema::{FitVsJpl, InputCovariance, ValidationResult};

    fn frame_of(f: FitFrame) -> Frame {
        match f {
            FitFrame::Icrf => Frame::ICRF,
            FitFrame::Ecliptic => Frame::EclipticJ2000,
        }
    }

    fn origin_of(o: FitOrigin) -> Origin {
        match o {
            FitOrigin::Ssb => Origin::SSB,
            FitOrigin::Sun => Origin::SUN,
        }
    }

    /// A 6 by 6 covariance as the engine's packed joint.
    #[allow(clippy::needless_range_loop)]
    pub fn joint_of(cov: &[[f64; 6]; 6]) -> PackedJoint {
        let mut tri = Vec::with_capacity(21);
        for r in 0..6 {
            for c in 0..=r {
                tri.push(cov[r][c]);
            }
        }
        PackedJoint {
            layout: AxisLayout {
                present: 0,
                considered: 0,
                marginalized: 0,
            },
            width: 6,
            tri,
            kind: CovarianceKind::Linear,
            quality: JointQuality::PositiveDefinite,
            functional: JointFunctional::State,
            provenance: JointProvenance::Asserted,
            asserted_source: Some(AssertedSource::ExternalFile),
        }
    }

    fn err(message: impl Into<String>) -> empyrean::Error {
        empyrean::Error {
            code: -1,
            message: message.into(),
            missing_data_files: Vec::new(),
            orbit_index: None,
            orbit_id: None,
            epoch_mjd_tdb: None,
        }
    }

    fn orbit_of(
        epoch: f64,
        state: [f64; 6],
        frame: Frame,
        origin: Origin,
        cov: Option<&[[f64; 6]; 6]>,
    ) -> Orbit {
        let mut o = Orbit::new(CoordinateState {
            epoch: Epoch::from_mjd_tdb(epoch),
            elements: state,
            covariance: None,
            representation: Representation::Cartesian,
            frame,
            origin,
        });
        if let Some(c) = cov {
            o = o.with_covariance(joint_of(c));
        }
        o
    }

    fn transformed(
        ctx: &Context,
        orbit: &Orbit,
        rep: Representation,
        frame: Frame,
        origin: Origin,
    ) -> Result<Orbit, empyrean::Error> {
        let batch = ctx.transform_orbits(std::slice::from_ref(orbit), rep, frame, origin)?;
        batch
            .orbits
            .into_iter()
            .next()
            .ok_or_else(|| err("transform_orbits returned no orbit"))
    }

    /// An orbit's elements and, where it carries one, its 6 by 6 covariance.
    pub type KepView = ([f64; 6], Option<[[f64; 6]; 6]>);

    /// An orbit's Sun-centred ecliptic-J2000 Keplerian elements and covariance.
    pub fn kep_view(ctx: &Context, orbit: &Orbit) -> Result<KepView, empyrean::Error> {
        let o = transformed(
            ctx,
            orbit,
            Representation::Keplerian,
            Frame::EclipticJ2000,
            Origin::SUN,
        )?;
        Ok((
            o.state.elements,
            o.covariance.as_ref().map(|j| j.state_block()),
        ))
    }

    /// The tool's fit as an engine orbit in the frame of its state, with its
    /// covariance carried into that frame by the engine when the two differ.
    pub fn fit_orbit(ctx: &Context, fit: &ToolFit) -> Result<Orbit, empyrean::Error> {
        let frame = frame_of(fit.frame);
        let origin = origin_of(fit.origin);
        match (&fit.cov, fit.cov_frame == fit.frame) {
            (None, _) => Ok(orbit_of(fit.epoch_mjd_tdb, fit.state, frame, origin, None)),
            (Some(c), true) => Ok(orbit_of(
                fit.epoch_mjd_tdb,
                fit.state,
                frame,
                origin,
                Some(c),
            )),
            (Some(c), false) => {
                // The covariance is in another frame than the state: carry the
                // state into the covariance's frame with the engine, then attach.
                let state_only = orbit_of(fit.epoch_mjd_tdb, fit.state, frame, origin, None);
                let moved = transformed(
                    ctx,
                    &state_only,
                    Representation::Cartesian,
                    frame_of(fit.cov_frame),
                    origin,
                )?;
                Ok(orbit_of(
                    fit.epoch_mjd_tdb,
                    moved.state.elements,
                    frame_of(fit.cov_frame),
                    origin,
                    Some(c),
                ))
            }
        }
    }

    /// JPL's solution as an engine orbit: the seed's state and joint, with the
    /// solution's non-gravitational model exactly as the plan row carries it.
    pub fn jpl_orbit(seed: &InputCovariance, plan: &ValidationResult) -> Orbit {
        let g = match (
            plan.ic_g_alpha,
            plan.ic_g_r0,
            plan.ic_g_m,
            plan.ic_g_n,
            plan.ic_g_k,
        ) {
            (Some(a), Some(r0), Some(m), Some(n), Some(k)) => Some([a, r0, m, n, k]),
            _ => None,
        };
        jpl_orbit_with(
            seed,
            [
                plan.ic_a1.unwrap_or(0.0),
                plan.ic_a2.unwrap_or(0.0),
                plan.ic_a3.unwrap_or(0.0),
            ],
            g,
            plan.ic_non_grav_dt,
        )
    }

    /// [`jpl_orbit`] from the model's parts: the Marsden terms, the g(r)
    /// constants (`None` keeps the engine's defaults) and the time delay.
    pub fn jpl_orbit_with(
        seed: &InputCovariance,
        marsden: [f64; 3],
        g: Option<[f64; 5]>,
        non_grav_dt: Option<f64>,
    ) -> Orbit {
        let mut o =
            crate::seed::engine_orbit(seed).with_nongrav(marsden[0], marsden[1], marsden[2]);
        if let Some([a, r0, m, n, k]) = g {
            o = o.with_g_function(a, r0, m, n, k);
        }
        o.with_non_grav_dt(non_grav_dt)
    }

    /// The catalog state as the plan carries it: JPL's SBDB state at its
    /// covariance epoch, converted by the engine to Cartesian, ICRF, about the
    /// Solar System barycentre (au, au/day). The one conversion every plan row
    /// starts from, whichever program builds the row.
    pub fn catalog_state(
        ctx: &Context,
        seed: &InputCovariance,
        marsden: [f64; 3],
        g: Option<[f64; 5]>,
        non_grav_dt: Option<f64>,
    ) -> Result<[f64; 6], empyrean::Error> {
        let (state, _) = cart_view(ctx, &jpl_orbit_with(seed, marsden, g, non_grav_dt))?;
        Ok([state[0], state[1], state[2], state[3], state[4], state[5]])
    }

    /// What [`apply_catalog_state`] did.
    #[derive(Debug, Default, Clone, PartialEq)]
    pub struct CatalogStart {
        /// Plan rows whose initial state is now the catalog state.
        pub rows_set: usize,
        /// Objects whose rows were set, with the catalog epoch (MJD TDB) each one starts at.
        pub objects: std::collections::BTreeMap<String, f64>,
        /// Objects with an initial state but no SBDB covariance record: their rows
        /// keep the state they had and are listed, never silently converted.
        pub not_converted: std::collections::BTreeSet<String>,
    }

    /// Make every plan row start from the catalog: JPL's SBDB state at the epoch SBDB
    /// publishes it together with its covariance, converted by the engine to the
    /// plan's one convention (Cartesian, ICRF, about the Solar System barycentre,
    /// au and au/day, TDB). A row's `ic_pos_au` and `ic_vel_au_d` are replaced; its
    /// `epoch_mjd_tdb` must already be the catalog epoch, else this fails naming the
    /// object (the references were built at that epoch, so a different one cannot be
    /// reused). Rows with no initial state (orbit determination) are left alone.
    pub fn apply_catalog_state(
        ctx: &Context,
        plan: &mut [ValidationResult],
        sbdb_dir: &std::path::Path,
    ) -> Result<CatalogStart, String> {
        let queries: std::collections::HashMap<&str, &str> = crate::catalog::all_objects()
            .into_iter()
            .map(|o| (o.name, o.sbdb_query))
            .collect();
        let mut out = CatalogStart::default();
        let mut seeds: std::collections::HashMap<String, Option<InputCovariance>> =
            std::collections::HashMap::new();
        // Every row that starts from a state: the propagation and ephemeris rows. `build_plan`
        // leaves their `ic_*` unset (it never seeds one from Horizons), so each is set here or the
        // call fails naming the row.
        for row in plan.iter_mut().filter(|r| {
            r.test_type == crate::schema::test_types::PROPAGATION
                || r.test_type == crate::schema::test_types::EPHEMERIS
        }) {
            let name = row.object.clone();
            let query = queries.get(name.as_str()).ok_or_else(|| {
                format!("{name}: not in the catalog, no SBDB record to start from")
            })?;
            if !seeds.contains_key(&name) {
                let seed = crate::seed::load(query, sbdb_dir)
                    .map_err(|e| format!("{name}: SBDB catalog state: {e}"))?;
                seeds.insert(name.clone(), seed);
            }
            let Some(seed) = seeds[&name].as_ref() else {
                return Err(format!(
                    "{name}: the SBDB record publishes no covariance, so it has no catalog state \
                     to start the {} row at dt={} from; refused by name",
                    row.test_type, row.dt_days
                ));
            };
            if (seed.epoch_mjd_tdb - row.epoch_mjd_tdb).abs() > 1e-9 {
                return Err(format!(
                    "{name}: the catalog epoch is MJD {} but the plan row is at MJD {}; the \
                     references at every horizon were built at the plan's epoch",
                    seed.epoch_mjd_tdb, row.epoch_mjd_tdb
                ));
            }
            let (state, _) = cart_view(ctx, &jpl_orbit(seed, row))
                .map_err(|e| format!("{name}: converting the catalog state: {e}"))?;
            row.ic_pos_au = Some([state[0], state[1], state[2]]);
            row.ic_vel_au_d = Some([state[3], state[4], state[5]]);
            out.rows_set += 1;
            out.objects.insert(name, seed.epoch_mjd_tdb);
        }
        Ok(out)
    }

    /// The first-order propagation config JPL's solution runs under: the standard
    /// force model, with the object's own perturber exclusions.
    pub fn jpl_config(excluded_naif: &[i32]) -> PropagationConfig {
        PropagationConfig {
            excluded_perturbers: excluded_naif
                .iter()
                .filter_map(|&n| Origin::from_naif_id(n))
                .collect(),
            uncertainty_method: empyrean::UncertaintyMethod::FirstOrder,
            frame: Frame::ICRF,
            ..PropagationConfig::default()
        }
    }

    /// An orbit propagated to `epoch_mjd_tdb`, as an engine orbit carrying its
    /// propagated joint.
    pub fn propagate_orbit(
        ctx: &Context,
        jpl: &Orbit,
        epoch_mjd_tdb: f64,
        cfg: &PropagationConfig,
    ) -> Result<Orbit, empyrean::Error> {
        let target = Epoch::from_mjd_tdb(epoch_mjd_tdb);
        let result = ctx.propagate(std::slice::from_ref(jpl), &[target], cfg)?;
        let st = result
            .states
            .first()
            .ok_or_else(|| err("propagation returned no states"))?;
        let mut o = Orbit::new(CoordinateState {
            epoch: st.epoch,
            elements: [
                st.position[0],
                st.position[1],
                st.position[2],
                st.velocity[0],
                st.velocity[1],
                st.velocity[2],
            ],
            covariance: None,
            representation: Representation::Cartesian,
            frame: st.frame,
            origin: st.origin,
        });
        o.covariance = st.joint.clone();
        Ok(o)
    }

    /// The inverse-square law of the Yarkovsky A2 in OrbFit's model and of layup's
    /// adopted terms: g(r) = (1 au / r)^2, as (alpha, r0, m, n, k).
    const INVERSE_SQUARE: (f64, f64, f64, f64, f64) = (1.0, 1.0, 2.0, 0.0, 0.0);

    /// A tool's orbit with its own non-gravitational model attached, so that
    /// propagating it carries the fit under the model the fit was made with.
    pub fn with_model(orbit: Orbit, model: &NonGrav) -> Orbit {
        let (a, g, dt) = match model {
            NonGrav::GravityOnly => ([0.0; 3], None, None),
            NonGrav::Fitted { a, g, dt } => (*a, Some((g[0], g[1], g[2], g[3], g[4])), *dt),
            NonGrav::OrbfitA2(a2) => ([0.0, *a2, 0.0], Some(INVERSE_SQUARE), None),
            NonGrav::LayupAdopted(a) => (*a, Some(INVERSE_SQUARE), None),
        };
        let mut o = orbit.with_nongrav(a[0], a[1], a[2]);
        if let Some((alpha, r0, m, n, k)) = g {
            o = o.with_g_function(alpha, r0, m, n, k);
        }
        o.with_non_grav_dt(dt)
    }

    /// The tool's fit carried to `epoch_mjd_tdb` by first-order propagation under
    /// the tool's own non-gravitational model, as an engine orbit with its
    /// propagated joint where the tool had a covariance.
    pub fn carry(
        ctx: &Context,
        fit: &ToolFit,
        epoch_mjd_tdb: f64,
        cfg: &PropagationConfig,
    ) -> Result<Orbit, empyrean::Error> {
        let orbit = with_model(fit_orbit(ctx, fit)?, &fit.nongrav);
        propagate_orbit(ctx, &orbit, epoch_mjd_tdb, cfg)
    }

    /// An orbit's Cartesian state, ICRF about the SSB (au, au/day), and, where it
    /// carries one, its 6 by 6 covariance in that basis.
    pub fn cart_view(ctx: &Context, orbit: &Orbit) -> Result<KepView, empyrean::Error> {
        let o = transformed(
            ctx,
            orbit,
            Representation::Cartesian,
            Frame::ICRF,
            Origin::SSB,
        )?;
        Ok((
            o.state.elements,
            o.covariance.as_ref().map(|j| j.state_block()),
        ))
    }

    /// The note a compared fit carries: the tool's own note, how far it was carried and under
    /// which model (empyrean's gravity, the tool's own non-grav terms; never the tool's own
    /// integrator), a σ_JPL that could not be computed named, and the independence assumption of
    /// the combined σ.
    pub fn fit_note(
        fit: &ToolFit,
        epoch_mjd_tdb: f64,
        sigma_jpl: Option<f64>,
        sigma_combined: Option<f64>,
    ) -> Option<String> {
        let mut parts: Vec<String> = fit.note.iter().cloned().collect();
        let carried = (fit.epoch_mjd_tdb - epoch_mjd_tdb).abs();
        if carried > 1e-6 && !fit.position_only {
            parts.push(format!(
                "carried {carried:.1} d from the tool's fit epoch under empyrean's gravity model; the tool's non-grav terms"
            ));
        }
        if sigma_jpl.is_none() {
            parts.push(
                "σ_JPL not computed: JPL's covariance at this epoch is not positive definite"
                    .to_string(),
            );
        }
        if sigma_combined.is_some() {
            parts.push(
                "combined σ assumes the tool's and JPL's errors are independent, though both fit overlapping astrometry; correlated fits make it read low (over-conservative)"
                    .to_string(),
            );
        }
        (!parts.is_empty()).then(|| parts.join("; "))
    }

    /// A refusal as a row: no offset, the reason on the row, so the card names it.
    pub fn refusal(
        epoch_mjd_tdb: f64,
        fit: Option<&ToolFit>,
        fit_epoch: f64,
        reason: String,
        jpl_nongrav: bool,
    ) -> FitVsJpl {
        // An epoch the refusal does not have is 0.0 (JSON has no NaN); the row's
        // `offset_km` is None and its note says why, so 0.0 is never read as an epoch.
        let finite = |v: f64| if v.is_finite() { v } else { 0.0 };
        FitVsJpl {
            epoch_mjd_tdb: finite(epoch_mjd_tdb),
            fit_epoch_mjd_tdb: finite(fit_epoch),
            offset_km: None,
            k: if fit.is_some_and(|f| f.position_only) {
                3
            } else {
                6
            },
            sigma_jpl: None,
            sigma_combined: None,
            position_only: fit.is_some_and(|f| f.position_only),
            treatment: fit
                .map(|f| f.nongrav.treatment().to_string())
                .unwrap_or_default(),
            jpl_nongrav,
            empyrean_offset_km: None,
            note: Some(reason),
        }
    }

    /// The position distance of two orbits at one epoch, km.
    pub fn offset_km(ctx: &Context, a: &Orbit, b: &Orbit) -> Result<f64, empyrean::Error> {
        let (pa, pb) = (cart_view(ctx, a)?.0, cart_view(ctx, b)?.0);
        Ok(
            ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2)).sqrt()
                * crate::compare::AU_KM,
        )
    }

    /// Compare one tool's orbit with JPL's at one epoch. `at_epoch` is the tool's
    /// orbit there (its fit carried, or for a position-only check the position it
    /// wrote); `jpl` is JPL's orbit there (the seed itself at the common epoch).
    ///
    /// The sigma scores are computed in Cartesian ICRF about the SSB, a basis that
    /// stays regular for an orbit near e = 1 (a Keplerian basis does not); the
    /// comparison record returned with them is in that same basis throughout.
    pub fn score(
        ctx: &Context,
        object: &str,
        fit: &ToolFit,
        epoch_mjd_tdb: f64,
        at_epoch: &Orbit,
        jpl: &Orbit,
        jpl_nongrav: bool,
    ) -> Result<(FitVsJpl, Option<crate::schema::OrbitComparison>), empyrean::Error> {
        let (tool_cart, tool_cov) = cart_view(ctx, at_epoch)?;
        let (jpl_cart, jpl_cov) = cart_view(ctx, jpl)?;
        let offset = ((tool_cart[0] - jpl_cart[0]).powi(2)
            + (tool_cart[1] - jpl_cart[1]).powi(2)
            + (tool_cart[2] - jpl_cart[2]).powi(2))
        .sqrt()
            * crate::compare::AU_KM;
        let make = |sigma_jpl, sigma_combined, k| FitVsJpl {
            epoch_mjd_tdb,
            fit_epoch_mjd_tdb: fit.epoch_mjd_tdb,
            offset_km: Some(offset),
            k,
            sigma_jpl,
            sigma_combined,
            position_only: fit.position_only,
            treatment: if fit.position_only {
                format!("{}; position only, not carried", fit.nongrav.treatment())
            } else {
                fit.nongrav.treatment().to_string()
            },
            jpl_nongrav,
            empyrean_offset_km: None,
            note: fit_note(fit, epoch_mjd_tdb, sigma_jpl, sigma_combined),
        };
        if fit.position_only {
            // Cartesian position against JPL's 3 by 3 position block.
            let d = [
                tool_cart[0] - jpl_cart[0],
                tool_cart[1] - jpl_cart[1],
                tool_cart[2] - jpl_cart[2],
            ];
            let sigma = jpl_cov.and_then(|c| {
                let p = [
                    [c[0][0], c[0][1], c[0][2]],
                    [c[1][0], c[1][1], c[1][2]],
                    [c[2][0], c[2][1], c[2][2]],
                ];
                mahalanobis_d2_3(&p, &d).map(|d2| (d2 / 3.0).sqrt())
            });
            return Ok((make(sigma, None, 3), None));
        }
        let d: [f64; 6] = std::array::from_fn(|i| tool_cart[i] - jpl_cart[i]);
        let fin = |v: f64| v.is_finite().then_some(v);
        let d2_ref = jpl_cov
            .as_ref()
            .and_then(|c| crate::orbit_compare::mahalanobis_d2_6(c, &d));
        let d2_comb = match (&tool_cov, &jpl_cov) {
            (Some(a), Some(b)) => {
                crate::orbit_compare::mahalanobis_d2_6(&crate::orbit_compare::mat6_add(a, b), &d)
            }
            _ => None,
        };
        // The comparison record, every field in the one Cartesian SSB ICRF basis
        // the distances are computed in.
        let cmp = crate::orbit_compare::compare_cart(
            object,
            crate::schema::orbit_sources::SBDB,
            epoch_mjd_tdb,
            (tool_cart, tool_cov),
            (jpl_cart, jpl_cov),
        );
        Ok((
            make(
                d2_ref.and_then(|v| fin((v / 6.0).sqrt())),
                d2_comb.and_then(|v| fin((v / 6.0).sqrt())),
                6,
            ),
            Some(cmp),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The engine the tests' TT epochs go through, built lazily so a test that needs none (every
    /// non-TT tool) never builds a context: the registered kernels, offline. Only the
    /// `kernel-tests` feature builds one; without it a TT conversion is refused by name.
    struct TestEngine {
        #[cfg(feature = "kernel-tests")]
        ctx: std::cell::OnceCell<empyrean::Context>,
    }
    impl TestEngine {
        #[cfg(feature = "kernel-tests")]
        fn ctx(&self) -> &empyrean::Context {
            self.ctx.get_or_init(|| {
                assert_eq!(
                    std::env::var("EMPYREAN_OFFLINE").as_deref(),
                    Ok("1"),
                    "EMPYREAN_OFFLINE=1 is required: this test builds an engine context"
                );
                empyrean::Context::from_data_dir_with(
                    None,
                    empyrean::DataDirOptions {
                        refresh: false,
                        ..empyrean::DataDirOptions::default()
                    },
                )
                .expect("the registered kernel set")
            })
        }
    }
    impl crate::adapter::Engine for TestEngine {
        fn move_state(
            &self,
            _e: f64,
            _s: [f64; 6],
            _from: (FitFrame, FitOrigin),
            _to: (FitFrame, FitOrigin),
        ) -> Result<[f64; 6], String> {
            #[cfg(feature = "kernel-tests")]
            {
                crate::adapter::ContextEngine(self.ctx()).move_state(_e, _s, _from, _to)
            }
            #[cfg(not(feature = "kernel-tests"))]
            Err("a frame move needs the engine (kernel-tests feature)".into())
        }
        fn mjd_utc_of_tdb(&self, _m: f64) -> Result<f64, String> {
            #[cfg(feature = "kernel-tests")]
            {
                crate::adapter::ContextEngine(self.ctx()).mjd_utc_of_tdb(_m)
            }
            #[cfg(not(feature = "kernel-tests"))]
            Err("a UTC epoch needs the engine (kernel-tests feature)".into())
        }
        fn mjd_tdb_of_utc(&self, _m: f64) -> Result<f64, String> {
            #[cfg(feature = "kernel-tests")]
            {
                crate::adapter::ContextEngine(self.ctx()).mjd_tdb_of_utc(_m)
            }
            #[cfg(not(feature = "kernel-tests"))]
            Err("a UTC epoch needs the engine (kernel-tests feature)".into())
        }
    }
    fn test_engine() -> TestEngine {
        TestEngine {
            #[cfg(feature = "kernel-tests")]
            ctx: std::cell::OnceCell::new(),
        }
    }
    fn tool_fit(tool: &str, r: &ValidationResult) -> Outcome {
        super::tool_fit(tool, r, &test_engine())
    }

    /// The tool's fit, panicking with what the outcome was otherwise.
    fn fit_of(o: Outcome) -> ToolFit {
        match o {
            Outcome::Fit(f) => *f,
            other => panic!("expected a fit, got {other:?}"),
        }
    }

    /// The reason of a refusal, panicking with what the outcome was otherwise.
    #[cfg(feature = "kernel-tests")]
    fn refused_reason(o: Outcome) -> String {
        match o {
            Outcome::Refused(why) => why,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[cfg(feature = "distribution")]
    #[test]
    fn a_carried_fit_says_how_far_and_under_which_model_and_what_the_sigmas_assume() {
        let fit = ToolFit {
            tool: "findorb",
            epoch_mjd_tdb: 55000.0,
            state: [0.0; 6],
            frame: FitFrame::Icrf,
            origin: FitOrigin::Ssb,
            cov: None,
            cov_frame: FitFrame::Icrf,
            position_only: false,
            nongrav: NonGrav::GravityOnly,
            note: Some("a tool note".to_string()),
        };
        let n = engine::fit_note(&fit, 55123.4, None, Some(1.0)).unwrap();
        assert!(n.contains("a tool note"));
        assert!(n.contains("carried 123.4 d"), "{n}");
        assert!(
            n.contains("empyrean's gravity model; the tool's non-grav terms"),
            "{n}"
        );
        assert!(n.contains("σ_JPL not computed"), "{n}");
        assert!(
            n.contains("independent, though both fit overlapping astrometry"),
            "{n}"
        );
        // A fit at the comparison epoch is not carried and is not described as carried.
        let at = engine::fit_note(&fit, 55000.0, Some(1.0), None).unwrap();
        assert_eq!(at, "a tool note");
    }

    fn row_with(f: impl FnOnce(&mut ValidationResult)) -> ValidationResult {
        let mut r = ValidationResult::empty();
        f(&mut r);
        r
    }

    fn spd() -> [[f64; 6]; 6] {
        let mut c = [[0.0; 6]; 6];
        for (i, row) in c.iter_mut().enumerate() {
            row[i] = 1e-12 * (1.0 + i as f64);
        }
        c
    }

    /// A covariance is used only if it is finite, symmetric, with a positive diagonal
    /// and positive definite; each refusal names why.
    #[test]
    fn a_covariance_is_used_only_if_it_is_a_symmetric_positive_definite_matrix() {
        let c = spd();
        assert!(usable(&c).is_ok());
        let mut neg = c;
        neg[3][3] = -1e-20;
        assert!(usable(&neg).unwrap_err().contains("not positive"));
        let mut asym = c;
        asym[1][4] = 5e-13;
        asym[4][1] = -5e-13;
        assert!(usable(&asym).unwrap_err().contains("not symmetric"));
        // Symmetric with a positive diagonal but not positive definite.
        let mut indef = c;
        indef[0][1] = 3e-12;
        indef[1][0] = 3e-12;
        assert!(
            usable(&indef)
                .unwrap_err()
                .contains("not positive definite")
        );
        let mut nan = c;
        nan[2][5] = f64::NAN;
        assert!(usable(&nan).unwrap_err().contains("non-finite"));
    }

    /// find_orb under its 50% coverage floor wrote a placeholder orbit, not a fit: the tool's
    /// fit is refused by name, and a fit at or over the floor is read as before. Mutation: drop
    /// the floor check in the `findorb` arm and the 2-of-883 row becomes a fit.
    #[test]
    fn a_find_orb_result_under_its_coverage_floor_is_refused_not_compared() {
        let placeholder = |used: u32, rejected: u32| {
            row_with(|r| {
                r.findorb_state_vector = Some([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
                r.findorb_epoch_jd_tt = Some(2_460_000.5);
                r.findorb_n_obs_used = Some(used);
                r.findorb_n_obs_rejected = Some(rejected);
            })
        };
        match tool_fit("findorb", &placeholder(2, 881)) {
            Outcome::Refused(why) => {
                assert!(why.contains("placeholder-orbit fallback"), "{why}");
                assert!(why.contains("2/883"), "{why}");
            }
            other => panic!("an under-floor find_orb result must be refused, got {other:?}"),
        }
        // Exactly at the floor is not under it: the row proceeds to the epoch conversion
        // (a refusal there names the epoch, never the placeholder).
        if let Outcome::Refused(why) = tool_fit("findorb", &placeholder(50, 50)) {
            assert!(!why.contains("placeholder"), "{why}");
        }
    }

    #[test]
    fn a_refused_covariance_is_named_on_the_fit_not_dropped_silently() {
        let mut bad = spd();
        bad[2][2] = -1.0;
        let f = fit_of(tool_fit(
            "adam-core-rust",
            &row_with(|r| {
                r.adam_core_rust_state_bcart_eq = Some([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
                r.adam_core_rust_epoch_mjd_tdb = Some(59_000.0);
                r.adam_core_rust_converged = Some(true);
                r.adam_core_rust_cov = Some(bad);
            }),
        ));
        assert!(f.cov.is_none());
        assert!(f.note.unwrap().contains("covariance not used"));
    }

    // TT epochs go through the engine, which needs the kernel set: `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn each_tools_fit_is_read_in_its_own_convention() {
        let fo = fit_of(tool_fit(
            "findorb",
            &row_with(|r| {
                r.findorb_state_vector = Some([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
                r.findorb_epoch_jd_tt = Some(2_456_000.5);
            }),
        ));
        assert_eq!((fo.frame, fo.origin), (FitFrame::Ecliptic, FitOrigin::Sun));
        assert!(((fo.epoch_mjd_tdb - 56_000.0) * 86_400.0).abs() < 0.002);
        assert_eq!(fo.nongrav, NonGrav::GravityOnly);

        let of = fit_of(tool_fit(
            "orbfit",
            &row_with(|r| {
                r.orbfit_orbit_pos_au = Some([1.0, 2.0, 3.0]);
                r.orbfit_orbit_vel_au_d = Some([0.1, 0.2, 0.3]);
                r.orbfit_epoch_mjd_tdb = Some(57_000.0);
            }),
        ));
        assert_eq!((of.frame, of.origin), (FitFrame::Icrf, FitOrigin::Sun));
        assert_eq!(of.cov_frame, FitFrame::Ecliptic);
        assert!(((of.epoch_mjd_tdb - 57_000.0) * 86_400.0).abs() < 0.002);

        let g = fit_of(tool_fit(
            "grss",
            &row_with(|r| {
                r.grss_pos_au = Some([1.0, 2.0, 3.0]);
                r.grss_vel_au_d = Some([0.1, 0.2, 0.3]);
                r.grss_epoch_mjd_tdb = Some(58_000.0);
                r.grss_converged = Some(true);
                r.grss_od_nongrav_gravity_only = Some(true);
                r.grss_od_nongrav_dt_modelled = Some(false);
            }),
        ));
        assert_eq!(
            (g.frame, g.origin, g.epoch_mjd_tdb),
            (FitFrame::Icrf, FitOrigin::Ssb, 58_000.0)
        );
        assert_eq!(g.nongrav, NonGrav::GravityOnly);

        let ac = fit_of(tool_fit(
            "adam-core-rust",
            &row_with(|r| {
                r.adam_core_rust_state_bcart_eq = Some([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
                r.adam_core_rust_epoch_mjd_tdb = Some(59_000.0);
                r.adam_core_rust_converged = Some(true);
            }),
        ));
        assert_eq!((ac.frame, ac.origin), (FitFrame::Icrf, FitOrigin::Ssb));

        let l = fit_of(tool_fit(
            "layup",
            &row_with(|r| {
                r.layup_state_bcart_eq = Some([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
                r.layup_epoch_mjd_tdb = Some(60_000.0);
                r.layup_flag = Some(0);
            }),
        ));
        assert_eq!((l.frame, l.origin), (FitFrame::Icrf, FitOrigin::Ssb));
    }

    /// Only a converged, accepted fit is compared, whichever tool wrote it.
    #[test]
    fn a_fit_that_did_not_converge_is_refused_by_name_for_every_tool() {
        let refused = |o: Outcome| match o {
            Outcome::Refused(why) => why,
            other => panic!("expected a refusal, got {other:?}"),
        };
        let grss = row_with(|r| {
            r.grss_pos_au = Some([1.0, 2.0, 3.0]);
            r.grss_vel_au_d = Some([0.1, 0.2, 0.3]);
            r.grss_epoch_mjd_tdb = Some(58_000.0);
            r.grss_converged = Some(false);
        });
        assert!(refused(tool_fit("grss", &grss)).contains("did not converge"));
        let mut grss_err = grss.clone();
        grss_err.grss_converged = Some(true);
        grss_err.grss_error = Some("did not converge in 30 iterations".into());
        assert!(refused(tool_fit("grss", &grss_err)).contains("did not converge"));
        let ac = row_with(|r| {
            r.adam_core_rust_state_bcart_eq = Some([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
            r.adam_core_rust_epoch_mjd_tdb = Some(59_000.0);
            r.adam_core_rust_converged = Some(false);
        });
        assert!(refused(tool_fit("adam-core-rust", &ac)).contains("did not converge"));
        let layup = row_with(|r| {
            r.layup_state_bcart_eq = Some([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
            r.layup_epoch_mjd_tdb = Some(60_000.0);
            r.layup_flag = Some(3);
            r.layup_flag_name = Some("FLAG_NO_ROOT_CONVERGED".into());
        });
        assert!(refused(tool_fit("layup", &layup)).contains("FLAG_NO_ROOT_CONVERGED"));
        // No flag and no `converged`: unknown convergence is did not converge.
        let mut unknown = layup.clone();
        unknown.layup_flag = None;
        unknown.layup_flag_name = None;
        unknown.layup_converged = None;
        let why = refused(tool_fit("layup", &unknown));
        assert!(
            why.contains("did not converge") && why.contains("not recorded"),
            "{why}"
        );
        // `converged: true` with no flag is accepted (a pre-flag row).
        unknown.layup_converged = Some(true);
        assert!(matches!(tool_fit("layup", &unknown), Outcome::Fit(_)));
        let kete = row_with(|r| {
            r.kete_pos_au = Some([1.0, 2.0, 3.0]);
            r.t_mjd_tdb = 61_000.0;
            r.kete_od_converged = Some(false);
        });
        assert!(refused(tool_fit("kete", &kete)).contains("did not converge"));
        // The accepted flags of layup are kept.
        for flag in crate::schema::LAYUP_WHOLE_ARC_FIT_FLAGS {
            let mut ok = layup.clone();
            ok.layup_flag = Some(flag);
            assert!(
                matches!(tool_fit("layup", &ok), Outcome::Fit(_)),
                "flag {flag}"
            );
        }
    }

    #[test]
    fn empyrean_converged_and_solved_for_what_decides_its_model() {
        let orbit = ToolFit {
            tool: "empyrean",
            epoch_mjd_tdb: 55_000.0,
            state: [1.0, 2.0, 3.0, 0.1, 0.2, 0.3],
            frame: FitFrame::Icrf,
            origin: FitOrigin::Ssb,
            cov: None,
            cov_frame: FitFrame::Icrf,
            position_only: false,
            nongrav: NonGrav::GravityOnly,
            note: None,
        };
        let row = |c, s: &str, a: [Option<f64>; 3]| EmpyreanFitRow {
            converged: c,
            solve_for_used: Some(s.to_string()),
            a,
            g: [Some(0.0); 5],
            dt: None,
        };
        let model = |o: Outcome| fit_of(o).nongrav;
        assert_eq!(
            model(empyrean_fit(
                orbit.clone(),
                &row(Some(true), "state_only", [None; 3])
            )),
            NonGrav::GravityOnly
        );
        assert_eq!(
            model(empyrean_fit(
                orbit.clone(),
                &row(
                    Some(true),
                    "state_and_nongrav",
                    [Some(1e-9), Some(-2e-10), Some(0.0)]
                )
            )),
            NonGrav::Fitted {
                a: [1e-9, -2e-10, 0.0],
                g: [0.0; 5],
                dt: None
            }
        );
        let why = |o: Outcome| match o {
            Outcome::Refused(w) => w,
            other => panic!("{other:?}"),
        };
        // 2P, 46P and 103P in the 0.11.0 data: solved for A terms, not recorded.
        assert_eq!(
            why(empyrean_fit(
                orbit.clone(),
                &row(Some(true), "state_and_nongrav", [None; 3])
            )),
            "fitted non-grav terms not recorded in this data"
        );
        // A-terms recorded without the g(r) they were fitted under are not carried.
        let mut no_g = row(
            Some(true),
            "state_and_nongrav",
            [Some(1e-9), Some(0.0), Some(0.0)],
        );
        no_g.g = [None; 5];
        assert_eq!(
            why(empyrean_fit(orbit.clone(), &no_g)),
            "the fit's g(r) constants and DT not recorded in this data"
        );
        assert!(
            why(empyrean_fit(
                orbit.clone(),
                &row(Some(false), "state_only", [None; 3])
            ))
            .contains("did not converge")
        );
        assert!(
            why(empyrean_fit(
                orbit.clone(),
                &EmpyreanFitRow {
                    converged: Some(true),
                    ..Default::default()
                }
            ))
            .contains("not recorded")
        );
    }

    #[test]
    fn a_current_orbfit_row_is_labelled_tdb_icrf_and_its_covariance_is_used() {
        let r = row_with(|r| {
            r.orbfit_orbit_pos_au = Some([1.0, 2.0, 3.0]);
            r.orbfit_orbit_vel_au_d = Some([0.1, 0.2, 0.3]);
            r.orbfit_epoch_mjd_tdb = Some(57_000.0);
            r.orbfit_epoch_scale = Some("TDB".into());
            r.orbfit_covariance_6x6 = Some(spd());
            r.orbfit_covariance_frame = Some("icrf".into());
            r.orbfit_nongrav_a = Some(vec![0.0, -3e-4]);
        });
        let f = fit_of(tool_fit("orbfit", &r));
        assert_eq!(
            f.epoch_mjd_tdb, 57_000.0,
            "a TDB epoch is not converted again"
        );
        assert_eq!(f.cov_frame, FitFrame::Icrf);
        assert!(
            f.cov.is_some(),
            "a current non-gravitational covariance is used"
        );
        assert!(f.note.unwrap().contains("state block only"));
        assert_eq!(
            f.nongrav,
            NonGrav::OrbfitA2(-3e-4 * ORBFIT_NONGRAV_UNIT_AU_PER_D2)
        );
    }

    /// The runner writes OrbFit's result as OrbFit wrote it: the epoch a TT date labelled `TT`, the
    /// state and covariance ecliptic J2000 labelled `ecliptic_j2000`. The harness moves the epoch
    /// to TDB (the periodic term, under 2 ms) and takes the frames from the label; an unknown
    /// scale or frame label is refused by name.
    // TT epochs go through the engine, which needs the kernel set: `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn a_tt_labelled_ecliptic_orbfit_row_is_converted_by_the_harness() {
        let r = row_with(|r| {
            r.orbfit_orbit_pos_au = Some([1.0, 2.0, 3.0]);
            r.orbfit_orbit_vel_au_d = Some([0.1, 0.2, 0.3]);
            r.orbfit_epoch_mjd_tt = Some(57_000.0);
            r.orbfit_epoch_scale = Some("TT".into());
            r.orbfit_covariance_6x6 = Some(spd());
            r.orbfit_covariance_frame = Some("ecliptic_j2000".into());
        });
        let f = fit_of(tool_fit("orbfit", &r));
        assert_eq!(f.frame, FitFrame::Ecliptic);
        assert_eq!(f.cov_frame, FitFrame::Ecliptic);
        assert_eq!(f.origin, FitOrigin::Sun);
        let d = (f.epoch_mjd_tdb - 57_000.0) * 86_400.0;
        assert!(d != 0.0 && d.abs() < 2.0e-3, "TDB - TT is a few ms: {d} s");
        assert!(f.cov.is_some());
        let bad = row_with(|r| {
            r.orbfit_orbit_pos_au = Some([1.0, 2.0, 3.0]);
            r.orbfit_orbit_vel_au_d = Some([0.1, 0.2, 0.3]);
            r.orbfit_epoch_mjd_tt = Some(57_000.0);
            r.orbfit_epoch_scale = Some("UT1".into());
        });
        assert!(refused_reason(tool_fit("orbfit", &bad)).contains("UT1"));
        let bad = row_with(|r| {
            r.orbfit_orbit_pos_au = Some([1.0, 2.0, 3.0]);
            r.orbfit_orbit_vel_au_d = Some([0.1, 0.2, 0.3]);
            r.orbfit_epoch_mjd_tt = Some(57_000.0);
            r.orbfit_epoch_scale = Some("TT".into());
            r.orbfit_covariance_frame = Some("galactic".into());
        });
        assert!(refused_reason(tool_fit("orbfit", &bad)).contains("galactic"));
    }

    /// An OrbFit NGR record this comparison does not understand is refused by name,
    /// never read as gravity only.
    // TT epochs go through the engine, which needs the kernel set: `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn an_orbfit_ngr_layout_that_is_not_understood_is_refused() {
        let base = |ngr: Vec<f64>| {
            row_with(|r| {
                r.orbfit_orbit_pos_au = Some([1.0, 2.0, 3.0]);
                r.orbfit_orbit_vel_au_d = Some([0.1, 0.2, 0.3]);
                r.orbfit_epoch_mjd_tdb = Some(57_000.0);
                r.orbfit_nongrav_a = Some(ngr);
            })
        };
        for (ngr, expect) in [
            (vec![0.0, 1.0, 2.0], "3 values"),
            (vec![0.0], "1 values"),
            (vec![2.5e-3, -3e-4], "non-zero first value"),
        ] {
            match tool_fit("orbfit", &base(ngr)) {
                Outcome::Refused(why) => assert!(why.contains(expect), "{why}"),
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn layups_adopted_terms_are_read_and_an_unknown_one_is_refused() {
        let base = |m: &[(&str, f64)]| {
            row_with(|r| {
                r.layup_state_bcart_eq = Some([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
                r.layup_epoch_mjd_tdb = Some(60_000.0);
                r.layup_flag = Some(0);
                r.layup_nongrav_adopted =
                    Some(m.iter().map(|(k, v)| (k.to_string(), *v)).collect());
            })
        };
        let f = fit_of(tool_fit("layup", &base(&[("A1", -5e-7)])));
        assert_eq!(f.nongrav, NonGrav::LayupAdopted([-5e-7, 0.0, 0.0]));
        assert_eq!(
            fit_of(tool_fit("layup", &base(&[]))).nongrav,
            NonGrav::GravityOnly
        );
        match tool_fit("layup", &base(&[("A4", 1.0)])) {
            Outcome::Refused(why) => assert!(why.contains("A4")),
            other => panic!("{other:?}"),
        }
        match tool_fit("layup", &base(&[("A2", f64::NAN)])) {
            Outcome::Refused(why) => assert!(why.contains("not finite")),
            other => panic!("{other:?}"),
        }
        // An error layup wrote is refused with the text the grid and card show, even on a row
        // with no state. Mutation: move the error read below the state read and this row is
        // Absent.
        let errored = row_with(|r| {
            r.layup_error = Some("orbitfit exit 1: ValueError: too many rows".to_string());
        });
        match tool_fit("layup", &errored) {
            Outcome::Refused(why) => {
                assert_eq!(why, "orbitfit exit 1: ValueError: too many rows");
            }
            other => panic!("{other:?}"),
        }
    }

    /// The model a runner records for a fit whose A2 alone was estimated: A1 and A3 held at 0.0,
    /// the Marsden g(r) law, no DT.
    const MARSDEN_G: [f64; 5] = [0.1112620426, 2.808, 2.15, 5.093, 4.6142];

    /// kete's fit is carried under the model its runner records it ended with; a current row
    /// carries a full state at its own fit epoch, a 0.11.0 row a position at the plan epoch.
    #[test]
    fn a_kete_fit_is_carried_under_the_model_it_ended_with_and_is_full_or_position_only() {
        let legacy = row_with(|r| {
            r.kete_pos_au = Some([1.0, 2.0, 3.0]);
            r.t_mjd_tdb = 61_000.0;
            r.kete_od_converged = Some(true);
            r.kete_od_nongrav_gravity_only = Some(false);
            r.kete_od_nongrav_a = Some([0.0, -3.1e-15, 0.0]);
            r.kete_od_nongrav_g = Some(MARSDEN_G);
            r.kete_od_nongrav_dt_modelled = Some(false);
        });
        let l = fit_of(tool_fit("kete", &legacy));
        assert!(
            l.position_only,
            "the 0.11.0 row is a position at the plan epoch"
        );
        assert_eq!(l.epoch_mjd_tdb, 61_000.0);
        // Only A2 was freed: A1 and A3 are the 0.0 the fit held, the A2 is the fitted value.
        assert_eq!(
            l.nongrav,
            NonGrav::Fitted {
                a: [0.0, -3.1e-15, 0.0],
                g: MARSDEN_G,
                dt: None
            }
        );
        let mut modern = legacy.clone();
        modern.kete_od_fit_pos_au = Some([1.0, 2.0, 3.0]);
        modern.kete_od_fit_vel_au_d = Some([0.1, 0.2, 0.3]);
        modern.kete_od_fit_epoch_mjd_tdb = Some(59_000.0);
        modern.kete_pos_au = Some([9.0, 9.0, 9.0]);
        let m = fit_of(tool_fit("kete", &modern));
        assert!(!m.position_only);
        assert_eq!((m.epoch_mjd_tdb, m.state[0]), (59_000.0, 1.0));
        assert_eq!(m.nongrav.treatment(), "fitted A-terms");
    }

    /// GRSS with A1 to A3 all estimated is carried under the three fitted values and the law it
    /// was given, with no DT.
    #[test]
    fn a_grss_fit_with_a1_to_a3_estimated_is_carried_under_its_fitted_terms() {
        let r = row_with(|r| {
            r.grss_pos_au = Some([1.0, 2.0, 3.0]);
            r.grss_vel_au_d = Some([0.1, 0.2, 0.3]);
            r.grss_epoch_mjd_tdb = Some(58_000.0);
            r.grss_converged = Some(true);
            r.grss_od_nongrav_gravity_only = Some(false);
            r.grss_od_nongrav_a = Some([1.0e-9, -2.0e-10, 3.0e-11]);
            r.grss_od_nongrav_g = Some(MARSDEN_G);
            r.grss_od_nongrav_dt_modelled = Some(false);
        });
        assert_eq!(
            fit_of(tool_fit("grss", &r)).nongrav,
            NonGrav::Fitted {
                a: [1.0e-9, -2.0e-10, 3.0e-11],
                g: MARSDEN_G,
                dt: None
            }
        );
        // Its covariance is the state block of that fit, and the card says so. Mutation:
        // dropping the note from GRSS's arm fails this.
        let mut with_cov = r.clone();
        let mut c = [[0.0; 6]; 6];
        for (i, row) in c.iter_mut().enumerate() {
            row[i] = 1e-12;
        }
        with_cov.grss_cov = Some(c);
        let note = fit_of(tool_fit("grss", &with_cov)).note.unwrap_or_default();
        assert!(note.contains(STATE_BLOCK_NOTE), "{note}");
    }

    /// A fit the runner says was told no A term is gravity-only, for each of the two tools.
    #[test]
    fn a_gravity_only_fit_is_carried_gravity_only_for_grss_and_kete() {
        let grss = row_with(|r| {
            r.grss_pos_au = Some([1.0, 2.0, 3.0]);
            r.grss_vel_au_d = Some([0.1, 0.2, 0.3]);
            r.grss_epoch_mjd_tdb = Some(58_000.0);
            r.grss_converged = Some(true);
            r.grss_od_nongrav_gravity_only = Some(true);
            r.grss_od_nongrav_dt_modelled = Some(false);
        });
        assert_eq!(
            fit_of(tool_fit("grss", &grss)).nongrav,
            NonGrav::GravityOnly
        );
        let kete = row_with(|r| {
            r.kete_pos_au = Some([1.0, 2.0, 3.0]);
            r.t_mjd_tdb = 61_000.0;
            r.kete_od_converged = Some(true);
            r.kete_od_nongrav_gravity_only = Some(true);
            r.kete_od_nongrav_dt_modelled = Some(false);
        });
        assert_eq!(
            fit_of(tool_fit("kete", &kete)).nongrav,
            NonGrav::GravityOnly
        );
    }

    /// A converged fit whose runner wrote no model (data from before it did) is refused by name,
    /// never read as gravity-only or carried under a default; so is a record that contradicts
    /// itself, and one that says the tool modelled DT.
    #[test]
    fn a_converged_fit_with_no_recorded_model_is_refused_never_defaulted() {
        let refused = |o: Outcome| match o {
            Outcome::Refused(why) => why,
            other => panic!("expected a refusal, got {other:?}"),
        };
        let grss = row_with(|r| {
            r.grss_pos_au = Some([1.0, 2.0, 3.0]);
            r.grss_vel_au_d = Some([0.1, 0.2, 0.3]);
            r.grss_epoch_mjd_tdb = Some(58_000.0);
            r.grss_converged = Some(true);
        });
        let why = refused(tool_fit("grss", &grss));
        assert!(why.contains("non-grav terms are not recorded"), "{why}");
        let kete = row_with(|r| {
            r.kete_pos_au = Some([1.0, 2.0, 3.0]);
            r.t_mjd_tdb = 61_000.0;
            r.kete_od_converged = Some(true);
        });
        let why = refused(tool_fit("kete", &kete));
        assert!(why.contains("non-grav terms are not recorded"), "{why}");
        // Terms without the gravity-only flag, or a flag without its terms, are not a model.
        let mut partial = kete.clone();
        partial.kete_od_nongrav_a = Some([0.0, 1e-15, 0.0]);
        partial.kete_od_nongrav_g = Some(MARSDEN_G);
        partial.kete_od_nongrav_dt_modelled = Some(false);
        assert!(refused(tool_fit("kete", &partial)).contains("not recorded"));
        let mut no_terms = kete.clone();
        no_terms.kete_od_nongrav_gravity_only = Some(false);
        no_terms.kete_od_nongrav_dt_modelled = Some(false);
        assert!(refused(tool_fit("kete", &no_terms)).contains("not recorded"));
        // Gravity-only beside A terms contradicts itself.
        let mut contradiction = partial.clone();
        contradiction.kete_od_nongrav_gravity_only = Some(true);
        assert!(refused(tool_fit("kete", &contradiction)).contains("not understood"));
        // A tool that says it modelled DT is not carried: this comparison holds none.
        let mut dt = partial.clone();
        dt.kete_od_nongrav_gravity_only = Some(false);
        dt.kete_od_nongrav_dt_modelled = Some(true);
        assert!(refused(tool_fit("kete", &dt)).contains("DT"));
    }

    /// Each GRSS failure kind is its own named category; an error with no kind keeps its own
    /// first line and is never relabelled `did not converge`; only a fit that never started is
    /// not attempted.
    #[test]
    fn grss_failures_are_named_by_kind_and_an_unkinded_error_is_never_relabelled() {
        let f = |k: Option<&str>, e: &str| grss_failure(k, e);
        let ns = f(
            Some("no_start"),
            "no start: no measured IOD scale in the od-start fixture",
        );
        assert_eq!(ns.category, "no start");
        assert!(
            ns.reason.starts_with("no start: no measured IOD scale"),
            "the reason carries no `not attempted: ` prefix; the cell adds it once"
        );
        assert!(!ns.attempted);
        let cr = f(
            Some("crashed"),
            "GRSS crashed: the fit process died on SIGSEGV, so no fit was produced",
        );
        assert_eq!(cr.category, "crashed: the fit process died on SIGSEGV");
        assert!(cr.attempted);
        let to = f(
            Some("timeout"),
            "GRSS timed out: the fit process ran past 600 s",
        );
        assert_eq!(to.category, "timed out: the fit process ran past 600 s");
        let ex = f(Some("exception"), "LinAlgError: SVD did not converge");
        assert_eq!(ex.category, "fit failed: LinAlgError: SVD did not converge");
        let ex2 = f(
            Some("exception"),
            "RuntimeError: LUDecompose: Matrix is degenerate",
        );
        assert_ne!(
            ex.category, ex2.category,
            "different exceptions are different categories"
        );
        let nc = f(
            Some("not_converged"),
            "GRSS LSQ did not converge in 10 iteration(s)",
        );
        assert_eq!(nc.category, "did not converge");
        // No kind: its own first line, not a category the harness chose.
        let old = f(None, "LinAlgError: SVD did not converge\nsecond line");
        assert_eq!(old.reason, "LinAlgError: SVD did not converge");
        assert_eq!(old.category, "LinAlgError: SVD did not converge");
        assert!(old.attempted);
        let unknown = f(Some("brand_new"), "something odd");
        assert_eq!(unknown.category, "something odd");
        // A converged-flagged fit that carries a kinded error is refused under its named reason.
        let r = row_with(|r| {
            r.grss_pos_au = Some([1.0, 2.0, 3.0]);
            r.grss_vel_au_d = Some([0.1, 0.2, 0.3]);
            r.grss_epoch_mjd_tdb = Some(58_000.0);
            r.grss_converged = Some(false);
            r.grss_error = Some("GRSS LSQ did not converge in 10 iteration(s)".into());
            r.grss_error_kind = Some("not_converged".into());
        });
        match tool_fit("grss", &r) {
            Outcome::Refused(why) => assert!(why.starts_with("did not converge: "), "{why}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_grss_row_with_an_error_is_not_a_fit() {
        let r = row_with(|r| {
            r.grss_pos_au = Some([1.0, 2.0, 3.0]);
            r.grss_vel_au_d = Some([0.1, 0.2, 0.3]);
            r.grss_epoch_mjd_tdb = Some(58_000.0);
            r.grss_converged = Some(true);
            r.grss_error = Some("did not converge".into());
        });
        assert!(matches!(tool_fit("grss", &r), Outcome::Refused(_)));
    }

    // TT epochs go through the engine, which needs the kernel set: `kernel-tests` only.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn orbfits_legacy_non_gravitational_covariance_is_not_used() {
        let make = |ng: bool| {
            row_with(|r| {
                r.orbfit_orbit_pos_au = Some([1.0, 2.0, 3.0]);
                r.orbfit_orbit_vel_au_d = Some([0.1, 0.2, 0.3]);
                r.orbfit_epoch_mjd_tdb = Some(57_000.0);
                r.orbfit_covariance_6x6 = Some(spd());
                r.orbfit_nongrav_a = ng.then(|| vec![0.0, -3e-4]);
            })
        };
        assert!(fit_of(tool_fit("orbfit", &make(false))).cov.is_some());
        let ng = fit_of(tool_fit("orbfit", &make(true)));
        assert!(ng.cov.is_none() && ng.note.is_some());
    }

    #[test]
    fn the_position_block_distance_is_the_mahalanobis_distance() {
        let s = [[4.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 1.0]];
        let d2 = mahalanobis_d2_3(&s, &[2.0, 3.0, 1.0]).unwrap();
        assert!((d2 - 3.0).abs() < 1e-12);
        let bad = [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(mahalanobis_d2_3(&bad, &[1.0, 1.0, 1.0]).is_none());
    }

    // ── the conversions, on known cases, through the engine ─────────────

    #[cfg(feature = "kernel-tests")]
    fn offline_ctx() -> empyrean::Context {
        assert_eq!(
            std::env::var("EMPYREAN_OFFLINE").as_deref(),
            Ok("1"),
            "EMPYREAN_OFFLINE=1 is required: this test builds an engine context"
        );
        empyrean::Context::from_data_dir_with(
            None,
            empyrean::DataDirOptions {
                refresh: false,
                ..empyrean::DataDirOptions::default()
            },
        )
        .expect("the registered kernel set, strict offline")
    }

    /// Sun-centred ecliptic Keplerian `(a, i)` of a tool's fit.
    #[cfg(feature = "kernel-tests")]
    fn a_and_i(ctx: &empyrean::Context, fit: &ToolFit) -> (f64, f64) {
        let orbit = engine::fit_orbit(ctx, fit).unwrap();
        let (kep, _) = engine::kep_view(ctx, &orbit).unwrap();
        (kep[0], kep[2])
    }

    #[cfg(feature = "kernel-tests")]
    fn fit(
        tool: &'static str,
        epoch: f64,
        state: [f64; 6],
        frame: FitFrame,
        origin: FitOrigin,
    ) -> ToolFit {
        ToolFit {
            tool,
            epoch_mjd_tdb: epoch,
            state,
            frame,
            origin,
            cov: None,
            cov_frame: frame,
            position_only: false,
            nongrav: NonGrav::GravityOnly,
            note: None,
        }
    }

    /// Eros's fitted state from each tool, each in its own frame, origin and time
    /// scale, lands on the same orbit: a = 1.458 au, i = 10.83 degrees (JPL: a =
    /// 1.4581, i = 10.8287). A wrong frame moves i by up to 23 degrees; a wrong
    /// origin moves a by the Sun's barycentric offset, which the last assertion
    /// shows is larger than the tolerance.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn eros_from_every_tool_is_the_same_orbit() {
        let ctx = offline_ctx();
        let eros = [
            // find_orb: heliocentric ecliptic, JD TT 2455924.976669.
            fit(
                "findorb",
                crate::adapter::Engine::mjd_tdb_of_tt(
                    &crate::adapter::ContextEngine(&ctx),
                    2_455_924.976_669 - JD_MINUS_MJD,
                )
                .unwrap(),
                [
                    -0.3177122380172739,
                    1.0956408517048613,
                    0.06807677919949431,
                    -0.016530058032456517,
                    -0.005598595915378294,
                    -0.00321470595207413,
                ],
                FitFrame::Ecliptic,
                FitOrigin::Sun,
            ),
            // OrbFit: heliocentric ICRF, MJD TT.
            fit(
                "orbfit",
                crate::adapter::Engine::mjd_tdb_of_tt(
                    &crate::adapter::ContextEngine(&ctx),
                    58_331.037_248_233,
                )
                .unwrap(),
                [
                    1.57379698310271,
                    -0.18170436231582354,
                    0.18107714403473912,
                    -0.00205655359601408,
                    0.011289885946789547,
                    0.006040411534393693,
                ],
                FitFrame::Icrf,
                FitOrigin::Sun,
            ),
            // GRSS: SSB ICRF, MJD TDB.
            fit(
                "grss",
                59_385.735_536_416_64,
                [
                    -0.06999666972742412,
                    -1.4606506942357589,
                    -0.8412055656087126,
                    0.011741633402089682,
                    -0.0029612390751038785,
                    0.0004421836113699446,
                ],
                FitFrame::Icrf,
                FitOrigin::Ssb,
            ),
            // adam-core (Rust): SSB equatorial, MJD TDB.
            fit(
                "adam-core-rust",
                55_952.406_115_736_18,
                [
                    -0.7458456194122497,
                    0.7960908857606859,
                    0.31828657496835383,
                    -0.01349035346914383,
                    -0.008935054884538812,
                    -0.007512174995932644,
                ],
                FitFrame::Icrf,
                FitOrigin::Ssb,
            ),
        ];
        for f in &eros {
            let (a, i) = a_and_i(&ctx, f);
            // The tools' osculating elements differ by their epochs: a to 2.2e-4 au and
            // i to 2.7e-3 degrees at most in this data.
            assert!((a - 1.4581).abs() < 4e-4, "{}: a = {a}", f.tool);
            assert!((i - 10.8287).abs() < 3e-3, "{}: i = {i}", f.tool);
        }
        // The same GRSS state read as Sun-centred is a different orbit.
        let mut wrong = eros[2].clone();
        wrong.origin = FitOrigin::Sun;
        let (a, _) = a_and_i(&ctx, &wrong);
        assert!(
            (a - 1.4581).abs() > 2e-3,
            "a wrong origin must show: a = {a}"
        );
        let mut wrong = eros[0].clone();
        wrong.frame = FitFrame::Icrf;
        let (_, i) = a_and_i(&ctx, &wrong);
        assert!(
            (i - 10.8287).abs() > 1.0,
            "a wrong frame must show: i = {i}"
        );
    }

    /// layup's SSB equatorial state for the Neptune Trojan 2005 TN53 lands on its
    /// known orbit (a = 30.23 au, e = 0.065, i = 24.97 degrees).
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn layups_state_is_ssb_equatorial() {
        let ctx = offline_ctx();
        let l = fit(
            "layup",
            53_701.876_790_762_88,
            [
                29.640530283934048,
                4.044321103841001,
                1.4773361090929362,
                -0.0006031172485180673,
                0.0020346737678628712,
                0.0023335857736365615,
            ],
            FitFrame::Icrf,
            FitOrigin::Ssb,
        );
        let (a, i) = a_and_i(&ctx, &l);
        assert!((a - 30.23).abs() < 0.5, "a = {a}");
        assert!((i - 24.97).abs() < 0.1, "i = {i}");
        let mut wrong = l.clone();
        wrong.frame = FitFrame::Ecliptic;
        let (_, i) = a_and_i(&ctx, &wrong);
        assert!((i - 24.97).abs() > 1.0, "a wrong frame must show: i = {i}");
    }

    /// An orbit scored against itself is zero sigma away, and a shifted one is not.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn a_fit_equal_to_the_reference_scores_zero() {
        let ctx = offline_ctx();
        let f = fit(
            "grss",
            59_385.735_536_416_64,
            [
                -0.06999666972742412,
                -1.4606506942357589,
                -0.8412055656087126,
                0.011741633402089682,
                -0.0029612390751038785,
                0.0004421836113699446,
            ],
            FitFrame::Icrf,
            FitOrigin::Ssb,
        );
        let mut cov = [[0.0; 6]; 6];
        for (k, row) in cov.iter_mut().enumerate() {
            row[k] = if k < 3 { 1e-14 } else { 1e-20 };
        }
        let reference_orbit = engine::fit_orbit(
            &ctx,
            &ToolFit {
                cov: Some(cov),
                ..f.clone()
            },
        )
        .unwrap();
        let own = engine::fit_orbit(&ctx, &f).unwrap();
        let (s0, _) = engine::score(
            &ctx,
            "Eros",
            &f,
            f.epoch_mjd_tdb,
            &own,
            &reference_orbit,
            false,
        )
        .unwrap();
        assert!(s0.sigma_jpl.unwrap() < 1e-6, "{s0:?}");
        assert!(s0.offset_km.unwrap() < 1e-3);
        let mut moved = f.clone();
        moved.state[0] += 1e-6;
        let moved_orbit = engine::fit_orbit(&ctx, &moved).unwrap();
        let (s1, _) = engine::score(
            &ctx,
            "Eros",
            &moved,
            moved.epoch_mjd_tdb,
            &moved_orbit,
            &reference_orbit,
            false,
        )
        .unwrap();
        assert!(s1.sigma_jpl.unwrap() > 0.5, "{s1:?}");
    }

    /// OrbFit's covariance is ecliptic while its state is ICRF: the engine carries
    /// the covariance with the state. An out-of-plane (ecliptic z) variance is
    /// seen in the inclination only when read in the ecliptic; read as ICRF it
    /// would come out different.
    #[cfg(feature = "kernel-tests")]
    #[test]
    fn orbfits_ecliptic_covariance_is_rotated_with_its_icrf_state() {
        let ctx = offline_ctx();
        let mut cov = [[0.0; 6]; 6];
        cov[2][2] = 1e-10;
        for (k, row) in cov.iter_mut().enumerate() {
            if k != 2 {
                row[k] = 1e-24;
            }
        }
        let base = ToolFit {
            cov: Some(cov),
            cov_frame: FitFrame::Ecliptic,
            ..fit(
                "orbfit",
                58_331.0,
                [
                    1.57379698310271,
                    -0.18170436231582354,
                    0.18107714403473912,
                    -0.00205655359601408,
                    0.011289885946789547,
                    0.006040411534393693,
                ],
                FitFrame::Icrf,
                FitOrigin::Sun,
            )
        };
        let var_i = |f: &ToolFit| {
            let o = engine::fit_orbit(&ctx, f).unwrap();
            engine::kep_view(&ctx, &o).unwrap().1.unwrap()[2][2]
        };
        let rotated = var_i(&base);
        let misread = var_i(&ToolFit {
            cov_frame: FitFrame::Icrf,
            ..base.clone()
        });
        assert!(rotated > 0.0 && misread > 0.0);
        assert!(
            (rotated / misread - 1.0).abs() > 0.2,
            "the frame of the covariance must matter: {rotated} vs {misread}"
        );
        // Read in the ecliptic, an ecliptic-z position variance of 1e-10 au^2 at a
        // distance of about 1.6 au is about (1e-5 au / 1.6 au)^2 in inclination
        // (radians squared), times (180/pi)^2 in degrees squared.
        let expected = (1e-5f64 / 1.58).powi(2) * (180.0 / std::f64::consts::PI).powi(2);
        assert!(
            (rotated / expected - 1.0).abs() < 0.5,
            "var(i) = {rotated}, expected about {expected}"
        );
    }

    /// find_orb's own error is not a fit: the tool_fit refuses it with find_orb's text (less the
    /// pointer to a log the page does not have), before it reads any state the row carries.
    /// Mutation: drop `findorb_failure_reason` from `findorb_no_fit_reason` and the row, which
    /// carries a state, is read as a fit (or an absence) instead of refused by name.
    #[test]
    fn a_find_orb_error_is_refused_with_its_own_text() {
        let r = row_with(|r| {
            r.findorb_state_vector = Some([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
            r.findorb_epoch_jd_tt = Some(2_460_000.5);
            r.findorb_error = Some("find_orb produced no solution (see log above)".to_string());
        });
        match tool_fit("findorb", &r) {
            Outcome::Refused(why) => assert_eq!(why, "find_orb produced no solution"),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    /// GRSS and kete decide "a fit" by one rule in the grid and here: converged and no error.
    /// kete's error beside a converged flag is refused with the error; GRSS with an RMS and no
    /// flag is refused. Mutation: restore the old kete arm (`converged` alone) and the first
    /// assert fails.
    #[test]
    fn grss_and_kete_are_fits_only_when_converged_with_no_error() {
        let refused = |o: Outcome| match o {
            Outcome::Refused(why) => why,
            other => panic!("expected a refusal, got {other:?}"),
        };
        let kete = row_with(|r| {
            r.kete_pos_au = Some([1.0, 2.0, 3.0]);
            r.t_mjd_tdb = 61_000.0;
            r.kete_od_converged = Some(true);
            r.kete_od_error = Some("ValueError: no constraint".to_string());
        });
        assert_eq!(
            refused(tool_fit("kete", &kete)),
            "ValueError: no constraint",
            "an error beside a converged flag is not a fit"
        );
        assert!(!kete.kete_is_a_fit());
        let grss = row_with(|r| {
            r.grss_epoch_mjd_tdb = Some(59_000.0);
            r.grss_pos_au = Some([1.0, 2.0, 3.0]);
            r.grss_vel_au_d = Some([0.1, 0.2, 0.3]);
            r.grss_rms_arcsec = Some(0.4);
        });
        assert!(refused(tool_fit("grss", &grss)).contains("did not converge"));
        assert!(!grss.grss_is_a_fit(), "an RMS with no flag is not a fit");
    }

    /// A reason shortened for a category never ends mid-word: it ends on a word and an ellipsis.
    /// Mutation: take 70 characters again and the cut lands inside "parameters".
    #[test]
    fn a_shortened_reason_never_ends_mid_word() {
        let long = "ValueError: The observations do not constrain the fit parameters and more words follow";
        for max in 20..long.len() {
            let t = shorten_at_word(long, max);
            if t == long {
                continue;
            }
            assert!(t.ends_with('\u{2026}'), "{t}");
            let kept = t.trim_end_matches('\u{2026}');
            assert!(
                long.starts_with(kept) && long[kept.len()..].starts_with(char::is_whitespace),
                "cut inside a word at {max}: {t}"
            );
            assert!(t.chars().count() <= max.max(12), "{t}");
        }
        assert_eq!(shorten_at_word("short", 70), "short");
        // One long word is kept whole.
        assert_eq!(
            shorten_at_word("Supercalifragilistic", 8),
            "Supercalifragilistic"
        );
    }

    /// kete's failure keeps its exception and its message under the card's category, as GRSS's
    /// does. Mutation: cut at the first colon again and the category is just "ValueError".
    #[test]
    fn kete_failure_category_keeps_the_message() {
        let c = kete_failure_category(
            "ValueError: The observations do not constrain the fit parameters [\"p\", \"f\"]; fix them",
        );
        assert!(
            c.starts_with("fit failed: ValueError: The observations do not constrain the fit"),
            "{c}"
        );
        assert!(c.ends_with('\u{2026}') || c.ends_with("them"), "{c}");
    }
}
