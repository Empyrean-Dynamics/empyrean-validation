# The validation contract

CATALOG -> CONVERSION [empyrean, if necessary] -> EXTERNAL TOOL -> RESULT -> CONVERSION
[empyrean, if necessary]. The design is in the lang repo's validation design document (the owner is
writing it; it is the authority). This file says where each rule is enforced. The contract table,
the lint lists (`scripts/lint_runner_conversions.py` `RULES` and `ALLOW`) and the invariant lists
change only with the owner's approval.

| # | Rule | Enforced by | Status |
|---|------|-------------|--------|
| 1 | Every row starts from JPL's catalog state at the catalog epoch (the SBDB covariance-block epoch); Horizons is the reference at catalog epoch + dt, never the start. | `runners/rust/src/runner.rs` `load_object_data`, `src/plan.rs`, `src/jpl_fit.rs` `catalog_state`; test `the_runner_starts_every_row_from_the_catalog_state`; the `catalog_vs_horizons` gate (`src/invariants.rs`: the bound in code is 10 m; the measured value on the 10-object run is 2.0 m, the 2 m figure the contract document quotes for the first ten objects). | enforced |
| 2 | Runners convert nothing and compare nothing: they pass the prepared input through and write native, labelled results. | `scripts/lint_runner_conversions.py` (CI: `python-tests.yml`), tests `scripts/tests/test_lint_runner_conversions.py`; the merge refuses a runner-written comparison or raw position (`src/bin/cli.rs` `convert_native_results`). | enforced: the lint reports zero findings. One owner-approved exception (2026-12-15): `runners/jorbit/jorbit_input.py`, "Time(value, scale='tdb') labels an empyrean-prepared TDB value; converts nothing" (test: value in equals value out, bit for bit) |
| 3 | Every tool has one adapter in the harness: a declared contract, `convert_inputs` and `convert_outputs` (either an explicit identity, a claim the known-answer tests cover), through the empyrean engine. | `src/adapter.rs` (`ToolContract`, `ToolAdapter`, `ADAPTERS`), tests `adapter::tests` (a registered tool or a `runners/` directory with no adapter fails; an identity claim on a non-catalog basis fails; labels that differ from the contract are refused by name). | enforced for ASSIST, find_orb, OpenOrb, OrbFit, layup, GRSS, adam-core (Rust), kete, jorbit and the five empyrean channels |
| 4 | Every comparison with Horizons is made by the harness, at the same instant: a native epoch (state or sky) more than the larger of 50 microseconds and half the tool's printed step from the reference refuses that row by name (the tool's other rows go on). A printed value rounds to within half its step, so half the step is the resolution the owner's ruling means: 438.21 us for OpenOrb's propagated epoch (half its 8-decimal print, 432 us, plus half the 10-decimal epoch the CLI was handed, 4.32 us (the in-process runner hands full doubles, inside that step; the bound stays the owner's 2026-12-20 ruling until it is re-ruled), plus three half-step f64 roundings at the coarser step above MJD 65536, 2^-36 d = 1.2573 us, so 1.5 x 1.2573 = 1.89 us; derived in `OORB_EPOCH_RESOLUTION_US`, owner's ruling 2026-12-20), 4.3 us for its UTC ephemeris epoch (10 decimals), under the floor for the rest. | `src/adapter.rs` `epoch_tolerance_us` and `sky_epoch_tolerance_us`, `src/bin/cli.rs` `convert_native_results` (refusals ride `ComparatorOutcome::refused`), the `native_epoch` gate; tests `every_converting_merge_refuses_...`, `sky_epochs_are_checked_...`, `every_tool_tolerance_is_max_50_us_and_half_the_printed_step`, `openorbs_epoch_tolerance_is_both_roundings`, `the_openorb_runner_hands_its_epochs_as_doubles_inside_the_declared_input_step`. | enforced. Tools whose epoch is their own: ASSIST (the simulation clock, formed `epoch + (sim.t - t0)`), GRSS (`sim.t`, state only), kete (`state.jd`, 40 us step, state only), adam-core and adam-core-rust (the coordinates' time, state and sky), OpenOrb's propagated state (the printed MJD TT, 8 decimals). OpenOrb's SKY epoch is NOT independent: its ephemeris task prints the UTC instant it built from the `--start-mjd-utc` the harness sent (`oorb.f90:7111-7113`, printed at `7191-7195`), so the check is a round trip. It shows that the printed UTC survives OpenOrb's UTC to TT to UTC conversion and the engine's inverse (a leap-second or conversion disagreement between the two), to the 10-decimal print (8.6 us); it does not show that OpenOrb evaluated the geometry at that instant. The record is kept, marked unchecked and listed "not independently checkable" by ci-check, never passed; a printed epoch more than the tolerance from the reference still refuses the row. jorbit, and the sky of GRSS and kete, evaluate at the requested instant and report no independent epoch: listed "not independently checkable" by ci-check, never passed. |
| 5 | A tool is asked for its fit at the catalog epoch only where that costs it no convergence; otherwise the fit is carried and labelled with the days carried and the model. | `runners/grss/run_grss.py` `_fit_epoch`, `src/jpl_fit.rs` `fit_note`, test `a_carried_fit_says_how_far_...`. | enforced |
| 6 | ci-check invariants on every run, each failure named by tool, object and value: at dt = 0 every tool equals the catalog state within conversion precision; the catalog state is within 10 m of Horizons at the catalog epoch; every native epoch matches its reference. | `src/invariants.rs`; `merge-external` writes `<merged>_invariants.json`, `ci-check --invariants` fails on any violated measurement and on a gate that measured nothing; tests plant a violation of each gate. | enforced |

Declared (owner's list, 2026-12-15): `runners/rust` has no Python tests. Its `tests/` directory holds
Rust integration tests (`radar_regression.rs`), run by `cargo test` in that crate; the gate script
runs that and records the declaration, and a pytest "nothing collected" (exit 5) is a failure, never a
pass. Suite gates test the suite, never the engine's results: whether empyrean converges or how close it
gets is what the report measures, so a failure reaches the page as a named row instead of stopping the
run (owner, 2026-12-18). `radar_regression.rs` checks that the radar records flow through the
channel; the radar fit's outcome is the report's orbit-determination radar row.

Epoch independence: jorbit and find_orb evaluate at the requested instant and report no independent epoch
(find_orb prints a state's date to 0.9 s and a sky row's in UTC of its own clock; its runner checks both); their
native-epoch rows are listed "not independently checkable" by ci-check, never passed. GRSS (`sim.t`),
kete (`state.jd`), adam-core-rust (`own_times`) and ASSIST (the
simulation clock) take their epoch from the tool's own output object, each proved by a runner test.
kete writes the covariance of its own fit (`uncertain_state.cartesian_cov_matrix`: the 6x6 block, Sun-centred ecliptic, au and au/day, at its fit epoch; `fit_covariance = true` in its contract).

Merge guard (C9): every runner record is checked at read for two records with one identity, refused by
name; a plan row's OD pair (plain and method-tagged) is keyed by its tag so each record lands on exactly
one row; the runner's own fields (timestamp, source_version, notes, force_model, epochs of its pass) are
carried on the row under the tool's name (`tool_run`), never exempted; `ic_*`, `ref_*` and the other plan
echoes are accepted only while equal to the plan's value; a record no row took is named unmatched.

Open: GRSS 4.6.0 (DT term; its macOS wheel does not load) and a newer OrbFit image (no changelog found)
are not adopted. Several suites still have skip-conditional tests (the gate prints their skips with -rs).

Owner-approved exemption (2026-12-15): `scripts/horizons_mint.py` is exempt from `test_no_upstream_fetch` (the suite's own Horizons client); the guard test `test_no_validation_job_invokes_the_horizons_mint_client` fails if any job outside `mint-inputs.yml` invokes it. The same holds for `scripts/mpc_mint.py` (owner ruling 2026-12-21: the mint pulls the MPC observations and the radar astrometry on one date, by hand), and `scripts/tests/test_mint_manual_only.py` fails if `mint-inputs.yml` gains any trigger but `workflow_dispatch`, or any other path can mint or upload a snapshot.

The Horizons mint uses the suite's own client (`scripts/horizons_mint.py`, tests
`scripts/tests/test_horizons_mint.py`), never the engine under test.

Horizons input and printed epochs (owner's ruling 2026-12-16, after rehearsal 2 run 49902876909 refused 5
of 119 Encke entries). Horizons parses a Julian-date TLIST into a binary64 float and computes at the
nearest double, which lies on a 40.23 microsecond grid at JD 2.46e6, so a JD input is computed up to 20.1
microseconds from the instant sent. A modified-Julian-date input is not quantized so (measured within
0.7 microseconds, live probe 2026-12-16; its rows are in `scripts/tests/test_horizons_mint.py`). So the mint
client sends EVERY epoch as an MJD (`TLIST_TYPE=MJD`) written from the exact decimal to 12 decimals (86 ns):
the TDB epoch for vectors (`TIME_TYPE=TDB`), the TT instant of the TDB epoch (pyerfa) for observer tables
(`TIME_TYPE=TT`). The snapshot keys and file names still name the logical TDB epoch. There is no MJD output
(`CAL_FORMAT` takes CAL, JD or BOTH): the printed epoch is the computed binary64 Julian date rounded to 9
decimals (an 86.4 microsecond step). Nothing is "unrounded": every printed epoch, vector or observer table,
is checked against the instant sent within a DERIVED bound, in the mint client (`epoch_bound_days`,
`scripts/horizons_mint.py`) and in the reader (`epoch_bound_days`, `src/horizons_ref.rs`):

    |printed JD - instant sent| <= half the print step (43.2 us)
                                  + half the binary64 spacing of that JD (20.1 us, `ulp`: a JD in [2^21, 2^22)
                                    has doubles 2^-31 d apart)
                                  + the rounding of the sent string (43 ns), and in the reader also half the
                                    spacing of the requested binary64 MJD (0.3 us)

63.4 microseconds in the client, 63.7 in the reader, at JD 2.46e6; the spacings are computed from the number,
never a hand constant. Rehearsal 2's refusal (printed 2460652.500000008 for a JD sent as 2460652.5000000086,
-51.8 us = 18.8 us quantization + 33 us print rounding) is inside it; the old-engine tables (a TDB value
labelled TT, 1.6 ms off) still refuse as an epoch scale mismatch. The bound checks that Horizons evaluated
the instant asked for to the printed digit; it cannot resolve below it. The RESOLUTION CANARY does: at the
start of every mint leg, before any entry, the client requests Earth about the SSB (`399`, `500@0`, vectors,
TDB, `REF_PLANE=FRAME`, km and km/s) at two MJD instants 30 microseconds apart near the leg's catalog epoch
in one TLIST, measures their separation from the returned states (displacement projected on velocity,
|dx . v| / |v|^2; rows are matched by this physical value, never by position, because Horizons sorts a TLIST by
time and the printed epoch cannot tell the two apart), and requires it within 1 microsecond of 30. Otherwise
the leg fails by name: "Horizons does not resolve MJD input below 1 us: measured ... for 30 us sent". The
measured value is printed in the leg's log and written to its canary report (`--canary-report`, uploaded as
`canary-<slug>` and gathered into the mint report). The canary's evaluation is unit-tested on the probe's
rows: the MJD rows pass and the same instants as Julian dates (30.24 us apart, measured 0.000 us) fail by name.
The repository holds no JPL or MPC file: the unit tests hardcode the few table rows they need, and a test that
compares JPL with JPL reads the pinned snapshot.

A reference may be absent, and only in one way (owner's ruling 2026-12-16: "We still want to compare what we can
for 2020 CD3"). Horizons can decline an ephemeris before the start of an object's span, as it now does for
2020 CD3 before 2014-12-31 (`No ephemeris for target "(2020 CD3)" prior to A.D. 2014-DEC-31 23:59:07.1839 TDB`;
observer tables answer `... 23:59:07.1840 TT`). The mint client seals that exact refusal as the entry, in the
unchanged file format, and the reader returns `RefError::OutsideSpan`, when three checks hold: the scale label
is the request's (`TIME_TYPE`: TDB for vectors, TT for observer tables), the target is the object requested
(`DES=<designation>;`), and the instant sent lies before the boundary (exact arithmetic, in the boundary's own
scale). Any other response without a table ("after A.D.", another wording, a failed check) still refuses by name
and fails the leg; nothing broader is accepted until a real example is seen. The rows at such a horizon (the
propagation row, and each site's ephemeris row, under every force model and uncertainty method) are DROPPED BY
NAME before any tool runs, with the reason `no JPL reference: Horizons has no ephemeris for <object> before
<boundary>`: the plan holds none of them, so every tool is treated alike (none is asked to run them, none is
scored on them), and the rust runner lists them in its dropped-row file. Every other row of the object, its
initial state at the catalog epoch and its orbit-determination rows included, is planned and compared as usual
(an absent initial state is not droppable and fails the plan by name). The report names the rows beside the
cards and in the summary, counted against no tool, and `ci-check` counts and names them as a note, not an
invariant failure. The mint report lists every sealed refusal by key with its boundary (`--sealed-report`).
Tests: `scripts/tests/test_horizons_mint.py`, `src/horizons_ref.rs`, `src/plan.rs`, `src/report.rs`,
`src/report/cards.rs`, `src/bin/cli.rs`.

TT and TDB (owner's list 2026-12-15): the harness holds no series. A TT or UTC epoch is moved to TDB by the
engine (`Engine::tdb_minus_tt_seconds`: the engine's UTC-TDB minus the exact TAI offset and 32.184 s, the
integer TAI-UTC recovered from the engine's own output, residual under 2 ms or refused by name); the
known answer is +1.2930 ms at MJD 60000.5 (erfa.dtdb, in `convert::tests`). The mint client is
independent of the engine and uses pyerfa (`scripts/requirements-mint.txt`, pinned). The walk
manifest (`windows.rs`) forms TT and TDB through the same engine path (its leap-second table is deleted; test
`a_window_cut_at_0h_tdb_on_a_leap_second_day_is_the_engines` pins MJD 57754; the no-default-features build
refuses by name). `the_harness_holds_no_tt_tdb_series` also fails on any leap-second table in `src/`.

OrbFit: its source (`/sa/god_fit/src` in the pinned image) converts TDT to TDB before every DE
evaluation: `tdt_tdb` in `suit/times_scales.f90` (TDB = TDT + 0.001658 sin(g + 0.0167 sin g), g the mean
anomaly of the Earth), called from `suit/read_ephem.f90` and, since 2022-07-14, `propag/force_model.f90`.
The TT-TDB term the harness applies to OrbFit's epoch is therefore correct, not a bias; OrbFit's own
one-term series differs from SOFA by tens of microseconds (not measured here).

Kernel tests (owner's ruling 2026-12-16): the tests that build an engine context or read the kernel set sit
behind the cargo feature `kernel-tests` (never `#[ignore]`, never skipped). `rust.yml` holds no `id-token` and
no kernel set and runs `cargo test` without the feature, so every PR runs every test that needs no kernels;
the kernel tests run in validation runs (the `prep` job of `validation.yml`, `cargo test --features
kernel-tests` with `EMPYREAN_OFFLINE=1`), NOT on every PR. A kernel test that is not behind the feature fails
`cargo test` in `rust.yml` by name (no kernel set there). Guards: `scripts/tests/test_kernel_tests_feature.py`
(scan: every test that builds a context or reads the kernels is gated; no `#[ignore]`) and
`test_rust_ci_holds_no_token_and_no_kernel_set_and_prep_runs_the_kernel_tests`.

Sky convention and force model (owner's rulings 2026-12-17, independent dynamics review at b903c7b). A tool's sky
cells are compared with Horizons' astrometric RA/Dec (quantity 1: light time only, Newtonian, no solar light
deflection, no aberration) only when the tool's declared convention EQUALS that one; otherwise they leave the sky
card and the tool's coverage says why ("includes solar light deflection; Horizons astrometric does not"). A tool's
propagation and ephemeris cells of an object are compared only when the tool can hold the force model of JPL's
solution; otherwise the object is excluded from the tool's cells, named, with "force model not supported: DT" (or
the terms missing). Both are declared in `ToolContract` (`sky_model`, `holds`, each with its evidence from the
tool's pinned source), enforced once in `convert_native_results` (`src/bin/cli.rs`) and read by the cards
(`src/report/cards.rs`, which score no row a tool is named unsupported on); the ASSIST text on the page is derived
from the exclusion list. A runner that cannot hold a term writes an unsupported reason and never runs the row
(ASSIST: DT; OpenOrb: any A term; jorbit: DT and any g(r) that is not the inverse-square law).

| tool | sky: light time / deflection / aberration | evidence | holds (JPL terms) | evidence |
|---|---|---|---|---|
| rust, python, c, cli, core | Newtonian / none / none (= Horizons) | the engine's ephemeris is light time only | A1 A2 A3 DT g(r) | `runners/rust/src/runner.rs` `with_nongrav`, `with_g_function`, `with_non_grav_dt` |
| adam-core-rust | Newtonian / none / none (= Horizons) | adam_core_rs_coords 0.8.0 `src/ephemeris.rs:511`, `src/propagation/ephemeris.rs:44` (`stellar_aberration: false`) | A1 A2 A3 g(r), no DT | `runners/adam-core-rust/src/plan.rs:57-99` |
| kete | Newtonian / none / none (= Horizons) | `runners/kete/run_kete.py` `_ephemeris_with_kete` (runner-composed light time) | A1 A2 A3 DT g(r) | `run_kete.py` `_kete_prop_opts` (`NonGravModel.new_comet`) |
| jorbit | Newtonian / none / none (= Horizons) | jorbit 1.7.3 `astrometry/sky_projection.py:96-165` | A1 A2 A3 with an inverse-square g(r) measured from the barycentre, no DT | jorbit 1.7.3 `accelerations/nongrav.py` `nongrav_acceleration`, added by `runners/jorbit/run_jorbit.py` |
| GRSS 4.5.7 | Shapiro / differential / none: NOT compared | `src/interpolate.cpp:307` and `src/observe.cpp:31-136` (deflection), `interpolate.cpp:377-381`, `observe.cpp:516-557` (Shapiro), stellar aberration commented out at `interpolate.cpp:197-201` | A1 A2 A3 g(r), no DT | `src/force.cpp:701-717` |
| OpenOrb | Shapiro / absolute (Sun) / none: NOT compared | `classes/Orbit_class.f90:4788-4812` (deflection), `5431-5441` (Shapiro) | none (gravity only) | no non-gravitational term in `Orbit_class.f90` |
| find_orb | Newtonian / none / none (= Horizons) | `find_orb/ephem0.cpp:2639` (`DISABLE_LIGHT_BENDING`, set by `runners/findorb/findorb_state.py`) | A1 A2 A3 with an inverse-square g(r), no DT | `find_orb/elem_out.cpp:3024` (the `-v` state) |
| ASSIST | reports no sky | | A1 A2 A3 g(r), no DT | `runners/assist/run_assist.py` `propagate_assist` (`particle_params`, `alpha`, `nk`, `nm`, `nn`, `r0`) |
| OrbFit, layup | report no sky | | orbit fits only | |

JPL's solution is read RAW from the SBDB record (`src/seed.rs` `load_nongrav`: A1-A3, DT, ALN, R0, NM, NN, NK), never
through the engine's SBDB reader (its Marsden alpha is 0.1113, not JPL's 0.1112620426: bead empyrean-xm3k8); a g(r)
parameter the record omits takes the Marsden water-sublimation constant (`seed::JPL_DEFAULT_*`, Marsden, Sekanina &
Yeomans 1973). JPL documents no g(r) default for a record that omits them (the SBDB API names `A1`, `A2`, ... only), so
the law is chosen by measurement, `tests/nongrav_law_measurement.rs`: against the sealed Horizons vectors water-ice
matches at every rung of every object with A terms and no g(r) (Toutatis 0.3 to 9.7 km against inverse-square's 0.8 to
29 km at 5 to 15 years; the comets 0.04 to 2 km against hundreds to hundreds of thousands). Test `the_plan_and_the_runner_do_not_use_the_engines_sbdb_reader` scans for the old read.

"Within 3 sigma" is the chi-square quantile (`src/chi2.rs`): a distance of k dimensions is within 3 sigma when
d^2 <= the 99.73 % quantile, 20.06 for k = 6 and 14.16 for k = 3, that is sigma_eq = sqrt(d^2/k) <= 1.83 and 2.17;
the old sigma_eq <= 3 admitted d^2 <= 54, about 6.2 sigma. The cards show the model's expected median (0.94 for
k = 6) beside it, and state that sigma_eq adds Sigma_fit + Sigma_JPL as if the two fits' errors were independent
though both fit overlapping astrometry: correlated fits make it read low (over-conservative).

GRSS's range: its `xIntegEval` is already relative to the observer (`interpolate.cpp:190-196`, `303-306`); the runner
writes that vector labelled `range_origin: observer` and the harness takes its length. The range-versus-light-time
guard (`adapter::sky_outputs`) runs in the merge and refuses a row by name when the range and c times the
light time differ by more than the Shapiro delay (41 km) or 1e-5 of the range (below rho_dot / c, 3e-5 at 9 km/s).

Orbit determination (owner's rulings 2026-12-17 "no answers, sensible setup" and 2026-12-21 "no fitter gets the terms"). A tool
is never given JPL's answer: no JPL orbit or catalog state as a fit's start, no JPL non-grav value held fixed, and no JPL
non-grav term, not even its name: the sidecar carries no `od_estimate_terms`, and every fitter picks its own model. empyrean
and layup choose theirs (Auto); kete, GRSS and OrbFit run their default fit, which estimates no non-grav term (kete's
`fit_orbit` with no `non_grav` model, GRSS with no a1-a3 free parameter, OrbFit's `neofit.nop.std`); find_orb (`fo` has no
option or environ key that selects a non-gravitational model) and adam-core-rust (`CORE_OD_V1` has no non-grav fit
parameter) fit gravity-only. Each fit's start and model are declared in `ToolContract.od_setup` and shown on the card ("own
IOD", "started from an IOD-sized offset of JPL's orbit"; "automatic",
"gravity-only"). Every tool's observations are cut to JPL's solution arc, once, for every tool, optical and radar: the first
to last observation DAY of the object's SBDB record (`empyrean-validation trim-psv`, from the pinned snapshot; `src/jpl_arc.rs`),
and never before the first day the registered Earth-orientation file serves (owner, 2026-12-22): that floor is read from the file,
is the same for every tool, and is named in the orbit-determination details.
Where the pinned file does not reach JPL's arc the tools fit a shorter arc than JPL's and the arc ledger
(`results/od-arcs.json`, `covers_jpl_arc: false`) names the object (rule 5: never silent); the report reads the ledger and its orbit-determination details name each such object once, with the pinned and the JPL date ranges. Every fit is scored on every object. Two tools are given an
orbit to start from: GRSS has no IOD, and OrbFit's own starting program (`neocp_prelim.x`, made for newly found objects) led to a
fit for 20 of 46 objects in 600 s each, against 36 from the offset (measured 2026-12-25). The engine returns no IOD state
(`determine` with `max_iterations: 0` returns a converged fit, `tests/od_iod_route.rs`, bead empyrean-g5w9c). They are never started
from JPL's orbit; they are given an IOD-sized random start (`src/od_start.rs`), the same start for both:

- the SIZE is measured, once, and sealed: kete's `initial_orbit_determination` (kete 3.3.0, offline) on the same observations the OD
  tools get, its state's distance from JPL's orbit at the IOD epoch (JPL's catalog state propagated there by the engine, under JPL's
  own non-gravitational model), in `fixtures/od-start-scale.json` (kete version, snapshot id, date), regenerated by
  `scripts/measure_od_start_scale.py` and checked against the pinned snapshot by `scripts/tests/test_od_start_scale.py` and
  `src/od_start.rs`. An object where kete's IOD fails has an entry stating the failure; GRSS and OrbFit have no start for it, named on
  the page, never a default;
- the DIRECTION is drawn, in JPL's own element space: z ~ N(0, Sigma_JPL) over the six cometary elements of the SBDB covariance block
  at the catalog epoch, seed = a stable hash (FNV-1a) of the object name, then scaled by one factor, through the engine, until the
  position offset from JPL's catalog state equals the measured IOD offset (to 1e-9, relative). A scaled draw that is unphysical (q not
  positive, e changing class, i outside 0 to 180 degrees, a refused conversion, a scale that does not converge) is rejected and the
  next draw of the same stream is used; the draw index and every rejection (index, reason) are recorded, never a silent default;
- `strip-plan` writes the start once, in ICRF about the barycentre, and each adapter moves it into its tool's basis, in the tool-inputs
  sidecar (`od_start`, or `od_start_error` for an object with none). A start equal to JPL's orbit is refused by name
  (`od_start::check_start`, `tool_inputs.od_start_input`); the runners refuse an object with no start by name;
- the seed, the draw index and the achieved position and velocity offsets travel on the fit's row (`grss_od_start`,
  `orbfit_od_start`) and show in the per-fit detail. The velocity offset is the draw's, not matched to kete's measured velocity.

The model a fit ends with is recorded by its runner and carried under by the harness, never assumed: kete writes
`kete_od_nongrav_gravity_only`, `kete_od_nongrav_a` (A1 to A3, au/day^2: the fitted value of a freed term, 0.0 for a held one, read from
`FitResult.non_grav.items`), `kete_od_nongrav_g` (`[alpha, r0, m, n, k]`) and `kete_od_nongrav_dt_modelled` (false); GRSS writes the same
under `grss_od_nongrav_*` (the A values from `it.x_nom`, the law from `OD_GR_LAW`). kete's g(r) is alpha (r/r0)^-m (1 + (r/r0)^n)^-k with
the constants the runner passes it, and its A are in au/day^2 (measured: a 1e-8 A1 displaces a circular 2 au orbit by 0.5 A g(r) t^2
to 1 % in 10 days); GRSS labels its A `AU/day^2` (`fit_simulation.py`). DT is modelled by neither, so a fit is carried with no DT. A
converged fit whose runner wrote no model (older data) is refused by name ("the fit's non-grav terms are not recorded"), never read as
gravity-only. A GRSS failure carries `grss_error_kind` (`no_start` and `no_input` are not attempted; `crashed`, `timeout`, `exception`
and `not_converged` are attempted), and the card names each (`not attempted: no start`, `crashed: ...`, `timed out: ...`,
`fit failed: <ExceptionType>: ...`, `did not converge`); an error with no kind shows its own first line. OrbFit's runner writes
`orbfit_error_kind` `no_start` when it has no start, and that arc is not attempted. On the arcs bars and grids an arc a tool ran that
ended with no converged fit is counted "no fit", whatever ended it; each cell's hover and the card's reason list name which
(owner, 2026-12-20). A GRSS fit runs in a worker
process limited to `GRSS_FIT_TIMEOUT_S` (600 s); the worker's result is written atomically and read before its exit status, which is
recorded in the row's note when nonzero. The post-fit RMS table counts a GRSS or kete fit only when the tool reports it converged
(`grss_converged`, `kete_od_converged`) and lists the others under the OD card's reason; find_orb and OrbFit write an RMS only for a
fit that produced one and are read as they are.

On every card where their fits appear (the RMS residual cards, the OD timing card, the OD accuracy and post-fit RMS tables, the arcs-fit bars, the OD panels), their bars
are drawn in another tone with hatching, with the text "needed help to start" and a legend ("needed help to start:
started from an IOD-sized offset of JPL's orbit"), never the colour alone. The Uncertainty card
plots empyrean's sigma_eq only and carries no tool bars. empyrean's second, A2-triggered fit and its non_grav_recovery axis and panel are deleted.

Engineering review fixes (owner's rulings 2026-12-17, independent review at b903c7b):

- Republish is a one-time supersede, in `validation.yml`, never a rewrite. `workflow_dispatch` inputs `supersede_release` (the exact
  version) and `errata` (text) are allowed only on `refs/heads/main`, for the full catalog, when the publish gate passes, and only for
  the version `runners/rust/Cargo.toml` pins (`scripts/validate_dispatch.py supersede`, which refuses every other case by name:
  `supersede_not_on_main`, `supersede_not_dispatched`, `supersede_on_a_subset`, `supersede_gate_closed`,
  `supersede_version_not_pinned`, `supersede_without_errata`, `errata_without_supersede`). `scripts/publish-release.sh` copies the old
  release's files, no-clobber, to `releases/v<version>/superseded-<UTC date>/` (never deleted; a second supersede the same day is refused),
  then writes the new page, which carries the correction date and the errata; the post-publish check requires this run's archive
  timestamp (and `Corrected <date>`) on the served page.
- Dispatch inputs are data, never code. Every job that runs make validates them first (`scripts/validate_dispatch.py inputs`: `objects`
  by exact membership in the catalog's names, the numbers as plain numbers), they reach jobs only through `env:`, and the Makefile reads
  each as data (`override X := $(value X)` and `"$$X"` in recipes, so a `$(shell ...)` or a `"` runs and breaks nothing).
- Rows the reference engine refuses are named, not dropped: the page lists them as empyrean's own failures (counted against empyrean's
  coverage and no other tool's), `ci-check` prints them, and the dropped-row files are published under `archive/<ts>/dropped/`. Rows the
  pinned snapshot has no reference for fail `ci-check` by name. Runner records no row took (unmatched) fail `ci-check` by name and are
  listed on the page with the rows the harness refused.
- `fit-vs-jpl` is a required comparator on a full run, like a tool: absent, failed or empty fails by name.
- Every merge read of a runner value goes through a typed reader; a wrong type (a string where a float is expected) is an error by name,
  and the dropped-field ledger counts per record.
- The invariant gates expect a measurement for every (gate, tool, object) a tool ran; each missing one is named.
- Channel artifacts are staged by the exact names the job matrices imply (`scripts/stage_channels.py`); an unexpected artifact or file, a
  collision, or a missing empyrean leg is refused by name. The kernel cache is verified by sha256 against the registered dataset's
  manifest (`scripts/verify_kernel_set.py`).
- A multi-path artifact upload is preceded by `scripts/require_paths.py` over its paths. A plan row never starts from Horizons' vector:
  `build_plan` sets no start state and `apply_catalog_state` refuses by name an object with no catalog state. The mint and the reader
  check Horizons' `Target body name` against the requested object. A card's cell is the mean of its rows for empyrean and for every tool.
- The upstream seal (`scripts/seal-upstream.sh`) is a denylist of seven hosts in `/etc/hosts` (JPL, NAIF, the MPC and the ESA Gaia archive that `import grss` asks for status messages), not an egress firewall: a client that reaches
  any other host, or an address directly, is not stopped. It keeps the validation jobs off JPL, NAIF and the MPC (the three sources of the
  inputs the suite pins); it does not prove a tool talks to nobody else. No egress firewall is built (owner's ruling).

Fits are judged by the observations, not by distance from JPL's orbit (owner, 2026-12-26). `empyrean-validation score-fits`
(`src/fit_score.rs`) carries every tool's fitted orbit, and JPL's own catalog orbit, to every optical observation with the engine
(standard force model, the object's own perturber left out, never an SPK ephemeris, the non-gravitational terms the tool solved)
and writes `results/fit_scores.json`, which the report reads alone. The same method for every tool: residual = observed minus
predicted on the sky, observed positions debiased once (EFCC2020), each component clipped to 5 arcsec, averaged by station and local
observing night; the RMS is weighted by 1/(sigma^2 + 0.1^2) of the night (`weights::pinned_scoring_sigma`, plus 0.1 arcsec for errors a night shares); a row is left out for every tool
alike, and counted by cause, when its station cannot be placed or the object is closer than 0.05 au to the observer on JPL's orbit,
never because of a residual. Two sets: the `fit` set is what the fits were given (`results/od-inputs/psv`), the `unseen` set the
pinned observations dated after JPL's last observation day. empyrean is compared with a tool only where there are 15 or more
station-nights: the ratio of the RMS values and a paired sign-flip permutation test (4000 draws, a seed from the object, set and
tool), Benjamini-Hochberg at 5% over every comparison; a call needs the corrected p and a ratio beyond 5%. JPL's orbit is left out
only where JPL's model holds a term the engine does not (`src/adapter.rs`); find_orb's orbit from under half its observations stays a
placeholder, not a fit. The summary's two RMS cards read `fit_scores.json` (each row: the tool's and empyrean's median on the objects
both ran, the bar of calls over the objects), section 1.3 draws the table of objects by tool and the residuals over time from it
(the residuals are `validation_report.fits.json`, beside the page, fetched when the plot is first needed and published wherever the
page is: `scripts/publish-release.sh`, the workflow's latest and archive copies and its artifact, with a test that the lists and the
page agree), and the distance from JPL's orbit stays in the section's older tables, labelled as such. Every gap in the table has one
plain reason on its hover (`fit_page::plain_reason`, a fixed vocabulary: never a log line, a path or a flag).

`empyrean-validation coverage` (`src/coverage.rs`, `make coverage`, local only) reads scored walk files (`*.scored.jsonl`, each with
its `.agg.json` beside it) and writes `results/coverage.json`, the third card of the summary's second row: per group (asteroids,
comets, interstellar objects) the share of empyrean's predictions beyond 1, 2 and 3 sigma of the ellipse it states, the expected
share exp(-k^2/2), and a 95% interval from resampling the objects (4000 draws, fixed seed). A prediction counts only when it is not in
the fit's sample, carries none of `same_night_continuation`, `d2_invalid_large_separation`, `behind_tangent_plane`, has
`pred_obs_trace_ratio >= 1`, and belongs to the arm `efcc.adap.vfc.n`. The engine version is read from the aggregates and recorded;
files from different versions are refused, and the report refuses a file whose engine is not the engine it is about (`fit_page::check_engine`),
naming both. The file also holds one row per object (group, predictions, share outside 1, 2 and 3 sigma); section 4.2 (4.3 where
"Predictive power" is 4.2) prints them, worst at 3 sigma first, and the card is titled "Partial-arc predictions outside empyrean's stated
ellipse" because the predictions come from fits to partial arcs. Without the file the summary shows the Uncertainty card there.

Summary cards (owner, 2026-12-21; `src/report/cards.rs`, `src/report/summary.rs`): a row prints the
tool's median and, beside it, empyrean's median on the same objects; p90 is the tick and is in the
row's disclosure. empyrean's headline leaves out the objects the run's merged rows mark unsupported
for empyrean (read off the rows, never named in code), and the Details name them. A cell whose two
values differ by under 5% of the larger is a tie; closer counts show closer, tie and farther. One
σ_eq on every surface: the Cartesian combined score at JPL's epoch the orbit-determination card (no longer in the summary where
the fit scores are; its data is in section 1.3's tables and Part 2)
reads (`unify_sigma_eq`); a run with none shows no σ_eq and s12 says why on hover, an object with none has none. It is
the same 6-degree-of-freedom √(d²/6) under Σ_fit + Σ_JPL, so the χ(6)/√6 expectations and the
99.73% bound (σ_eq ≤ 1.83) apply to it unchanged. σ_eq is withheld, with the run's radar counts as
the reason, on objects whose JPL fit used radar. Each tool's gravity model is declared once
(`GRAVITY_MODELS`, held to the registry by a test) and printed in the tool's section at the end.
Rule 5 holds for every fact the summary dropped: each is on a card row, in a Details table, in a
cell's hover below Part 1 or in a runner's section.

Page layout (owner, 2026-12-25; `src/report/runners.rs`): the report is plots and tables. How a number
was made is in one section per runner at the end, empyrean first: the calls the runner times, the
configuration the run recorded (a long value by its head, the whole of it on hover), the rows it did not
run and its caveats, one short sentence each. Caveats a tool's contract states (terms it cannot hold, a
start it cannot make, a gravity-only fit) are derived from the contract. A section the run holds nothing
for is not drawn, and empyrean's caveats say what was not measured.

## Core runner refs whose `od_converged` is the acceptance verdict

Owner's ruling of 2026-12-20. The core channel's `od_converged` is written by the `validate-core` runner, and
at the runner ref `pin/v0.11.1-validate` (empyrean-core v0.11.1 plus runner-only changes) it holds the engine's
fit-acceptability verdict (`acceptability.fit_acceptable`), not convergence, and the runner has no
`orbit_determination_radar` arm (it writes the plan's radar row back empty, with its own note). For a listed
runner ref the OD convergence matrix shows a core row with `od_converged = false` that carries a complete fit
(`od_iterations`, `od_rms_combined_arcsec`) as a flagged fit (a fit, never a failure), and shows the core radar
rows as not attempted with the runner's own text. `ci-check` counts a flagged fit toward the convergence floor
and prints the count (`n_flagged` in the summary) as a NOTE. For any other ref the flag is read as written, so a new pin
ref renders as written until the owner adds it.

The ref the report reads is Cargo.toml's `[package.metadata.empyrean-validation] reference-core-ref`, compiled in
at build time by `build.rs` (a missing, empty or duplicated table or key fails the build). It is the same ref the
workflow builds the core runner from (`.github/actions/engine-setup`), and `scripts/check-reference-core.sh`
guarantees that ref differs from the distribution's core tag only in Cargo.toml and `src/bin/`. The list is one
constant, `CORE_ACCEPTANCE_VERDICT_REFS` in `src/report.rs`; the gate is `core_runner_records_acceptance_verdict`.
Changing the list needs the owner.

## Named skip-conditional tests

`python-tests.yml` runs the tool-free suites with `-rs` and pipes the output through `scripts/check_skips.py`, which fails on any
skip not listed here (path and reason). Each named skip runs un-skipped where its tool or data is installed: a tool's runner suite in
that tool's leg (`make test-runner`, which fails a leg that skips), `runners/sunstate` and `runners/rust` kernel tests in `prep`.

- `runners/oorb/tests/test_run_oorb.py`: "set OORB_DATA_DIR and FIXTURES_PSV" (runs in the oorb leg)
- `runners/oorb/tests/test_agreement.py`: "set OORB_DATA_DIR; build the CLI and the patched pyoorb" (runs in the oorb leg, where setup.sh builds both)
- `runners/oorb/tests/test_pyoorb_patch.py`: "oorb source not built (make setup-oorb)" (runs in the oorb leg, against the pinned source)
- `runners/findorb/tests/test_findorb_common.py`: "find_orb source not built" (runs in the findorb leg, where setup.sh builds the source)
- `runners/layup/tests/test_run_layup.py`: "could not import 'pandas'" (runs in the layup leg)
- `runners/kete/tests/test_ades_psv.py`: "set KETE_DATA_DIR" (runs in the kete leg)
- `runners/kete/tests/test_kete_cache.py`: "set KETE_DATA_DIR" (runs in the kete leg)
- `runners/kete/tests/test_run_kete.py`: "set KETE_DATA_DIR" (runs in the kete leg)
- `runners/jorbit/tests/test_jorbit_offline.py`: "jorbit not installed" (runs in the jorbit leg)
- `runners/jorbit/tests/test_run_jorbit.py`: "set JORBIT_DATA_DIR" (runs in the jorbit leg)
- `runners/cli/tests/test_drive_products.py`: "cli binary or data dir unavailable (offline unit tests still run)" (runs in the cli channel leg, `make test-channel-runner`)
- `runners/cli/tests/test_drive_products.py`: "cli binary / data dir / 2018 LA fixture unavailable" (runs in the cli channel leg, `make test-channel-runner`)
- `runners/cli/tests/test_drive_products.py`: "cli binary or data dir unavailable" (runs in the cli channel leg, `make test-channel-runner`)
- `runners/cli/tests/test_drive_products.py`: "c runner or data dir unavailable" (runs in the cli channel leg, `make test-channel-runner`)
- `runners/cli/tests/test_reps_override.py`: "daemon binary or data dir unavailable" (runs in the cli channel leg, `make test-channel-runner`)
- `runners/sunstate/tests/test_de440_sun.py`: "set DE440_BSP" (runs in prep with the registered kernel set)

## Where each test suite runs

Every suite has a job that runs it; a suite no job runs is a defect (engineering review E6).

| suite | job | note |
|---|---|---|
| `cargo test` (harness) | `rust.yml` test | no kernels |
| `cargo test --features kernel-tests` (harness) | `validation.yml` prep | registered kernel set, offline |
| `runners/rust` `cargo test` | `rust.yml` test | no kernels; the fixtures snapshot is restored first |
| `runners/rust` `cargo test --features kernel-tests` | `validation.yml` prep | the 31 unit tests and `tests/radar_regression.rs` that build an engine context |
| `runners/adam-core-rust` `cargo test --locked` | `rust.yml` build-lint | |
| `scripts/tests` | `python-tests.yml` | |
| `runners/{toolinputs,orbfit,oorb,findorb,sigmafill,layup,kete,jorbit,assist,cli,sunstate}/tests` | `python-tests.yml` | tool-free; skips checked by `scripts/check_skips.py` |
| `runners/{findorb,oorb,orbfit,kete,jorbit,assist,layup,grss}/tests` | the external legs, `make test-runner TOOL=<tool>` | tool installed; a skip fails the leg |
| `runners/{python,c,cli}/tests` | the empyrean channel legs, first leg of each channel, `make test-channel-runner` | wheel and engine library installed; a skip fails the leg |
| `runners/sunstate/tests` (DE440 cases) | `validation.yml` prep | `DE440_BSP` set; a skip fails the step |
| `scripts/tests` marked `needs_build` | `validation.yml` prep | after `make build`; a skip fails the step; `python-tests.yml` deselects them |

Every pytest run, in a workflow step or a Makefile recipe, goes through `make ensure-test-deps PY=<interpreter>` first
(`scripts/ensure_test_deps.sh`), which installs `scripts/requirements-test.txt` (the one pinned pytest, 9.0.3) into that
interpreter: its own pip, else `uv pip` for a pip-less `uv venv`; an interpreter that can take neither is refused by name.
No setup script and no wheel venv installs test tools, and `scripts/tests/test_ensure_test_deps.py` fails any step or recipe
that runs pytest without the helper. The tool-free suites' own packages are `scripts/requirements-python-tests.txt`.
`scripts/local-gate.sh` runs the same commands locally, each in a fresh environment.
