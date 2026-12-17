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
| 3 | Every tool has one adapter in the harness: a declared contract, `convert_inputs` and `convert_outputs` (either an explicit identity, a claim the known-answer tests cover), through the empyrean engine. | `src/adapter.rs` (`ToolContract`, `ToolAdapter`, `ADAPTERS`), tests `adapter::tests` (a registered tool or a `runners/` directory with no adapter fails; an identity claim on a non-catalog basis fails; labels that differ from the contract are refused by name). | enforced for ASSIST, find_orb, OpenOrb, OrbFit, layup, GRSS, adam-core (Python, Rust), kete, jorbit and the five empyrean channels |
| 4 | Every comparison with Horizons is made by the harness, at the same instant: a native epoch (state or sky) more than the larger of 50 microseconds and half the tool's printed step from the reference refuses that row by name (the tool's other rows go on). A printed value rounds to within half its step, so half the step is the resolution the owner's ruling means: 432 us for OpenOrb's propagated epoch (8 decimals), 4.3 us for its UTC ephemeris epoch (10 decimals), under the floor for the rest. | `src/adapter.rs` `epoch_tolerance_us` and `sky_epoch_tolerance_us`, `src/bin/cli.rs` `convert_native_results` (refusals ride `ComparatorOutcome::refused`), the `native_epoch` gate; tests `every_converting_merge_refuses_...`, `sky_epochs_are_checked_...`, `every_tool_tolerance_is_max_50_us_and_half_the_printed_step`. | enforced. Tools whose epoch is their own: ASSIST (the simulation clock, formed `epoch + (sim.t - t0)`), GRSS (`sim.t`, state only), kete (`state.jd`, 40 us step, state only), adam-core and adam-core-rust (the coordinates' time, state and sky), OpenOrb (printed MJD TT and UTC). jorbit, and the sky of GRSS and kete, evaluate at the requested instant and report no independent epoch: listed "not independently checkable" by ci-check, never passed. |
| 5 | A tool is asked for its fit at the catalog epoch only where that costs it no convergence; otherwise the fit is carried and labelled with the days carried and the model. | `runners/grss/run_grss.py` `_fit_epoch`, `src/jpl_fit.rs` `fit_note`, test `a_carried_fit_says_how_far_...`. | enforced |
| 6 | ci-check invariants on every run, each failure named by tool, object and value: at dt = 0 every tool equals the catalog state within conversion precision; the catalog state is within 10 m of Horizons at the catalog epoch; every native epoch matches its reference. | `src/invariants.rs`; `merge-external` writes `<merged>_invariants.json`, `ci-check --invariants` fails on any violated measurement and on a gate that measured nothing; tests plant a violation of each gate. | enforced |

Declared (owner's list, 2026-12-15): `runners/rust` has no Python tests. Its `tests/` directory holds
Rust integration tests (`radar_regression.rs`), run by `cargo test` in that crate; the gate script
runs that and records the declaration, and a pytest "nothing collected" (exit 5) is a failure, never a
pass. `runners/adam-core` has real Python tests that import adam-core and fail by name when it is absent.

Epoch independence: jorbit evaluates at the requested instant and reports no independent epoch; its
native-epoch rows are listed "not independently checkable" by ci-check, never passed. GRSS (`sim.t`),
kete (`state.jd`), adam-core (the coordinates' time), adam-core-rust (`own_times`) and ASSIST (the
simulation clock) take their epoch from the tool's own output object, each proved by a runner test.
kete writes no covariance (`fit_covariance = false` in its contract).

Merge guard (C9): every runner record is checked at read for two records with one identity, refused by
name; a plan row's OD pair (plain and method-tagged) is keyed by its tag so each record lands on exactly
one row; the runner's own fields (timestamp, source_version, notes, force_model, epochs of its pass) are
carried on the row under the tool's name (`tool_run`), never exempted; `ic_*`, `ref_*` and the other plan
echoes are accepted only while equal to the plan's value; a record no row took is named unmatched.

Open: GRSS 4.6.0 (DT term; its macOS wheel does not load) and a newer OrbFit image (no changelog found)
are not adopted. Several suites still have skip-conditional tests (the gate prints their skips with -rs).

Owner-approved exemption (2026-12-15): `scripts/horizons_mint.py` is exempt from `test_no_upstream_fetch` (the suite's own Horizons client); the guard test `test_no_validation_job_invokes_the_horizons_mint_client` fails if any job outside `mint-inputs.yml` invokes it.

The Horizons mint uses the suite's own client (`scripts/horizons_mint.py`, tests
`scripts/tests/test_horizons_mint.py`), never the engine under test.

Horizons input and printed epochs (owner's ruling 2026-12-16, after rehearsal 2 run 49902876909 refused 5
of 119 Encke entries). Horizons parses a Julian-date TLIST into a binary64 float and computes at the
nearest double, which lies on a 40.23 microsecond grid at JD 2.46e6, so a JD input is computed up to 20.1
microseconds from the instant sent. A modified-Julian-date input is not quantized so (measured within
0.7 microseconds, live probe 2026-12-16; recorded in `fixtures/known-answers/horizons-probe/`). So the mint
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
recorded responses: the MJD rows pass and the same instants as Julian dates (30.24 us apart, measured 0.000 us)
fail by name. The rehearsal-1 fixtures in `fixtures/known-answers/horizons/` are JD-input mints, kept for the
reader's parse tests (README there) until MJD-input mints replace them.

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
`src/report/cards.rs`, `src/bin/cli.rs`; real responses in `fixtures/known-answers/horizons-span/`.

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
