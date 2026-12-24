"""Every orbit-determination tool reads the observations cut to JPL's solution arc, and nothing else
reads them: the Makefile points the OD consumers at the cut directories and the history readers
(the walk-forward arms and the synthetic fixtures) at the pinned ones.

Mutation: point `FIXTURES_PSV` back at `fixtures/psv`, or the walk at `$(FIXTURES_PSV)`, and a test
here fails.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
MAKEFILE = (ROOT / "Makefile").read_text()


def test_the_od_consumers_read_the_cut_fixtures_and_the_pinned_ones_stay_pinned():
    assert "FIXTURES_PSV := $(RESULTS_DIR)/od-inputs/psv\n" in MAKEFILE
    assert "FIXTURES_PSV_RADAR := $(RESULTS_DIR)/od-inputs/psv-radar\n" in MAKEFILE
    assert "PINNED_PSV := $(ROOT)/fixtures/psv\n" in MAKEFILE
    # The history readers: windows, walk and synth use the pinned files (there is no local mint).
    for pattern in (
        r"windows[^\n]*--fixtures-dir \$\(PINNED_PSV\)",
        r"walk --manifest \$\(WALK_MANIFEST\)[^\n]*--fixtures-dir \$\(PINNED_PSV\)",
    ):
        assert re.search(pattern, MAKEFILE), pattern


def test_the_cut_radar_folder_is_where_the_channel_runners_look_for_it():
    """The rust, python and cli runners take the optical folder and read the radar one as its
    sibling `psv-radar`. The first cut layout named it `psv-radar-od`: no runner found it, and the
    channels' radar fits were gone (hosted run 51205567358). Mutation: rename either folder, or
    leave one out of the plan artifact the legs download, and this fails."""
    def var(name):
        return pathlib.PurePosixPath(re.search(rf"^{name} := (\S+)$", MAKEFILE, re.M).group(1))

    optical, radar = var("FIXTURES_PSV"), var("FIXTURES_PSV_RADAR")
    assert radar == optical.parent / "psv-radar"
    for rel, look in {
        "runners/rust/src/runner.rs": '.map(|p| p.join("psv-radar"))',
        "runners/python/run.py": 'args.fixtures_dir.parent / "psv-radar"',
        "runners/cli/drive.py": 'args.fixtures_dir.parent / "psv-radar"',
    }.items():
        assert look in _src(rel), rel
    workflow = _src(".github/workflows/validation.yml")
    for d in (optical, radar):
        assert f"empyrean-validation/{str(d).replace('$(RESULTS_DIR)', 'results')}/*\n" in workflow, d


def test_every_od_entry_point_builds_or_checks_the_cut_fixtures_first():
    for target in (r"\$\(RUST_OD\): \$\(RUST_BIN\) \| fixtures od-fixtures",
                   r"shard-reference: .* \| fixtures od-fixtures",
                   r"\$\(OBS_TIMES\): .* \| fixtures od-fixtures",
                   r"\$\(LAYUP_OUT\): \| fixtures od-fixtures"):
        assert re.search(target, MAKEFILE), target
    # Every external tool and channel leg that reads the OD fixtures lists it beside check-plan.
    assert MAKEFILE.count("check-plan fixtures od-fixtures check-data-dir") >= 10
    # Where the harness is built the cut is made; in a prebuilt leg it is refused by name when the
    # plan artifact did not carry it.
    built = MAKEFILE.split("else\nod-fixtures: | fixtures")[1].split("endif")[0]
    assert "trim-psv" in built and "--ledger $(OD_ARCS)" in built and "test -x" in built
    prebuilt = MAKEFILE.split("ifeq ($(PLAN_PREBUILT),1)\nod-fixtures: | fixtures")[1].split("else")[0]
    assert "OD_ARCS" in prebuilt and "carries no cut OD fixtures" in prebuilt


def test_every_job_that_replays_a_plan_has_the_cut_fixtures_first():
    """A leg with PLAN_PREBUILT=1 refuses to run without the cut observations. The channel and
    external legs get them with the `plan` artifact; the heavy channel legs start before it exists
    and must cut their own. Mutation: drop the heavy legs' cut step and this fails."""
    jobs = re.split(r"^  (?=[a-z][a-z-]*:\n)", _src(".github/workflows/validation.yml").split("\njobs:\n")[1], flags=re.M)
    replaying = {}
    for job in jobs:
        m = re.search(r"^\s+(?:run: )?make run-", job, re.M)
        if m:
            before = job[: m.start()]
            replaying[job.split(":")[0]] = (
                re.search(r"download-artifact@\S+\n\s+with:\n\s+name: plan\n", before) is not None
                or re.search(r"run: make od-fixtures\b(?!.*PLAN_PREBUILT)", before) is not None)
    assert set(replaying) == {"empyrean", "empyrean-heavy", "external"}, replaying
    assert all(replaying.values()), replaying


def test_kete_is_not_handed_the_tool_inputs_sidecar_for_terms():
    kete = MAKEFILE.split("$(KETE_OUT): $(PLAN)")[1].split("\n\n")[0]
    assert "--tool-inputs" not in kete


def test_every_report_invocation_reads_the_arc_ledger():
    """The report names each object whose pinned observations do not reach JPL's arc: every
    `report` call in the Makefile passes `--od-arcs $(OD_ARCS)` (the file `trim-psv` writes).
    Mutation: drop the flag from one invocation and the counts differ."""
    calls = re.findall(r"\$\(EMP_VAL_BIN\) report \\\n(?:\t[^\n]*\\\n)+\t[^\n]*\n", MAKEFILE)
    assert len(calls) == 3, "the three report targets (report, walk report, reduce)"
    for c in calls:
        assert "--od-arcs $(OD_ARCS)" in c, c


def _src(rel):
    return (ROOT / rel).read_text()


def test_every_consumer_of_the_whole_history_reads_it_through_the_one_floor():
    """The observation floor (the first day the registered Earth-orientation file covers) is one
    function, `jpl_arc::obs_floor_day`, and one reader, `jpl_arc::read_floored_psv`. `windows`,
    `walk` and `synthesize` each read their fixtures through the reader with the floor the command
    derived; `trim-psv` cuts with the same floor. No consumer holds a day of its own.
    Mutation: read one of them with `read_to_string`, or hard-code a day, and this fails."""
    reader = {
        "src/windows.rs": "read_floored_psv(&psv, &opts.obs_floor)",
        "runners/rust/src/synth.rs": "read_floored_psv(&path, &args.obs_floor)",
        "runners/rust/src/walk.rs": "read_floored_psv(path, obs_floor)",
    }
    for rel, call in reader.items():
        assert call in _src(rel), (rel, call)
    # The commands that start them derive the floor from the registered data, each one.
    main = _src("runners/rust/src/main.rs")
    assert main.count("obs_floor_day(args.data_dir.as_deref())") == 2  # synthesize and walk
    cli = _src("src/bin/cli.rs")
    assert "obs_floor_day(None)" in cli  # windows
    assert "obs_floor_day(args.data_dir.as_deref())" in cli  # trim-psv
    # No hard-coded day outside tests: the constant is gone.
    for rel in ("src/jpl_arc.rs", "src/windows.rs", "src/bin/cli.rs", "runners/rust/src/main.rs",
                "runners/rust/src/synth.rs", "runners/rust/src/walk.rs"):
        body = _src(rel).split("#[cfg(test)]")[0]
        assert not re.search(r'"19[56]\d-\d\d-\d\d"', body), rel
        assert "OBS_FLOOR_DAY" not in body, rel


def test_the_od_fixtures_cut_hands_the_data_dir_to_the_floor():
    """`trim-psv` derives the floor from the registered kernel set the target is given
    (`DATA_DIR`), so the cut and the history readers cannot disagree."""
    built = MAKEFILE.split("else\nod-fixtures: | fixtures")[1].split("endif")[0]
    assert "--data-dir $(DATA_DIR)" in built or "$(if $(DATA_DIR),--data-dir $(DATA_DIR),)" in built
