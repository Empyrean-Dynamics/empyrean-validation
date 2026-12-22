"""No validation job reaches JPL, NAIF or the MPC.

Owner ruling (bead empyrean-qf03y): those hosts publish the products the suite
reads, and every one of those products comes into a validation run from our own
buckets (the inputs snapshot, the registered kernel set, the third-party tool
set), minted by the manual mint-inputs run, which is the only workflow allowed
to reach them. These tests read the files that make up a run (no YAML
dependency) and fail on each way to break that:

  * a JPL (ssd.jpl.nasa.gov, ssd-api.jpl.nasa.gov), NAIF (naif.jpl.nasa.gov) or
    MPC (*minorplanetcenter.net) URL in the workflows, the actions, the
    Makefile, the scripts or the runner setup files, outside mint-inputs.yml,
    full-line comments (provenance) and the named exemptions below;
  * an engine job that does not seal those hosts before its first setup step;
  * an external leg that seals late without being on the allowlist, or a
    change to the allowlist that the workflow and this file do not both make.

The allowlist names the external tools whose setup or import still fetches
from one of these hosts. It can only shrink: CEILING is the list as it stood
when the rule was written, and a tool outside it fails here.
"""

import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
WF = ROOT / ".github" / "workflows"
ACTIONS = ROOT / ".github" / "actions"
VALIDATION = (WF / "validation.yml").read_text()
SEAL = ROOT / "scripts" / "seal-upstream.sh"

# The external tools that still fetch from JPL, NAIF or the MPC, with what they
# fetch. Each would be sealed after its setup instead of before it. Every tool
# now reads its files from the third-party tool set, so the list is empty.
ALLOWLIST: dict[str, str] = {}
# The list may lose tools, never gain one: it is empty and stays so.
CEILING: frozenset[str] = frozenset()

HOSTS = ("ssd.jpl.nasa.gov", "ssd-api.jpl.nasa.gov", "naif.jpl.nasa.gov", "minorplanetcenter.net")
# A URL: a scheme, or a host followed by a path. A host named in prose ("reads
# them from ssd.jpl.nasa.gov") is neither and is not a fetch.
URL_RE = re.compile(
    r"(?:(?:https?|ftp)://(?:[\w-]+\.)*(?:" + "|".join(re.escape(h) for h in HOSTS) + r"))"
    r"|(?:(?<![\w.-])(?:[\w-]+\.)*(?:" + "|".join(re.escape(h) for h in HOSTS) + r")/)"
)

ENGINE_JOBS = ["prep", "reference", "reference-heavy", "assemble", "assemble-final", "empyrean", "empyrean-heavy", "reduce"]


# Named exemptions: the suite's own Horizons client (owner-approved 2026-12-15) and the MPC and
# radar pull (owner ruling 2026-12-21: the mint pulls everything, on one date, by hand). They are
# the only code that reaches those hosts for the snapshot. They are invoked by the manual
# mint-inputs workflow and by nothing else (see the guard test below).
MINT_CLIENT = "horizons_mint.py"
MINT_CLIENTS = (MINT_CLIENT, "mpc_mint.py")
# The local mint (`make mint-inputs`) records the four endpoints its clients read in its local
# manifest's provenance, as the workflow's assemble job does; it makes no request itself.
LOCAL_MINT_SCRIPT = "mint_local.sh"
MINT_CLIENT_REASON = "the suite's own mint clients; run only by mint-inputs.yml"


def scanned_files():
    files = [p for p in WF.glob("*.yml") if p.name != "mint-inputs.yml"]
    files += sorted(ACTIONS.rglob("*.yml"))
    files.append(ROOT / "Makefile")
    files += sorted(
        p for p in (ROOT / "scripts").glob("*") if p.suffix in (".py", ".sh") and p.name not in (*MINT_CLIENTS, LOCAL_MINT_SCRIPT)
    )
    files += sorted((ROOT / "runners").glob("*/setup.sh"))
    files += sorted((ROOT / "runners").glob("*/stage_data.py"))
    files += sorted((ROOT / "runners").glob("*/*_offline.py"))
    return files


def upstream_urls(path):
    text = path.read_text()
    exempt: set[int] = set()  # no Makefile recipe is exempt: there is no local mint
    hits = []
    for i, ln in enumerate(text.splitlines()):
        if ln.lstrip().startswith("#") or i in exempt:
            continue
        for m in URL_RE.finditer(ln):
            hits.append(f"{path.relative_to(ROOT)}:{i + 1}: {m.group(0)}")
    return hits


def jobs(text):
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\n", body, flags=re.MULTILINE)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}


def steps(job_text):
    """The job's steps in order, each as its text."""
    body = job_text.split("\n    steps:\n", 1)[1]
    return [s for s in re.split(r"^      - ", body, flags=re.MULTILINE)[1:]]


def is_checkout(step):
    return "uses: actions/checkout@" in step


def is_seal(step):
    return "./scripts/seal-upstream.sh" in step


def test_the_url_scan_catches_a_fetch_and_passes_prose():
    for bad in (
        "curl -o x https://ssd.jpl.nasa.gov/ftp/eph/planets/x.440",
        'NAIF="https://naif.jpl.nasa.gov/pub/naif/generic_kernels"',
        "wget naif.jpl.nasa.gov/pub/naif/x.bsp",
        "requests.get('https://data.minorplanetcenter.net/api/obscodes')",
        "https://ssd-api.jpl.nasa.gov/sbdb.api",
    ):
        assert URL_RE.search(bad), bad
    for ok in ("staged from ssd.jpl.nasa.gov's names", "storage.googleapis.com/x", "HOSTS=(naif.jpl.nasa.gov)"):
        assert not URL_RE.search(ok), ok


def test_no_run_file_names_a_jpl_naif_or_mpc_url():
    hits = [h for p in scanned_files() for h in upstream_urls(p)]
    assert not hits, "a validation run would reach JPL, NAIF or the MPC:\n  " + "\n  ".join(hits)


def test_the_scan_covers_the_files_that_used_to_fetch():
    names = {str(p.relative_to(ROOT)) for p in scanned_files()}
    for needed in (
        ".github/workflows/validation.yml",
        ".github/actions/engine-setup/action.yml",
        "Makefile",
        "scripts/seal-upstream.sh",
        "runners/assist/setup.sh",
        "runners/grss/setup.sh",
        "runners/findorb/setup.sh",
    ):
        assert needed in names, needed
    assert ".github/workflows/mint-inputs.yml" not in names


def test_the_allowlist_only_shrinks_and_the_workflow_agrees():
    assert set(ALLOWLIST) <= CEILING, f"the upstream-fetch allowlist grew: {sorted(set(ALLOWLIST) - CEILING)}"
    m = re.search(r"^  UPSTREAM_FETCH_ALLOWLIST: '(\[.*\])'$", VALIDATION, re.MULTILINE)
    assert m, "the workflow env names no UPSTREAM_FETCH_ALLOWLIST"
    assert sorted(json.loads(m.group(1))) == sorted(ALLOWLIST), "the workflow's allowlist and this file's disagree"


def test_every_engine_job_seals_all_seven_hosts_before_any_setup():
    all_jobs = jobs(VALIDATION)
    for name in ENGINE_JOBS:
        st = steps(all_jobs[name])
        i = next(i for i, s in enumerate(st) if is_checkout(s))
        for before in st[:i]:
            run = before.split("run:", 1)[-1] if "run:" in before else "uses"
            cmds = [ln.strip() for ln in run.splitlines() if ln.strip() and ln.strip() != "|" and not ln.strip().startswith("#")]
            assert cmds and all(c.startswith("echo ") for c in cmds), f"{name}: only logging may precede the checkout and the seal"
        assert is_seal(st[i + 1]), f"{name}: the step after the checkout must be the seal"
        assert re.search(r"run: \./scripts/seal-upstream\.sh\s*$", st[i + 1], re.MULTILINE), f"{name}: an engine job seals all seven hosts"
        assert sum(is_seal(s) for s in st) == 1, f"{name}: one seal, before setup"


def test_external_legs_seal_before_setup_unless_allowlisted():
    st = steps(jobs(VALIDATION)["external"])
    assert is_checkout(st[0])
    early, late = st[1], [s for s in st if is_seal(s)]
    assert is_seal(early), "an external leg seals right after its checkout"
    assert "if: ${{ !contains(fromJSON(env.UPSTREAM_FETCH_ALLOWLIST), matrix.tool) }}" in early
    assert re.search(r"run: \./scripts/seal-upstream\.sh\s*$", early, re.MULTILINE), "the early seal covers all seven hosts"
    assert len(late) == 2
    late = late[1]
    assert "if: ${{ contains(fromJSON(env.UPSTREAM_FETCH_ALLOWLIST), matrix.tool) }}" in late
    names = [s.split("\n", 1)[0] for s in st]
    i_setup = next(i for i, n in enumerate(names) if n.startswith("name: Setup ${{ matrix.tool }}"))
    i_run = next(i for i, n in enumerate(names) if n.startswith("name: Run ${{ matrix.tool }}"))
    i_late = st.index(late)
    assert i_setup < i_late < i_run, "the allowlisted tools seal after setup and before the run"
    assert re.search(r"run: \./scripts/seal-upstream\.sh\s*$", late, re.MULTILINE), "the late seal covers all seven hosts too"
    assert "--allow-naif" not in VALIDATION, "no leg leaves NAIF open"


def test_the_seal_script_always_covers_all_seven_hosts():
    text = SEAL.read_text()
    hosts = re.search(r"HOSTS=\(\n(.*?)\n\)", text, re.DOTALL).group(1).split()
    assert sorted(hosts) == sorted(
        [
            "ssd.jpl.nasa.gov",
            "ssd-api.jpl.nasa.gov",
            "naif.jpl.nasa.gov",
            "data.minorplanetcenter.net",
            "minorplanetcenter.net",
            "www.minorplanetcenter.net",
            # `import grss` asks the ESA Gaia archive for its status messages (astroquery.gaia).
            "gea.esac.esa.int",
        ]
    )
    assert "HOSTS+=" not in text and "--allow-naif" not in text, "the seal has no way to leave a host open"


def test_find_orb_assist_and_grss_read_the_third_party_set():
    setup = (ACTIONS / "engine-setup" / "action.yml").read_text()
    assert "linux_p1550p2650.440" not in "\n".join(ln for ln in setup.splitlines() if not ln.lstrip().startswith("#"))
    make = (ROOT / "Makefile").read_text()
    assert "ASSIST_DATA_DIR ?= $(DATA_DIR)/third-party/assist" in make
    assert "FINDORB_DATA_DIR ?= $(DATA_DIR)/third-party/findorb" in make
    assert "GRSS_DATA_DIR ?= $(DATA_DIR)/third-party/grss" in make
    for tool in ("assist", "grss"):
        text = (ROOT / "runners" / tool / "setup.sh").read_text()
        code = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
        assert "curl" not in code and "wget" not in code, f"{tool}'s setup downloads"
    restore = re.search(r"- name: Restore the third-party tool set\n\s+if: (.*)\n", VALIDATION.split("\n  external:\n", 1)[1]).group(1)
    for tool in ("layup", "assist", "findorb", "grss"):
        assert f'"{tool}"' in restore, f"the {tool} leg does not restore the third-party set"


def test_the_grss_setup_stages_every_table_grss_would_download_from_its_folder():
    """GRSS's debiasing table and observatory tables come from its folder of the
    third-party tool set, copied under the package directory where GRSS opens them;
    nothing in the setup fetches them, and the run checks each by name."""
    text = (ROOT / "runners" / "grss" / "setup.sh").read_text()
    code = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    for name, under in (("bias.dat", "debias/lowres_data"), ("codes.json", "fit"), ("special_codes.json", "fit")):
        assert re.search(rf'stage_from_set "{re.escape(name)}"\s+"{re.escape(name)}"\s+"\$GRSS_PKG/{under}"', code), name
    for fetch in ("get_debiasing_data", "_download_codes_file", "import grss", "from grss"):
        assert fetch not in code, f"runners/grss/setup.sh still runs {fetch}"
    run = (ROOT / "runners" / "grss" / "run_grss.py").read_text()
    for rel in ("debias/lowres_data/bias.dat", "fit/codes.json", "fit/special_codes.json"):
        assert f'"{rel}"' in run, f"run_grss.py does not check {rel}"
    restore = VALIDATION.split("\n  external:\n", 1)[1]
    sentinels = re.search(r'grss\)\s+dirs="grss";\s+need="([^"]+)"', restore).group(1).split()
    assert {"grss/bias.dat", "grss/codes.json", "grss/special_codes.json"} <= set(sentinels)


def test_the_grss_setup_never_imports_grss_with_its_shell_outs_live():
    """`import grss` runs grss.utils.initialize(), which shells out to get_kernels.py
    and pulls the full kernel set from NAIF and the SSD (and replaces a day-old
    earth_latest.bpc with NAIF's). The setup finds the package with find_spec, and
    the one import it keeps (the observatory-codes step) neuters os.system first."""
    text = (ROOT / "runners" / "grss" / "setup.sh").read_text()
    code = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    assert any("importlib.util.find_spec(\"grss\")" in ln for ln in code), "the setup locates grss without importing it"
    for i, ln in enumerate(code):
        if re.search(r"\bimport grss\b|from grss\b|grss\.utils as", ln):
            guarded = any("os.system = lambda" in prev for prev in code[max(0, i - 3) : i])
            assert guarded, f"runners/grss/setup.sh imports grss with its shell-outs live: {ln.strip()}"


def test_adam_core_rust_reads_only_its_third_party_folder_by_explicit_path():
    """adam-core's Rust API resolves data through a chain that ends in a fetch from
    PyPI (adam_core_rs_kernel_data's Resolver). The runner never calls it: every
    file comes from the adam-core-rust folder of the third-party tool set by an
    explicit path, adam_assist's resolver feature is off, the run sets
    ADAM_CORE_KERNEL_OFFLINE=1, and the leg restores (or, under act, copies) that
    folder with every file it opens."""
    make = (ROOT / "Makefile").read_text()
    assert "ADAM_CORE_RUST_DATA_DIR ?= $(DATA_DIR)/third-party/adam-core-rust" in make
    assert "ADAM_CORE_KERNEL_OFFLINE=1 ADAM_CORE_KERNEL_PYTHON= $(ADAM_CORE_RUST_BIN)" in make
    runner = ROOT / "runners" / "adam-core-rust"
    setup = "\n".join(ln for ln in (runner / "setup.sh").read_text().splitlines() if not ln.lstrip().startswith("#"))
    assert "curl" not in setup and "wget" not in setup, "the setup downloads"
    cargo = (runner / "Cargo.toml").read_text()
    assert 'adam_assist = { version = "=0.7.0", default-features = false }' in cargo, "adam_assist's resolver feature is on"
    src = "\n".join(
        ln for p in sorted((runner / "src").glob("*.rs")) for ln in p.read_text().splitlines() if not ln.lstrip().startswith("//")
    )
    for call in ("from_default_kernels", "Resolver::", "setup_spice_backend", "assist_ephemeris_paths", "default_spice_kernel_paths", "obscodes_json("):
        assert call not in src, f"the runner reaches adam-core's resolver through {call}"
    assert 'set_var("ADAM_CORE_KERNEL_OFFLINE", "1")' in src
    external = VALIDATION.split("\n  external:\n", 1)[1]
    restore = re.search(r"- name: Restore the third-party tool set\n\s+if: (.*)\n", external).group(1)
    assert '"adam-core-rust"' in restore, "the adam-core-rust leg does not restore the third-party set"
    sentinels = set(re.search(r'adam-core-rust\)\s+dirs="adam-core-rust";\s+need="([^"]+)"', external).group(1).split())
    needed = {
        "adam-core-rust/" + n
        for n in ("latest_leapseconds.tls", "de440.bsp", "earth_200101_990827_predict.bpc", "earth_620120_240827.bpc",
                  "earth_latest_high_prec.bpc", "earth_assoc_itrf93.tf", "obscodes_extended.json", "sb441-n16.bsp", "bias.dat")
    }
    assert sentinels == needed, sentinels ^ needed


def test_no_validation_job_invokes_the_horizons_mint_client():
    """The exemption holds only while nothing but mint-inputs.yml runs the client."""
    for client in MINT_CLIENTS:
        assert (ROOT / "scripts" / client).is_file(), MINT_CLIENT_REASON
        offenders = [
            f"{p.relative_to(ROOT)}"
            for p in [*WF.glob("*.yml"), *ACTIONS.rglob("*.yml"), ROOT / "Makefile"]
            if p.name != "mint-inputs.yml"
            and any(client in ln and not ln.lstrip().startswith("#") for ln in p.read_text().splitlines())
        ]
        assert not offenders, f"{client} is invoked outside mint-inputs.yml: {offenders}"
        # The workflow reaches the clients through the shared steps file it sources.
        assert client in (ROOT / "scripts" / "mint_steps.sh").read_text()
        assert ". scripts/mint_steps.sh" in (WF / "mint-inputs.yml").read_text()
