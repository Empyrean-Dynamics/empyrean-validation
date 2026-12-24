"""Every test that builds an engine context or reads the kernel set is behind the `kernel-tests`
cargo feature; no test is ignored or skipped.

`cargo test` (rust.yml, every PR) runs without the feature and with no kernel set, so a test that
needs one fails there by name. `cargo test --features kernel-tests` runs in the validation `prep`
job, the only job with the read-only token and the restored kernels. This scan is the static half
of that guard (the run without kernels is the dynamic half).
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
# Textual signs a test builds an engine context or reads the kernel set directly.
KERNEL_TOKENS = (
    "from_data_dir",
    "offline_context()",
    "EMPYREAN_DATA_DIR",
    "offline_ctx()",
    "ContextEngine(&ctx)",
    # the rust runner's test helpers that build the context or load an object through it
    "test_ctx()",
    "snapshot_data(",
)


def rust_files():
    """The harness and the rust runner (whose 31 context-building tests no job ran, review E6)."""
    return sorted(p for d in ("src", "tests", "runners/rust/src", "runners/rust/tests") for p in (ROOT / d).rglob("*.rs"))


def blank_strings(text):
    """The text with comments and the contents of string and char literals blanked (same length),
    so braces inside them do not count. A small Rust lexer: line and block comments, "..." and
    r#"..."# strings, 'c' chars (a `'` that is a lifetime has no closing quote and is kept)."""
    out = list(text)
    n, i = len(text), 0

    def blank(a, b):
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            blank(i, j)
            i = j
        elif c == "r" and re.match(r'r#*"', text[i : i + 12]) and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            h = re.match(r"r(#*)\"", text[i:]).group(1)
            end = '"' + h
            j = text.find(end, i + 2 + len(h))
            j = n if j < 0 else j + len(end)
            blank(i + 1, j)
            i = j
        elif c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            blank(i + 1, j)
            i = j + 1
        elif c == "'":
            m = re.match(r"'(?:\\.[^']{0,8}|[^'\\\n])'", text[i:])
            if m:
                blank(i + 1, i + m.end() - 1)
                i += m.end()
            else:
                i += 1
        else:
            i += 1
    return "".join(out)


def spans(text, open_pat):
    """(start, end) character spans of the `{...}` block that follows each match of `open_pat`."""
    out = []
    code = blank_strings(text)
    for m in re.finditer(open_pat, code):
        i = code.index("{", m.end())
        depth, j = 0, i
        while j < len(code):
            if code[j] == "{":
                depth += 1
            elif code[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        out.append((m.start(), j))
    return out


def attr_block(text, pos):
    """The consecutive attribute and comment lines around the item whose first attribute (or
    keyword) starts at `pos`: those above it and those between it and its `fn` / `mod`."""
    lines = text.splitlines()
    n = text[:pos].count("\n")  # the line of pos
    is_attr = lambda l: l.lstrip().startswith(("#[", "//"))
    lo = n
    while lo > 0 and is_attr(lines[lo - 1]):
        lo -= 1
    hi = n
    while hi + 1 < len(lines) and is_attr(lines[hi + 1]):
        hi += 1
    return "\n".join(lines[lo : hi + 1])


def gated(text, pos):
    """Whether the item at `pos` carries cfg(feature = "kernel-tests") directly or through an
    enclosing `mod` that does."""
    if '#![cfg(feature = "kernel-tests")]' in text:
        return True  # the whole file (an integration test crate)
    if 'feature = "kernel-tests"' in attr_block(text, pos):
        return True
    for s, e in spans(text, r"\bmod\s+\w+\s*"):
        if s < pos < e and 'feature = "kernel-tests"' in attr_block(text, s):
            return True
    return False


def test_every_test_that_builds_a_context_or_reads_the_kernels_is_behind_the_feature():
    offenders = []
    checked = 0
    for p in rust_files():
        text = p.read_text()
        for m in re.finditer(r"#\[test\]", text):
            fn = re.compile(r"\bfn\s+(\w+)").search(text, m.end())
            s, e = spans(text[m.end():], r"\bfn\s+\w+")[0]
            body = text[m.end() + s : m.end() + e]
            checked += 1
            if any(t in body for t in KERNEL_TOKENS) and not gated(text, m.start()):
                offenders.append(f"{p.relative_to(ROOT)}: {fn.group(1)}")
    assert checked > 400, checked
    assert not offenders, "tests that need the kernel set but are not behind `kernel-tests`:\n  " + "\n  ".join(offenders)


def test_the_scan_catches_an_ungated_kernel_test_and_passes_a_gated_one():
    ungated = '#[test]\nfn a() {\n    let c = offline_context().unwrap();\n}\n'
    gated_t = '#[cfg(feature = "kernel-tests")]\n#[test]\nfn a() {\n    let c = offline_context().unwrap();\n}\n'
    assert not gated(ungated, ungated.index("#[test]"))
    assert gated(gated_t, gated_t.index("#[test]"))
    mod_t = '#[cfg(feature = "kernel-tests")]\nmod m {\n    #[test]\n    fn a() { offline_context(); }\n}\n'
    assert gated(mod_t, mod_t.index("#[test]"))


def test_no_test_is_ignored_or_skipped():
    offenders = [
        f"{p.relative_to(ROOT)}:{i}"
        for p in rust_files()
        for i, line in enumerate(p.read_text().splitlines(), 1)
        if re.match(r"\s*#\[ignore", line)
    ]
    assert not offenders, f"`#[ignore]` hides a test: {offenders}"


def test_the_feature_exists_and_needs_only_the_distribution_feature():
    cargo = (ROOT / "Cargo.toml").read_text()
    assert re.search(r'^kernel-tests\s*=\s*\["distribution"\]', cargo, re.M)


def test_the_rust_runner_has_the_feature_and_its_tests_run_in_a_job():
    cargo = (ROOT / "runners" / "rust" / "Cargo.toml").read_text()
    assert re.search(r"^kernel-tests\s*=\s*\[\]", cargo, re.M)
    rust_yml = (ROOT / ".github" / "workflows" / "rust.yml").read_text()
    after = rust_yml.split("Unit tests (rust runner, no kernel set)", 1)[1].split("\n      - name:", 1)[0]
    assert "working-directory: runners/rust" in after and "cargo test" in after and "kernel-tests" not in after
    prep = (ROOT / ".github" / "workflows" / "validation.yml").read_text().split("\n  prep:\n", 1)[1].split("\n  reference:\n", 1)[0]
    step = prep.split("Kernel tests (rust runner", 1)[1].split("\n      - name:", 1)[0]
    assert "working-directory: empyrean-validation/runners/rust" in step
    assert "cargo test --features kernel-tests" in step and 'EMPYREAN_OFFLINE: "1"' in step
    # No new token: the step sits inside prep's existing grant and mints nothing.
    assert "id-token" not in step and "google-github-actions/auth" not in step
