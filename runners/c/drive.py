"""empyrean validation runner — C channel driver.

Reads a rust-channel ValidationResult JSON, replays each row through
the C executable at validation/runners/c/runner (built via `make`),
and emits a c-channel JSON in the same schema. Output `emp_pos_au`,
`emp_time_ms`, plus ephemeris/OD-specific fields are repopulated from
the C runner's stdout.

The runner protocol is one row per stdin line, prefixed with mode:
- "prop EPOCH IC[6] A1-3 G[5] FORCE TARGET DT EXCL [METHOD]"
- "eph  EPOCH IC[6] A1-3 G[5] FORCE TARGET DT OBS_CODE EXCL [METHOD]"
- "od   FORCE EXCLUDE_NAIF METHOD ADES_PATH"
- "odng FORCE EXCLUDE_NAIF ADES_PATH"

EXCL is the row's ``excluded_perturbers_naif`` (``-`` for none, else the NAIF
ids comma-separated), bound to the propagation config exactly as the core
channel applies it: on a self-perturber row it keeps the body out of its own
force model, where without it the engine serves the body's SPK instead of
integrating (a different request than the reference's).

A prop / eph orbit the engine declines comes back as ``refused
failed:<variant> <engine text>``; the row is written with
``orbit_delivered = false``, that status and the engine's text, and no
residual. An ``ok`` line carrying a non-finite position is never turned into
residuals.

This mirrors the CLI runner's protocol (validation/runners/cli/drive.py),
so both channels use the same fork-once-stream-many model.

# Per-method uncertainty axis (0.11)

Each plan row's ``propagation_uncertainty`` composite ``<method>_<arm>`` tag is
replayed through the C ABI's uncertainty surface, parsing what the engine
*delivered* (never the request) into the schema's 12 per-method fields:
``resolved_method``, ``cov_kind``, ``cov_joint_width``, ``cov_tri``,
``orbit_delivered``, ``orbit_status`` and the six ``mix_*``.

- **Propagation rows** send the tag as the trailing ``prop`` token (every
  tag, ``none`` included; only the untagged legacy row sends none). ``none``
  attaches no covariance, so its products carry only the per-orbit outcome.
  For every other tag the driver sends the row's ``input_cov`` (the object's own
  SBDB covariance and the state of the same solution) after the tag, the binary
  attaches it, runs the rung and
  appends 12 product tokens read off the delivered packed joint (``orbit_cov``),
  the per-orbit outcome (``outcomes[0]``) and — for a mixture — ``mixture_tally``,
  then an ``input_cov_source=`` echo of what it ran from, which becomes the
  row's ``input_cov_source`` (``sbdb:<orbit_id>``, or ``none``).
  A token-less response leaves all 12 fields null, byte-identical to the
  pre-widening row.
- **Ephemeris rows** send the tag as the optional trailing ``eph`` token after
  the observer, exactly like the prop line's 19th token, followed by the same seed tokens. The binary attaches the
  SBDB covariance, runs the rung and appends the same 12 product tokens read
  off the delivered ephemeris ENTRY's own packed joint (``entry.joint``), the
  per-orbit outcome (``outcomes[0]``) and the entry's PRE-RETENTION
  ``mixture_tally``. The bare ``resolved_method`` is composed with the row's arm.
  A token-less row leaves all 12 fields null, byte-identical to before.
- **OD fit rows** send the tag as the ``od`` command's METHOD token. ``-`` is
  the legacy untagged fit (first-order + non-grav recovery). A tagged fit
  returns the delivered products (``first_order`` / ``auto`` deliver; ``none``
  delivers covariance-free) or a ``refused <engine text>`` line for a method the
  engine refuses BY NAME, recorded as ``orbit_delivered = false`` with the
  refusal in ``orbit_status``.

Products NOT reachable through the C ABI at this pin are named "not produced",
never a blank or a zero:
- **Collapsed moment views** (``emp_pos_cov_au2`` / ``emp_radec_cov_arcsec2``) —
  a named gap on the prop and ephemeris rows: the C binary emits no
  Jacobian-projected 6×6. The per-method joint products themselves ARE carried
  on the ephemeris rows (above).
- **``orbit_determination_transport`` rows** — not produced on this channel at
  this pin (the core channel produces them); skipped so the report renders
  "not produced" for the cell, mirroring the rust / python / cli channels.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

_TIER_TO_INT = {"approximate": 0, "basic": 1, "standard": 2}
_AU_KM = 149_597_870.700


# The composite uncertainty-tag vocabulary, a LITERAL mirror of
# empyrean_validation::schema::uncertainty_modes (src/schema.rs): seven method
# prefixes × three detection/timing arms, spelled `<method>_<arm>`. Pinned
# against the schema by the driver's tests (the regex-on-schema.rs approach),
# so a drift in either the mirror or the schema turns the pin red. Identical to
# the cli driver's copy (runners/cli/drive.py).
_UNCERTAINTY_METHODS = (
    "none",
    "first_order",
    "second_order",
    "auto",
    "sigma_point",
    "monte_carlo",
    "gaussian_mixture",
)
_UNCERTAINTY_ARMS = (
    "detection_on",
    "detection_off",
    "detection_off_assist_default_like",
)


def _split_tag(tag: str | None) -> tuple[str | None, str | None]:
    """Split a composite ``<method>_<arm>`` tag into ``(method, arm)``, or
    ``(None, None)`` for any tag outside the vocabulary. No prefix guessing: the
    method must be a whole ``_UNCERTAINTY_METHODS`` entry and the remainder a
    whole ``_UNCERTAINTY_ARMS`` entry, so ``second_order_detection_on`` reads as
    ``second_order`` + ``detection_on``, never ``second`` + the rest.
    """
    if tag is None:
        return (None, None)
    for method in _UNCERTAINTY_METHODS:
        if tag.startswith(method) and tag[len(method) : len(method) + 1] == "_":
            arm = tag[len(method) + 1 :]
            if arm in _UNCERTAINTY_ARMS:
                return (method, arm)
    return (None, None)


def _method_of(tag: str | None) -> str | None:
    """The method prefix of a composite tag (mirrors ``uncertainty_modes::method_of``)."""
    return _split_tag(tag)[0]


def _arm_of(tag: str | None) -> str | None:
    """The arm suffix of a composite tag (mirrors ``uncertainty_modes::arm_of``)."""
    return _split_tag(tag)[1]


# The 12 per-method product fields plus the 2 collapsed moment views that travel
# with them. A c output row starts as a copy of its rust-channel input row, so
# each must be CLEARED before the c channel repopulates it from ITS OWN binary
# delivery — otherwise the input channel's products ride out under this
# channel's name (a leak). Cleared by DELETE (not set-to-null) so a token-less
# row stays byte-identical to the pre-widening output, which omitted these keys.
# The c binary emits no collapsed moment view, so emp_pos_cov_au2 /
# emp_radec_cov_arcsec2 are reset and never repopulated here (a named c gap).
# Mirrors runners/cli/drive.py `_PER_METHOD_FIELDS`.
_PER_METHOD_FIELDS = (
    "resolved_method",
    "cov_kind",
    "cov_joint_width",
    "cov_tri",
    "orbit_delivered",
    "orbit_status",
    "mix_n_components_total",
    "mix_weight_delivered",
    "mix_n_failed",
    "mix_n_unresolved",
    "mix_n_curvature_refused",
    "mix_n_sky_linearization_refused",
    "emp_pos_cov_au2",
    "emp_radec_cov_arcsec2",
)


def _reset_per_method(row: dict) -> None:
    """Delete every inherited per-method product field (and the moment views
    that travel with them) from a c output row, so the input channel's products
    never ride out under this channel's name. Delete rather than null-out so a
    token-less row serializes byte-identically to before.
    """
    for k in _PER_METHOD_FIELDS:
        row.pop(k, None)


def _method_token(r: dict) -> str | None:
    """The trailing method token for a plan row: its ``propagation_uncertainty``
    composite tag, or ``None`` for the untagged legacy row only. The ``none``
    method sends its tag too: the binary attaches no covariance for it, but
    reports the per-orbit outcome, so a ``none`` row reads ``orbit_delivered`` /
    ``orbit_status`` off the engine like every other method (the rust
    reference's rule; the python channel's too).
    """
    return r.get("propagation_uncertainty")


def _product_bool(v: str) -> bool | None:
    """Parse the binary's ``orbit_delivered`` flag (``1`` / ``0``); the literal
    ``na`` (never emitted for this field, handled defensively) → ``None``.
    """
    return None if v == "na" else (v == "1")


def _product_int(v: str) -> int | None:
    """Parse an integer product token (``cov_kind`` / ``cov_joint_width`` / the
    ``mix_n_*`` tallies); the literal ``na`` → ``None``."""
    return None if v == "na" else int(v)


def _product_float(v: str) -> float | None:
    """Parse a float product token (``mix_weight_delivered``); ``na`` → ``None``."""
    return None if v == "na" else float(v)


def _product_str(v: str) -> str | None:
    """Parse a string product token (``resolved_method`` / ``orbit_status``);
    ``na`` → ``None``."""
    return None if v == "na" else v


def _product_tri(v: str) -> list[float] | None:
    """Parse the ``cov_tri`` token: a comma-separated packed lower triangle, or
    the literal ``na`` → ``None``.
    """
    return None if v == "na" else [float(x) for x in v.split(",")]


# One parser per per-method product token the binary's ``render_products``
# appends (runners/c/runner.c). The token keys ARE the schema field names, so a
# parsed token maps straight onto the JSON row. The literal ``na`` (absent
# scalar / absent triangle) becomes null; ``cov_tri`` is a list of floats;
# ``orbit_delivered`` is a bool. Identical to the cli driver's map.
_PRODUCT_TOKEN_PARSERS = {
    "resolved_method": _product_str,
    "cov_kind": _product_int,
    "cov_joint_width": _product_int,
    "cov_tri": _product_tri,
    "orbit_delivered": _product_bool,
    "orbit_status": _product_str,
    "mix_n_components_total": _product_int,
    "mix_weight_delivered": _product_float,
    "mix_n_failed": _product_int,
    "mix_n_unresolved": _product_int,
    "mix_n_curvature_refused": _product_int,
    "mix_n_sky_linearization_refused": _product_int,
}


def _parse_products(tokens: list[str]) -> dict:
    """Parse the per-method product tokens the binary appends into the schema's
    12 per-method JSON fields. Each token is a whitespace-free ``key=value``; an
    absent scalar is the literal ``na`` → JSON null, ``cov_tri`` a comma list of
    floats, ``orbit_delivered`` a bool. An unknown key or a missing field is
    refused by name (no hidden fallback), so a wire/driver drift surfaces loudly
    instead of silently dropping a product.
    """
    out: dict = {}
    for tok in tokens:
        key, sep, val = tok.partition("=")
        if not sep:
            raise ValueError(f"malformed product token (no '='): {tok!r}")
        parser = _PRODUCT_TOKEN_PARSERS.get(key)
        if parser is None:
            raise ValueError(f"unknown product token key: {key!r}")
        out[key] = parser(val)
    missing = set(_PRODUCT_TOKEN_PARSERS) - set(out)
    if missing:
        raise ValueError(f"missing product tokens: {sorted(missing)}")
    return out


_INPUT_COV_KEY = "input_cov_source="


def _split_input_cov_echo(tokens: list[str]) -> tuple[list[str], str]:
    """Split the binary's trailing ``input_cov_source=<source>`` echo (what the
    row actually ran from: ``sbdb:<orbit_id>`` of the seed it was handed, or
    ``none``) off the product tokens. A response without it is refused by name:
    a channel that cannot say where its covariance came from has not run one.
    """
    if not tokens or not tokens[-1].startswith(_INPUT_COV_KEY):
        raise ValueError("the runner's response carries no input_cov_source echo")
    return tokens[:-1], tokens[-1][len(_INPUT_COV_KEY):]


def _driver_source_version() -> str:
    """Provenance string stamped on every c-channel row.

    The C runner is a separate binary linked against the empyrean C ABI and
    exposes no version command, so this driver reports the version of the
    ``empyrean`` distribution installed in its own environment — labelled
    ``(driver-reported)`` because it is the driver's view, which may differ
    from the binary's linked libempyrean if they were built separately.
    No-hidden-fallbacks: an unresolved version stamps an explicit
    ``unknown (<reason>)`` rather than a silent blank.
    """
    try:
        return f"empyrean {version('empyrean')} (driver-reported)"
    except PackageNotFoundError:
        return "empyrean unknown (empyrean distribution not found)"
    except Exception as e:  # noqa: BLE001
        return f"empyrean unknown ({e})"


def _ic_line(r):
    ic_pos = r.get("ic_pos_au")
    ic_vel = r.get("ic_vel_au_d")
    if ic_pos is None or ic_vel is None:
        return None
    tier = _TIER_TO_INT.get(r["force_model"])
    if tier is None:
        return None
    # Trailing DT (days). NaN = no delay (asteroids and short-period
    # comets without an SBDB-fit DT). Both runners must accept the
    # 18-field shape — this column is required, not optional.
    dt = r.get("ic_non_grav_dt")
    dt_s = "nan" if dt is None else repr(dt)
    return (
        f"{r['epoch_mjd_tdb']!r} "
        f"{ic_pos[0]!r} {ic_pos[1]!r} {ic_pos[2]!r} "
        f"{ic_vel[0]!r} {ic_vel[1]!r} {ic_vel[2]!r} "
        f"{r.get('ic_a1') or 0.0!r} {r.get('ic_a2') or 0.0!r} {r.get('ic_a3') or 0.0!r} "
        f"{r.get('ic_g_alpha') or 0.0!r} {r.get('ic_g_r0') or 0.0!r} "
        f"{r.get('ic_g_m') or 0.0!r} {r.get('ic_g_n') or 0.0!r} {r.get('ic_g_k') or 0.0!r} "
        f"{tier} "
        f"{r['t_mjd_tdb']!r} "
        f"{dt_s}"
    )


def _excl_token(r) -> str:
    """The EXCL token for a plan row: its ``excluded_perturbers_naif`` as
    comma-separated NAIF ids, or ``-`` when it excludes none."""
    excl = r.get("excluded_perturbers_naif") or []
    return ",".join(str(int(n)) for n in excl) if excl else "-"


def _is_covariance_free(tag: str | None) -> bool:
    """Whether a composite tag names the ``none`` method (no covariance)."""
    return tag is not None and _split_tag(tag)[0] == "none"


def _seed_tokens(r) -> str:
    """The seed tokens a covariance-bearing method line carries after its method
    token: the object's own SBDB covariance and the state of the same solution,
    read from the row's ``input_cov`` (ORBIT_ID EPOCH Q E I NODE PERI TP PRESENT
    WIDTH SRP TRI; see ``parse_seed`` in runner.c). A covariance-bearing row with
    no ``input_cov`` is refused here by name: the suite never makes a covariance
    up, so there is nothing to send in its place. The orbit id must be a single
    token. Mirrors the cli driver's ``_seed_tokens``.
    """
    c = r.get("input_cov")
    if not c:
        raise ValueError(
            f"{r.get('object')} {r.get('propagation_uncertainty')}: a covariance-bearing "
            "row carries no input_cov (the object's SBDB covariance); the channel never "
            "runs one without it"
        )
    oid = str(c["orbit_id"])
    if not oid or any(ch.isspace() for ch in oid):
        raise ValueError(f"unusable SBDB orbit id {oid!r}")
    el = " ".join(repr(float(v)) for v in c["elements"])
    srp = repr(float(c["srp_amrat"])) if c.get("srp_amrat") is not None else "-"
    tri = ",".join(repr(float(v)) for v in c["tri"])
    return (
        f"{oid} {repr(float(c['epoch_mjd_tdb']))} {el} "
        f"{int(c['layout_present'])} {int(c['width'])} {srp} {tri}"
    )


def _method_tail(r) -> str:
    """The method token plus, for a covariance-bearing method, its seed tokens;
    empty for the untagged legacy row."""
    method = _method_token(r)
    if not method:
        return ""
    if _is_covariance_free(method):
        return f" {method}"
    return f" {method} {_seed_tokens(r)}"


def _prop_daemon_line(r) -> str | None:
    """The runner ``prop`` line for a plan row: the 18 fixed fields, the EXCL
    token, and the trailing method token (every tag, ``none`` included) with the
    seed tokens of a covariance-bearing method. Returns ``None`` when the row has
    no usable IC (the caller skips it). The untagged legacy row sends no method
    token, so its response stays the 8-field ``ok`` line. Mirrors the cli
    driver's ``_prop_daemon_line``.
    """
    ic = _ic_line(r)
    if ic is None:
        return None
    return f"prop {ic} {_excl_token(r)}" + _method_tail(r)


def _eph_daemon_line(r) -> str | None:
    """The runner ``eph`` line for a plan row: the 18 fixed fields, the
    observer, the EXCL token, and the trailing method token (every tag,
    ``none`` included). ``None`` when the row has no usable IC or no
    observer. Mirrors the cli driver's ``_eph_daemon_line``.
    """
    ic = _ic_line(r)
    obs = r.get("observer")
    if ic is None or not obs:
        return None
    return f"eph {ic} {obs} {_excl_token(r)}" + _method_tail(r)


# The measured fields a prop / eph row carries. A refused row carries none of
# them: there is no position to measure.
_MEASURED_FIELDS = (
    "emp_pos_au",
    "emp_vs_horizons_km",
    "emp_time_ms",
    "separation_arcsec",
    "d_ra_arcsec",
    "d_dec_arcsec",
    "d_rho_km",
    "d_light_time_s",
)


def _refused_row(r, out_line, timestamp, source_version) -> dict:
    """The row for a prop / eph orbit the engine declined: the runner's
    ``refused failed:<variant> <engine text>`` line becomes
    ``orbit_delivered = false``, ``orbit_status = failed:<variant>`` and the
    engine's text in ``notes``, with every measured field null. Never a skip:
    the reference row it pairs with is then judged as a refusal mismatch.
    Mirrors the cli driver's ``_refused_row``.
    """
    _, _, rest = out_line.partition(" ")
    status, _, message = rest.strip().partition(" ")
    if not status.startswith("failed:"):
        raise ValueError(f"malformed refused line (no failed:<variant>): {out_line!r}")
    new = dict(r)
    new["channel"] = "c"
    new["timestamp"] = timestamp
    new["source_version"] = source_version
    _reset_per_method(new)
    for k in _MEASURED_FIELDS:
        new[k] = None
    new["orbit_delivered"] = False
    new["orbit_status"] = status
    base = new.get("notes") or ""
    note = f"engine declined the orbit: {message.strip()}"
    new["notes"] = note if not base else f"{base}; {note}"
    return new


def _build_prop_row(r, parts, method, timestamp, source_version) -> dict:
    """Assemble a c-channel propagation output row from the runner response
    ``parts`` (already split + validated). The 8 fixed fields (state + timing)
    are set exactly as the covariance-free path did; the per-method fields are
    reset — so a leaked input product never rides out under this channel — and,
    when a method token was sent, repopulated from the binary's product tokens.
    A token-less (``none`` / legacy) response leaves all 12 null, byte-identical
    to the pre-widening row. Mirrors the cli driver's ``_build_prop_row``.
    """
    x, y, z, _vx, _vy, _vz, ms = map(float, parts[1:8])
    new = dict(r)
    new["channel"] = "c"
    new["timestamp"] = timestamp
    new["source_version"] = source_version
    _reset_per_method(new)
    new["emp_pos_au"] = [x, y, z]
    new["emp_time_ms"] = ms
    ref = r.get("ref_pos_au")
    if ref:
        d = math.sqrt(sum(([x, y, z][i] - ref[i]) ** 2 for i in range(3)))
        new["emp_vs_horizons_km"] = d * _AU_KM
    if method is not None:
        products, source = _split_input_cov_echo(parts[8:])
        new["input_cov_source"] = source
        for k, v in _parse_products(products).items():
            new[k] = v
        # The binary emits `resolved_method` as the delivered kind's bare method
        # name; compose it with this row's arm so it reads as a composite tag,
        # like `propagation_uncertainty`.
        delivered = new.get("resolved_method")
        arm = _arm_of(new.get("propagation_uncertainty"))
        if delivered is not None and arm is not None:
            new["resolved_method"] = f"{delivered}_{arm}"
    return new


def _read_line(proc):
    out = proc.stdout.readline().strip()
    return out


def _float_or_none(tok):
    """Parse one `odng` coefficient/σ token. The runner emits the literal
    "null" when non-grav was not actually recovered (9×9 covariance absent
    or a non-finite fit); map that — and any NaN that slips through — to
    None so the row reads loudly as "non-grav not recovered" rather than 0."""
    if tok == "null":
        return None
    v = float(tok)
    return None if math.isnan(v) else v


class _RowAccount:
    """The runner's own count line, honest by construction: every plan row
    ends as exactly one of written, declined (written, but the engine
    declined it: ``orbit_delivered = false`` or a FAIL note carrying the
    engine's error) or skipped (no row), so W + D + S = N. A plan
    ``non_grav_recovery`` row is written by its object's legacy fit (the
    second pass), so the row that pass generates stands for it. Mirrored in
    the python / c / cli drivers.
    """

    def __init__(self, n_loaded: int) -> None:
        self.n = n_loaded
        self.written = 0
        self.declined = 0
        self.skipped = 0
        self.ng_plan = 0
        self.ng_generated = 0
        self.surplus = 0
        self._declined_ids: set[int] = set()
        self._row: dict | None = None
        self._start = 0

    def declined_row(self, row: dict) -> dict:
        """Mark ``row`` as a declined row, and return it for the append."""
        self._declined_ids.add(id(row))
        return row

    def begin(self, r: dict, out_rows: list) -> None:
        """Settle the previous plan row, then start ``r``."""
        self._settle(out_rows)
        self._row, self._start = r, len(out_rows)

    def _settle(self, out_rows: list) -> None:
        r, produced = self._row, out_rows[self._start :]
        self._row = None
        if r is None:
            return
        tt = r.get("test_type")
        if not produced:
            if tt == "non_grav_recovery":
                self.ng_plan += 1
            else:
                self.skipped += 1
            return
        main = next((x for x in produced if x.get("test_type") == tt), produced[0])
        if id(main) in self._declined_ids:
            self.declined += 1
        else:
            self.written += 1
        for x in produced:
            if x is main:
                continue
            if x.get("test_type") == "non_grav_recovery":
                self.ng_generated += 1
            else:
                self.surplus += 1

    def finish(self, out_rows: list) -> tuple[int, int, int, bool]:
        """Settle the last row and return ``(written, declined, skipped, ok)``;
        ``ok`` is false when the rows do not account for the plan exactly."""
        self._settle(out_rows)
        written = self.written + min(self.ng_generated, self.ng_plan)
        skipped = self.skipped + max(0, self.ng_plan - self.ng_generated)
        surplus = self.surplus + max(0, self.ng_generated - self.ng_plan)
        ok = surplus == 0 and written + self.declined + skipped == self.n
        return written, self.declined, skipped, ok

    def line(self, out_rows: list, channel: str, path) -> tuple[str, bool]:
        """The count line: ``Loaded N rows; wrote W, declined D, skipped S``."""
        w, d, s, ok = self.finish(out_rows)
        return (
            f"Loaded {self.n} rows; wrote {w}, declined {d}, skipped {s} "
            f"({w} + {d} + {s} = {w + d + s}); {len(out_rows)} {channel} rows to {path}",
            ok,
        )


def _plan_non_grav_refs(rows: list) -> dict:
    """The legacy fits whose non-grav second pass writes a plan row:
    ``(object, force_model)`` -> the SBDB reference (A1, A2, A3) carried by
    that plan ``non_grav_recovery`` row. Mirrored in the python / cli drivers.

    The plan is the contract. The rust runner writes the row only where its own
    gate passes (SBDB A2 != 0), so re-deriving the gate here from the
    propagation rows' A1/A2/A3 ran the pass on an object the plan holds no row
    for (2020 CD3, A1 only): a surplus row whenever that fit converges. A plan
    row without its reference, or one listed twice, is refused by name.
    """
    refs: dict = {}
    for r in rows:
        if r.get("test_type") != "non_grav_recovery":
            continue
        key = (r["object"], r.get("force_model"))
        a = (r.get("ic_a1"), r.get("ic_a2"), r.get("ic_a3"))
        if any(v is None for v in a):
            raise SystemExit(f"ERROR: the plan's non_grav_recovery row for {key[0]} ({key[1]}) carries no SBDB reference A1/A2/A3.")
        if key in refs:
            raise SystemExit(f"ERROR: the plan holds two non_grav_recovery rows for {key[0]} ({key[1]}).")
        refs[key] = a
    return refs


def _reps_key(r: dict) -> tuple:
    """A row's identity for the repetition override: the harness-wide key
    (object, test_type, propagation_uncertainty, dt, observer, force_model)."""
    return (
        r["object"],
        r["test_type"],
        r.get("propagation_uncertainty"),
        float(r["dt_days"]),
        r.get("observer"),
        r.get("force_model"),
    )


def _load_reps_override(path: Path | None) -> dict:
    """The per-row timing repetitions from ``--reps-override`` (a JSON list of
    row identities, each with ``reps``): the heavy row's three timing
    repetitions run on three legs, one each. The driver sends a ``reps N`` line
    ahead of the row's prop / eph line, and the daemon applies it to that line
    alone. A side file, never a plan key, because a plan key would flow into
    the output through the row copy. Fewer than one repetition is refused."""
    if path is None:
        return {}
    out: dict = {}
    for e in json.loads(path.read_text()):
        n = e["reps"]
        if not isinstance(n, int) or n < 1:
            raise SystemExit(f"ERROR: --reps-override {path}: row {_reps_key(e)} asks for {n!r} repetitions.")
        k = _reps_key(e)
        if k in out:
            raise SystemExit(f"ERROR: --reps-override {path}: row {k} is listed twice.")
        out[k] = n
    return out


def _send_reps(proc, reps_override: dict, r: dict) -> None:
    """Tell the daemon how many timing repetitions the next prop / eph line runs
    when the row carries an override; the daemon replies to nothing."""
    n = reps_override.get(_reps_key(r))
    if n is not None:
        proc.stdin.write(f"reps {n}\n")


def _context_rows(context: Path | None, input_rows: list) -> list:
    """The rows the cross-row lookups read: the full plan when ``--context`` is
    given, the input itself otherwise. A context that lacks an object of the
    input is refused by name, since its non-grav second pass would silently
    vanish."""
    if context is None:
        return input_rows
    rows = json.loads(context.read_text())
    have = {r["object"] for r in rows}
    missing = sorted({r["object"] for r in input_rows} - have)
    if missing:
        raise SystemExit(f"ERROR: --context {context} holds no rows for {', '.join(missing)}.")
    return rows


# How long the runner may take to exit once its input closes. Every row has
# been answered by then, so the bound only has to catch a runner that never
# exits. The earlier five seconds failed a finished heavy C leg in an act
# rehearsal whose runner took longer than that to exit under memory pressure.
RUNNER_EXIT_TIMEOUT_S = 120


def _close_runner(proc: subprocess.Popen, channel: str) -> None:
    """Close the runner's input and wait for it to exit, draining its output
    pipes meanwhile so a runner writing at exit cannot block on a full pipe.
    A runner still running ``RUNNER_EXIT_TIMEOUT_S`` seconds later is killed
    and the leg fails by name."""
    try:
        proc.communicate(timeout=RUNNER_EXIT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        _, err = proc.communicate()
        tail = (err or "").strip().splitlines()[-5:]
        raise SystemExit(
            f"ERROR: the {channel} runner answered every row but had not exited "
            f"{RUNNER_EXIT_TIMEOUT_S} s after its input closed, so it was killed."
            + (f"\n       Its last stderr lines: {' | '.join(tail)}" if tail else "")
        ) from None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input",
        required=True,
        type=Path,
        action="append",
        help="rust-channel JSON (repeat to feed prop+eph and OD inputs)",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("results/validation_c.json"),
        help="output c-channel JSON",
    )
    p.add_argument(
        "--runner",
        type=Path,
        default=Path(__file__).parent / "runner",
        help="C runner executable",
    )
    p.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="empyrean data directory (defaults to ~/.empyrean/data/)",
    )
    p.add_argument(
        "--context",
        type=Path,
        default=None,
        help="the full plan, for the lookups that cross rows (the non-grav "
        "reference); defaults to --input. A channel leg replays a subset of the plan.",
    )
    p.add_argument(
        "--reps-override",
        type=Path,
        default=None,
        help="JSON list of row identities with `reps`: the timing repetitions those "
        "rows run instead of the default best-of-3 (a replica leg of the heavy row runs it once).",
    )
    p.add_argument(
        "--fixtures-dir",
        type=Path,
        default=Path(__file__).parent.parent.parent / "fixtures" / "psv",
        help="PSV fixture directory for OD rows",
    )
    args = p.parse_args()

    if not args.runner.exists():
        print(f"runner not built at {args.runner}; run `make` in c/", file=sys.stderr)
        return 2

    rust_rows = []
    for inp in args.input:
        rust_rows.extend(json.loads(inp.read_text()))
    if not rust_rows:
        print("input JSON(s) empty", file=sys.stderr)
        return 1

    # The legacy fits whose non-grav second pass writes a plan row, read off
    # the plan's own non_grav_recovery rows in the CONTEXT: the full plan, or
    # the input itself without --context. Reading the full plan keeps the
    # account strict: a leg that held an object's legacy fit without its plan
    # non-grav row (a split scheduling unit) writes the pass's row as a
    # surplus instead of losing it.
    ng_refs = _plan_non_grav_refs(_context_rows(args.context, rust_rows))
    reps_override = _load_reps_override(args.reps_override)
    if reps_override:
        unknown = sorted(set(reps_override) - {_reps_key(r) for r in rust_rows})
        if unknown:
            raise SystemExit(f"ERROR: --reps-override names a row that is not in the input: {unknown[0]}")
        print(f"Repetition override on {len(reps_override)} row(s).", file=sys.stderr)

    cmd = [str(args.runner)]
    if args.data_dir:
        cmd.append(args.data_dir)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    # Wait for "ready"
    while True:
        line = proc.stderr.readline()
        if not line:
            print("runner exited without ready signal", file=sys.stderr)
            return 1
        if line.strip() == "ready":
            break
        sys.stderr.write(line)

    print(
        f"Loaded {len(rust_rows)} rust rows; replaying through C channel...",
        file=sys.stderr,
    )

    timestamp = datetime.now(timezone.utc).isoformat()
    source_version = _driver_source_version()
    out_rows = []
    acct = _RowAccount(len(rust_rows))
    n_missing_fixture = 0

    for r in rust_rows:
        acct.begin(r, out_rows)
        tt = r.get("test_type")
        # Per-method OD transport rows are `not produced` on this channel at
        # this pin (the core channel produces them); skipping them leaves their
        # cell reading `not produced` in the report — never a blank row.
        # Mirrors the rust / python / cli channels.
        if tt == "orbit_determination_transport":
            continue
        if tt == "propagation":
            # The daemon line: 18 fixed fields + optional method token. Every
            # covariance-bearing method sends its tag and seed so the binary attaches the
            # SBDB covariance and appends the 12 products and the source echo; `none` / the
            # untagged legacy row send the bare line.
            line = _prop_daemon_line(r)
            if line is None:
                continue
            method = _method_token(r)
            _send_reps(proc, reps_override, r)
            proc.stdin.write(f"{line}\n")
            proc.stdin.flush()
            out_line = _read_line(proc)
            if out_line.startswith("refused"):
                out_rows.append(acct.declined_row(_refused_row(r, out_line, timestamp, source_version)))
                continue
            if not out_line or out_line.startswith("fail"):
                print(
                    f"  {r['object']} dt={r['dt_days']:+.0f}d prop FAIL: {out_line}",
                    file=sys.stderr,
                )
                continue
            parts = out_line.split()
            # A method row carries the 12 product tokens and the
            # input_cov_source echo after the 8 fixed fields; a token-less
            # (untagged legacy) row is the 8-field line.
            expected = 21 if method is not None else 8
            if len(parts) != expected or parts[0] != "ok":
                print(f"  unexpected prop output: {out_line!r}", file=sys.stderr)
                continue
            if not all(math.isfinite(float(v)) for v in parts[1:4]):
                print(
                    f"  {r['object']} dt={r['dt_days']:+.0f}d prop: non-finite position "
                    f"on an ok line, no residual computed: {out_line!r}",
                    file=sys.stderr,
                )
                continue
            out_rows.append(_build_prop_row(r, parts, method, timestamp, source_version))

        elif tt == "ephemeris":
            # The observer, the EXCL token, then the optional method token,
            # exactly like the prop line: every method but `none` attaches the
            # SBDB covariance so the entry delivers a joint; `none` / the
            # untagged row sends no method token.
            eph_line = _eph_daemon_line(r)
            if eph_line is None:
                continue
            method = _method_token(r)
            _send_reps(proc, reps_override, r)
            proc.stdin.write(f"{eph_line}\n")
            proc.stdin.flush()
            out_line = _read_line(proc)
            if out_line.startswith("refused"):
                out_rows.append(acct.declined_row(_refused_row(r, out_line, timestamp, source_version)))
                continue
            if not out_line or out_line.startswith("fail"):
                print(
                    f"  {r['object']} dt={r['dt_days']:+.0f}d eph FAIL: {out_line}",
                    file=sys.stderr,
                )
                continue
            parts = out_line.split()
            # A method row carries the 12 product tokens and the input_cov_source
            # echo after the 5 fixed eph fields (ra dec rho lt ms); a token-less
            # row is the 6-field line.
            expected = 19 if method is not None else 6
            if len(parts) != expected or parts[0] != "ok":
                print(f"  unexpected eph output: {out_line!r}", file=sys.stderr)
                continue
            ra_deg, dec_deg, rho_au, lt_d, ms = map(float, parts[1:6])
            if not all(math.isfinite(v) for v in (ra_deg, dec_deg, rho_au)):
                print(
                    f"  {r['object']} dt={r['dt_days']:+.0f}d eph: non-finite position "
                    f"on an ok line, no residual computed: {out_line!r}",
                    file=sys.stderr,
                )
                continue
            new = dict(r)
            new["channel"] = "c"
            new["timestamp"] = timestamp
            new["source_version"] = source_version
            # Reset the 12 per-method fields + 2 moment views first (so an
            # inherited rust product never leaks), then — when a method token
            # was sent — repopulate them from the binary's product tokens read
            # off the delivered entry's packed joint.
            _reset_per_method(new)
            new["emp_time_ms"] = ms
            if method is not None:
                products, source = _split_input_cov_echo(parts[6:])
                new["input_cov_source"] = source
                for k, v in _parse_products(products).items():
                    new[k] = v
                # The binary emits `resolved_method` as the delivered kind's bare
                # method name; compose it with this row's arm so it reads as a
                # composite tag, like the prop line (`_build_prop_row`).
                delivered = new.get("resolved_method")
                arm = _arm_of(new.get("propagation_uncertainty"))
                if delivered is not None and arm is not None:
                    new["resolved_method"] = f"{delivered}_{arm}"
            ref_ra = r.get("ref_ra_rad")
            ref_dec = r.get("ref_dec_rad")
            if ref_ra is not None and ref_dec is not None:
                emp_ra_rad = math.radians(ra_deg)
                emp_dec_rad = math.radians(dec_deg)
                cos_d1 = math.cos(emp_dec_rad)
                cos_d2 = math.cos(ref_dec)
                sin_d1 = math.sin(emp_dec_rad)
                sin_d2 = math.sin(ref_dec)
                dra = ref_ra - emp_ra_rad
                n1 = cos_d2 * math.sin(dra)
                n2 = cos_d1 * sin_d2 - sin_d1 * cos_d2 * math.cos(dra)
                num = math.sqrt(n1 * n1 + n2 * n2)
                den = sin_d1 * sin_d2 + cos_d1 * cos_d2 * math.cos(dra)
                sep_rad = math.atan2(num, den)
                new["separation_arcsec"] = math.degrees(sep_rad) * 3600.0
                new["d_ra_arcsec"] = (
                    math.degrees((emp_ra_rad - ref_ra) * cos_d1) * 3600.0
                )
                new["d_dec_arcsec"] = math.degrees(emp_dec_rad - ref_dec) * 3600.0
            ref_rho = r.get("ref_rho_au")
            if ref_rho is not None:
                new["d_rho_km"] = (rho_au - ref_rho) * _AU_KM
            ref_lt = r.get("ref_light_time_d")
            if ref_lt is not None and not math.isnan(lt_d):
                new["d_light_time_s"] = (lt_d - ref_lt) * 86400.0
            out_rows.append(new)

        elif tt == "orbit_determination":
            # Object names with "/" (the comets / interstellars) store the
            # fixture with the slash rewritten to "_" so it is not read as a
            # path separator.
            psv = args.fixtures_dir / f"{r['object'].replace('/', '_')}.psv"
            if not psv.exists():
                # Loudly, and fatally at the end. This used to skip with no
                # message at all: the OD row vanished from the C channel's
                # output and the run still exited 0, so a channel that fitted
                # nothing was indistinguishable from one that fitted
                # everything. The fixtures are fetched + hash-verified by
                # `make fixtures` (fixtures/README.md), so a missing one here
                # means something bypassed that gate, never a normal condition.
                print(
                    f"  {r['object']} OD FAIL: no PSV fixture at {psv}",
                    file=sys.stderr,
                )
                n_missing_fixture += 1
                continue
            tier = _TIER_TO_INT.get(r["force_model"])
            if tier is None:
                continue
            # Pick first excluded NAIF id (currently at most one — the
            # body itself for SB441-N16 self-perturbers); 0 = no exclusion.
            excl = r.get("excluded_perturbers_naif") or []
            exclude_naif = int(excl[0]) if excl else 0
            # The OD method axis: the input row's tag selects the fit's
            # `ODConfig.uncertainty_method`. `-` is the legacy untagged fit
            # (first-order + non-grav recovery, the 10-field line); a composite
            # tag runs that method.
            tag = r.get("propagation_uncertainty")
            method_token = "-" if tag is None else tag
            proc.stdin.write(f"od {tier} {exclude_naif} {method_token} {psv}\n")
            proc.stdin.flush()
            out_line = _read_line(proc)
            if out_line and out_line.startswith("refused"):
                # A method-tagged fit the engine refused BY NAME (the richer
                # methods have no honest first-order implementation): record the
                # refusal, never a silent downgrade or a dropped row. The refusal
                # text is the trailing field (spaces preserved) and names the
                # engine method.
                text = out_line[len("refused") :].strip()
                new = dict(r)
                new["channel"] = "c"
                new["timestamp"] = timestamp
                new["source_version"] = source_version
                _reset_per_method(new)
                new["emp_pos_au"] = None
                new["orbit_delivered"] = False
                new["orbit_status"] = text
                method_name = _method_of(tag)
                base = new.get("notes") or ""
                refused = f"uncertainty method {method_name} refused by the engine"
                new["notes"] = refused if not base else f"{base}; {refused}"
                out_rows.append(acct.declined_row(new))
                continue
            if not out_line or out_line.startswith("fail"):
                print(f"  {r['object']} OD FAIL: {out_line}", file=sys.stderr)
                continue
            parts = out_line.split()

            if tag is not None:
                # ── Method-tagged delivered fit ────────────────────────────
                # `ok` + state[6] + iters + ms + the per-method product tokens
                # (runner.c `render_products`). No non-grav second pass — that
                # rides the legacy untagged fit, once per object.
                if parts[0] != "ok" or len(parts) < 9:
                    print(f"  unexpected od output: {out_line!r}", file=sys.stderr)
                    continue
                x, y, z = map(float, parts[1:4])
                iters = int(parts[7])
                ms = float(parts[8])
                new = dict(r)
                new["channel"] = "c"
                new["timestamp"] = timestamp
                new["source_version"] = source_version
                _reset_per_method(new)
                new["emp_pos_au"] = [x, y, z]
                new["emp_time_ms"] = ms
                new["od_iterations"] = iters
                for k, v in _parse_products(parts[9:]).items():
                    new[k] = v
                # The binary emits `resolved_method` as the delivered kind's bare
                # method name; compose it with this row's arm (like the prop
                # rows) so it reads as a composite tag.
                delivered = new.get("resolved_method")
                arm = _arm_of(tag)
                if delivered is not None and arm is not None:
                    new["resolved_method"] = f"{delivered}_{arm}"
                out_rows.append(new)
                continue

            # ── Legacy untagged fit: the 10-field optical line ─────────────
            # ok + state[6] + iters + ms + rms_combined = 10 fields.
            if len(parts) != 10 or parts[0] != "ok":
                print(f"  unexpected od output: {out_line!r}", file=sys.stderr)
                continue
            x, y, z = map(float, parts[1:4])
            iters = int(parts[7])
            ms = float(parts[8])
            od_rms = float(parts[9])
            new = dict(r)
            new["channel"] = "c"
            new["timestamp"] = timestamp
            new["source_version"] = source_version
            # The legacy untagged fit carries no OD method axis and no per-method
            # products (reset above); the method-tagged rows carry it. The
            # non_grav_recovery row below is a dict(r) copy.
            _reset_per_method(new)
            new["emp_pos_au"] = [x, y, z]
            new["emp_time_ms"] = ms
            new["od_iterations"] = iters
            new["od_rms_combined_arcsec"] = od_rms
            out_rows.append(new)

            # ── Second OD: non-grav recovery ──────────────────────────────
            # For a fit whose plan holds a `non_grav_recovery` row (the plan
            # carries the rust runner's gate, see _plan_non_grav_refs), run a
            # second determine with solve_for = StateAndNonGrav on the SAME
            # optical fixture and emit a `non_grav_recovery` row carrying the
            # FITTED A1/A2/A3 + 1σ
            # (od_a*/od_a*_sigma) so the report can compare fitted-vs-JPL in σ.
            # The runner emits "null" for both a coefficient and its σ when
            # non-grav was not actually recovered (9×9 covariance absent — the
            # current engine bug where StateAndNonGrav silently falls back to a
            # 6-param state-only fit — or a non-finite value); those map to
            # None here, never 0/NaN.
            if (r["object"], r.get("force_model")) in ng_refs:
                proc.stdin.write(f"odng {tier} {exclude_naif} {psv}\n")
                proc.stdin.flush()
                ng_line = _read_line(proc)
                if not ng_line or ng_line.startswith("fail"):
                    print(
                        f"  {r['object']} non-grav OD FAIL: {ng_line}", file=sys.stderr
                    )
                else:
                    ng_parts = ng_line.split()
                    # ok + a[3] + sigma[3] + iters + ms + rms + pos[3] = 13.
                    if len(ng_parts) != 13 or ng_parts[0] != "ok":
                        print(f"  unexpected odng output: {ng_line!r}", file=sys.stderr)
                    else:
                        od_a1 = _float_or_none(ng_parts[1])
                        od_a2 = _float_or_none(ng_parts[2])
                        od_a3 = _float_or_none(ng_parts[3])
                        od_a1_sigma = _float_or_none(ng_parts[4])
                        od_a2_sigma = _float_or_none(ng_parts[5])
                        od_a3_sigma = _float_or_none(ng_parts[6])
                        ng_iters = int(ng_parts[7])
                        ng_ms = float(ng_parts[8])
                        # rms + fitted position of the NON-GRAV solution, so
                        # the row reports the 9-param fit's residual / state
                        # rather than inheriting the optical-only values.
                        ng_rms = float(ng_parts[9])
                        ng_x, ng_y, ng_z = map(float, ng_parts[10:13])
                        ng_row = dict(r)
                        ng_row["channel"] = "c"
                        ng_row["timestamp"] = timestamp
                        ng_row["source_version"] = source_version
                        # Mirrors the legacy OD fit row: no OD method axis, so
                        # the 12 per-method fields are reset.
                        _reset_per_method(ng_row)
                        ng_row["test_type"] = "non_grav_recovery"
                        ng_row["emp_pos_au"] = [ng_x, ng_y, ng_z]
                        ng_row["emp_time_ms"] = ng_ms
                        ng_row["od_iterations"] = ng_iters
                        ng_row["od_rms_combined_arcsec"] = ng_rms
                        ng_row["od_a1"] = od_a1
                        ng_row["od_a2"] = od_a2
                        ng_row["od_a3"] = od_a3
                        ng_row["od_a1_sigma"] = od_a1_sigma
                        ng_row["od_a2_sigma"] = od_a2_sigma
                        ng_row["od_a3_sigma"] = od_a3_sigma
                        out_rows.append(ng_row)

        else:
            # A test type this channel has no arm for (and the plan's
            # non_grav_recovery row, which the legacy fit's second pass
            # writes): no row here; the row account settles it.
            continue

    _close_runner(proc, "C")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        _payload = json.dumps(out_rows, indent=2, default=str, allow_nan=False)
    except ValueError as _e:
        print(
            f"ERROR: refusing to write non-finite values to {args.output}: {_e}\n"
            "       Bare NaN/Infinity is invalid JSON — Rust's serde_json rejects it, so this\n"
            "       whole channel would fail the reduce merge with a line number and no cause.\n"
            "       A quantity that could not be computed must be null.",
            file=sys.stderr,
        )
        raise
    args.output.write_text(_payload)
    line, accounted = acct.line(out_rows, "c", args.output)
    print(line, file=sys.stderr)
    if not accounted:
        print(
            "ERROR: the rows written do not account for the plan rows loaded "
            "(written + declined + skipped must equal loaded, with no surplus row).",
            file=sys.stderr,
        )
        return 1
    if n_missing_fixture:
        print(
            f"ERROR: {n_missing_fixture} OD row(s) had no PSV fixture under "
            f"{args.fixtures_dir}.\n"
            "       The fixtures come from the GCS snapshot pinned by "
            "fixtures/manifest.json;\n"
            "       `make fixtures` fetches + verifies them. Those OD rows are "
            "missing from this "
            "channel's output entirely.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
