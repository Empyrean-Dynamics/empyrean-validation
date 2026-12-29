"""Fit ONE object with layup's Python API, at layup's own documented best practice.

The ``layup orbitfit`` CLI exposes only the boolean ``--weight-data`` and
``--debias``; the settings the suite wants are API-only, so this thin driver (run
under the layup venv, one process per object or walk window, with the parent's
timeout) calls ``layup.orbitfit.orbitfit`` the way ``orbitfit_cli`` does
(layup 1.1.0, ``layup/orbitfit.py`` ``orbitfit_cli``), with:

* ``weight_data="supplied"``: layup uses the per-observation ``rmsRA`` / ``rmsDec``
  columns directly ("e.g. ADES-reported uncertainties", the ``orbitfit`` docstring).
  The parent has already written the observation's REPORTED sigma there, or, where
  none was reported, the shared public Vereš 2017 value (``runners/sigmafill``), so
  no observation falls to layup's flat C++ default;
* ``debias=True``: EFCC18 catalog debiasing (layup's ``generate_bias_dict`` reads
  the high-resolution ``bias.dat`` staged from ``debias_hires2018.tgz``);
* ``fit_nongrav="auto"``: layup's adaptive non-gravitational model (its issue #357,
  the ``orbitfit`` docstring): gravity-only is kept unless its reduced chi-square
  is unacceptable, otherwise the most parsimonious warranted A1/A2/A3 model is
  adopted, at layup's default ``NongravAutoThresholds`` and default g(r);
* ``iod="auto"`` and ``engine="cartesian"``, layup's documented defaults.

What the timer holds. Each public ``orbitfit`` call parses the 594 MB ``bias.dat``
(``generate_bias_dict``) and starts a ``spawn`` worker process (``process_data_by_id``),
which together are 95 to 99 % of its wall time. Loading data is outside the timer, so
this driver loads the bias table once before the call and lets ``orbitfit`` run in
process: layup's own ``_orbitfit``, the function its pool runs for ONE object, is what
is timed (debiasing of each observation, the observations, the initial orbit and the
fit). Nothing of layup is copied: two names in ``layup.orbitfit`` are rebound, and the
public ``orbitfit`` does the rest. The observer-state setup that ``orbitfit`` does
before the pool is outside the timer. The fit is bit-identical to the public call's
(``tests`` and the review table hold the comparison). A fresh process per object has no
process to warm, so there is no warm-up.

``--guess`` (the walk's warm start) passes a STATE-ONLY ``BCART_EQ`` guess as
``initial_guess``, read with the input reader exactly as ``orbitfit_cli`` reads
``-g``. Writes layup's own result csv (``<out>``), the CLI's output format
(``BCART_EQ``), so the parent reads it exactly as it read the CLI's.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


class FitClock:
    """The milliseconds layup's per-object fit has run, summed over the objects of a call."""

    def __init__(self) -> None:
        self.ms = 0.0
        self.calls = 0


def in_process_by_id(clock: FitClock):
    """Stand in for ``layup.utilities.data_processing_utilities.process_data_by_id``.

    Same split by primary id (``np.unique`` order) and same concatenation as layup's, but
    the per-object function runs in this process, and only that call is timed. A fit that
    raises is timed too (it cost time) and the exception goes up unchanged.
    """

    def process_data_by_id(data, n_workers, func, primary_id_column_name, per_object_budget_s=None, **kwargs):
        import numpy as np

        if len(data) == 0:
            return data
        kwargs["primary_id_column_name"] = primary_id_column_name
        results = []
        for oid in np.unique(data[primary_id_column_name]):
            chunk = data[data[primary_id_column_name] == oid]
            t0 = time.perf_counter()
            try:
                results.append(func(chunk, **kwargs))
            finally:
                clock.ms += (time.perf_counter() - t0) * 1000.0
                clock.calls += 1
        return np.concatenate(results) if results else np.empty(0)

    return process_data_by_id


def install_timed_fit(cache_dir: str, clock: FitClock) -> float:
    """Load layup's bias table now and run its pool-free per-object fit from here on.

    Returns the load time in milliseconds (outside the fit timer).
    """
    import layup.orbitfit as lo
    from layup.utilities.debiasing import generate_bias_dict

    t0 = time.perf_counter()
    bias = generate_bias_dict(cache_dir)
    load_ms = (time.perf_counter() - t0) * 1000.0
    lo.generate_bias_dict = lambda cache_dir=None: bias
    lo.process_data_by_id = in_process_by_id(clock)
    return load_ms


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("--ar", required=True)
    p.add_argument("--primary-id", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--guess", type=Path, default=None,
                   help="State-only BCART_EQ initial guess (layup's -g), same primary id.")
    p.add_argument("--time-out", type=Path, default=None,
                   help="Timing protocol: write the milliseconds layup's per-object fit ran (`_orbitfit`) "
                        "here, a failed fit included. The bias table load, the worker start, the observer "
                        "setup, the process start, the imports and the input read are outside it. "
                        "This process is fresh for the object, so there is no warm-up.")
    args = p.parse_args()

    from layup.orbitfit import (
        INPUT_FORMAT_READERS,
        REQUIRED_INPUT_GUESS_COLUMN_NAMES,
        REQUIRED_INPUT_OBSERVATIONS_COLUMN_NAMES,
        orbitfit,
    )
    from layup.utilities.data_processing_utilities import create_chunks
    from layup.utilities.file_io.file_output import write_csv

    reader_class, sep = INPUT_FORMAT_READERS["ADES_psv"]
    reader = reader_class(
        args.input,
        primary_id_column_name=args.primary_id,
        sep=sep,
        required_columns=REQUIRED_INPUT_OBSERVATIONS_COLUMN_NAMES,
    )
    guess_reader = None
    if args.guess is not None:
        guess_reader = reader_class(
            args.guess,
            primary_id_column_name=args.primary_id,
            sep=sep,
            required_columns=REQUIRED_INPUT_GUESS_COLUMN_NAMES,
        )
    clock = FitClock()
    installed = False
    n = 0
    for chunk in create_chunks(reader, 10_000):
        data = reader.read_objects(chunk)
        initial_guess = None
        if guess_reader is not None:
            initial_guess = guess_reader.read_objects(chunk)
            formats = {str(f) for f in initial_guess["FORMAT"]}
            if formats != {"BCART_EQ"}:
                print(f"guess must be BCART_EQ, got {sorted(formats)}", file=sys.stderr)
                return 4
        if not installed:
            # The bias table is parsed here, after the inputs have been read and checked and before
            # the clock: loading data is outside the timer.
            install_timed_fit(args.ar, clock)
            installed = True

        def run():
            return orbitfit(
                data,
                cache_dir=args.ar,
                initial_guess=initial_guess,
                num_workers=1,
                primary_id_column_name=args.primary_id,
                debias=True,
                weight_data="supplied",
                iod="auto",
                engine="cartesian",
                fit_nongrav="auto",
            )

        try:
            fit = run()
        finally:
            if args.time_out is not None and clock.calls:
                args.time_out.write_text(repr(clock.ms))
        write_csv(fit, str(args.out))
        n += len(fit)
    if n == 0:
        print("orbitfit returned no orbit", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
