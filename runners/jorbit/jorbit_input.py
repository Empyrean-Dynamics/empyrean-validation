"""jorbit's native input object, built from the harness's prepared number.

jorbit's ephemeris API takes astropy ``Time`` objects. This builds one from a Julian date that
empyrean already prepared in TDB: it states the scale the number is in and converts nothing.
Owner-approved lint exception (CONTRACT.md): "Time(value, scale='tdb') labels an
empyrean-prepared TDB value; converts nothing".
"""

from __future__ import annotations


def jorbit_time(jd_tdb):
    """An astropy ``Time`` array holding Julian dates that are already TDB."""
    from astropy.time import Time

    return Time(list(jd_tdb), format="jd", scale="tdb")
