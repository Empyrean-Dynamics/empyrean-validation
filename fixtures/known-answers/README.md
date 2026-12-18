# Known answers

- `horizons/`: Horizons references copied from the pinned snapshot `2026-12-17-c3f7d9c4ccea` (full
  mint, run 49969898821), which sent every epoch as a MODIFIED-JULIAN-DATE input (`TLIST_TYPE=MJD`)
  with the suite's own client. Each file has the same key as in the snapshot. The 2P/Encke entries
  are at MJD 60742.0, the SBDB epoch of the snapshot (the rehearsal-1 files were at 60735.0, the
  epoch of the SBDB solution then). The reader's tests read them and assert the printed values.
- `horizons-old-engine/`: tables minted by the engine's own client (a TDB value labelled TT); the
  reader must refuse them as an epoch scale mismatch.
- `horizons-probe/`: recorded responses of the live probe that measured Horizons' input
  resolution (real Horizons output). `V0_anchor.json` is Earth about the SSB at MJD 60652.0;
  `V_MJD.json` and `V_JD.json` are five instants a few hundred microseconds later (fractions of a day
  8.0, 8.6, 8.65, 8.6504 and 9.0 e-9), sent once as MJD (`TLIST_TYPE=MJD`) and once as the same
  numbers as Julian dates. The MJD rows land within 0.7 us of the instants sent; the JD rows land on a
  40.2 us grid. `scripts/tests/test_horizons_mint.py` evaluates the resolution canary on them.
- `horizons-span/`: real Horizons responses for 2020 CD3 (fetched 2026-12-16 with the mint client's own
  request builder), in the snapshot's entry format. After JPL restricted the object's span, vectors at MJD
  53439.0 TDB and observer tables at the TT instant of 53439.0 (W84) and 55264.0 (500) are the exact
  refusal `No ephemeris for target "(2020 CD3)" prior to A.D. 2014-DEC-31 23:59:07.1839 TDB` (observer
  tables: `.1840 TT`); vectors at MJD 57089.0 (2015) and 88000.0 (2099) are normal tables, so the span is
  limited only at its start. The mint client and the reader tests read them.
