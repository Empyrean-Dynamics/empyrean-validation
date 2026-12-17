# Known answers

- `horizons/`: Horizons references minted by the rehearsal-1 mint, which sent every epoch as a
  JULIAN-DATE input (`TLIST_TYPE=JD`). They are kept for the reader's parse tests and are labelled
  JD-input in the tests that read them. They are replaced by MJD-input mints (`TLIST_TYPE=MJD`) after
  the next rehearsal.
- `horizons-old-engine/`: tables minted by the engine's own client (a TDB value labelled TT); the
  reader must refuse them as an epoch scale mismatch.
- `horizons-probe/`: recorded responses of the live probe that measured Horizons' input
  resolution (real Horizons output). `V0_anchor.json` is Earth about the SSB at MJD 60652.0;
  `V_MJD.json` and `V_JD.json` are five instants a few hundred microseconds later (fractions of a day
  8.0, 8.6, 8.65, 8.6504 and 9.0 e-9), sent once as MJD (`TLIST_TYPE=MJD`) and once as the same
  numbers as Julian dates. The MJD rows land within 0.7 us of the instants sent; the JD rows land on a
  40.2 us grid. `scripts/tests/test_horizons_mint.py` evaluates the resolution canary on them.
