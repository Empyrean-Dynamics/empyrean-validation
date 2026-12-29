# Known answers

Hardcoded numbers for the unit tests. No JPL or MPC file is kept here: that data is in the pinned inputs
snapshot (see `../README.md`), and a test that needs a Horizons response writes the few lines it checks.

- `conversions.json`: one state and one sky position per tool in the tool's own convention, with the
  converted value, for `src/convert.rs`.
- `oorb_printed_output.txt`, `oorb_printed_ephemeris.txt`: lines as OpenOrb prints them, for the
  time-scale tests in `src/adapter.rs` and `runners/oorb`.
