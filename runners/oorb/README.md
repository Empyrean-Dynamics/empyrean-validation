# OpenOrb external-reference runner

Propagation and ephemeris through [OpenOrb](https://github.com/oorb/oorb)
(Granvik et al.), the Fortran orbit-computation library, driven as its `oorb`
CLI in a subprocess. OpenOrb is GPL-3.0 and is never linked into empyrean.

## Build

`setup.sh` clones OpenOrb, checks out the pinned commit `2334c5c0` (master of
2026-11-26) and builds the binary with gfortran (`./configure gfortran opt`,
`make`). It builds nothing else: `make ephem`, which downloads JPL's ASCII
ephemeris, is never run. A failed build fails the script. The commit is
written to `install/COMMIT` and stamped on every row.

## Data: the oorb folder of the third-party tool set

Every file OpenOrb opens comes from the `oorb/` folder of the third-party tool
set (`--data-dir`, the Makefile's `OORB_DATA_DIR`), linked into a private
`OORB_DATA` directory; the runner refuses to start when one is missing:

| File | What it is |
|---|---|
| `de440.dat` | DE440 in OpenOrb's binary form (built by OpenOrb's own `make ephem` from JPL's ASCII DE440) |
| `OBSCODE.dat`, `ET-UT.dat`, `TAI-UTC.dat` | observatory codes and time tables, as shipped in the OpenOrb repository at `2334c5c0` |
| `asteroid_indices.txt`, `asteroid_ephemeris.txt`, `asteroid_masses.txt` | the BC430 asteroid perturbers, read when `perturber.asteroids: T` |

## Model

The shipped `oorb.conf` with its dynamical model set to n-body (it ships
2-body) and `perturber.asteroids: T`: planets, Moon, Pluto, relativity and the
sixteen SB441-N16 asteroids, taken from the BC430 files (Baer and Chesley's own
masses and ephemerides), integrated with the shipped Bulirsch-Stoer at step 1.0 d.
The runner stages a private `asteroid_indices.txt` that keeps the file's line
order (OpenOrb pairs the mass and ephemeris files by line) and comments out
every asteroid that is not one of the sixteen. A missing one of the sixteen is
refused by name. The file is read once per process, when `oorb_init` runs.

An object that is itself one of the sixteen runs with its own line commented out,
in a process of its own, so no other row sees the change. OpenOrb models no
non-gravitational acceleration, so a row whose plan carries A1/A2/A3 is a named
unsupported row, never run: `oorb_unsupported` says "force model not
supported: A1/A2/A3: ...".

OpenOrb's clock is TDB. pyoorb labels TT and TDB with one and the same number
(`Time_class.f90:494-499`) and reads DE440 with it unconverted
(`planetary_data.f90:572-613`, `integrators.f90:2185`). empyrean prepares the
catalog state heliocentric, with its epochs in TDB, into the plan's tool-inputs
sidecar (`--tool-inputs`); the runner passes pyoorb's scale code unchanged and
labels what comes back as TDB. An ephemeris takes UTC: pyoorb turns it into TT
and uses that number as TDB, so true UTC puts the planets up to 1.657 ms early
(at most about 50 m, 0.07 mas at 1 au; computed from the source, not measured).
The runner converts nothing. Every row carries `oorb_version` and
`oorb_settings`.

## Credit

The BC430 asteroid ephemerides and masses: Baer, J. & Chesley, S. R. (2017),
"BC430 Asteroid Ephemerides", Zenodo, doi:10.5281/zenodo.3558850, licensed
CC-BY-4.0 (redistribution with attribution).
