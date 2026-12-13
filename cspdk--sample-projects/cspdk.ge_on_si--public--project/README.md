# CORNERSTONE Ge-on-Si at 3.8 µm

Use these Python examples to measure rib waveguide loss, compare edge
couplers and characterise Y-splitters and directional couplers at 3.8 µm.

## First run

From this project directory, with Python 3.12 and uv installed, run

```bash
uv run --project ../.. python -m mycspdk
uv run --project ../.. --extra dev python -m pytest -q
```

Run these commands inside the CSPDK checkout. Add `--help` after
`mycspdk` for options or `--output build/trial` for a separate run.

Open `build/waveguide_loop.gds` and `build/edge_coupler_die.gds`.
The printed cut-back result should be **5 dB/cm**. This is the assumed
rib loss in the model. Change the straight length in the
[loop](mycspdk/samples/waveguide_loop.py) to see its effect on transmission.

## Interference between two Y junctions

Open [edge_mzi.gsch](mycspdk/edge_mzi.gsch) in GDSFactory+ v2 with the
development PDK. Sweep `o1` to `o2` from 3.7 to 3.9 µm. Compare **Layout**
with `build/edge_mzi.csv`. Near 3.8 µm, peaks are about 25 nm apart.
Set `upper_rise=400` in [the Python cell](mycspdk/samples/edge_mzi.py)
to balance the arms and remove the fringes.

![Ge-on-Si interferometer and simulated facet-to-facet transmission](docs/images/edge_mzi.png)

## Other measurements

CSPDK 2.2.0 skips the MZI and both splitter and coupler sweeps.
The development PDK also exports both experimental dies, a facet
measurement map and a 3.7–3.9 µm directional coupler sweep. The
[measurement guide](MEASUREMENTS.md) compares rows 10 and 15 and explains
how to run the development wheel.

In GDSFactory+ v2, open the [waveguide loop](mycspdk/waveguide_loop.gsch)
to edit the schematic.
