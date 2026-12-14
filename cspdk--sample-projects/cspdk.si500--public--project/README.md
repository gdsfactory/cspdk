# CORNERSTONE Si500 sample project

The examples default to the 1550 nm C-band rib (`xs_rc500`) in `cspdk.si500`.
With Python 3.12 and uv, run these commands from this directory to export
the layouts and check the port maps without opening a viewer.

```bash
uv run --project ../.. python -m mycspdk
uv run --project ../.. --extra dev python -m pytest -q
```

Run these commands inside the CSPDK checkout. Add `--help` after
`mycspdk` for options or `--output build/trial` for a separate run.

Open `build/thermal_mzi_die.gds` and `build/coupler_gap_sweep.gds`.
Each has a matching CSV with coordinates in µm relative to die centre.
Use the `vertical_te` rows for fibre alignment and the `pad` rows for
probing. Only pads connected to heaters are listed.

For the passive gap sweep, `build/coupler_paths.csv` lists each launch
and its through and cross fibres, plus references and alignment loops.
Look up those port names in `build/coupler_gap_sweep.csv` for coordinates.

On [the heated die](mycspdk/samples/thermal_mzi_die.py), launch at `W9`
and read `E9` and `E10` for H50. Follow the leads to pads `N15` and `N16`,
300 µm apart. Compare with the passive P50 at `W3`, `E3` and `E4`. The
[measurement guide](MEASUREMENTS.md) lists the fibre and pad numbers
and explains the six gaps in the directional coupler sweep.

In GDSFactory+ v2, open the [MZI with three gratings](mycspdk/mzi_gratings_rc.gsch)
to edit the schematic.

## Two-stage passive lattice filter

Use the checkout for this example, including the editor. CSPDK 2.2.0
assumes a fixed 50/50 split regardless of the gap or coupling length.

```bash
uv run --project ../.. python -m mycspdk --lattice
```

This also writes `build/lattice_filter.gds` and a matching fibre map in µm
relative to the cell origin. Launch TE light at `W1` and collect `E1` (through)
and `E2` (cross). Both fibre pairs have 127 µm pitch. `W2` is the second input.
The [Python example](mycspdk/samples/lattice_filter.py) extracts each layout
and runs SAX. `build/lattice_spectra.csv` gives linear fibre-to-fibre power
fractions for three gaps. `build/lattice_spectra.png` plots the same sweep.

![Simulated Si500 transmission from W1 to both outputs and gap dependence of the through port](docs/images/lattice_spectra.png)

Open [lattice_filter.gsch](mycspdk/lattice_filter.gsch) in GDSFactory+ v2.
Compare the **Layout** and **Schematic** sweeps from 1.535 to 1.565 µm.
At a 0.350 µm gap, the 2.134, 9.673 and 2.134 µm coupling lengths target
14.6%, 50% and 14.6% cross power at 1550 nm. Change `gap` on all three
couplers to 0.330 or 0.370 µm to see the through notch become shallower.
Try changing `length` on `dc2` alone or `leg_length` on both delays. Each
upper arm adds 64.8 µm by default, giving about 9.55 nm between notches.

The [Si500 models](../../cspdk/si500/model_sources.md) use simulated
supermodes including the curved approaches, 0.3 dB assumed loss per
coupler, lossless guides and a Gaussian grating response. Stay within
200–400 nm gaps and 1500–1600 nm wavelengths. The predicted notch depth
is sensitive to fabrication variation and has no wafer calibration.

## Tunable filter bank

```bash
uv run --project ../.. python -m mycspdk --filter-bank
```

The [filter bank](mycspdk/samples/filter_bank.py) adds `build/filter_bank.gds`
to the default exports. Its 11.47 × 4.9 mm die holds four independently heated
MZIs and two passive two-stage lattices. `filter_bank.csv` gives the fibre
and probe centres in µm. `filter_bank_paths.csv` maps each launch to its
outputs, pads, arm imbalance per stage and estimated free spectral range
(FSR) near 1550 nm. The estimate uses λ²/(n<sub>g</sub> ΔL) with group index 3.881.

![Si500 filter bank with independent heaters and passive lattice filters](docs/images/filter_bank.png)

| Filter | West inputs | East outputs | Pads | ΔL per stage (µm) | FSR (nm) |
| --- | --- | --- | --- | ---: | ---: |
| L1 | W1, W2 | E1, E2 | — | 64.8 | 9.55 |
| L2 | W3, W4 | E3, E4 | — | 129.6 | 4.78 |
| H1 | W5, W6 | E5, E6 | N4, N5 | 32.4 | 19.11 |
| H2 | W7, W8 | E7, E8 | N11, N12 | 64.8 | 9.55 |
| H3 | W9, W10 | E9, E10 | N18, N19 | 129.6 | 4.78 |
| H4 | W11, W12 | E11, E12 | N25, N26 | 259.2 | 2.39 |

Align on the outer loopbacks and measure the straight references W0 to E0
and W13 to E13. Launch TE light into one input at a time and sweep both
outputs with the heaters off. Compare H2 with L1 and H3 with L2 to see how
a second stage changes the passband at similar fringe spacing.

Track one MZI minimum while tuning its pad pair within independently
established limits. A shift of half the measured FSR corresponds to about
π radians of differential phase. Record voltage and current separately.
The sample has no calibrated heater power or temperature model.
