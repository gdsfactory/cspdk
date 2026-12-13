# CORNERSTONE SiN200 visible sample project

Measure splitter balance at 520 nm and estimate waveguide loss at 520,
638 and 780 nm. Run from this directory with Python 3.12 and uv.

```bash
uv run --project ../.. python -m mycspdk
uv run --project ../.. --extra dev python -m pytest -q
```

Run these commands inside the CSPDK checkout. Add `--help` after
`mycspdk` for options or `--output build/trial` for a separate run.

## Check the 1×8 splitter

![Balanced splitter tree with eight outputs on 127 µm pitch](docs/images/splitter_tree.png)

Open `build/splitter_tree.gds` and locate the fibres with
`build/splitter_tree.csv`. Launch 520 nm TE light at the west grating
(`in`) and collect `out_1` through `out_8` from south to north on a 127 µm
array. Set the fibres 17° from vertical. Divide each output power by the
sum of all eight powers in linear units. An equal split gives 12.5% each.

The [tree](mycspdk/samples/splitter_tree.py) uses three stages of 1×2
MMIs. Mirrored 360 nm S-bends give every output the same path length,
with 10 µm tapers to the 270 nm MMI and grating ports.

## Measure waveguide loss

Open `build/visible_cutback.gds` and use `build/visible_cutback.csv` to
locate all 15 fibre pairs in µm from the die centre.
`build/visible_cutback_paths.csv` pairs the ports and lists each guide’s
wavelength, width, fibre angle and measured layout lengths. Start with
`n638_0_in` and `n638_0_out`, the shortest 638 nm path. The 520 nm paths
use 360 nm waveguides between the grating tapers.

See the [measurement guide](MEASUREMENTS.md) for grating angles and an
example loss fit. Run `uv run --project ../.. python mycspdk/samples/mzi_with_gratings.py`
to view a passive interferometer and plot its SAX spectra. The 520 nm
example uses a 30 µm arm imbalance to keep each 270 nm wide straight
within the 20 µm length limit. The 638 and 780 nm examples use 100 µm.

The optional `uv run --project ../.. gfp test` command requires an active
[GDSFactory+](https://gdsfactory.com) subscription.

In GDSFactory+ v2, open the [MZI with three gratings](mycspdk/mzi_gratings_n780.gsch)
and sweep 760–800 nm. Compare the two output powers around 780 nm.
