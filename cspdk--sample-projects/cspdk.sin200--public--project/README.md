# CORNERSTONE SiN200 visible sample project

Estimate waveguide loss at 520, 638 and 780 nm using five cutback paths
per wavelength. Run from this directory.

```bash
uv sync
uv run python -m mycspdk
uv run pytest -q
```

Open `build/visible_cutback.gds` and use `build/visible_cutback.csv` to
locate all 15 fibre pairs in µm from the die centre. Start with
`n638_0_in` and `n638_0_out`, the shortest 638 nm path. The 520 nm paths
use 360 nm waveguides between the grating tapers.

See the [measurement guide](MEASUREMENTS.md) for grating angles and an
example loss fit. Run `uv run python mycspdk/samples/mzi_with_gratings.py`
to view a passive interferometer and plot its SAX spectra.

The optional `uv run gfp test` command requires an active
[GDSFactory+](https://gdsfactory.com) subscription.

In GDSFactory+ v2, open the [MZI with three gratings](mycspdk/mzi_gratings_n780.gsch)
to edit the schematic.
