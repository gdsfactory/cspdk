# CORNERSTONE SiN300 sample project

Compare two heater widths with passive references on 18 C-band and
O-band Mach–Zehnder interferometers (MZIs). Run from this directory.

```bash
uv sync
uv run python -m mycspdk
uv run pytest -q
```

Open `build/heater_die.gds` and use `build/heater_die.csv` to locate 54
fibre ports (`vertical_te`) and 24 probe centres (`pad`) in µm from the
die centre. Start with `C200_W0` and compare it with `C200_W2000`. The
example includes no calibrated heater drive limits.

Add `--spectra` to `uv run python -m mycspdk` to export the simulated
power split of the two passive references. The [measurement guide](MEASUREMENTS.md)
covers fringe spacing, probe pitches and institution naming.

The optional `uv run gfp test` command requires an active
[GDSFactory+](https://gdsfactory.com) subscription.

In GDSFactory+ v2, open the [MZI with three gratings](mycspdk/mzi_gratings_nc.gsch)
to edit the schematic.
