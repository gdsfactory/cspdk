# CORNERSTONE Si340 sample project

Compare three heater lengths against passive references on a 12-device
C-band Mach–Zehnder interferometer (MZI) die. Run from this directory.

```bash
uv sync
uv run python -m mycspdk
uv run pytest -q
```

Open `build/thermal_mzi_die.gds` and use `build/thermal_mzi_die.csv` to
locate 36 fibre ports (`vertical_te`) and 18 probe centres (`pad`) in µm
from the die centre. Start with `H0_D50` and compare it with `H200_D50`.
The rib gratings and heater response require characterisation.

See the [measurement guide](MEASUREMENTS.md) for the device map and
limitations. Run `uv run python mycspdk/samples/mzi_with_gratings.py`
to view the passive MZI and plot its SAX spectra.

The optional `uv run gfp test` command requires an active
[GDSFactory+](https://gdsfactory.com) subscription.

In GDSFactory+ v2, open the [rib MZI with three gratings](mycspdk/mzi_gratings_rc.gsch)
to edit the schematic. The output fibres are 500 µm apart.
