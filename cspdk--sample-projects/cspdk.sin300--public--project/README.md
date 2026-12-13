# CORNERSTONE SiN300 sample project

Compare two heater widths with passive references on 18 C-band and
O-band Mach–Zehnder interferometers (MZIs). Run from this directory with
Python 3.12 and uv.

```bash
uv run --project ../.. python -m mycspdk
uv run --project ../.. --extra dev python -m pytest -q
```

Run these commands inside the CSPDK checkout. Add `--help` after
`mycspdk` for options or `--output build/trial` for a separate run.

Open `build/heater_die.gds` and use `build/heater_die.csv` to locate 54
fibre ports (`vertical_te`) and 24 probe centres (`pad`) in µm from the
die centre. In the top row, compare the passive `C200_W0` with `C200_W2000`.
Follow the leads to `C200_W2000_e1` and `C200_W2000_e2`, 120 µm apart.
The example includes no calibrated heater drive limits.

Add `--spectra` to `uv run --project ../.. python -m mycspdk` to export the simulated
power split of the two passive references. The [measurement guide](MEASUREMENTS.md)
covers fringe spacing, probe pitches and institution naming.

The optional `uv run --project ../.. gfp test` command requires an active
[GDSFactory+](https://gdsfactory.com) subscription.

In GDSFactory+ v2, open the [MZI with three gratings](mycspdk/mzi_gratings_nc.gsch)
to edit the schematic.
