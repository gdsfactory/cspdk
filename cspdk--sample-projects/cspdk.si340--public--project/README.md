# CORNERSTONE Si340 sample project

Compare three heater lengths against passive references on a 12-device
C-band Mach–Zehnder interferometer (MZI) die. Run from this directory with
Python 3.12 and uv.

```bash
uv run --project ../.. python -m mycspdk
uv run --project ../.. --extra dev python -m pytest -q
```

Run these commands inside the CSPDK checkout. Add `--help` after
`mycspdk` for options or `--output build/trial` for a separate run.

Open `build/thermal_mzi_die.gds` and use `build/thermal_mzi_die.csv` to
locate 36 fibre ports (`vertical_te`) and 18 probe centres (`pad`) in µm
from the die centre. In the middle row, compare the passive `H0_D50` with
`H200_D50`. Follow the leads from `H200_D50_e1` and `H200_D50_e2`, spaced
500 µm apart, to the two ends of its heater.
Run `uv run --project ../.. python -m mycspdk --spectra` for the three passive reference curves.
The rib gratings and heater response require characterisation.

See the [measurement guide](MEASUREMENTS.md) for the device map and
limitations. Run `uv run --project ../.. python mycspdk/samples/mzi_with_gratings.py`
to view the passive MZI and plot its SAX spectra.

The optional `uv run --project ../.. gfp test` command requires an active
[GDSFactory+](https://gdsfactory.com) subscription.

The Si340 rib router and contoured protection mask require the checkout.
For the editor, follow the [project setup](../../README.md#sample-projects).

In GDSFactory+ v2, open the [rib MZI with three gratings](mycspdk/mzi_gratings_rc.gsch)
to edit the schematic. The output fibres are 500 µm apart.
