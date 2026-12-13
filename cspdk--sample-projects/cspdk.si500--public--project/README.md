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
