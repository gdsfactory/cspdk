# CORNERSTONE Si500 sample project

The examples default to the 1550 nm C-band rib (`xs_rc500`) in `cspdk.si500`.
From this project directory, export the layouts and check the port maps
without opening a viewer.

```bash
uv sync
uv run python -m mycspdk
uv run pytest -q
```

Each GDS in `build/` has a CSV with the same name. Coordinates are in µm
relative to die centre. Use the `vertical_te` rows for fibre alignment and
the `pad` rows for probing. Only pads connected to heaters are listed.

Start with H50 in [the heated die](mycspdk/samples/thermal_mzi_die.py).
Compare its transmission with P50, the passive reference. The
[measurement guide](MEASUREMENTS.md) lists the fibre and pad numbers
and explains the six gaps in the directional coupler sweep.

In GDSFactory+ v2, open the [MZI with three gratings](mycspdk/mzi_gratings_rc.gsch)
to edit the schematic.
