# CORNERSTONE Si220 heated interferometer

Build a C-band Mach–Zehnder interferometer with four grating couplers
and two wired probe pads. Run these commands here with Python 3.12 and uv.

```bash
uv sync
uv run python -m mycspdk
uv run pytest -q
```

Open `build/transceiver_mzi.gds` and its matching CSV. From left to right,
the fibres are `o2`, `o1`, `o4`, `o3` at 127 µm pitch. Launch at `o1`
and read `o4` and `o3`. The heater pads `e1` and `e2` are 250 µm apart.
Run `uv run python -m mycspdk --heater-length 320` to change the
[heater](mycspdk/samples/transceiver_mzi.py) from 100 to 320 µm.
Add `--all` to simulate the same length.

## More examples

The [GDSFactory+](https://gdsfactory.com) editor and the automatic heater
routing in the [Clements mesh](mycspdk/samples/sample_clements_mesh.py)
and [OPA switch tree](mycspdk/samples/sample_mzi_tree.py) require an
active subscription.

- Compare [heater I–V curves](mycspdk/samples/heater_iv_curve.py) and
  [resistance versus length](mycspdk/samples/heater_resistance_vs_length.py).
- Run `uv sync --extra notebooks` to try the
  [MZI optimisation](notebooks/4_circuit_optimization.ipynb).

- Run `uv run python -m mycspdk --all` to compare SAX and Circulax and
  build the 1×16 switch and phased array. See the [measurement guide](MEASUREMENTS.md).
- [Start a notebook](notebooks/README.md) for layout, simulation or optimisation.
- In GDSFactory+ v2, open [the heater sweep](mycspdk/mzi_heater_sweep.gsch)
  and simulate the schematic. Both detectors should change power. Layout
  simulation with CSPDK 2.2.0 shorts the heater terminals during extraction
  and gives a flat response. Use the development PDK for that comparison.
