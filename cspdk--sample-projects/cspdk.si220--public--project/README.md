# CORNERSTONE Si220 switch test die and heated interferometer

Build a C-band Mach–Zehnder interferometer with four grating couplers
and two wired probe pads. Run these commands here with Python 3.12 and uv.

```bash
uv run --project ../.. python -m mycspdk
uv run --project ../.. --extra dev python -m pytest -q
```

Run these commands inside the CSPDK checkout. Add `--help` after
`mycspdk` for options or `--output build/trial` for a separate run.

Open `build/transceiver_mzi.gds` and `build/transceiver_mzi.csv`.
From left to right, the fibres are `o2`, `o1`, `o4`, `o3` at 127 µm pitch.
Launch at `o1` and read `o4` and `o3`. Above the interferometer, follow the metal
leads from pads `e1` and `e2` to opposite ends of the upper-arm heater.
The CSV gives pad centres in µm, 250 µm apart.

Try a longer [heater](mycspdk/samples/transceiver_mzi.py) and compare the
lead directions with the default 100 µm example. The pad pitch stays fixed.

```bash
uv run --project ../.. python -m mycspdk --heater-length 320 --output build/long
```

Add `--all` to simulate the same length.

## Heater sweep in GDSFactory+ v2

Open this folder in its own window. To use the checkout, run
`uv add --editable ../..` here first. This changes the local project files.
Choose **Select PDK → cspdk.si220** and open
[mzi_heater_sweep.gsch](mycspdk/mzi_heater_sweep.gsch). Both `S` and `C`
should show four-port MMI symbols. If either is a dashed box, use
**Reload Schematic** after the Si220 library loads.

Choose **Simulate → Advanced → DC → Schematic** to sweep the current
from 0 to 40 mA. The bar and cross powers should vary in opposite directions.
Repeat with **Layout** using the checkout. CSPDK 2.2.0 shorts the heater
terminals during extraction and gives a flat layout response.

## Switch test die

![Half die with reference links, phased array, 16-way switch and four heated MZIs](docs/images/switch_test_die.png)

Run `uv run --project ../.. python -m mycspdk --all` to build
[`switch_test_die`](mycspdk/samples/switch_test_die.py). Open
`build/switch_test_die.gds` alongside `build/switch_test_die.csv`.
The map lists 54 fibre sites and 46 pad centres in µm from the centre of
a 5500 × 4900 µm Run 50 half die. Use the four corner crosses for alignment.

- Start with `REFC_W0` to `REFC_E0` for a C-band reference. The north
  corners each have four passive links, C-band on the left and O-band
  (`REFO`) on the right. Between them, `ARRAY` has four heated channels
  with outputs on 127 µm pitch.
- Launch at `SW_in` and read `SW_out_1` through `SW_out_16`, south to north.
  Prefix the switch names in [the measurement guide](MEASUREMENTS.md)
  with `SW_`, for example `SW_S1_L` and `SW_S1_R`.
- Compare `H100`, `H200`, `H300` and `H400` across the south edge. These
  MZIs use fixed heater lengths in µm. Each has the same four-fibre order
  as the standalone MZI. The `--heater-length` option changes only the
  standalone layout and its simulated sweep.

The export uses the example top name `Cell0_Example`. Before submission,
use your institution's name and run the foundry design rule checks.

## Passive routing

Run `uv run --project ../.. python -m mycspdk.sample_route_python` to write
`build/fibre_links.gds` and estimate the loss of each link at 1565 nm.
The [routing example](mycspdk/sample_route_python.py) connects four pairs
of gratings on 127 µm pitch. Each west port feeds the east port with the
same number. The estimate includes both gratings.

## More examples

The [GDSFactory+](https://gdsfactory.com) editor and the automatic heater
routing in the [Clements mesh](mycspdk/samples/sample_clements_mesh.py)
and [OPA switch tree](mycspdk/samples/sample_mzi_tree.py) require an
active subscription.

Both dies use a 300 µm taper from a 450 nm strip to a 350 nm facet tip.
This example illustrates routing. The coupling efficiency is uncharacterised.

![Clements mesh, OPA switch tree, edge taper and off-grid connection](docs/images/si220-routing.png)

- Compare [heater I–V curves](mycspdk/samples/heater_iv_curve.py) and
  [resistance versus length](mycspdk/samples/heater_resistance_vs_length.py).
- Follow the [notebook setup](notebooks/README.md) to try the
  [MZI optimisation](notebooks/4_circuit_optimization.ipynb).
- Run `uv run --project ../.. python -m mycspdk --all` to compare SAX and Circulax and
  build the 1×16 switch and phased array. See the [measurement guide](MEASUREMENTS.md).
