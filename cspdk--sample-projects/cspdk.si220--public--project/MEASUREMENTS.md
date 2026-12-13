# Si220 fibre and probe maps

From the project directory, run `uv run --project ../.. python -m mycspdk --all`. Each GDS
in `build/` has a matching CSV with the coordinates of its fibres and probe
pads in µm from the layout origin. The [switch test die](README.md#switch-test-die)
includes a half-die frame. Add a frame to any standalone layout and
follow the foundry submission procedure before fabrication.

## Select one of 16 outputs

The [switch tree](mycspdk/samples/switch_tree.py) uses 15 balanced thermal
interferometers. Each has a 1×2 MMI splitter and a 2×2 MMI combiner.
Launch at `in` on the west side. Outputs run south to north on a 127 µm pitch
along the east side. The left and right probe pads of each switch are 200 µm
apart. Use `S1_L` and `S1_R` for the first switch.

Use `switch_paths.csv` to find the four switches along a path. For example,
to select `out_11`, take the north branch of S1, south of S3, north of S6
and south of S13. Calibrate each branch on the bench. The table specifies
physical directions and makes no assumption about the voltage needed to
select either output.

![Probe pairs and the route to output 11](docs/images/switch_map.png)

Try `switch_tree(stages=3, output_pitch=250)` for eight outputs. The
staggered placement leaves room for straight leads to opposite pad banks.
All three examples use ordinary GDSFactory routing.

## Compare four emitter channels

The [phased array](mycspdk/samples/sample_lidar.py) uses three 1×2 MMIs
to split one launch into four equal-length paths. The default emitter pitch
is 40 µm. Pair each `out_1` through `out_4` with the corresponding heater
terminals, for example `e1_l` and `e1_r`. From west to east the south bank
drives channels 1 and 2, while the north bank drives 4 and 3. The layout
provides independent phase control. It does not predict far-field steering.

## Compare two simulations of a passive transceiver

The [thermal transceiver](mycspdk/samples/transceiver_mzi.py) has four
gratings, two probe pads and external illumination and receivers.
Open `transceiver_mzi.png` and `transfer.csv` to compare the 1550 nm
SAX and Circulax predictions for launch at `o1`. Both use the same MZI
core netlist and heater assumptions. The two outputs exchange power as
the heater phase changes. The simulation omits the fibre fanout, grating
and electrical lead losses. The simulated voltages give no drive rating.

![Phased array, transceiver and simulated output powers](docs/images/phase_control.png)

## Check layout connectivity

[The LVS tests](tests/test_system_lvs.py) use Elvis to check the GDS
hierarchy and port metadata against Python connection maps. They compare
the switch unit and tree separately, trace the phased-array feed, and check
the transceiver core, fibre array and pad connections. A deliberate branch
swap must fail. These checks complement the polygon continuity tests and
the foundry DRC process. They need the hierarchical GDS with port metadata.

## Heater current sweep

Open [mzi_heater_sweep.gsch](mycspdk/mzi_heater_sweep.gsch) in GDSFactory+ v2
and select **Simulate → Advanced → DC → Schematic**. As the current through
heater `H` increases, light switches between the `bar` and `cross` outputs.

Ground means 0 V in this simulation. `GND` provides the return path for
the current source. `GND_ref_l` and `GND_ref_r` hold both ends of the
reference heater `R` at 0 V, so no current flows through it. These symbols
set simulation conditions. They don't add metal connections to the layout.
`dark` monitors the unused optical input.

[thermal_mzi_sweep.py](mycspdk/samples/thermal_mzi_sweep.py) shows the
same experiment in Python with an illustrative thermal model.

![Thermal MZI sweep](docs/images/thermal_mzi_sweep.png)
