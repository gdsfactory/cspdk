# CORNERSTONE suspended silicon at 3.8 µm

Measure propagation and bend loss separately with twelve folded TE waveguides
on an 11.47 × 4.9 mm die. Use the optional [absorption sensor](#mid-infrared-absorption-sensor)
to compare a sample against a blank. Both examples use `cspdk.si_sus` and `xs_sus`.

## First run

From this project directory with Python 3.12 and uv installed, run

```bash
uv run --project ../.. python -m mycspdk
uv run --project ../.. --extra dev python -m pytest -q
```

Run these commands inside the CSPDK checkout. Add `--help` after
`mycspdk` for options or `--output build/trial` for a separate run.

This writes `build/loss_die.gds` and `build/loss_die.csv` without opening
a viewer. Only the optional `uv run --project ../.. gfp test` command requires a
[GDSFactory+](https://gdsfactory.com) subscription.

## Mid-infrared absorption sensor

```bash
uv run --project ../.. python -m mycspdk --sensor
```

This also exports a separate sensor block. Inspect the folded waveguides in
`build/absorption_sensor.gds` with core markers enabled. The companion
`absorption_sensor_mask.gds` contains just the etch pattern for integration
into a die. Edit the two lane lengths and gratings in
[absorption_sensor.gsch](mycspdk/absorption_sensor.gsch). The command builds its own layout
from the [Python example](mycspdk/samples/absorption_sensor.py) and simulates
the routed netlist in SAX. Match any schematic edits in Python before exporting.

In GDSFactory+ v2, sweep 3.73–3.87 µm from `long_in` to `long_out` and
from `short_in` to `short_out`. These are the blank traces. The Python
example adds the sample absorption to the waveguides for the second scan.

![Long and short path transmission and recovery of an assumed absorption line](docs/images/sensor_spectrum.png)

The example assumes a Gaussian **added modal loss of 2 dB/cm at 3810 nm**
with a 12 nm full width at half maximum. This synthetic line illustrates
the calculation only. It provides no analyte calibration or detection
limit. The model uses 5 dB/cm background loss, zero excess bend loss and
placeholder gratings (6 dB peak loss per grating, 150 nm bandwidth).

### Measure a sample against a blank

1. Use `build/absorption_sensor.csv` to align a 127 µm pitch mid-IR fibre
   array to the west-facing gratings. Count from the lowest y coordinate.
   Use fibres 1 → 4 for the long path and 5 → 8 for the short reference.
   Launch TE and optimise alignment before the first scan.
2. With a blank covering both paths, record linear transmission
   `T = P_out / P_in` for each path on the same wavelength grid. Repeat
   with the sample over both paths, keeping the fibre array fixed.
   Repeat the blank scan to check drift.
3. Pass the four traces to `recover_absorption`. Use the length difference
   from the port map. Both paths have six identical bends, so the extra
   1 cm in the long path consists entirely of straight waveguide.

```text
R = (T_long_sample / T_short_sample) / (T_long_blank / T_short_blank)
added loss (dB/cm) = −10 log10(R) / (L_long − L_short in cm)
```

The double ratio cancels stable differences in coupling and common loss
changes. Uneven sample coverage or path-dependent drift can bias the
result. Compare the four simulated power ratios and recovered loss in
`build/sensor_spectrum.csv` with `build/sensor_spectrum.png`.

## Loss die measurement map

Each row has a nominal length in mm (L). Each column has a fixed count of
90° bends (B) with a 40.75 µm centreline radius. Both gratings face west.
The output sits 762 µm above the input, six 127 µm fibre pitches away.

| Input y (µm) | x = −5100 µm | x = 0 µm | x = 3000 µm |
| --- | --- | --- | --- |
| 1350 | L3 B2 | L3 B6 | L3 B10 |
| 150 | L5 B2 | L5 B6 | L5 B10 |
| −1050 | L7 B2 | L7 B6 | L7 B10 |
| −2250 | L9 B2 | L9 B6 | L9 B10 |

Use the CSV for exact path lengths including bends and fibre positions
relative to die centre. For example, `L5_B6` corresponds to ports
`L5_B6_in` and `L5_B6_out`.

## Fit measured loss

Copy `build/loss_die.csv` to `build/measured.csv` so a new mask export
leaves your data intact. Add a column named `insertion_loss_db` with
positive fibre-to-fibre insertion loss, `10 log10(P_in / P_out)`, at one
wavelength. Remove unmeasured rows. Use at least three paths with independent
changes in length and bend count, for example `L3_B2`, `L5_B2` and `L3_B6`.

```bash
uv run --project ../.. python -m mycspdk.fit_loss build/measured.csv
```

The fit uses all supplied rows and the exact `length_um` values, including
bend arcs. It converts lengths to centimetres and fits three terms by
least squares.

```text
insertion_loss_db = offset_db + propagation_db_cm × length_um / 10000 + bend_db × bends_90
```

The common offset includes both grating couplers. The bend term is the excess
loss per 90° turn, including transitions. Repeat alignments to check how much
coupling varies between measurements.

The separate SAX example in [waveguide_loop.py](mycspdk/samples/waveguide_loop.py)
uses 5 dB/cm propagation loss and zero excess bend loss. It omits the
placeholder grating response.

## Mask export

The example top cell is `Cell0_Example`. Call `write_loss_die` in
[loss_die.py](mycspdk/samples/loss_die.py) with your institution name
to change it. The export includes slots on 404/0, the outline on 99/0 and
labels on 100/0. It omits the 404/10 core marker. The design uses the MPW 7
**CORNERSTONE to bias** option (`suspended_si_foundry_bias` for DRC).
Confirm the submission requirements with the foundry before fabrication.

In GDSFactory+ v2, open the [waveguide loop](mycspdk/waveguide_loop.gsch)
to edit the schematic.
