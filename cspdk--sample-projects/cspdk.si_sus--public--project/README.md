# CORNERSTONE suspended silicon at 3.8 µm

Measure propagation and bend loss separately with twelve folded TE waveguides
on an 11.47 × 4.9 mm die. The sample uses `cspdk.si_sus` and `xs_sus`.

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

## Measurement map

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
