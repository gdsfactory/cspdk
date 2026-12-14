# Si500 measurements at 1550 nm

To view the examples individually, run

```bash
uv run --project ../.. python mycspdk/samples/mzi_with_gratings.py
uv run --project ../.. python mycspdk/samples/thermal_mzi_die.py
uv run --project ../.. python mycspdk/samples/coupler_gap_sweep.py
```

`mzi_with_gratings.py` plots two complementary output spectra using SAX.

## Measure heater tuning

`thermal_mzi_die()` pairs three heated 2×2 MZIs with passive copies on the
11.47 × 4.9 mm packaging die. Each label gives the extra lower-arm length
in µm. Fibre rows run south to north at 250 µm pitch. North pads run west
to east from N0 at 300 µm pitch. The heater label appears between its pads.

| Heated MZI | Inputs | Outputs | Probe pads | Passive twin | Inputs | Outputs |
| --- | --- | --- | --- | --- | --- | --- |
| H0 | W7, W8 | E7, E8 | N7, N8 | P0 | W1, W2 | E1, E2 |
| H50 | W9, W10 | E9, E10 | N15, N16 | P50 | W3, W4 | E3, E4 |
| H100 | W11, W12 | E11, E12 | N23, N24 | P100 | W5, W6 | E5, E6 |

1. Align on the outer loopbacks and record straight transmission on
   `W0 → E0` and `W13 → E13`. Launch TE light into one west input at a time.
2. Record both east outputs with the heater off and repeat on the passive
   twin. For H50 and H100, track a transmission minimum as you sweep the
   wavelength around 1550 nm. For balanced H0, track the output power split.
3. Probe one pair at a time within independently established device limits.
   Record voltage, current and both outputs. The product of voltage and
   current includes lead and contact losses. The 280 × 4 µm upper-arm
   heater has no calibrated power rating or thermal model in this example.

Before submission, give the top cell your institution's `Cell0_` name
and run the foundry checks.

## Measure a directional coupler

`coupler_gap_sweep()` routes six 20 µm couplers on the 11.47 × 4.9 mm packaging
die. The west and east grating rows are numbered from south to north. Use
`W0 → E0` and `W13 → E13` as straight transmission references. The outer
loopbacks on each side help with fibre alignment.

Run `uv run --project ../.. python -m mycspdk` to write `build/coupler_paths.csv`.
Use `input` to identify a launch, including when gaps repeat. Look up the
three port names in `build/coupler_gap_sweep.csv` for fibre coordinates.
For the first pair, launch W1 and collect through on E1 and cross on E2.
Launch W2 separately to reverse those output roles. The table below
shows the lower input of each pair.

The CSV reports the drawn `gap_nm` and the parallel section's `length_um`.
Straight references and loopbacks have a single output in `through` and
blank `cross`, `gap_nm` and `length_um` fields.

| Input | Through | Cross | Gap (nm) | Simulated TE cross fraction at 1550 nm |
| --- | --- | --- | --- | --- |
| W1 | E1 | E2 | 236 | 59.0% |
| W3 | E3 | E4 | 250 | 72.9% |
| W5 | E5 | E6 | 275 | 90.7% |
| W7 | E7 | E8 | 300 | 99.0% |
| W9 | E9 | E10 | 350 | 94.0% |
| W11 | E11 | E12 | 400 | 75.3% |

For each wavelength, subtract the dark readings in linear power units.
Skip points where any signal is at or below the noise floor. For a symmetric
coupler with stable collection efficiencies, pair the two launches on the
same device. Pass through then cross for each launch, swapping E1 and E2
on the second launch.

```python
from mycspdk.samples.coupler_gap_sweep import cross_fraction

split = cross_fraction(w1_e1, w1_e2, w2_e2, w2_e1)
```

The geometric means of the two through and two cross readings contain the
same launch and collection factors, which cancel in the fraction. Check
each launch separately with calibrated outputs if you suspect asymmetry.
The simulation predicts a peak near 300 nm and coupling back to the
through arm at smaller gaps.

These exploratory FEM predictions include both curved approaches. They
assume adiabatic propagation and nominal geometry, and exclude grating
losses and fabrication variation. CSPDK 2.2.0 uses a fixed
50/50 estimate. With the updated C-band SAX model, evaluate
`PDK.models["coupler"](wl=1.55, gap=gap_nm / 1000, length=length_um)`
and use `o1 → o4` for through and `o1 → o3` for cross. The assumed common
loss cancels in the fraction. To reproduce the FEM table, run this command
from the [CSPDK repository root](https://github.com/gdsfactory/cspdk).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --extra femwell python scripts/coupler_fem.py si500
```

For a custom sweep, export the layout and paths together. Unused rows
become extra straight references.

```python
from pathlib import Path

from cspdk.si500 import PDK
from mycspdk.samples.coupler_gap_sweep import coupler_gap_sweep, write_measurements

PDK.activate()
chip = coupler_gap_sweep(gaps=(0.200, 0.230, 0.250))
chip.write_gds("custom.gds")
write_measurements(chip, Path("custom_paths.csv"))
```

The optional
`cross_section="xs_ro500"` rib is experimental and reuses the C-band gratings.
Sweeping this variant down to 200 nm requires the development PDK with the
O-band bend fix.
