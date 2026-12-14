# Ge-on-Si measurements near 3.8 µm

For the development PDK, follow the [editor setup](../../README.md#sample-projects)
in the checkout. For the pinned release, use `uv sync` in this project.
Open this directory in GDSFactory+ v2. Check that the PDK reads
`cspdk.ge_on_si`, the simulation sweeps `wl` from 3.7 to 3.9 µm and
Livewire uses `xs_rib` with 300 µm circular bends.

| Output | CSPDK 2.2.0 | CSPDK checkout |
| --- | --- | --- |
| `waveguide_loop.gds` and SAX loss estimate | Yes | Yes |
| `edge_coupler_die.gds` | Assembled from tapers and straights | Includes `edge_coupler.csv` |
| `edge_mzi.gds` and `edge_mzi.csv` | Skipped | Yes |
| `ysplitter_die.gds` and `ysplitter.csv` | Skipped | Yes |
| `coupler_die.gds` and `coupler.csv` | Skipped | Includes `coupler_spectra.csv` |
| [`--spectrometer`](README.md#mid-ir-fourier-transform-spectrometer) | Skipped | GDS, facet map, calibration, synthetic readout and reconstruction |

CSPDK 2.2.0 lacks the splitter, directional coupler and facet models, so
the corresponding tests skip. To try a development wheel, set
`CSPDK_WHEEL` to the wheel's full path and run

```bash
uv run --with "$CSPDK_WHEEL" python -m mycspdk
uv run --with "$CSPDK_WHEEL" python -m pytest -q
```

The test dies are experimental and await foundry validation.

## Check waveguide loss

The [loop](mycspdk/samples/waveguide_loop.py) has two straight arms and a
U-turn. The first run compares loops with 1 mm and 4 mm of total straight
length. Dividing their difference in insertion loss by 0.3 cm recovers the
PDK's assumed **5 dB/cm** propagation loss at 3.8 µm. The model borrows
the strip qualification target for the rib. To measure rib loss, repeat
the calculation with measured insertion losses and identical launch conditions.

Run `uv run --project ../.. python -m mycspdk.samples.waveguide_loop` to open the layout
and plot three SAX spectra. For a single spectrum in Python, use

```python
from mycspdk.samples.waveguide_loop import loop_transmission

wavelength_um, power = loop_transmission(length=2000)
```

## Compare the interferometer spectra

The two facets sit at x = ±5735 µm, y = 0. Launch at the west facet and
collect at the east facet. The first Y splits the light. Two S-bends per
arm set the path difference before the second Y combines the fields.

The Python sweep includes both facets. In the editor, **Schematic** omits
250 µm of connecting straights per path. At the assumed 5 dB/cm this makes
its peaks 0.125 dB higher than **Layout**. The fringe positions agree.
Facet overlap is estimated at 3.8 µm and held fixed across the sweep.
The model excludes bend radiation and facet reflections.

## Compare edge couplers

The [facet die](mycspdk/samples/edge_coupler_die.py) has ten west-to-east
paths on a 250 µm pitch. Each tip stays at full width through the 35 µm
dicing strip. Compare rows at a common width to investigate taper loss.
Each path includes both facets and the intervening rib. The label above
each path identifies the reference (REF) or the row (EC1–EC9), facet
width (W) and taper length (L), both in µm.

| Row from south | Facet width | Taper lengths per end |
| --- | --- | --- |
| 0 | 3.2 µm rib | No taper |
| 1–3 | 10 µm | 250, 500, 1000 µm |
| 4–6 | 10.5 µm | 250, 500, 1000 µm |
| 7–9 | 11 µm | 250, 500, 1000 µm |

Divide the received power in each row by that in row 0 and compare with
`build/edge_coupler.csv`. For a centred 8 µm mode-field diameter at 3.8 µm,
the simulated power overlap is 0.325 at one bare rib end and 0.533 at one
10.5 µm facet. Both ends contribute, giving **2.69 times the reference
power** in rows 4–6. The model assumes adiabatic tapers, so all three
lengths give the same prediction. Measure their differences to investigate
taper loss. Reflections, misalignment and higher-order modes are omitted.

## Measure splitter transmission and balance

The [splitter die](mycspdk/samples/ysplitter_die.py) has 38 facets, each
10.5 µm wide. Open `build/ysplitter.csv` for the input and output coordinates
in µm relative to die centre and the simulated power ratios. Start at row 0
in the south and work north. East outputs have a 250 µm pitch.

| Row | Input flare | Notch gaps from south to north |
| --- | --- | --- |
| 0 | Through reference | Matched facets and upper-arm S-bend |
| 1–4 | 30 µm | 700, 800, 900, 1000 nm |
| 5–8 | 40 µm | 700, 800, 900, 1000 nm |
| 9–12 | 50 µm | 700, 800, 900, 1000 nm |

1. Launch TE light at 3.8 µm into `west_0` and record power at `east_0`.
2. Keep launch power constant. For each remaining row, divide each output
   power by the reference power, using linear units.
3. Sum the two ratios for total transmission. Divide the upper ratio by
   the sum for the upper arm's share.

Row 6 has a 40 µm flare and 800 nm notch. The scalar beam propagation
model predicts **0.48849 per arm** relative to the reference. The model
assumes symmetry and omits reflections, vertical radiation and polarisation
conversion. Measure the actual balance on the die.

## Choose a directional coupler

The [coupler die](mycspdk/samples/coupler_die.py) has two straight
references in row 0 and 16 four-port devices. The fibre pitch is 250 µm.
The rows run south to north in four blocks of increasing gap (700, 800,
900 and 1000 nm). Each block sweeps coupling lengths of 60, 110, 155 and
210 µm. Use `build/coupler.csv` to locate each facet relative to die centre.

1. Launch TE light at 3.8 µm into the lower west facet in row 0. Record the
   lower east power as the reference.
2. Use the same launch power at each lower west input. Record the lower
   east (through) and upper east (cross) powers in linear units.
3. Divide cross power by the sum of both outputs for the cross fraction.
   Divide that sum by the reference power to check transmission.

At 3.8 µm, rows 10 and 15 have almost equal power in both outputs.
Row 15 delivers more total power in the simulation.

| Row | Gap | Length | Cross fraction | Total relative to row 0 |
| --- | --- | --- | --- | --- |
| 10 | 900 nm | 110 µm | 50.4% | 80.0% |
| 15 | 1000 nm | 155 µm | 49.8% | 92.1% |

For a wavelength sweep, repeat the reference measurement at each wavelength.
Compare the results with `build/coupler_spectra.csv`, which covers all 16
devices from 3700 to 3900 nm in 2 nm steps. The model interpolates scalar
beam propagation simulations and assumes matched access paths. It predicts
the split and relative transmission, with no estimate of fibre bandwidth.

![Predicted split and relative transmission of rows 10 and 15](docs/images/coupler_spectra.png)

The CSPDK source repository includes the simulation scripts
`scripts/ge_on_si_facet_modes.py` (requires the `femwell` extra),
`scripts/ge_on_si_ysplitter.py` and `scripts/ge_on_si_coupler.py`.
Run `scripts/ge_on_si_tables.py` to reproduce the wavelength tables.
