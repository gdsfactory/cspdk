# CORNERSTONE SiN200 visible sample project

Measure splitter balance at 520 nm, estimate waveguide loss across three
bands and [simulate an optical phased array](#optical-phased-array-at-638-or-780-nm)
at 638 or 780 nm. Run from this directory with Python 3.12 and uv.

```bash
uv run --project ../.. python -m mycspdk
uv run --project ../.. --extra dev python -m pytest -q
```

Run these commands inside the CSPDK checkout. Add `--help` after
`mycspdk` for options or `--output build/trial` for a separate run.

## Three-band characterisation die

Run `uv run --project ../.. python -m mycspdk --visible-die` to export
[64 test sites](mycspdk/samples/visible_die.py) on the 11.47 × 15.45 mm
MPW 4 outline. Open `build/visible_die.gds`. The four crosses on the label
layer mark (±5420, ±7470) µm from the die centre.

![SiN200 die with 520 nm splitters in the south, 638 and 780 nm arrays above and a cutback bank in each band](docs/images/visible_die.png)

Select an input in `build/visible_die_sites.csv` and find its coordinates
in `build/visible_die.csv`. All 459 ports use µm from the die centre.
Output names start with the site ID. Use the listed TE fibre angle and
start each band with its 1 mm cutback. Use `extra_length_um` to fit loss
against the 3, 5, 7 and 9 mm arms.

| Band | Measurement |
| --- | --- |
| 520 nm | Compare 2, 4 and 8 outputs at 127 and 250 µm pitch, then check the 16-way tree at 127 µm. For example, launch at `S8-P127_in` and measure `S8-P127_out_1` through `S8-P127_out_8`. |
| 638 and 780 nm | Each row holds seven arrays with fixed phase steps from −135° to +135° in 45° increments. Pitch increases northwards from 10 to 15 to 20 µm. Compare `A638-10-M90` and `A638-10-P90` with the equal-path centre `A638-10-P0` using the imaging setup below. |

## Check the 1×8 splitter

![Balanced splitter tree with eight outputs on 127 µm pitch](docs/images/splitter_tree.png)

Open `build/splitter_tree.gds` and locate the fibres with
`build/splitter_tree.csv`. Launch 520 nm TE light at the west grating
(`in`) and collect `out_1` through `out_8` from south to north on a 127 µm
array. Set the fibres 17° from vertical. Divide each output power by the
sum of all eight powers in linear units. An equal split gives 12.5% each.

The [tree](mycspdk/samples/splitter_tree.py) uses three stages of 1×2
MMIs. Mirrored 360 nm S-bends give every output the same path length,
with 10 µm tapers to the 270 nm MMI and grating ports.

For a second comparison, the [MPW 4 cutbacks](https://github.com/gdsfactory/cspdk/blob/main/references/december-2026/CORNERSTONE-Silicon-Nitride-Visible-MPW4-Standard-Components.pdf)
on p. 11 give 3.19 dB per lower branch and 3.03 dB per upper branch.
If that imbalance repeats at every stage, `out_8` should be 0.48 dB
stronger than `out_1`. This estimate assumes identical routing and fibre
coupling losses. Check alignment before attributing a difference to the MMIs.

## Measure waveguide loss

Open `build/visible_cutback.gds` and use `build/visible_cutback.csv` to
locate all 15 fibre pairs in µm from the die centre.
`build/visible_cutback_paths.csv` pairs the ports and lists each guide’s
wavelength, width, fibre angle and measured layout lengths. Start with
`n638_0_in` and `n638_0_out`, the shortest 638 nm path. The 520 nm paths
use 360 nm waveguides between the grating tapers.

See the [measurement guide](MEASUREMENTS.md) for grating angles and an
example loss fit. Run `uv run --project ../.. python mycspdk/samples/mzi_with_gratings.py`
to view a passive interferometer and plot its SAX spectra. The 520 nm
example uses a 30 µm arm imbalance to keep each 270 nm wide straight
within the 20 µm length limit. The 638 and 780 nm examples use 100 µm.

The optional `uv run --project ../.. gfp test` command requires an active
[GDSFactory+](https://gdsfactory.com) subscription.

In GDSFactory+ v2, open the [MZI with three gratings](mycspdk/mzi_gratings_n780.gsch)
and sweep 760–800 nm. Compare the two output powers around 780 nm.

## Optical phased array at 638 or 780 nm

The [passive array](mycspdk/samples/phased_array.py) feeds eight grating
emitters at 10 µm pitch. Compare the two designs in separate directories.

```bash
uv run --project ../.. python -m mycspdk --array
uv run --project ../.. python -m mycspdk --array 780 --output build/780
```

Open `phased_array.gds` and use `phased_array.csv` to locate the gratings.
Launch coherent TE light at the west port `in`, with the fibre tilted 18°
from vertical at 638 nm or 22° at 780 nm. Collect light from the east gratings
(`emit_1` to `emit_8`, south to north) with an objective. Image its back
focal plane to compare the positions of the interference peaks.

![At 638 nm the phase rises by 90 degrees per emitter and the array factor shifts relative to an equal-path feed](docs/images/array_factor.png)

The three stages follow the 520 nm splitter tree. Shifting the two S-bend
outputs at each split by the same vertical offset preserves the pitch
while changing the path lengths. For a 90° step at 638 nm, the upper
branch is longer by about 376, 188 and 94 nm in successive stages. Each
path is therefore about 94 nm longer than the one to its south. Changing
`phase_step_deg` in `phased_array()` changes the mask. There is no active
phase tuning.

SAX extracts complex transmissions from the routed circuit, including
the gratings, for `array_fields.csv`. The plot `array_factor.png` and
`array_factor.csv` compare this design with a separate equal-path layout.
The calculation sums the fields at their drawn positions with transverse
phase −2π y sin(θ)/λ, then divides the squared magnitude by the squared
sum of field magnitudes. Positive θ points north in air. This transverse
angle is independent of the input fibre tilt.

At 638 nm, the shifted peak near +0.915° repeats near −2.745° and
+4.575°. These **grating lobes** occur because the pitch spans many
wavelengths. Their spacing in sin(θ) is λ/pitch. This normalised array
factor assumes identical emitters. The [PDK models](../../cspdk/sin200/model_sources.md)
describe fibre coupling and omit the single-grating radiation pattern,
mutual coupling and fabrication errors. Absolute emitted power and
relative lobe heights require measurement or an electromagnetic model.

Open [phased_array.gsch](mycspdk/phased_array.gsch) in GDSFactory+ v2.
Change the project's 780 nm sweep to **0.620–0.656 µm** with 73 points.
At 0.638 µm, compare **Layout** with `array_fields.csv`. Adjacent emitters
step by 89.90°. **Schematic** evaluates the S-bend curves directly, while
the layout records their lengths to the nearest nanometre. This accounts
for differences of less than 1° in the eight simulated phases.
Use the Python export for the 780 nm mask.
