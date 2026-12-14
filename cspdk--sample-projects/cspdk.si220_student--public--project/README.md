# CORNERSTONE Student SOI MPW 9

Compare two unbalanced Mach–Zehnder interferometers (MZIs) and a straight
reference on 220 nm SOI. CSPDK 2.2.0 lacks the Student PDK. To use the
checkout, run these commands with Python 3.12 and uv from this directory
inside the repository.

```bash
uv run --project ../.. python -m mycspdk
uv run --project ../.. --extra dev python -m pytest -q
```

The `--project ../..` option selects the repository's environment.
Add `--help` after `mycspdk` to list options or `--output build/trial` to
keep a second run separate from the original files.

Open `build/mzi_die.gds` for layout review. The 6 × 3 mm outline marks the
student design area. `build/mzi_die.csv` lists the six TE grating centres in
µm from the centre of that area. Use two independently positioned fibres,
launching on the left and collecting on the right.

| Label | y (µm) | Measurement |
| --- | ---: | --- |
| REF | −250 | Straight reference for the grating pair |
| D50 | 0 | 50 µm extra length in the lower arm |
| D100 | 250 | 100 µm extra length in the lower arm |

`build/transmission.csv` contains SAX predictions for the exported layout
from 1530 to 1570 nm. Each row gives the wavelength in nm and three linear
power fractions, including both gratings. Plot `D50 / REF` and `D100 / REF`
against `wavelength_nm` to remove the common grating response.

Near 1550 nm the predicted free spectral range (spacing between adjacent
peaks) is about 12.4 nm for D50 and 6.2 nm for D100. Compare these with
λ²/(n_g ΔL) using the model's approximate group index of 3.87. These
predictions assume a Gaussian grating response and 3 dB/cm propagation
loss. Normalising a measurement by REF still leaves splitter loss and
differences in fibre alignment.

![Student MZI layout and simulated transmission for both path delays](docs/images/student_mzi.png)

## Change the delay in GDSFactory+ v2

Open [delay.gsch](mycspdk/delay.gsch) and simulate transmission from
`o1` to `o2` over 1.53–1.57 µm. The centre component `mzi` starts at
the D50 setting. Select it, change `delay` from 50 to 100 µm, save and
simulate again. The spacing between peaks should halve. Use the
[reference pair](mycspdk/reference.gsch) to compare the grating response.

The schematic and [Python layout](mycspdk/samples/mzi_die.py) share the
`student_mzi` cell. Editing the schematic leaves the three die rows unchanged.
Both dies use the single 120 nm etch. Check the deck against the Student
MPW 9 rules before submission. The generic SOI pre-DRC expects a different
die size and flags the Student grating's 335 nm teeth under its 350 nm rule.

## Four experiments on one teaching die

```bash
uv run --project ../.. python -m mycspdk --lab-die
```

This adds `build/lab_die.gds`, `build/lab_die.csv` and `build/lab_spectra.csv`
to the default MZI export. The [Python layout](mycspdk/samples/lab_die.py)
places twelve sites on a separate 6 × 3 mm Student die. The corner crosses
and site labels are on the etched label layer.

![Student lab die with splitters, interferometers, feedback rings and loss paths](docs/images/lab_die.png)

Use the 27 fibre coordinates in `lab_die.csv`, in µm from die centre.
Start with independent TE probes at 10° and align on **A1**. Launch from
the left and collect on the right. The horizontal separation is 1425.6 µm
throughout. Record output power divided by input power on a common
wavelength grid. Repeat A1 between rows to check alignment drift.

| Sites | Exercise | What to compare |
| --- | --- | --- |
| A1–A3 | Splitter balance | A1 is the straight reference. For the 1×2 and 2×2 MMIs, divide upper output power by the sum of both outputs. Launch into `A3_in` with `A3_in_top` dark. Expect about 50% for both splitters. |
| B1–B3 | Interference | Divide by A1. The matched MZI should be nearly flat. Compare the 50 and 100 µm delays with the 12.4 and 6.2 nm fringe spacings above. |
| C1–C3 | Ring resonance | Each 2×2 MMI feeds its upper output back to its upper input. Divide by A1 and measure adjacent dip spacing as the loop height increases from 90 to 160 to 230 µm. The model gives about 1.21, 0.95 and 0.78 nm. |
| D1–D3 | Propagation loss | Move the receiving fibre 420 µm above the input. At each wavelength, fit insertion loss in dB against `straight_um / 10000`. The slope is dB/cm. All three paths have twelve identical bends. |

`lab_spectra.csv` contains SAX predictions for the routed layout at 0.025 nm
steps. The raw output columns are linear power fractions. The
`analyse_lab` function calculates `*_upper_share`, `*_relative` and
`loss_db_cm` from those fractions. The simulated cutback recovers the
assumed 3 dB/cm. Repeat fibre realignment to estimate uncertainty before
interpreting a measured slope.

The [Student models](../../cspdk/si220_student/model_sources.md) assume
quadrature at the 2×2 MMI and omit its internal delay. The ring exercise
illustrates how the spacing changes with loop length. Absolute resonance
wavelengths and spacings require characterisation of the MMI. The export
uses a descriptive top-cell name for layout review. Follow the current
Student submission rules for naming and mask preparation.
