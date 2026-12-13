# CORNERSTONE Student SOI MPW 9

Compare two unbalanced Mach–Zehnder interferometers (MZIs) and a straight
reference on 220 nm SOI. CSPDK 2.2.0 lacks the Student PDK. Until the next
release, run these commands with Python 3.12 and uv from this directory
inside the CSPDK checkout.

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
The layout uses the single 120 nm etch. Review the Student MPW 9 rules
and run the appropriate foundry checks before submission.
