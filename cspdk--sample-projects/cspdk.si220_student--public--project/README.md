# CORNERSTONE Student SOI MPW 9

Compare two unbalanced Mach–Zehnder interferometers (MZIs) and a straight
reference on 220 nm SOI. Run from this directory in the CSPDK checkout.
Until the Student PDK is released, uv uses the editable checkout two
directories above this project.

```bash
uv sync
uv run python -m mycspdk
uv run pytest -q
```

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

Edit the [reference pair](mycspdk/reference.gsch) in GDSFactory+ v2 or
change the arms in [the Python layout](mycspdk/samples/mzi_die.py).
The layout uses the single 120 nm etch. Review the Student MPW 9 rules
and run the appropriate foundry checks before submission.
