# SiN300 heater measurements

## Measure heater efficiency

The 11.47 × 15.45 mm die has six rows of three matched MZIs. Each MZI has a
100 µm path imbalance. Read the labels from top to bottom, then left to
right within each row.

| Row | Passive reference | Template width, 0.9 µm | Recommended width, 2 µm |
| --- | --- | --- | --- |
| C band, 200 µm | C200_W0 | C200_W900 | C200_W2000 |
| C band, 400 µm | C400_W0 | C400_W900 | C400_W2000 |
| C band, 800 µm | C800_W0 | C800_W900 | C800_W2000 |
| O band, 200 µm | O200_W0 | O200_W900 | O200_W2000 |
| O band, 400 µm | O400_W0 | O400_W900 | O400_W2000 |
| O band, 800 µm | O800_W0 | O800_W900 | O800_W2000 |

The row gives the filament length. `W` gives the width in nm. CORNERSTONE
recommends 2 µm for reliability. The 200 µm × 0.9 µm heater reproduces the
template geometry. The other lengths are experimental variants.

1. Align three fibres on 127 µm pitch below each MZI. Start at 20° for C
   band or 7° for O band. From left to right, `o1` is the input, and `o3`
   and `o2` are the complementary outputs.
2. Record the passive spectrum for the row and the unpowered spectrum of
   each heated device. Probe the upper pads, `e1` on the left and `e2` on
   the right. Pad centres are 120, 320 or 720 µm apart for the three lengths.
3. At a fixed wavelength, plot the fraction of total output power at `o3`
   against measured electrical power `V × I`. Compare the power between
   adjacent maxima and minima to estimate the power for a π phase shift.
   The sample includes no calibrated thermal response or drive limits.

Ports start with the device label, for example `C200_W2000_e1`. The PDK's
electrical ports lie on the north edges of the 100 µm square pads. The
CSV gives their centres, 50 µm south of those ports.

## Check the passive references

Run `uv run --project ../.. python -m mycspdk --spectra` to simulate the routed `C200_W0`
and `O200_W0` layouts. Compare `o3_fraction` in `build/passive_spectra.csv`
with the measured fraction `P(o3) / (P(o2) + P(o3))` in linear power units.
For the 100 µm imbalance, the development models predict about 12.2 nm
between adjacent peaks near 1550 nm and 8.5 nm near 1310 nm. Compare the
spacing first. Fabrication shifts can move the absolute peak wavelengths.

## Export with an institution name

Replace `Example` with your institution name. This writes `heater_die.gds`
in the current directory with a `Cell0_` top cell and no port metadata.

```bash
uv run --project ../.. python mycspdk/samples/heater_die.py --institution Example
```
