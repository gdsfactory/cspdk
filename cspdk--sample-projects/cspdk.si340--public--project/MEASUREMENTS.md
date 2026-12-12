# Si340 thermal MZI measurements

## Compare heater lengths on a half die

`thermal_mzi_die.py` lays out 12 C-band strip MZIs on a 5.5 × 4.9 mm die.
Each label gives the exposed filament length H and arm length difference D
in micrometres. The H0 column contains a passive reference for each row.

| Row | Reference | 100 µm | 200 µm | 400 µm |
| --- | --- | --- | --- | --- |
| Top | H0 D0 | H100 D0 | H200 D0 | H400 D0 |
| Middle | H0 D50 | H100 D50 | H200 D50 | H400 D50 |
| Bottom | H0 D100 | H100 D100 | H200 D100 | H400 D100 |

Each device has three south-facing gratings on a 127 µm pitch. From left
to right, use `o1` as input and `o3`, `o2` as outputs. The two 100 µm square
probe pads (`e1`, `e2`) sit above the heated devices on a 500 µm pitch.
Die port names include the device label, for example `H200_D50_e1`.

The die is an experimental layout. Its rib gratings include layer 5 for
the Si340 grating overlap rule and connect through 200 µm rib-to-strip
tapers. The rib grating variant has no foundry-verified optical response.
The 2.5 µm filament uses the PDK heater cross-section. Heater resistance,
thermal tuning and drive limits require characterisation. The passive SAX
example does not model these effects.

## Simulate a passive MZI

`mzi_with_gratings.py` routes an input grating and two output gratings to an
MZI. Run the script to plot both output spectra with SAX. In `mzi_spectrum()`,
change `delta_length` to explore the spacing between fringes. Use `xs_sc340`
for C-band strip, `xs_so340` for O-band strip or `xs_rc340` for C-band rib.
