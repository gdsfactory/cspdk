# CORNERSTONE Si340 sample project

Compare three heater lengths against passive references on a 12-device
C-band Mach–Zehnder interferometer (MZI) die. Run from this directory with
Python 3.12 and uv.

```bash
uv run --project ../.. python -m mycspdk
uv run --project ../.. --extra dev python -m pytest -q
```

Run these commands inside the CSPDK checkout. Add `--help` after
`mycspdk` for options or `--output build/trial` for a separate run.

Open `build/thermal_mzi_die.gds` and use `build/thermal_mzi_die.csv` to
locate 36 fibre ports (`vertical_te`) and 18 probe centres (`pad`) in µm
from the die centre. In the middle row, compare the passive `H0_D50` with
`H200_D50`. Follow the leads from `H200_D50_e1` and `H200_D50_e2`, spaced
500 µm apart, to the two ends of its heater.
Run `uv run --project ../.. python -m mycspdk --spectra` for the three passive reference curves.
The rib gratings and heater response require characterisation.

See the [measurement guide](MEASUREMENTS.md) for the device map and
limitations. Run `uv run --project ../.. python mycspdk/samples/mzi_with_gratings.py`
to view the passive MZI and plot its SAX spectra.

The optional `uv run --project ../.. gfp test` command requires an active
[GDSFactory+](https://gdsfactory.com) subscription.

The Si340 rib router and contoured protection mask require the checkout.
For the editor, follow the [project setup](../../README.md#sample-projects).

In GDSFactory+ v2, open the [rib MZI with three gratings](mycspdk/mzi_gratings_rc.gsch)
to edit the schematic. The output fibres are 500 µm apart.

## Passive 90° hybrid for coherent reception

```bash
uv run --project ../.. python -m mycspdk --hybrid
```

Alongside the thermal die, this writes `build/optical_hybrid.gds` and a
matching `.csv` port map. From left to right the six TE gratings are
**I−, signal, Q−, Q+, LO, I+** on a 127 µm pitch. Launch a coherent signal
and local oscillator (LO) and subtract the paired output powers to recover
the in-phase (I) and quadrature (Q) components.

Open [optical_hybrid.gsch](mycspdk/optical_hybrid.gsch) to edit the
`hybrid_core` and gratings or inspect wavelength-dependent transmission.
The [Python sample](mycspdk/samples/optical_hybrid.py) performs a separate
phase scan at 1550 nm with 1 mW per input fibre. SAX solves the netlist
extracted from the routed layout, including gratings. The sample adds both
fields at each output before computing power. `build/hybrid_phase.csv`
contains all four powers and both differences in µW. The matching PNG
marks four QPSK phases on the I/Q trace.

![Simulated I and Q power differences versus phase and the four QPSK symbols](docs/images/hybrid_phase.png)

Two 1×2 splitters feed two 2×2 MMI mixers. Moving the I mixer by 73 nm
lengthens one arm and shortens the other, giving 146 nm of differential
length (90.23° at a modelled effective index of 2.661). To see both
channels coincide, set `offset=0` in `optical_hybrid` and rerun the scan.

The [Si340 models](../../cspdk/si340/model_sources.md) assume equal MMI
splitting, ideal through/cross quadrature, 0.3 dB excess loss per MMI and
lossless propagation. Elliptical gratings reuse the rectangular response.
The simulation omits detectors, noise and fabrication variation.

## Hybrid characterisation die

```bash
uv run --project ../.. python -m mycspdk --hybrid-die
```

The [Python layout](mycspdk/samples/hybrid_die.py) adds a separate
`build/hybrid_die.gds` to the default thermal die export. Its 11.47 × 4.9 mm
frame contains 48 six-fibre hybrids and 12 alignment banks. Use the four
corner crosses on the label layer to orient the map. `build/hybrid_die.csv`
lists all 360 fibre coordinates in µm from die centre. Each port name starts
with its site address, for example `A06_signal`.
CSPDK 2.2.0 uses different grating geometry at the same fibre coordinates.

![Si340 hybrid die with six rows of receivers and reference banks at both ends](docs/images/hybrid_die.png)

1. Align a 127 µm pitch TE fibre array at **A01**. Check the three loopbacks
   between fibres 1–6, 2–5 and 3–4, counting from the left. Repeat at column
   10 after each row to check alignment drift.
2. At **A02**, sweep the relative input phase as above. I and Q should
   coincide at this zero-delay control. At **A06**, expect approximately
   90° separation at 1550 nm. Measure columns 03–09 to compare mixer
   displacement trims of −15 to +15 nm in 5 nm steps.
3. Compare column 06 down rows A–F. The differential delay includes
   0, 1, 2, 4, 8 and 16 extra guided wavelengths respectively at 1550 nm.
   These nominally equivalent biases have different wavelength dependence.
   For example, the predicted phase at 1560 nm is 89.3° for A06 and 30.0°
   for F06.

`build/hybrid_dispersion.csv` gives the wrapped differential phase in degrees
from 1525 to 1575 nm. The calculation uses the placed mixer displacement
and the Si340 strip propagation model. It assumes matched bends and ideal
MMIs. Compare it with the phase difference fitted to the two balanced
power traces at each wavelength.
