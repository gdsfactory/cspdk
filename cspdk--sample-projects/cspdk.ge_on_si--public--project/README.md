# CORNERSTONE Ge-on-Si at 3.8 µm

Measure rib waveguide loss, compare couplers and Y-splitters, or
[reconstruct a spectrum](#mid-ir-fourier-transform-spectrometer)
with 18 interferometers at 3.8 µm.

## First run

From this project directory, with Python 3.12 and uv installed, run

```bash
uv run --project ../.. python -m mycspdk
uv run --project ../.. --extra dev python -m pytest -q
```

Run these commands inside the CSPDK checkout. Add `--help` after
`mycspdk` for options or `--output build/trial` for a separate run.

Open `build/waveguide_loop.gds` and `build/edge_coupler_die.gds`.
The printed cut-back result should be **5 dB/cm**. This is the assumed
rib loss in the model. Change the straight length in the
[loop](mycspdk/samples/waveguide_loop.py) to see its effect on transmission.

## Interference between two Y junctions

Open this project folder in its own GDSFactory+ window. The editor needs
the checkout for the facet model. Run `uv add --editable ../..` from this
folder to update the local project files. If SAX reports a missing
`edge_coupler`, check **Select PDK → cspdk.ge_on_si**, then **Restart Server**
and **Reload Schematic**. The command-line `--project ../..` option alone
leaves the editor environment unchanged.

Open [edge_mzi.gsch](mycspdk/edge_mzi.gsch) in GDSFactory+ v2 with the
development PDK. Sweep `o1` to `o2` from 3.7 to 3.9 µm. Compare **Layout**
with `build/edge_mzi.csv`. Near 3.8 µm, peaks are about 25 nm apart.
Set `upper_rise=400` in [the Python cell](mycspdk/samples/edge_mzi.py)
to balance the arms and remove the fringes.

![Ge-on-Si interferometer and simulated facet-to-facet transmission](docs/images/edge_mzi.png)

## Other measurements

CSPDK 2.2.0 skips the MZI and both splitter and coupler sweeps.
The development PDK also exports both experimental dies, a facet
measurement map and a 3.7–3.9 µm directional coupler sweep. The
[measurement guide](MEASUREMENTS.md) compares rows 10 and 15 and explains
how to run the development wheel.

In GDSFactory+ v2, open the [waveguide loop](mycspdk/waveguide_loop.gsch)
to edit the schematic.

## Mid-IR Fourier transform spectrometer

```bash
uv run --project ../.. python -m mycspdk --spectrometer
```

With the development PDK, this also writes `build/spectrometer.gds` and
`build/spectrometer_ports.csv`. The [array](mycspdk/samples/spectrometer.py)
samples an interferogram with 18 independent, facet-coupled MZIs. The S-bends
add 8.4 µm of arm imbalance per row. In [the schematic](mycspdk/spectrometer.gsch),
compare the balanced `west_0` to `east_0` path with `west_17` to `east_17`.
The latter has a 142.8 µm path difference and fringes about 24.4 nm apart.

![Simulated transfer matrix, synthetic readout and recovered spectrum](docs/images/spectrometer.png)

SAX computes the facet-to-facet power transfer from the routed layout.
The example passes synthetic peaks at 3754 and 3842 nm through that matrix
and adds Gaussian readout noise with a standard deviation of 0.2% of the
balanced signal. The fit uses nonnegative least squares and assumes uniform
power density within each of 16 bins. The simulated matrix has a condition
number of 9.5 after binning. The **12.5 nm bin width** is a reconstruction
choice. Actual resolution requires a two-line test on
hardware. The [models](../../cspdk/ge_on_si/model_sources.md) assume fixed
facet overlap and 5 dB/cm rib loss and omit bend radiation and reflections.

### Calibrate and measure

1. Use the port map to launch TE light at each west facet and read the
   matching east facet. Sweep a narrow-line source from 3700.25 to
   3899.75 nm in 0.5 nm steps. Subtract dark readings and divide by
   incident power. Follow the columns of `build/spectrometer_calibration.csv`.
2. Filter the unknown source to 3700–3900 nm to avoid aliasing. Keep the
   launch spectrum and alignment stable across the 18 sequential readings.
   Correct for dark signal and source drift. The simulated example saves
   ideal and noisy powers in `build/spectrometer_readout.csv`.
3. Pass the 18 × 400 measured transmission matrix and 18 collected powers
   in row order to `reconstruct(response, readout)`. Transpose the calibration
   CSV after dropping the wavelength column. Compare the output format with
   `build/spectrometer_reconstruction.csv` and `build/spectrometer.png`.
