# CORNERSTONE SiN300 sample project

Compare two heater widths with passive references on 18 C-band and
O-band Mach–Zehnder interferometers (MZIs). Run from this directory with
Python 3.12 and uv.

```bash
uv run --project ../.. python -m mycspdk
uv run --project ../.. --extra dev python -m pytest -q
```

Run these commands inside the CSPDK checkout. Add `--help` after
`mycspdk` for options or `--output build/trial` for a separate run.

Open `build/heater_die.gds` and use `build/heater_die.csv` to locate 54
fibre ports (`vertical_te`) and 24 probe centres (`pad`) in µm from the
die centre. In the top row, compare the passive `C200_W0` with `C200_W2000`.
Follow the leads to `C200_W2000_e1` and `C200_W2000_e2`, 120 µm apart.
The example includes no calibrated heater drive limits.

Add `--spectra` to `uv run --project ../.. python -m mycspdk` to export the simulated
power split of the two passive references. The [measurement guide](MEASUREMENTS.md)
covers fringe spacing, probe pitches and institution naming.

The optional `uv run --project ../.. gfp test` command requires an active
[GDSFactory+](https://gdsfactory.com) subscription.

In GDSFactory+ v2, open the [MZI with three gratings](mycspdk/mzi_gratings_nc.gsch)
to edit the schematic.

## Passive 1×4 O-band demultiplexer

Use the checkout for this example, including the editor. CSPDK 2.2.0
uses different O-band models and predicts different channel wavelengths.

Run the [three-MZI example](mycspdk/samples/demux.py) from this directory.

```bash
uv run --project ../.. python -m mycspdk --demux
```

Open `build/demux.gds` and use `build/demux.csv` to locate the five TE
gratings on a 127 µm pitch. Launch into `in`, the top grating. From bottom
to top, the outputs are `out1`, `out2`, `out3` and `out4`. The spectrum in
`build/demux.png` and `build/demux_spectra.csv` includes both gratings
on each path. SAX uses the recursive layout netlist and SiN300 models.

![Simulated transmission peaks at 1304, 1308, 1312 and 1316 nm for out2, out4, out1 and out3 respectively](docs/images/demux.png)

The first MZI alternates between branches every 4 nm. Its 105.846 µm
imbalance gives an 8 nm free spectral range near 1310 nm using
λ²/(n<sub>g</sub> ΔL) with group index 2.0292. The upper and lower MZIs use
53.024 and 52.822 µm imbalances for approximately 16 nm periods.
Their 0.202 µm difference is about a quarter guided wavelength, which
offsets their passbands by one channel. Adjust the three `demux()`
lengths in 2 nm steps to keep both halves of each delay on the mask grid.

At the four target wavelengths, SAX predicts 23–25 dB fibre-to-fibre
loss and over 31 dB separation from the strongest unwanted output.
The [model assumptions](../../cspdk/sin300/model_sources.md) include
simulated waveguide indices, assumed MMI phases, 7° grating fits and
no bend radiation loss for the Euler and S-bends. Fabrication errors
can shift the passbands.

In GDSFactory+ v2, open [demux.gsch](mycspdk/demux.gsch), change the
project's C-band sweep to 1.302–1.318 µm and compare the Layout
simulation with `build/demux_spectra.csv`.

## WDM link characterisation die

Run `uv run --project ../.. python -m mycspdk --wdm-die` to add the
[55-site WDM die](mycspdk/samples/wdm_die.py) to the heater exports.
Open `build/wdm_die.gds`. The 335 fibre centres in `build/wdm_die.csv`
are in µm from the centre of the 11.47 × 15.45 mm outline. Crosses on
the label layer mark (±5400, ±7400) µm.

![Five WDM channel spacings with standalone receivers, short and long links and straight references](docs/images/wdm_die.png)

From south to north the five groups target channel spacings of 1, 2, 3,
4 and 6 nm around 1310 nm. Each group has three rows. `M100`, `Z` and
`P100` change the first receiver MZI's path imbalance by −100, 0 and
+100 nm. The transmitter stays fixed. Use TE light and a 7° fibre tilt.

1. Start with `D4_REF500_in` and `D4_REF500_out`. This straight reference
   matches the grating separation of the adjacent 500 µm bus links.
2. Check the standalone `D4_RX_Z` as for the demultiplexer above.
   On `D4_B500_Z`, launch 1304 nm at `tx2` on the west bank and read
   `rx2` and its three neighbours on the east bank. Each bank has
   four fibres numbered south to north at 127 µm pitch. A reciprocal
   transmitter combines the inputs onto one strip feeding the receiver.
3. Compare the shifted rows and repeat on `B2000` with `REF2000`.
   Compare reference losses across the extra 1.5 mm to check propagation
   loss. The straight model assumes zero loss.

The checkout writes `build/wdm_channels.csv` with SAX predictions at
each of the 120 nominal launches. Isolation is the target transmission
minus the strongest unwanted transmission in dB. The model predicts
over 31 dB for matched links and about 10–11 dB for shifted links.
Sweep around each target to check fabrication shifts. CSPDK 2.2.0
exports the die and port map only for this example.
