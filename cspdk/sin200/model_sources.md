## Sources and limits

Choose the TE strip with `cross_section` and set `wl` in µm. The table gives
the nominal wavelength for each model. The grating values come from the
[Visible MPW 4 Standard Components library](https://github.com/gdsfactory/cspdk/blob/main/references/december-2026/CORNERSTONE-Silicon-Nitride-Visible-MPW4-Standard-Components.pdf).

| Cross-section | Wavelength | Simulated effective / group index | Rectangular grating loss and 3 dB bandwidth |
| --- | --- | --- | --- |
| `xs_n780` | 780 nm | 1.660832 / 2.100454 | 9 dB from the specification limit, 64 nm simulated (p. 4) |
| `xs_n638` | 638 nm | 1.694902 / 2.181484 | 8.34 dB experimental, 43 nm simulated (p. 7) |
| `xs_n520` | 520 nm | 1.737776 / 2.274366 | 10.4 dB and 28 nm simulated (p. 10) |

The grating values are proxies for the MPW 4 masks. The GDS uses a
668 nm pitch at 780 nm (669 nm in the PDF), 200 µm tapers at 638 and
520 nm (150 µm in the PDF), and 30 periods at 520 nm (20 in the PDF).
The models accept both full-precision template settings and their
three-decimal layout netlist values.

The [Femwell solver](https://github.com/gdsfactory/cspdk/blob/main/scripts/nitride_modes.py)
uses 10° sidewalls, mid-height widths, Luke et al. (2015) nitride and
Malitson (1965) silica. It fits the fundamental TE index at five wavelengths
per band. The table gives the centre index and the group index from its slope.
Reproduce the fits with
`OPENBLAS_NUM_THREADS=1 uv run --extra femwell python scripts/nitride_modes.py sin200`.

At 520 nm the router also uses 350 nm guides and the sample chips use
360 nm guides. Use `xs_n520_350` or `xs_n520_360` for these routes, or set
`width` on `xs_n520`. Linear tapers between 270, 350 and 360 nm integrate
the local index along the transition. Wider guides support higher modes.
The model assumes adiabatic TE₀ propagation and omits conversion and bend
radiation. Unsupported widths and wavelengths return NaN.

| Model family | Basis | Sweep data (nm) | Evidence and assumptions |
| --- | --- | --- | --- |
| `straight`, `bend_euler`, `bend_s`, `taper` | Simulation + assumption | 500–540, 618–658, 755–805 | The 5 dB/cm default uses the 780 nm qualification limit in the [Visible MPW 4 guidelines](https://github.com/gdsfactory/cspdk/blob/main/references/december-2026/CORNERSTONE-Silicon-Nitride-Visible-MPW-4-Design-Guidelines.pdf), p. 12, Table 4. At 638 and 520 nm it is a placeholder. Bends use the straight index at the drawn width. |
| `grating_coupler_rectangular`, `grating_coupler_elliptical` | Fit + proxy | — | The Gaussian response uses the values above. Elliptical gratings reuse the rectangular model without a separate fit. Both models return NaN for changes to the template dimensions, design wavelength or fibre angle. |
| `mmi1x2` | Measurement + placeholder | — | Upper and lower path cutbacks at 780 and 520 nm. The 638 nm model uses an equal split with 0.3 dB excess loss. |
| `mmi1x2_n638`, `mmi2x2` | Placeholder | — | Equal split with 0.3 dB excess loss. Only one 2×2 output is reported on pp. 6, 9 and 12. |
| `coupler` | Simulation + assumption | 500–540, 618–658, 755–805 | Vectorial FEM for the even and odd TE modes. The assumed 0.3 dB total loss includes both approaches and the parallel section. |
| `wire_corner` | Placeholder | — | The heater is layout only. `wire_corner` returns zero optical transmission and supplies no electrical resistance. |

### MMI cutbacks

The measured slopes include the split. O11 (upper, `o2`) and O12 (lower,
`o3`) lose 3.35 and 3.08 dB at 780 nm (p. 5), and 3.03 and 3.19 dB at
520 nm (p. 11). At 638 nm the two slopes imply 106.4% total power.
Page 8 flags large experimental errors, so the model excludes that pair.

A numeric `loss_dB` replaces the cutbacks with equal splitting and the
specified excess loss. The 200 nm Gaussian power FWHM and relative phases
are assumptions. Changes to the preset MMI dimensions return NaN.

### Directional couplers

Femwell models fully etched guides in silica with 10° sidewalls and the
drawn width at half height. The model integrates the mode splitting and
mean phase correction along both 25 µm Bézier approaches and the parallel
section. It returns NaN outside the tabulated bands and 200–400 nm gap
range or for changes to span or 4 µm port pitch.

At the default 236 nm gap and 20 µm parallel length, simulated cross
power is 99.6%, 95.1% and 64.4% at 780, 638 and 520 nm after normalisation.
The calculation omits radiation, mode conversion and fabrication variation.
It has no wafer calibration. The former `fwhm` setting no longer applies.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --extra femwell python scripts/coupler_fem.py sin200 --write
```
