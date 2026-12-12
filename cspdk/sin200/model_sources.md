## Sources and limits

Choose the TE strip with `cross_section` and set `wl` in µm. The table gives
the nominal wavelength for each model. The grating values come from the
[Visible MPW 4 Standard Components library](https://github.com/gdsfactory/cspdk/blob/main/references/december-2026/CORNERSTONE-Silicon-Nitride-Visible-MPW4-Standard-Components.pdf).

| Cross-section | Wavelength | Simulated effective / group index | Rectangular grating loss and 3 dB bandwidth |
| --- | --- | --- | --- |
| `xs_n780` | 780 nm | 1.6609 / 2.1009 | 9 dB from the specification limit, 64 nm simulated (p. 4) |
| `xs_n638` | 638 nm | 1.6951 / 2.1823 | 8.34 dB experimental, 43 nm simulated (p. 7) |
| `xs_n520` | 520 nm | 1.7381 / 2.2756 | 10.4 dB and 28 nm simulated (p. 10) |

The index estimates use Femwell for a 200 nm SiN core in silica, with
SiN dispersion from Luke et al. (2015) and silica dispersion from Malitson
(1965). The group index uses a central difference at ±5 nm.

| Model family | Evidence and assumptions |
| --- | --- |
| `straight`, `bend_euler`, `bend_s`, `taper` | The 5 dB/cm default uses the 780 nm qualification limit in the [Visible MPW 4 guidelines](https://github.com/gdsfactory/cspdk/blob/main/references/december-2026/CORNERSTONE-Silicon-Nitride-Visible-MPW-4-Design-Guidelines.pdf), p. 12, Table 4. At 638 and 520 nm it is a placeholder. Bends and tapers use straight-waveguide propagation over their path length. |
| `grating_coupler_rectangular`, `grating_coupler_elliptical` | The Gaussian response uses the values above. Elliptical gratings reuse the rectangular model without a separate fit. |
| `mmi1x2`, `mmi2x2`, `coupler` | The 50/50 split, 0.3 dB excess loss and 200 nm spectral width are placeholders. Varying the coupler gap or length leaves the splitting ratio unchanged. |
| `wire_corner` | The heater is layout only. `wire_corner` returns zero optical transmission and supplies no electrical resistance. |
