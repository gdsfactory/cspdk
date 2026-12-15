## Sources and limits

Set `wl` explicitly in µm. The C-band strip (`xs_nc`) uses 1550 nm as its
reference wavelength and the O-band strip (`xs_no`) uses 1310 nm.
Page numbers refer to the
[SiN300 MPW 14 Standard Components library](https://github.com/gdsfactory/cspdk/blob/main/references/december-2026/CORNERSTONE-Silicon-Nitride-MPW-14-Standard-Components.pdf).

| Model family | Basis | Sweep data (nm) | Evidence and assumptions |
| --- | --- | --- | --- |
| `straight`, `taper` | Simulation | — | Simulated TE₀ effective and group indices are 1.5978 and 1.9680 at 1550 nm, 1.6337 and 2.0292 at 1310 nm. Propagation loss defaults to zero. Tapers use the nominal strip width throughout. Straight and bend models return NaN for non-nominal core widths. |
| `bend_circular` | Measurement fit | — | Fitted loss per 90° is 0.023308 dB at 1550 nm and 80 µm radius (p. 9), and 0.013785 dB at 1310 nm and 60 µm radius (p. 15). Phase follows the arc length. |
| `bend_euler`, `bend_s` | Simulation + assumption | — | The placeholder propagation rate of 0.03 dB/cm along the path omits bend radiation. |
| `grating_coupler_rectangular` | Measurement fit | 1260–1335, 1530–1600 | Angle-dependent Gaussian fit to the two-grating links on pp. 6 and 12. Use the same angle at both ends to reproduce the measured link. |
| `grating_coupler_elliptical` | Placeholder | — | The 6 dB peak loss and 35 nm bandwidth remain placeholders. The measured gratings have straight teeth. The elliptical estimate covers 343 nm and 330 nm ridges in C-band and 482 nm ridges in O-band. Other dimensions return NaN. |
| `mmi1x2` | Measurement + assumption | — | Cutback slopes of 3.4016 dB/path at 1550 nm (p. 7) and 3.2388 dB/path at 1310 nm (p. 13). Both outputs use the reported slope. |
| `mmi2x2`, `mmi2x2_nc` | Placeholder | — | At 1550 nm the fitted cross and bar slopes (p. 8) imply 105.2% total power. The model assumes equal splitting with 0.3 dB excess loss. |
| `mmi2x2_no` | Measurement + assumption | — | At 1310 nm the cross path loses 3.194 dB and the bar path 3.6328 dB (p. 14). The model mirrors these paths for the other input. |
| `coupler` | Simulation + assumption | 1260–1360, 1500–1600 | Vectorial FEM for the even and odd TE modes. The assumed 0.3 dB total loss includes both approaches and the parallel section. |
| `crossing`, `crossing_nc`, `crossing_no` | Ideal | — | Legacy 1550 and 1310 nm strip crossings, omitted from the MPW 14 template. The centre assumes zero insertion loss, crosstalk and phase delay. Only the two added straight sections contribute phase. Negative extensions return NaN. |
| `wire_corner` | Placeholder | — | Heaters and photodiodes are layout only. `wire_corner` returns zero optical transmission and supplies no electrical resistance. |

The circular bend uses the slope of loss against bend count. This includes
propagation in the bend. The model excludes the fixed system loss at the
intercept, scales the slope by absolute angle and assumes the same loss per
degree at other radii and wavelengths in the band. Setting a numeric `loss`
replaces the fit with propagation alone in dB/cm. Use `loss=0.03` to recover
the previous attenuation or `loss=0` for phase alone.

For a straight waveguide loss budget, supply propagation loss explicitly. The C-band TE
target of less than 0.6 dB/cm in the [MPW 14 guidelines](https://github.com/gdsfactory/cspdk/blob/main/references/december-2026/CORNERSTONE-Silicon-Nitride-MPW-14-Design-Guidelines.pdf),
p. 14, Table 5, is a qualification criterion for straight waveguides.

### Rectangular grating alignment

The 30-period cells use 20° in C band and 7° in O band. Set `fiber_angle`
in degrees to change the alignment in the model. The mask stays the same.
The fit interpolates peak wavelength, loss and width between measured angles
and holds the nearest values outside the measured range.

| Band | Fibre angles | Measured span | Estimated loss per grating at the default angle |
| --- | --- | --- | --- |
| C | 19°, 20° | 1530–1600 nm | 11.6 dB at the 1555 nm peak |
| O | 7° to 11° in 1° steps | 1260–1335 nm | 10.9 dB at the 1298 nm peak |

The fit uses 5 nm samples of the published curves. For a pair with positive
loss in dB, fit `L(λ) = a (λ − λ₀)² + b` by least squares. Assuming identical
gratings, each has peak loss `b/2` and power FWHM `sqrt(80 log10(2) / a)`.
The pair includes any loss in the test path, so these estimates can overstate
the loss of an isolated grating. Treat values outside the measured span as
extrapolations, including the estimated 11° peak at 1255 nm. The model does
not predict changes to the grating mask. Changing its dimensions or design
wavelength returns NaN. The fibre alignment can still be swept on the
template mask.

### Reproduce the waveguide indices

Run the [mode solver](https://github.com/gdsfactory/cspdk/blob/main/scripts/nitride_modes.py)
from the repository root.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --extra femwell python scripts/nitride_modes.py sin300
```

The simulation uses a fully etched 300 nm core, 10° sidewalls and mid-height
widths of 1.20 µm (C) and 0.95 µm (O). It approximates the surrounding oxide
by a 2 µm margin on all sides. The material dispersion comes from
[Luke et al.](https://doi.org/10.1364/OL.40.004823) for silicon nitride and
[Malitson](https://doi.org/10.1364/JOSA.55.001205) for silica. The solver
estimates group index using the phase indices at ±5 nm and checks convergence
on 50 nm and 30 nm meshes. These estimates have no wafer calibration.

### MMI cutbacks

The fits use the slope against device count. Fixed grating and system losses
contribute to the intercept. The slopes include splitting and may include
routing loss that changes with the count. The model selects the 2×2 data
by cross-section. For input `o1`, cross is `o3` and bar is `o4`.

Explicit losses or custom split ratios replace the cutbacks. The 200 nm
Gaussian power FWHM and relative phases are assumptions. Changes to the
preset MMI dimensions return NaN.

### Directional couplers

Femwell models fully etched guides in silica with 10° sidewalls and the
drawn width at half height. The model integrates the mode splitting and
mean phase correction along both 20 µm Bézier approaches and the parallel
section. It returns NaN outside the tabulated bands and 250–500 nm gap
range or for changes to span or 4 µm port pitch.

At the default 250 nm gap and 20 µm parallel length, simulated cross
power is 99.4% and 99.1% at 1550 and 1310 nm after normalisation.
The calculation omits radiation, mode conversion and fabrication variation.
It has no wafer calibration. The band aliases no longer take MMI splitting or bandwidth settings.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --extra femwell python scripts/coupler_fem.py sin300 --write
```
