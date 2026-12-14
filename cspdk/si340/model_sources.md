## Sources and limits

Page references are to the [49th-call Standard Components library](https://github.com/gdsfactory/cspdk/blob/main/references/CORNERSTONE-49th-Call-Standard-Components.pdf).
Propagation loss defaults to **0 dB/cm**. For a loss budget, set `loss` explicitly.
The [design guidelines](https://github.com/gdsfactory/cspdk/blob/main/references/CORNERSTONE-49th-Call-Design-Guidelines-1.pdf)
give C-band TE qualification targets below 5 dB/cm for straight strips and
3 dB/cm for straight ribs (p. 15).

| Model family | Basis | Sweep data (nm) | Evidence and assumptions |
| --- | --- | --- | --- |
| `straight`, `bend_circular`, `bend_euler`, `bend_s`, `taper` | Simulation | — | Tidy3D simulations give the TE effective and group indices for a 450 nm strip and an 800 nm rib at 1550 nm, and a 400 nm strip at 1310 nm. Bends and tapers use the nominal waveguide indices throughout. Straight and bend models return NaN for non-nominal core widths. |
| `taper_rib_to_strip` | Approximation | — | The 200 µm transition on p. 14 uses the mean of the C-band rib and strip indices. The model omits mode conversion loss and requires the 800 nm rib, 10.8 µm slab and 450 nm strip. |
| `grating_coupler_rectangular`, `grating_coupler_elliptical` | Fit + placeholder | — | The C-band strip grating on p. 3 has 5–7 dB loss and a 1550–1570 nm centre wavelength. The Gaussian model uses 6 dB at 1560 nm and converts the 35 nm lower bound on 1 dB bandwidth to about 61 nm FWHM. Rib and elliptical gratings reuse this response. For O-band, p. 9 gives dimensions only. Both grating shapes use a placeholder of 6 dB loss at 1310 nm with 35 nm FWHM. Both grating models return NaN for dimensions outside the selected band template. |
| `mmi1x2`, `mmi2x2` | Placeholder | — | MMI estimates require the preset body, taper and port dimensions for the selected waveguide. Pages 5–6 and 11–12 give strip dimensions. Strip and rib models assume 0.3 dB excess loss and 200 nm FWHM. |
| `coupler` | Simulation + assumption | 1260–1360, 1500–1600 | Local vectorial FEM for the O-band strip and both C-band profiles. The default 0.3 dB excess loss is assumed. |
| `wire_corner` | Placeholder | — | The electrical ports have zero optical transmission. This placeholder supplies no resistance. |

Run `uv run --extra tidy3d python cspdk/si340/samples/mode_solver.py` to reproduce the waveguide indices.

### Directional couplers

The model integrates the even and odd fundamental TE propagation constants
along both Bézier approaches and the parallel section. The guide phase uses
the indices above plus the mean shift from coupling. At a 236 nm gap and
20 µm parallel length, the predicted fractions of transmitted power at
`o3` for input `o1` are 35.8% for C-band strip, 9.6% for O-band strip and
76.8% for C-band rib at their respective centre wavelengths.

Use 200–400 nm gaps, 4 µm port pitch and 15 µm approaches for strips or
30 µm for rib. Other dimensions or wavelengths outside the selected
band return NaN. Set `loss_dB=0` for lossless propagation. The old MMI
bandwidth and splitting controls no longer apply to the coupler aliases.

The calculation assumes vertical walls and adiabatic propagation. It
omits reflections, bend radiation, higher-mode conversion and fabrication
variation. Strip coupling beyond 1.5 µm separation is negligible at the
simulated wavelengths. These estimates have no wafer calibration.

Regenerate the tables from the repository root with the optional FEM solver.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --extra femwell python scripts/coupler_fem.py si340 --write
```
