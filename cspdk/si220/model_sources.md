## Sources and limits

Page references are to the [Run 50 Standard Components library](https://github.com/gdsfactory/cspdk/blob/main/references/october-2026/CORNERSTONE-50th-Call-Standard-Components.pdf).
Choose the band with the cross-section and set the wavelength explicitly.
The nominal wavelengths are 1550 nm for C-band and 1310 nm for O-band.
The loss values apply at those wavelengths unless a range is given.
The `_strip` and `_rib` variants use the corresponding row below.

The straight-waveguide indices come from Tidy3D mode solves with 450 nm
(C-band) or 400 nm (O-band) silicon cores, a 220 nm device layer and a
100 nm slab for ribs. See [strip](https://github.com/gdsfactory/cspdk/blob/main/cspdk/si220/samples/mode_solver_s.py)
and [rib](https://github.com/gdsfactory/cspdk/blob/main/cspdk/si220/samples/mode_solver_r.py)
for the solver inputs.

| Model family | Basis | Sweep data (nm) | Evidence and assumptions |
| --- | --- | --- | --- |
| `straight`, `bend_euler`, `bend_s` | Simulation + assumption | — | The models use the simulated indices along the path. The default 3 dB/cm is an assumption, including in O-band. Bends omit radiation loss. Straight and bend models return NaN for non-nominal core widths. |
| `bend_circular` | Measurement + proxy | — | Measured loss per 90° bend on pp. 10, 18 and 46. The O-band rib uses C-band rib data. Radii outside the measured range use the nearest measured loss. |
| `taper`, `taper_strip_to_ridge`, `trans_rib10`, `trans_rib20`, `trans_rib50` | Approximation | — | Uniform propagation with zero default loss. The transition shape has no effect on transmission. |
| `taper_mm2sm`, `taper_rib_to_strip` | Measurement + proxy | — | Measured C-band losses for 300–600 µm multimode tapers (pp. 12 and 20) and 10–50 µm slab tapers (p. 21). Lengths outside these ranges return NaN. O-band uses the same losses. Both models require the nominal core width for the selected band. The multimode input must be 10 µm wide. The slab taper approximates phase with the rib index up to the slab tip and the strip index beyond it. |
| `mmi1x2` | Measurement + proxy | — | Measured insertion loss on pp. 8, 15 and 43. The model subtracts the ideal 50/50 split to obtain excess loss. The O-band rib uses the strip value. |
| `mmi2x2` | Measurement + placeholder | — | Measured C-band strip bar and cross losses on p. 16. C-band rib and both O-band variants assume 0.3 dB excess loss per output. |
| `ysplitter` | Measurement | — | Cutback measurements on pp. 17 and 45 apply to the 40 µm long splitter with a 20 µm output pitch and the standard C- or O-band strip. Other geometries return NaN unless you set `loss_dB` to the excess loss above an ideal 50/50 split. |
| `crossing`, `crossing_rib` | Measurement + assumption | — | Both use the selected strip or rib loss on pp. 11, 19, 41 and 47 at the nominal widths. The template has zero assumed phase and crosstalk. Only the two added straights contribute phase and propagation loss. Custom profiles and negative extensions return NaN. |
| `grating_coupler_rectangular`, `grating_coupler_elliptical` | Fit + proxy | — | Gaussian fits to the rib grating loss and bandwidth ranges on pp. 6 and 37. Strip gratings and the default elliptical design reuse these fits. Changing the grating dimensions returns `NaN`. The rectangular cell’s `wavelength` is a label and does not change the layout. |
| `coupler`, `coupler_ring`, `coupler_ring_coupling_area`, `directional_coupler`, `directional_coupler_no_phase` | Simulation fit | 1260–1360, 1500–1600 | Tidy3D TE supermode splitting at seven gaps from 100 to 500 nm. Signed fields follow coupled-mode theory along the parallel section and both approaches. No foundry validation. |
| `straight_heater_metal`, `straight_heater_meander`, `mzi_heater_loop` | Placeholder | — | The two straight heater models use the 320 µm layout length by default. The voltage-to-phase conversion is illustrative. The loop combines the straight, circular bend and MMI models. Calibrate the heater before predicting tuning power. |
| `heater`, `wire_corner` | Placeholder | — | The heater models an ideal link between pads. The wire corner returns zero transmission. Neither gives an electrical resistance. |

MMI losses apply to the Run 50 body, tapers and access guides. The nominal
ports define the phase reference. The Gaussian power FWHM of 200 nm and
relative output phases are assumptions. Extra straight length at each port adds
waveguide phase and loss. Shortening the 5 µm rib leads or changing the core
or taper dimensions returns NaN, including with a loss override.

The coupler fits cover 450 nm wide guides in C-band and 400 nm in O-band.
Unsupported widths, gaps outside 100–500 nm and wavelengths outside the selected
band return NaN. The 100 nm lower fit limit is below the 200 nm layout gap rule.
Remove any saved `width=1.0` placeholder from older coupler settings so the
model uses the nominal width of the selected cross-section.

The parallel section interpolates log splitting linearly between gaps and
quadratically through three wavelengths. This preserves all 84 simulated
values. For the approaches, the model assumes exponential decay with
additional separation, fitted across the seven gaps at each wavelength.
It integrates along the coupling axis using the Bézier separation or the
ring turn up to the end of the bus. An explicit `bend_radius` selects a
two-arc approximation for the directional coupler. The standalone
`coupler_ring_coupling_area` model assumes complete circular turns.
Curvature-induced changes to the local modes are unmodelled.
Ring couplers use the same bend model as the rest of the ring. Choose
`bend="bend_circular"` for the measured or proxy bend loss described above.

Run `uv run python cspdk/si220/samples/coupler_cmt.py --from-cache` to regenerate
`models/coupler_fits.json` from the cached simulation data. Each fit records the
input checksum, geometry, simulated ranges and maximum log residual of the approach fit.
