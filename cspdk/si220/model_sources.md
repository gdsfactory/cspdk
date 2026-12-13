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
| `straight`, `bend_euler`, `bend_s` | Simulation + assumption | — | The models use the simulated indices along the path. The default 3 dB/cm is an assumption, including in O-band. Bends omit radiation loss. |
| `bend_circular` | Measurement + proxy | — | Measured loss per 90° bend on pp. 10, 18 and 46. The O-band rib uses C-band rib data. |
| `taper`, `taper_strip_to_ridge`, `trans_rib10`, `trans_rib20`, `trans_rib50` | Approximation | — | Uniform propagation with zero default loss. The transition shape has no effect on transmission. |
| `taper_mm2sm`, `taper_rib_to_strip` | Measurement + proxy | — | Measured C-band losses for 300–600 µm multimode tapers (pp. 12 and 20) and 10–50 µm slab tapers (p. 21). O-band uses the same losses. The slab taper approximates phase with the rib index up to the slab tip and the strip index beyond it. |
| `mmi1x2` | Measurement + proxy | — | Measured insertion loss on pp. 8, 15 and 43. The model subtracts the ideal 50/50 split to obtain excess loss. The O-band rib uses the strip value. |
| `mmi2x2` | Measurement + placeholder | — | Measured C-band strip bar and cross losses on p. 16. C-band rib and both O-band variants assume 0.3 dB excess loss per output. |
| `ysplitter` | Measurement | — | Cutback measurements on pp. 17 and 45 apply to the 40 µm long splitter with a 20 µm output pitch and the standard C- or O-band strip. Other geometries return NaN unless you set `loss_dB` to the excess loss above an ideal 50/50 split. |
| `crossing`, `crossing_rib` | Measurement | — | Measured losses on pp. 11, 19, 41 and 47 at the nominal widths. Custom cross-sections return NaN. Each path adds the phase and loss of two optional straight extensions. |
| `grating_coupler_rectangular`, `grating_coupler_elliptical` | Fit + proxy | — | Gaussian fits to the rib grating loss and bandwidth ranges on pp. 6 and 37. Strip gratings and the default elliptical design reuse these fits. Changing the grating dimensions returns `NaN`. The rectangular cell’s `wavelength` is a label and does not change the layout. |
| `coupler`, `coupler_ring`, `coupler_ring_coupling_area`, `directional_coupler`, `directional_coupler_no_phase` | Simulation fit | 1260–1360, 1500–1600 | Fits to simulated TE supermode splitting over 1500–1600 nm or 1260–1360 nm. Gaps outside 100–500 nm use an extrapolation of the fit, even where the lookup table contains an entry. The ring coupler includes both straight bus extensions and assumes quarter-circle bends on the ring side. |
| `straight_heater_metal`, `straight_heater_meander`, `mzi_heater_loop` | Placeholder | — | The two straight heater models use the 320 µm layout length by default. The voltage-to-phase conversion is illustrative. The loop combines the straight, circular bend and MMI models. Calibrate the heater before predicting tuning power. |
| `heater`, `wire_corner` | Placeholder | — | The heater models an ideal link between pads. The wire corner returns zero transmission. Neither gives an electrical resistance. |

To reproduce the coupler tables from the cached mode solves, run
`uv run python cspdk/si220/samples/coupler_cmt.py --from-cache` from a development
checkout. This rewrites the eight NetCDF tables. Each array records the input
key and checksum, waveguide dimensions, simulated gap range and wavelength limits.
