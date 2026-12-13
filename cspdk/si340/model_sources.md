## Sources and limits

Page references are to the [49th-call Standard Components library](https://github.com/gdsfactory/cspdk/blob/main/references/CORNERSTONE-49th-Call-Standard-Components.pdf).
Propagation loss defaults to **0 dB/cm**. For a loss budget, set `loss` explicitly.
The [design guidelines](https://github.com/gdsfactory/cspdk/blob/main/references/CORNERSTONE-49th-Call-Design-Guidelines-1.pdf)
give C-band TE qualification targets below 5 dB/cm for straight strips and
3 dB/cm for straight ribs (p. 15).

| Model family | Basis | Sweep data (nm) | Evidence and assumptions |
| --- | --- | --- | --- |
| `straight`, `bend_circular`, `bend_euler`, `bend_s`, `taper` | Simulation | — | Tidy3D simulations give the TE effective and group indices for a 450 nm strip and an 800 nm rib at 1550 nm, and a 400 nm strip at 1310 nm. Bends and tapers use uniform waveguide propagation over the path length. |
| `taper_rib_to_strip` | Approximation | — | The 200 µm transition on p. 14 uses the mean of the C-band rib and strip indices. The model omits mode conversion loss. |
| `grating_coupler_rectangular`, `grating_coupler_elliptical` | Fit + placeholder | — | The C-band strip grating on p. 3 has 5–7 dB loss and a 1550–1570 nm centre wavelength. The Gaussian model uses 6 dB at 1560 nm and converts the 35 nm lower bound on 1 dB bandwidth to about 61 nm FWHM. Rib and elliptical gratings reuse this response. For O-band, p. 9 gives dimensions only. Both grating shapes use a placeholder of 6 dB loss at 1310 nm with 35 nm FWHM. Changes to the rectangular template return NaN. |
| `mmi1x2`, `mmi2x2` | Placeholder | — | Pages 5–6 and 11–12 give strip dimensions. Strip and rib models assume 0.3 dB excess loss and 200 nm FWHM. |
| `coupler` | Placeholder | — | A 50/50 MMI stands in for the coupler. The directional coupler returns NaN for any change to its 236 nm gap and 20 µm coupling length. |
| `wire_corner` | Placeholder | — | The electrical ports have zero optical transmission. This placeholder supplies no resistance. |

Run `uv run --extra tidy3d python cspdk/si340/samples/mode_solver.py` to reproduce the waveguide indices.
