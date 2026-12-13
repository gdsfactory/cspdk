## Sources and limits

The models describe the TE mode at **3.8 µm**. The [MPW 7 guidelines](https://github.com/gdsfactory/cspdk/blob/main/references/CORNERSTONE_Suspended-Si_MPW_7-_Design_Guidelines1.pdf)
set a qualification target below 5 dB/cm for a straight single-mode waveguide
(p. 9). The models assume 5 dB/cm for straights, bends and tapers.
The [suspended silicon library](https://github.com/gdsfactory/cspdk/blob/main/references/CORNERSTONE-Suspended-Si-Standard-Components-Library-Feb-2022.pdf)
gives dimensions but no measured transmission data on pp. 6–9.

| Model family | Basis | Sweep data (nm) | Evidence and assumptions |
| --- | --- | --- | --- |
| `straight` | Simulation | — | Femwell simulations cover 1.4–1.6 µm widths. At a 1.5 µm width and 450 nm thickness the mode has an effective index of 2.3828 and a group index of 3.7328. The simulation approximates the slotted side cladding on p. 6 as a uniform effective medium. |
| `bend_circular`, `bend_euler`, `bend_s` | Approximation | — | The model applies straight waveguide propagation along the curved path. It omits bend radiation loss. |
| `taper` | Approximation | — | The model integrates the local interpolated indices along a linear taper. It omits mode mismatch. |
| `grating_coupler_rectangular` | Placeholder | — | The grating on p. 7 uses a placeholder Gaussian response with 6 dB loss at 3.8 µm and 150 nm FWHM. Changes to the nominal geometry or fibre angle return NaN. |

The straight, bend and taper models interpolate effective and group indices
from five widths spaced 50 nm apart. Widths outside 1.4–1.6 µm return NaN.
Four independent midpoint solves differed from the interpolation by less
than 0.0002 in each index. This checks interpolation within the effective
medium approximation. It does not measure fabrication error.

Run `uv run --extra femwell python cspdk/si_sus/samples/mode_solver.py`
to reproduce the index table at 3.8 µm.
