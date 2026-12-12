## Sources and limits

The models describe the TE mode at **3.8 µm**. The [MPW 7 guidelines](https://github.com/gdsfactory/cspdk/blob/main/references/CORNERSTONE_Suspended-Si_MPW_7-_Design_Guidelines1.pdf)
set a qualification target below 5 dB/cm for a straight single-mode waveguide
(p. 9). The models assume 5 dB/cm for straights, bends and tapers.
The [suspended silicon library](https://github.com/gdsfactory/cspdk/blob/main/references/CORNERSTONE-Suspended-Si-Standard-Components-Library-Feb-2022.pdf)
gives dimensions but no measured transmission data on pp. 6–9.

| Model family | Evidence and assumptions |
| --- | --- |
| `straight` | A Femwell simulation of the 1.5 µm × 450 nm suspended core gives an effective index of 2.3828 and a group index of 3.7328. The simulation approximates the slotted side cladding on p. 6 as a uniform effective medium. |
| `bend_circular`, `bend_euler`, `bend_s` | The model applies straight waveguide propagation along the curved path. It omits bend radiation loss. |
| `taper` | The model uses a uniform 1.5 µm waveguide of the same length and omits mode mismatch. |
| `grating_coupler_rectangular` | The grating on p. 7 uses a placeholder Gaussian response with 6 dB loss at 3.8 µm and 150 nm FWHM. |

Run `uv run --extra femwell python cspdk/si_sus/samples/mode_solver.py` to reproduce the waveguide indices.
