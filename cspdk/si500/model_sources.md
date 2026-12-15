## Sources and limits

The [42nd-call Standard Components library](https://github.com/gdsfactory/cspdk/blob/main/references/CORNERSTONE-42nd-Call-Standard-Components.pdf)
covers C-band devices. **O-band support is experimental.** At 1310 nm the
gratings reuse the C-band loss and bandwidth. O-band MMIs assume an equal
split with 0.3 dB excess loss and 200 nm FWHM.

| Model family | Basis | Sweep data (nm) | Evidence and assumptions |
| --- | --- | --- | --- |
| `straight`, `bend_circular`, `bend_euler`, `bend_s`, `taper` | Simulation | — | Tidy3D simulations give TE effective and group indices for a 450 nm rib at 1550 nm and a 400 nm rib at 1310 nm. Both have a 200 nm slab (p. 6). Bends and tapers use the nominal waveguide indices throughout. Straight and bend models return NaN for non-nominal core widths. |
| `grating_coupler_rectangular`, `grating_coupler_elliptical` | Fit + proxy | — | Page 5 reports 5–6 dB loss and a 1550–1570 nm centre wavelength for the rectangular grating. The Gaussian model uses 5.5 dB at 1560 nm and converts the 30 nm lower bound on 1 dB bandwidth to about 52 nm FWHM. Both grating models return NaN for dimensions outside the selected band template. The elliptical grating reuses this response. |
| `mmi1x2`, `mmi2x2` | Measurement + assumption | — | The 1550 nm cutback slopes on pp. 7–8 include the power split. Relative phases and 200 nm FWHM are assumptions. Custom dimensions return NaN. |
| `coupler` | Simulation + assumption | 1260–1360, 1500–1600 | Vectorial FEM supermodes for the 450 nm C-band and 400 nm O-band ribs, including both approaches. The default 0.3 dB total loss is assumed. |
| `wire_corner` | Placeholder | — | The electrical ports have zero optical transmission. This placeholder supplies no resistance. |

Propagation loss defaults to **0 dB/cm**. The [design guidelines](https://github.com/gdsfactory/cspdk/blob/main/references/CORNERSTONE-42nd-Call-Design-Guidelines.pdf)
list a qualification target below 4 dB/cm for a straight **strip** (p. 11).
Supply a rib loss estimate with `loss` when budgeting circuit loss.

### C-band MMI cutbacks

The arrows in the cutback plots identify the input and output ports. These
values are losses in dB per device, including the split. Supplying `loss_dB`
replaces them with a common excess loss for an equal split.

| Device | Input | Upper output | Lower output |
| --- | --- | --- | --- |
| 1×2 | `o1` | `o2` 2.9723 | `o3` 3.424 |
| 2×2 | `o1` | `o3` 3.2954 | `o4` 3.072 |
| 2×2 | `o2` | `o3` 2.8489 | `o4` 3.383 |

Page 7 lists a 220 nm platform for the 1×2 MMI. We associate its cutbacks
with Si500 because the GDS cell name, 300 nm rib etch and 37.5 × 6 µm
body match the Si500 template. Confirm the stack with CORNERSTONE before
using these losses for sign-off.

The grating data sheet (p. 5) lists a 2 µm buried oxide, while the library stack (p. 6) and design guidelines (p. 3) specify the 3 µm used in the PDK.

Run `uv run --extra tidy3d python cspdk/si500/samples/mode_solver_r500.py` to reproduce the waveguide indices.

### Directional coupler

Femwell solves even and odd TE modes at the centre and both ends of each
band. The model integrates half the propagation constant difference
along both 15 µm Bézier approaches and the parallel section. The through
and cross fields use `cos(φ)` and `i sin(φ)`. Their common phase uses
the isolated rib along the drawn path plus the simulated mean phase shift
relative to the guides at 4 µm pitch.

The model interpolates the logarithm of the splitting and the signed mean
phase correction. It covers gaps of 200–400 nm in C-band and 236–400 nm
in O-band. Smaller O-band gaps shorten the Bézier handles and increase
polarisation mixing. Out-of-range gaps and wavelengths or changes to
approach span or pitch return NaN.

At the default 236 nm gap and 20 µm parallel length, normalised cross power
is 59.0% at 1550 nm and 83.6% at 1310 nm (`cross_section="xs_ro500"`).
Set `loss_dB=0` for lossless propagation. On `coupler_rc`,
pass loss by keyword. The old MMI bandwidth and splitting controls no
longer apply.

Refining the mesh from 50 to 30 nm changed normalised cross power by
less than 0.5 percentage points at the tabulated wavelengths and gaps
for the 20 µm section. This adiabatic estimate omits bend radiation,
reflections and fabrication variation. It has no wafer calibration.

Regenerate the [simulation table](https://github.com/gdsfactory/cspdk/blob/main/scripts/coupler_fem.py)
from the repository root with the optional FEM solver.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --extra femwell python scripts/coupler_fem.py si500 --write
```
