## Sources and limits

The [42nd-call Standard Components library](https://github.com/gdsfactory/cspdk/blob/main/references/CORNERSTONE-42nd-Call-Standard-Components.pdf)
covers C-band devices. **O-band support is experimental.** Only the waveguide
indices come from an O-band simulation. At 1310 nm the gratings reuse the
C-band loss and bandwidth. The MMIs and directional coupler use an equal
split with 0.3 dB excess loss and 200 nm FWHM.

| Model family | Basis | Sweep data (nm) | Evidence and assumptions |
| --- | --- | --- | --- |
| `straight`, `bend_circular`, `bend_euler`, `bend_s`, `taper` | Simulation | — | Tidy3D simulations give TE effective and group indices for a 450 nm rib at 1550 nm and a 400 nm rib at 1310 nm. Both have a 200 nm slab (p. 6). Bends and tapers use uniform waveguide propagation over the path length. |
| `grating_coupler_rectangular`, `grating_coupler_elliptical` | Fit + proxy | — | Page 5 reports 5–6 dB loss and a 1550–1570 nm centre wavelength for the rectangular grating. The Gaussian model uses 5.5 dB at 1560 nm and converts the 30 nm lower bound on 1 dB bandwidth to about 52 nm FWHM. Changes to the rectangular template return NaN. The elliptical grating reuses this response. |
| `mmi1x2`, `mmi2x2` | Measurement + assumption | — | The 1550 nm cutback slopes on pp. 7–8 include the power split. Relative phases and 200 nm FWHM are assumptions. Custom dimensions return NaN. |
| `coupler` | Placeholder | — | A 50/50 MMI stands in for the coupler. The directional coupler returns NaN for any change to its 236 nm gap and 20 µm coupling length. |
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

### Exploratory coupler simulation at 1550 nm

The [gap sweep script](https://github.com/gdsfactory/cspdk/blob/main/scripts/si500_coupler.py)
predicts the TE cross fraction for the 450 nm rib. Run it from the CSPDK
repository root with the optional FEM solver.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --extra femwell python scripts/si500_coupler.py
```

Femwell solves even and odd modes of two parallel ribs. The script integrates
`π (n_even − n_odd) / λ` over the 20 µm straight and both 15 µm S-bend spans
using their local separation. The squared sine of that integral gives the
fraction at `o3` for input `o1`. At the 236 nm gap, including both bends gives
59% compared with 95% for the straight alone.

Refining the core mesh from 50 to 30 nm changed the simulated fraction by
less than 0.4 percentage points over the sweep. This checks numerical
resolution only. The calculation assumes adiabatic transitions, vertical
sidewalls and nominal dimensions. It omits reflections, radiation and
fabrication variation. The SAX model retains the nominal 50/50 estimate.
