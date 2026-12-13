## Sources and limits

The student MPW 9 models describe a 450 nm wide TE rib near 1550 nm. Page
numbers refer to the [CORNERSTONE Standard Components Library (On SOI Platforms)](https://github.com/gdsfactory/cspdk/blob/main/references/Standard-Components-Library.pdf).

| Model family | Basis | Sweep data (nm) | Evidence and assumptions |
| --- | --- | --- | --- |
| `straight` | Simulation + assumption | — | The simulated Si220 rib indices approximate the same 220 nm core and 100 nm slab shown on p. 3. The effective index is 2.54 and the group index is 3.87. The default 3 dB/cm loss is an assumption. Set `loss_dB_cm` to use measured propagation loss. |
| `bend_circular` | Measurement | — | The 25 µm radius bend on p. 7 loses 0.030998 dB per 90°. The model scales this total loss with absolute angle and uses the arc length for phase. Changing radius changes only the phase. |
| `mmi1x2` | Measurement | — | The 2×1 MMI cutback on p. 5 gives 3.0621 dB per output. Both outputs have equal phase. |
| `mmi2x2` | Measurement | — | The two cutbacks on p. 6 give 3.3673 dB on the bar path (`o1` to `o4`) and 3.3073 dB on the cross path (`o1` to `o3`). The 90° relative phase is assumed. |
| `crossing` | Measurement | — | The 450 nm measurement on p. 8 gives 0.12467 dB between opposite ports. The model neglects crosstalk. Each optional extension adds straight-guide phase and loss. |
| `grating_coupler` | Fit | — | Page 4 reports 5.5–6.5 dB loss per coupler, a centre wavelength of 1550–1580 nm and a 1 dB bandwidth above 35 nm. The Gaussian uses the midpoints of the first two ranges and 35 nm as its 1 dB width, giving about 61 nm at half power. |

The straight and bend models return NaN for widths other than 450 nm.
The measured MMI losses apply only to the default body, gap, tapers and
access lengths. The grating spectrum applies only to the MPW 9 template.
Changing any grating setting or MMI dimension returns NaN in simulation.
You can still draw alternative layouts.

The MMI path losses already include the power split. The MMI and crossing
models hold those losses constant across wavelength and omit delay inside the device.
