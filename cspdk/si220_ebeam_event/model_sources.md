## Sources and limits

These models describe the **1550 nm TE rib** for the e-beam event. The
[event notes](https://github.com/gdsfactory/cspdk/blob/main/cspdk/si220_ebeam_event/README.md#models)
summarise the values supplied by CORNERSTONE and the remaining assumptions.

| Model family | Basis | Sweep data (nm) | Evidence and assumptions |
| --- | --- | --- | --- |
| `straight`, `bend_circular`, `bend_euler`, `bend_s` | Specification + proxy | — | The event specification supplies a group index of 3.85 and a propagation loss of 2.5 dB/cm. The effective index of 2.54 is a placeholder from a Si220 rib mode solve. Only the 450 nm rib is modelled. Circular bends inherit the routing radius unless explicitly overridden. Bends use their path length and omit radiation loss. |
| `coupler`, `coupler_ring` | Placeholder | — | The `coupling` parameter sets the fraction of power transferred, initially 0.5 for a directional coupler and 0.1 for a ring coupler. Both are placeholders. Changing the directional coupler gap changes the S-bend path length but leaves the power split fixed. The ring phase follows the circular or Euler quarter turns, including the Euler fraction. Each bus extension adds straight propagation over its drawn length, which defaults to the ring radius plus 5 µm. |
| `grating_coupler` | Proxy | — | The student MPW 9 Standard Components library, p. 4, reports 5.5–6.5 dB loss, a 1550–1580 nm centre and a 1 dB bandwidth above 35 nm. The event model uses a Gaussian centred at 1565 nm with 6 dB peak loss. Taking 35 nm as the 1 dB width gives about 61 nm at half power. |

Use measured data to calibrate coupling and grating response before predicting
a gap or grating geometry from a spectrum. The student data cover only the nominal 670 nm
period and 50% fill factor. The other sweep rows and changes to the remaining
grating dimensions return NaN in simulation.
