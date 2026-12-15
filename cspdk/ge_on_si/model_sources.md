## Sources and limits

Use these SAX models for the **fundamental TE mode near 3.8 µm**. The
Y-splitter and directional coupler interpolate scalar simulations at 3.68,
3.74, 3.8, 3.86 and 3.92 µm. They return NaN outside this range. The
facet overlap remains fixed at its 3.8 µm estimate, so a circuit sweep
cannot predict the bandwidth of the input and output facets.

The [MPW 7 guidelines](https://github.com/gdsfactory/cspdk/blob/main/references/CORNERSTONE-GeonSi-MPW-7-Design-Guidelines.pdf)
give a propagation loss target below 5 dB/cm for a straight single-mode
**strip** (table 3, p. 9). The models borrow **5 dB/cm** for the partially
etched Ge rib. Pass a measured rib loss as `loss` in dB/cm when available.
Negative loss or path length returns NaN to avoid modelling gain.

| Model family | Basis | Sweep data (nm) | Evidence and assumptions |
| --- | --- | --- | --- |
| `straight` | Simulation | — | A second-order Femwell solve gives an effective index of 3.9529 and group index of 4.144 for the 3.2 µm rib. SAX uses first-order dispersion. |
| `bend_circular`, `bend_euler`, `bend_s` | Approximation | — | The models apply straight-rib propagation along each centreline and omit bend radiation. The circular bend uses the foundry's 300 µm radius by default. |
| `taper` | Simulation | — | The default is a uniform 3.2 µm rib. For a linear transition between 3.2 µm and 10–11 µm in either direction, the model interpolates the mean TE index computed for the edge coupler. Other endpoint widths return NaN. |
| `edge_coupler` | Simulation | — | The model interpolates simulated overlap and phase indices for 10, 10.5 and 11 µm facets. The reference plane includes the 35 µm dicing allowance (p. 4). |
| `ysplitter` | Simulation | 3680–3920 | The model interpolates total fundamental power and excess phase in wavelength, flare length (30–50 µm) and gap (0.7–1 µm). The two outputs share the power equally. |
| `coupler` | Simulation | 3680–3920 | Four guided modes accumulate phase over a 60–210 µm parallel section. The model interpolates their phase slopes and the complex weights from both 120 µm transitions in wavelength and gap (0.7–1 µm). |

`straight`, `bend_circular`, `bend_euler` and `bend_s` return NaN for any
width other than 3.2 µm. An omitted width or `width=None` uses 3.2 µm.
These models and `taper` accept the named `xs_rib` cross-section, including
settings for `radius` and `radius_min`. An explicit bend radius overrides the
cross-section radius. Other custom cross-sections return NaN because the
netlist may omit their rib width.

For `taper`, an omitted `width2` inherits `width1`. The taper and edge
coupler share the 3.8 µm adiabatic phase estimate and use the rib group
index for dispersion. Only the edge coupler includes Gaussian overlap.
Neither model predicts conversion loss for a short taper.

The last three models are experimental and await foundry validation. They
return NaN outside their supported geometry. To separate the directional
coupler's splitting ratio from its total transmission, launch at `o1` and
compare the through port `o4` with the cross port `o3`.

```python
from cspdk.ge_on_si.models import coupler

s = coupler(wl=3.8, length=155, gap=1)
through = abs(s["o1", "o4"]) ** 2
cross = abs(s["o1", "o3"]) ** 2
print(f"Total {through + cross:.1%}, cross fraction {cross / (through + cross):.1%}")
# Total 88.0%, cross fraction 49.8%
```

With this geometry the estimated cross fraction rises from 44.9% at
3.7 µm to 55.5% at 3.9 µm. The model uses the first-order rib phase as a
common reference and adds the simulated excess phase of each output.

### Reproduce the simulations

Run these commands from the CSPDK repository root.

- `uv run --extra femwell python scripts/ge_on_si_facet_modes.py` solves a
  vertical-wall rib in 3 µm of Ge on silicon with air cladding and a 1.8 µm
  etch. It computes the transverse electric-field overlap with a centred
  Gaussian of 8 µm mode-field diameter. The squared overlap is 0.533 at
  10.5 µm. The model assumes an adiabatic taper and omits reflections and
  misalignment. It cannot determine the best taper length.
- `uv run python scripts/ge_on_si_tables.py` prints the contents of
  `cspdk/ge_on_si/_bpm_data.py`. It solves 12 Y-splitter geometries and four
  coupler gaps at each wavelength. The real Ge and Si indices in
  `scripts/ge_on_si_bpm.py` come from the Tidy3D 2.11.2 material library
  (Ge Icenogle1976 and cSi Li1993_293K), rounded to four decimal places.
- `uv run python scripts/ge_on_si_ysplitter.py` checks the Y-splitter at
  3.8 µm. The default 40 µm flare and 0.8 µm notch transmit 97.7% of the
  power into the two fundamental modes before applying rib loss.
- `uv run python scripts/ge_on_si_coupler.py` checks all 16 measurement
  layouts at 3.8 µm against propagation through both bends and the
  parallel section. Complex amplitudes agree
  within 0.0004. Halving the 50 nm longitudinal and 25 nm transverse steps
  changes the directly simulated amplitudes by less than 0.001 at the default
  geometry and at 210 µm length with 0.7 µm gap.

The coupler and Y-splitter masks use the same transverse slices as the
beam propagation solver. At fixed x each arm spans 3.2 µm in y. For the
0.7 µm gap, the steepest cubic slope is 1.5 × 6.05 / 120, so the local
width normal to the arm is about 3.191 µm. A constant normal width would
require a different mask and new simulation tables.

Both splitter simulations use the same scalar beam propagation solver.
It represents the full Ge rib and 1.2 µm trench floor by their vertical TE
slab indices. It omits reflections, vertical radiation and polarisation
conversion. Mesh refinement checks numerical convergence only.

The Ge-on-Si regression tests compare the complex output amplitudes
against direct propagation with a coarser mesh (100 nm along the rib,
50 nm across it). At the band edges and at 3.71 and 3.89 µm the tested
examples agree within 0.006 for the coupler and 0.002 for the Y-splitter.
These comparisons check the model reduction and interpolation within the
same scalar approximation. They do not quantify fabrication uncertainty.
