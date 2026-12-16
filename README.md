
# CORNERSTONE PDK 2.3.0

Design and simulate photonic circuits for the University of Southampton's
[CORNERSTONE](https://www.cornerstone.sotonfab.co.uk/) multi-project wafer runs.
Choose a platform below for its cells, models and sample project.

<!-- BADGES:START -->
[![Docs](https://github.com/gdsfactory/cspdk/actions/workflows/pages.yml/badge.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/pages.yml)
[![Tests](https://github.com/gdsfactory/cspdk/actions/workflows/test_code.yml/badge.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/test_code.yml)
[![DRC](https://github.com/gdsfactory/cspdk/raw/badges/drc.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/drc.yml)
[![Test Coverage](https://github.com/gdsfactory/cspdk/raw/badges/coverage.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/test_code.yml)
[![Model Coverage](https://github.com/gdsfactory/cspdk/raw/badges/model_coverage.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/model_coverage.yml)
[![Issues](https://github.com/gdsfactory/cspdk/raw/badges/issues.svg)](https://github.com/gdsfactory/cspdk/issues)
[![PRs](https://github.com/gdsfactory/cspdk/raw/badges/prs.svg)](https://github.com/gdsfactory/cspdk/pulls)
<!-- BADGES:END -->


<img src="https://raw.githubusercontent.com/gdsfactory/cspdk/main/docs/logo.png" alt="Cornerstone logo" width="380">

## Supported Process Variants

| Module | Process | Waveguide | Wavelength | Heaters |
|--------|---------|-----------|------------|---------|
| `cspdk.si220` | SOI 220nm | Strip + Rib | C-band / O-band | Yes |
| `cspdk.si340` | SOI 340nm | Strip + Rib | C-band / O-band | Yes |
| `cspdk.si500` | SOI 500nm | Rib | C-band (O-band `_ro` cells have no foundry data) | Yes |
| `cspdk.sin300` | SiN 300nm | Strip | C-band / O-band | Yes |
| `cspdk.sin200` | SiN 200nm | Strip | Visible (520/638/780nm) | Yes |
| `cspdk.ge_on_si` | Ge-on-Si | Rib | Mid-IR (3800nm) | No |
| `cspdk.si_sus` | Suspended Si | Suspended | Mid-IR (3800nm) | No |
| [`cspdk.si220_student`](https://github.com/gdsfactory/cspdk/blob/main/cspdk/si220_student/README.md) | Student SOI MPW 9 | Rib | C-band | No |
| `cspdk.si220_ebeam_event` | SOI 220nm e-beam, [**event-only**](https://github.com/gdsfactory/cspdk/blob/main/cspdk/si220_ebeam_event/README.md) | Rib | C-band | No |

Every variant includes SAX circuit models. The model pages distinguish
measurements, simulations and assumptions. To check a model from Python,
look up its source and the wavelength interval covered by data. A missing
interval means the spectral range has not been established.

```python
from cspdk.model_sources import model_sources

source = model_sources("ge_on_si")["coupler"]
print(source.basis, source.sweep_nm(3800))  # Simulation (3680, 3920)
print(source.notes)
```

Look up layer materials by their exact stack name, for example
`from cspdk.materials import MATERIAL_CARDS` and
`MATERIAL_CARDS["Ge"].optical.provenance`. The Si, SiN and Ge cards
describe lossless materials from the literature. The Al and TiN cards
contain assumed DC conductivities for exploratory extraction only.
CORNERSTONE film data are [still needed](https://github.com/gdsfactory/cspdk/issues/458).
These cards do not change the circuit models.

### Updating saved coupler simulations from 2.2.0

For an existing layout, extract a fresh netlist to pick up the drawn gap,
coupling length and bends. For saved SAX calls, keep `wl` in µm and pass
the other settings by keyword. Apply these changes only to couplers.

| Models | Changes to saved settings |
| --- | --- |
| Si220 `coupler`, `coupler_strip`, `coupler_rib`, `directional_coupler`, `directional_coupler_no_phase` | Remove `width=1.0` if it came from the old model defaults. The fit uses 0.45 µm in C-band and 0.40 µm in O-band. A real 1 µm guide is outside the fit and returns `NaN`. |
| Si340 `coupler_sc`, `coupler_so`, `coupler_rc`, Si500 `coupler_rc`, SiN300 `coupler_nc`, `coupler_no` | Remove `wl0`, `fwhm`, `shift`, `loss_dB_cross`, `loss_dB_thru`, `splitting_ratio_cross` and `splitting_ratio_thru`. Keep `loss_dB` for common excess loss. |
| SiN200 `coupler`, `coupler_n520`, `coupler_n638`, `coupler_n780` | Remove `fwhm`. |

For older Si220 settings such as `cross_section="strip"`, select the
profile used by the layout, for example `strip_oband` for a 400 nm O-band
strip at 1.30 µm. Recheck the output powers. The new models predict the
split from geometry and wavelength. A manually fitted split or bandwidth
has no direct equivalent.

## Sample projects

Choose a [sample folder](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/)
and run these commands **from that folder** with Python 3.12 and uv.
The first builds the default layouts and measurement tables in `build/`.
Append a flag from the table for the application, or `--help` for all options.

```bash
uv run python -m mycspdk
uv run python -m pytest -q
```

| Project | Export option | Open in `mycspdk/` | What to try |
| --- | --- | --- | --- |
| [Si220](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.si220--public--project/) | `--all` | `mzi_heater_sweep.gsch` | Sweep 0–40 mA in **Advanced → DC** and watch the two outputs exchange power. The export includes a 1×16 switch and 46 probe pads. |
| [Si340](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.si340--public--project/) | `--hybrid` | `optical_hybrid.gsch` | Compare the four outputs during an I/Q phase scan. Use `--hybrid-die` for 48 hybrids and 12 reference banks. |
| [Si500](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.si500--public--project/) | `--lattice` | `lattice_filter.gsch` | Sweep 1.535–1.565 µm and compare three coupler gaps in the exported spectra. Use `--filter-bank` for four heated MZIs and two passive lattices. |
| [SiN200](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.sin200--public--project/) | `--array` | `phased_array.gsch` | Compare eight emitters at 638 nm. Try `--array 780` or use `--visible-die` for 64 sites across all three bands. |
| [SiN300](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.sin300--public--project/) | `--demux` | `demux.gsch` | Set the sweep to 1.302–1.318 µm and find the peak of each of four channels. Use `--wdm-die` to compare five channel spacings and two bus lengths. |
| [Suspended Si](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.si_sus--public--project/) | `--sensor` | `absorption_sensor.gsch` | Use the short and long paths to recover an illustrative absorption line at 3810 nm. |
| [Ge-on-Si](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.ge_on_si--public--project/) | `--spectrometer` | `spectrometer.gsch` | Compare rows 0 and 17 over 3.7–3.9 µm, then reconstruct a synthetic spectrum from all 18 rows. |
| [Student SOI](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.si220_student--public--project/) | `--lab-die` | `delay.gsch` | Compare splitter ratios, MZI fringes, ring resonances and cutback loss across 12 sites. |
| [E-beam event](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.si220_ebeam_event--public--project/) | Default | `ring_through.gsch` | Locate a through-port resonance and find the loopback on the exposure test die. |

### Open a sample in GDSFactory+ v2

Open **one sample folder per window**. Each has its own PDK settings and
a package named `mycspdk`. Opening the repository root can mix up the
component libraries. Run these commands in the sample folder to install
the pinned release and open the project.

```bash
uv sync
code -n .
```

Use **Select PDK** to match the sample folder, then **Reload Schematic**
if symbols appear as dashed boxes or SAX reports a missing model.
For instance, the heated MZI needs `cspdk.si220` and the edge-coupled MZI
needs `cspdk.ge_on_si`. Use **Refresh GDS** to update layer names and the
four-corner fit button in Mosaic to show the whole circuit.

To test local PDK changes from a sample folder inside this repository,
run `uv run --project ../.. python -m mycspdk`. To use the checkout in
the editor too, run `uv add --editable ../..` and keep the resulting
project and lockfile changes local.

The project READMEs explain the measurements and model assumptions.
For a wiring exercise, see the
[Si220 LVS workshop](https://github.com/gdsfactory/cspdk/tree/main/training/lvs_examples/).

## Installation

We recommend `uv`

```bash
# On macOS and Linux.
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
# On Windows.
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Installation for users

Use Python 3.12–3.14. The sample projects use Python 3.12.

```
uv pip install cspdk --upgrade
```

The base package supports layout and SAX circuit simulation. It never
installs `gdsfactoryplus`; the GDSFactory+ integration is an opt-in extra
(proprietary SDK, Python 3.12 wheels). For mode solving, install the solver
used by your example.

```bash
uv pip install 'cspdk[femwell]'  # Suspended Si and Ge-on-Si mode calculations
uv pip install 'cspdk[tidy3d]'   # SOI and SiN mode examples
uv pip install 'cspdk[gdsfactoryplus]'  # opt-in: GDSFactory+ integration
```

On Linux ARM64 use the base package. The optional FEM stack requires a
compatible Gmsh distribution.

### Installation for contributors


Clone the repository and install the development dependencies.

```bash
git clone https://github.com/gdsfactory/cspdk.git
cd cspdk
uv venv --python 3.12
uv sync --extra docs --extra dev
```

The `dev` group is installed by default and pulls the `gdsfactoryplus` extra
for the GDSFactory+ CI tooling (`gfp`).

## Documentation

- [gdsfactory docs](https://gdsfactory.github.io/gdsfactory/)

## Pre-commit

Pre-commit hooks are centrally maintained in [pdk-ci-workflow-public](https://github.com/doplaydo/pdk-ci-workflow-public). `make dev` fetches the canonical config and installs the git hook.

```bash
make dev
```

## Tests

Run the test suite with `make test`.

The six [Si220 laser sites](https://github.com/gdsfactory/cspdk/blob/main/references/components.md#integrated-laser-sc-pp-23-25-dg-section-42)
use the 220 nm tip from the Run 50 template, which triggers the width check.
The geometry tests compare every layer at the default settings. Confirm
changes to the tip length or grating height with CORNERSTONE before submission.

## Release

1. Bump the version:

```bash
tbump 0.0.1
```
This triggers the release workflow that builds wheels and uploads them.

2. Create a pull request with the updated changelog since last release.
