
# CORNERSTONE PDK 2.2.0

Design and simulate photonic circuits for the University of Southampton's
[CORNERSTONE](https://www.cornerstone.sotonfab.co.uk/) multi-project wafer runs.
Choose a platform below for layout cells, circuit models and sample projects.

<!-- BADGES:START -->
[![Docs](https://github.com/gdsfactory/cspdk/actions/workflows/pages.yml/badge.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/pages.yml)
[![Tests](https://github.com/gdsfactory/cspdk/actions/workflows/test_code.yml/badge.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/test_code.yml)
[![DRC](https://github.com/gdsfactory/cspdk/raw/badges/drc.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/drc.yml)
[![Test Coverage](https://github.com/gdsfactory/cspdk/raw/badges/coverage.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/test_code.yml)
[![Model Coverage](https://github.com/gdsfactory/cspdk/raw/badges/model_coverage.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/model_coverage.yml)
[![Issues](https://github.com/gdsfactory/cspdk/raw/badges/issues.svg)](https://github.com/gdsfactory/cspdk/issues)
[![PRs](https://github.com/gdsfactory/cspdk/raw/badges/prs.svg)](https://github.com/gdsfactory/cspdk/pulls)
<!-- BADGES:END -->


![](https://i.imgur.com/V5Ukc6j.png)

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

Every variant includes SAX circuit models. Check individual cells for data
sources, operating bands and experimental assumptions.

Look up layer materials by their exact stack name, for example
`from cspdk.materials import MATERIAL_CARDS` and
`MATERIAL_CARDS["Ge"].optical.provenance`. The Si, SiN and Ge cards
describe lossless materials from the literature. The Al and TiN cards
contain assumed DC conductivities for exploratory extraction only.
CORNERSTONE film data are [still needed](https://github.com/gdsfactory/cspdk/issues/458).
These cards do not change the circuit models.

## Sample projects

From any sample project directory, use Python 3.12 and uv.

```bash
uv sync
uv run python -m mycspdk
uv run pytest -q
```

GDSFactory+ v2 uses the selected PDK to name layers in the layout viewer.
If a Si220 layout shows only `3/0`, use **Select PDK** to choose
`cspdk.si220`, then **Refresh GDS**. Si220 uses `WG` on `3/0`.
Ge-on-Si uses `WG` on `303/0`.

Open `build/` for the layouts. The project README explains what to measure.
For an optional exercise in diagnosing faulty wiring, see the
[Si220 LVS workshop](https://github.com/gdsfactory/cspdk/tree/main/training/lvs_examples/).

| Platform | Example |
| --- | --- |
| [Si220](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.si220--public--project/) | Heated MZI with fibre and probe access. Add a 1×16 switch and phased array with `--all` |
| [Si340](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.si340--public--project/) | Heated interferometers and passive references on a half die |
| [Si500](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.si500--public--project/) | Coupler gap sweep and matched passive and heated interferometers with routed pads |
| [SiN200](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.sin200--public--project/) | Visible cutback measurements at 520, 638 and 780 nm |
| [SiN300](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.sin300--public--project/) | Compare 0.9 and 2 µm heater filaments in both bands |
| [Suspended Si](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.si_sus--public--project/) | Separate propagation loss from bend loss with twelve paths |
| [Ge-on-Si](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.ge_on_si--public--project/) | Waveguide cut-back and experimental edge coupler, Y-splitter and directional coupler dies with simulated measurement maps |
| [Student SOI](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.si220_student--public--project/) | Compare a passive MZI with a reference on the 6 × 3 mm student die |
| [E-beam event](https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk.si220_ebeam_event--public--project/) | Ring die with a loopback and exposure checks |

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

The base package supports layout and SAX circuit simulation. For mode
solving, install the solver used by your example.

```bash
uv pip install 'cspdk[femwell]'  # Suspended Si and Ge-on-Si mode calculations
uv pip install 'cspdk[tidy3d]'   # SOI and SiN mode examples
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

## Documentation

- [gdsfactory docs](https://gdsfactory.github.io/gdsfactory/)

## Pre-commit

Pre-commit hooks are centrally maintained in [pdk-ci-workflow-public](https://github.com/doplaydo/pdk-ci-workflow-public). `make dev` fetches the canonical config and installs the git hook.

```bash
make dev
```

## Tests

Run the test suite with `make test`.

### Default-cell DRC

The Default cell DRC workflow builds one layout for each process. Each default cell has
at least 250 µm of clearance. The job archives the flat layout, a JSON map
of cell bounding boxes and exclusions, and the KLayout report when available.
Without service credentials the job checks the build only.

To inspect the Si340 layout locally, run

```bash
uv run python scripts/drc_cells.py build si340 build/check
```

**These grids contain deliberately invalid geometry. Do not submit them for
fabrication.** The narrow line, narrow gap and applicable grating controls
must trigger their expected rules. To check a downloaded CI artifact,
extract it into a separate directory and run
`uv run python scripts/drc_cells.py check <directory>`. The checker rejects
missing controls, unassigned markers and unexpected violations. It reports
the six known Run 50 laser width exceptions and the Si220 Y-splitter gap
separately. A second marker on the same cell and rule fails the check.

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
