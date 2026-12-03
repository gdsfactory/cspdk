
# CORNERSTONE PDK 2.1.0

The University of Southampton's CORNERSTONE silicon photonics platform, a 220nm SOI multi-project-wafer process built for accessible, low-cost prototyping.

<!-- BADGES:START -->
[![Docs](https://github.com/gdsfactory/cspdk/actions/workflows/pages.yml/badge.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/pages.yml)
[![Tests](https://github.com/gdsfactory/cspdk/actions/workflows/test_code.yml/badge.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/test_code.yml)
[![DRC](https://github.com/gdsfactory/cspdk/raw/badges/drc.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/drc.yml)
[![Model Regression](https://github.com/gdsfactory/cspdk/actions/workflows/model_regression.yml/badge.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/model_regression.yml)
[![Test Coverage](https://github.com/gdsfactory/cspdk/raw/badges/coverage.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/test_coverage.yml)
[![Model Coverage](https://github.com/gdsfactory/cspdk/raw/badges/model_coverage.svg)](https://github.com/gdsfactory/cspdk/actions/workflows/model_coverage.yml)
[![Issues](https://github.com/gdsfactory/cspdk/raw/badges/issues.svg)](https://github.com/gdsfactory/cspdk/issues)
[![PRs](https://github.com/gdsfactory/cspdk/raw/badges/prs.svg)](https://github.com/gdsfactory/cspdk/pulls)
<!-- BADGES:END -->


![](https://i.imgur.com/V5Ukc6j.png)

[CORNERSTONE](https://www.cornerstone.sotonfab.co.uk/) Photonics PDK.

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
| `cspdk.si220_ebeam_event` | SOI 220nm e-beam, [**event-only**](cspdk/si220_ebeam_event/README.md) | Rib | C-band | No |

Every variant includes SAX circuit models for its optical cells.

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

Use Python 3.12, 3.13 or 3.14. We recommend [VSCode](https://code.visualstudio.com/) as an IDE.

```
uv pip install cspdk --upgrade
```

cspdk does not depend on [GDSFactory+](https://gdsfactory.com). To use it with GDSFactory+, install that separately (it ships Python 3.12 wheels only):

```
uv pip install gdsfactoryplus
```

Then you need to restart Klayout to make sure the new technology installed appears.

### Installation for contributors


Then you can install with:

```bash
git clone https://github.com/gdsfactory/cspdk.git
cd cspdk
uv venv --python 3.12
uv sync --extra docs --extra dev
```

`uv sync` also installs GDSFactory+ (the `dev` dependency group), which the `gfp test` CI jobs use.

## Documentation

- [gdsfactory docs](https://gdsfactory.github.io/gdsfactory/)

## Pre-commit

Pre-commit hooks are centrally maintained in [pdk-ci-workflow-public](https://github.com/doplaydo/pdk-ci-workflow-public). `make dev` fetches the canonical config and installs the git hook.

```bash
make dev
```

## Tests

Run the test suite:

```bash
make test
```

## Release

1. Bump the version:

```bash
tbump 0.0.1
```
This triggers the release workflow that builds wheels and uploads them.

2. Create a pull request with the updated changelog since last release.
