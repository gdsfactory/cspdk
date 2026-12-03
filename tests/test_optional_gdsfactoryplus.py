"""cspdk must work without GDSFactory+, which is only a development dependency."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_gdsfactoryplus_is_not_a_runtime_dependency() -> None:
    """GDSFactory+ is in the dev dependency group, not in [project] dependencies."""
    config = tomllib.loads(PYPROJECT.read_text())
    runtime = config["project"]["dependencies"]
    assert not any(dep.startswith("gdsfactoryplus") for dep in runtime)
    assert any(
        dep.startswith("gdsfactoryplus") for dep in config["dependency-groups"]["dev"]
    )


def test_flavours_import_without_gdsfactoryplus() -> None:
    """Every flavour imports and activates with gdsfactoryplus made unimportable."""
    flavours = [
        "si220",
        "si220_ebeam_event",
        "si340",
        "si500",
        "si_sus",
        "sin200",
        "sin300",
        "ge_on_si",
    ]
    script = (
        "import importlib, sys\n"
        "sys.modules['gdsfactoryplus'] = None\n"
        f"for name in {flavours!r}:\n"
        "    importlib.import_module(f'cspdk.{name}').PDK.activate()\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=300)
