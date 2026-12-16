"""The proprietary GDSFactory+ SDK is an opt-in extra: a plain install never pulls it."""

import subprocess
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from test_model_contract import FLAVOURS

ROOT = Path(__file__).parent.parent
PROPRIETARY = ("gdsfactoryplus", "gsim")


def _names(reqs: list[str]) -> set[str]:
    return {Requirement(r).name.lower() for r in reqs}


def test_pyproject_places_gdsfactoryplus_in_its_own_extra() -> None:
    """The extra holds it; no other extra or core dependency does."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    extras = data["project"]["optional-dependencies"]
    assert "gdsfactoryplus" in _names(extras["gdsfactoryplus"])
    others = {r for k, v in extras.items() if k != "gdsfactoryplus" for r in _names(v)}
    assert not set(PROPRIETARY) & (others | _names(data["project"]["dependencies"]))
    assert "cspdk[gdsfactoryplus]" in data["dependency-groups"]["dev"]


def test_install_closure_has_no_proprietary_packages() -> None:
    """Every other extra stays free of it."""
    out = subprocess.run(
        (
            "uv export --frozen --no-dev --all-extras --no-extra gdsfactoryplus"
            " --no-hashes --no-emit-project"
        ).split(),
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert not [line for line in out.splitlines() if line.startswith(PROPRIETARY)]


def test_pdks_activate_without_gdsfactoryplus() -> None:
    """Every flavour imports and activates with ``import gdsfactoryplus`` failing."""
    code = (
        "import importlib, sys\n"
        "sys.modules['gdsfactoryplus'] = None\n"
        f"for f in {FLAVOURS!r}:\n"
        "    importlib.import_module(f'cspdk.{f}').PDK.activate()\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
