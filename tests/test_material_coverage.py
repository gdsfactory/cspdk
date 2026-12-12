"""Check every layer of every CSPDK flavour against the material registry."""

from importlib import import_module
from pathlib import Path

import pytest

import cspdk
from cspdk.materials import MATERIAL_CARDS

FLAVOURS = sorted(
    path.parent.name for path in Path(cspdk.__file__).parent.glob("*/tech.py")
)


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_all_materials_resolve(flavour: str) -> None:
    """Resolve each layer by its exact, case-sensitive material name."""
    stack = import_module(f"cspdk.{flavour}.tech").LAYER_STACK
    assert stack.layers
    for name, layer in stack.layers.items():
        card = MATERIAL_CARDS.get(layer.material)
        assert card is not None, (
            f"{flavour}.{name}: unknown material {layer.material!r}"
        )
        assert card.name == layer.material


@pytest.mark.parametrize(
    ("material", "wavelengths"),
    [
        ("Si", (1.31, 1.55, 3.8)),
        ("SiN", (0.52, 0.638, 0.78, 1.31, 1.55)),
        ("Ge", (3.8,)),
    ],
)
def test_optical_materials_cover_design_wavelengths(
    material: str, wavelengths: tuple[float, ...]
) -> None:
    """Do not extrapolate the optical data to a platform's design wavelength."""
    optical = MATERIAL_CARDS[material].optical
    assert optical.provenance.citations
    validity = optical.permittivity.validity
    band = validity.over["wavelength"]
    assert band.unit == "um"
    assert all(band.min <= wl <= band.max for wl in wavelengths)
    assert validity.on_out_of_range == "raise"


@pytest.mark.parametrize("material", ["Al", "TiN"])
def test_provisional_conductors(material: str) -> None:
    """Keep uncalibrated metal estimates separate from optical properties."""
    card = MATERIAL_CARDS[material]
    assert card.optical is None
    assert card.rf.provenance.maturity == "toy_model"
    assert card.rf.conductivity.unit == "S/m"
    assert card.rf.conductivity.value > 0
