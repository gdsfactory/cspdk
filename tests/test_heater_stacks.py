"""Heater and pad contacts in the 3D layer stacks."""

from importlib import import_module

import pytest


@pytest.mark.parametrize("flavour", ["si220", "si340", "si500", "sin200", "sin300"])
def test_heater_pad_contact(flavour):
    """The nominal films must touch wherever their masks overlap."""
    layers = import_module(f"cspdk.{flavour}.tech").LAYER_STACK.layers
    heater, pad = layers["heater"], layers["metal"]
    assert heater.material == "TiN"
    assert heater.thickness == pytest.approx(0.150)
    assert pad.material == "Al"
    assert pad.thickness == pytest.approx(0.220)
    # The Si500 and visible SiN stacks reference both lift-offs to the oxide.
    # The other three model the pad at the top of the filament at a contact.
    if flavour in {"si500", "sin200"}:
        assert pad.zmin == pytest.approx(heater.zmin)
    else:
        assert pad.zmin == pytest.approx(heater.zmin + heater.thickness)


@pytest.mark.parametrize(
    "flavour,core,clad", [("si220", 0.22, 1.0), ("sin300", 0.30, 2.0)]
)
def test_contact_height(flavour, core, clad):
    """Contact height follows oxide and filament thickness unless overridden."""
    stack = import_module(f"cspdk.{flavour}.tech").get_layer_stack
    default = stack().layers
    assert default["heater"].zmin == pytest.approx(core + clad)
    assert default["metal"].zmin == pytest.approx(core + clad + 0.15)
    custom = stack(
        thickness_clad=1.8, thickness_heater=0.16, thickness_metal=0.23
    ).layers
    assert custom["metal"].zmin == pytest.approx(core + 1.8 + 0.16)
    explicit = stack(zmin_heater=2.1, zmin_metal=2.2).layers
    assert explicit["heater"].zmin == 2.1
    assert explicit["metal"].zmin == 2.2


@pytest.mark.parametrize("flavour", ["si220", "si340", "si500", "sin200", "sin300"])
def test_common_cladding_keyword(flavour):
    """All metal platforms accept the same cladding override in µm."""
    stack = import_module(f"cspdk.{flavour}.tech").get_layer_stack
    a, b = (stack(thickness_clad=t).layers for t in (1.2, 1.6))
    for film in ("metal", "heater"):
        assert b[film].zmin - a[film].zmin == pytest.approx(0.4)


def test_sin200_legacy_cladding():
    """Preserve the original SiN200 calling convention and reject duplicate inputs."""
    from cspdk.sin200.tech import get_layer_stack

    for stack in (get_layer_stack(0.2, 1.5), get_layer_stack(thickness_cladding=1.5)):
        assert stack.layers["heater"].zmin == pytest.approx(1.7)
    with pytest.raises(ValueError, match="only one"):
        get_layer_stack(thickness_clad=1.0, thickness_cladding=1.5)
