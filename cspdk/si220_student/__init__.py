"""CORNERSTONE Student SOI MPW 9, single-etch 220 nm rib platform."""

from cspdk._layers import CornerstonePdk as Pdk
from cspdk._schematic import get_cells_with_models
from cspdk.si220_student import cells, models, tech
from cspdk.si220_student.config import PATH
from cspdk.si220_student.tech import LAYER, LAYER_STACK, LAYER_VIEWS

_cells = get_cells_with_models(cells)
PDK = Pdk(
    name="cornerstone_si220_student",
    cells=_cells,
    cross_sections=tech.cross_sections,
    layers=LAYER,
    layer_stack=LAYER_STACK,
    layer_views=LAYER_VIEWS,
    models=models.get_models(),
    routing_strategies=tech.routing_strategies,
)


def get_pdk() -> Pdk:
    """Return the student PDK without changing the active process."""
    return PDK


def activate_pdk() -> None:
    """Activate the student PDK."""
    PDK.activate()


__all__ = [
    "LAYER",
    "LAYER_STACK",
    "LAYER_VIEWS",
    "PATH",
    "PDK",
    "activate_pdk",
    "cells",
    "get_pdk",
    "models",
    "tech",
]
