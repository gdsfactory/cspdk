"""Cornerstone SiN200 PDK."""

from functools import lru_cache

from gdsfactory.config import CONF
from gdsfactory.cross_section import get_cross_sections

from cspdk._layers import CornerstonePdk as Pdk
from cspdk._schematic import get_cells_with_models
from cspdk.sin200 import cells, config, models, tech
from cspdk.sin200.config import PATH
from cspdk.sin200.models import get_models
from cspdk.sin200.tech import LAYER, LAYER_STACK, LAYER_VIEWS, routing_strategies

_models = get_models()
_cells = get_cells_with_models(cells)
_cross_sections = get_cross_sections(tech)

CONF.pdk = "cspdk.sin200"


layer_transitions = {
    LAYER.NITRIDE: cells.taper,
}


@lru_cache
def get_pdk() -> Pdk:
    """Return Cornerstone SiN200 PDK."""
    return Pdk(
        name="cornerstone_sin200",
        cells=_cells,
        cross_sections=_cross_sections,
        layers=LAYER,
        connectivity=tech.CONNECTIVITY,
        layer_stack=LAYER_STACK,
        layer_views=LAYER_VIEWS,
        models=_models,
        routing_strategies=routing_strategies,
        layer_transitions=layer_transitions,
    )


def activate_pdk() -> None:
    """Activate Cornerstone SiN200 PDK."""
    pdk = get_pdk()
    pdk.activate()


PDK = get_pdk()

__all__ = [
    "LAYER",
    "LAYER_STACK",
    "LAYER_VIEWS",
    "PATH",
    "cells",
    "config",
    "models",
    "tech",
]
