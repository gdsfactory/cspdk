"""Cornerstone Suspended Si PDK."""

from functools import lru_cache

from gdsfactory.config import CONF
from gdsfactory.cross_section import get_cross_sections

from cspdk._layers import CornerstonePdk as Pdk
from cspdk._schematic import get_cells_with_models
from cspdk.si_sus import cells, config, tech
from cspdk.si_sus.config import PATH
from cspdk.si_sus.models import get_models
from cspdk.si_sus.tech import LAYER, LAYER_STACK, LAYER_VIEWS, routing_strategies

_models = get_models()
_cells = get_cells_with_models(cells)
_cross_sections = get_cross_sections(tech)

CONF.pdk = "cspdk.si_sus"


# optical ports sit on the WG_MARK core marker, so width tapers key on it
layer_transitions = {
    LAYER.WG_MARK: cells.taper,
}


@lru_cache
def get_pdk() -> Pdk:
    """Return Cornerstone Suspended Si PDK."""
    return Pdk(
        name="cornerstone_si_sus",
        cells=_cells,
        cross_sections=_cross_sections,
        layers=LAYER,
        layer_stack=LAYER_STACK,
        layer_views=LAYER_VIEWS,
        models=_models,
        routing_strategies=routing_strategies,
        layer_transitions=layer_transitions,
    )


def activate_pdk() -> None:
    """Activate Cornerstone Suspended Si PDK."""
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
    "tech",
]
