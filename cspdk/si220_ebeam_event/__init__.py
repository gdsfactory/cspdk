"""CORNERSTONE e-beam workshop PDK. EVENT-ONLY, provisional rules: see README.md."""

from functools import lru_cache

from gdsfactory.config import CONF
from gdsfactory.cross_section import get_cross_sections

from cspdk._layers import CornerstonePdk as Pdk
from cspdk._schematic import get_cells_with_models
from cspdk.si220_ebeam_event import cells, config, tech
from cspdk.si220_ebeam_event.config import PATH
from cspdk.si220_ebeam_event.drc import Violation, check
from cspdk.si220_ebeam_event.mask import exposure_region, post_process
from cspdk.si220_ebeam_event.models import get_models
from cspdk.si220_ebeam_event.tech import (
    LAYER,
    LAYER_STACK,
    LAYER_VIEWS,
    TECH,
    routing_strategies,
)

_models = get_models()
_cells = get_cells_with_models(cells)
_cross_sections = get_cross_sections(tech)

CONF.pdk = "cspdk.si220_ebeam_event"


@lru_cache
def get_pdk() -> Pdk:
    """Return the PDK."""
    return Pdk(
        name="cornerstone_si220_ebeam_event",
        cells=_cells,
        cross_sections=_cross_sections,
        layers=LAYER,
        layer_stack=LAYER_STACK,
        layer_views=LAYER_VIEWS,
        models=_models,
        routing_strategies=routing_strategies,
    )


def activate_pdk() -> None:
    """Activate the PDK."""
    pdk = get_pdk()
    pdk.activate()


PDK = get_pdk()

__all__ = [
    "LAYER",
    "LAYER_STACK",
    "LAYER_VIEWS",
    "PATH",
    "TECH",
    "Violation",
    "cells",
    "check",
    "config",
    "exposure_region",
    "post_process",
    "tech",
]
