"""Student SOI MPW 9. One 120 nm silicon etch on 220 nm SOI."""

from functools import partial
from typing import NamedTuple

import gdsfactory as gf
import klayout.db as kdb
from gdsfactory.technology import (
    LayerLevel,
    LayerMap,
    LayerStack,
    LayerViews,
    LogicalLayer,
)
from gdsfactory.typings import Layer

from cspdk._checks import check_min
from cspdk.si220_student.config import PATH


class LAYER(LayerMap):
    """Draw protected ribs on WG and additional etch on ETCH or LBL."""

    WG: Layer = (3, 0)
    ETCH: Layer = (4, 0)
    FLOORPLAN: Layer = (99, 0)
    LBL: Layer = (100, 0)
    routing_error_marker: Layer = (1000, 0)


LAYER_VIEWS = LayerViews(PATH.lyp_yaml)
TRENCH = 5.0
GRATING_PEAK = 1.565  # µm, midpoint of the MPW 9 centre wavelength range
RULES = "Student MPW 9, Table 2"


class _GratingTemplate(NamedTuple):
    """MPW 9 geometry for the measured grating spectrum, in µm."""

    period: float = 0.670
    fill_factor: float = 0.5
    n_periods: int = 60
    length_taper: float = 350.0
    width_grating: float = 10.0
    length_end: float = 3.828
    cross_section: str = "rib"


GRATING_TEMPLATE = _GratingTemplate()


def etch_region(component: gf.Component) -> kdb.Region:
    """Preview the MPW 9 etch in database units, leaving the design intact."""
    wg = component.get_region(LAYER.WG, merge=True)
    trench = wg.sized(component.kcl.to_dbu(TRENCH)) - wg
    return (
        trench + component.get_region(LAYER.ETCH) + component.get_region(LAYER.LBL)
    ).merged()


def get_layer_stack() -> LayerStack:
    """Model the remaining silicon within the drawn floorplan after mask prep."""
    wg = LogicalLayer(layer=LAYER.WG)
    floor = LogicalLayer(layer=LAYER.FLOORPLAN)
    cut = LogicalLayer(layer=LAYER.ETCH) + LogicalLayer(layer=LAYER.LBL)
    grown = wg.sized(round(TRENCH * 1000))
    return LayerStack(
        layers={
            "core": LayerLevel(
                layer=wg - cut, derived_layer=wg, material="Si", thickness=0.22, zmin=0
            ),
            "slab": LayerLevel(
                layer=(grown - wg) + cut,
                derived_layer=LogicalLayer(layer=LAYER.ETCH),
                material="Si",
                thickness=0.10,
                zmin=0,
            ),
            "field": LayerLevel(
                layer=floor - grown - cut,
                derived_layer=floor,
                material="Si",
                thickness=0.22,
                zmin=0,
            ),
        }
    )


LAYER_STACK = get_layer_stack()


@gf.xsection
def rib(width: float = 0.45, radius: float = 25.0, **kwargs) -> gf.CrossSection:
    """C-band rib with a 100 nm residual slab and no separate slab mask."""
    check_min("width", width, 0.30, "Student MPW 9, Table 2 (unrestricted length)")
    return gf.cross_section.cross_section(
        width=width, layer=LAYER.WG, radius=radius, radius_min=25.0, **kwargs
    )


cross_sections = {"rib": rib}

route_single = partial(
    gf.routing.route_single,
    cross_section="rib",
    straight="straight",
    bend="bend_circular",
)
route_bundle = partial(
    gf.routing.route_bundle,
    cross_section="rib",
    straight="straight",
    bend="bend_circular",
)
routing_strategies = {"route_single": route_single, "route_bundle": route_bundle}
