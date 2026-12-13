"""Student SOI MPW 9. One 120 nm silicon etch on 220 nm SOI."""

from functools import partial

import gdsfactory as gf
import klayout.db as kdb
from gdsfactory.technology import (
    LayerLevel,
    LayerStack,
    LayerViews,
    LogicalLayer,
)

from cspdk._cells import _StudentGrating
from cspdk._checks import check_min
from cspdk._layers import Si220StudentLayers as LAYER
from cspdk._layers import register_layers
from cspdk.si220_student.config import PATH

register_layers(LAYER)
LAYER_VIEWS = LayerViews(PATH.lyp_yaml)
TRENCH = 5.0
GRATING_PEAK = 1.565  # µm, midpoint of the MPW 9 centre wavelength range
RULES = "Student MPW 9, Table 2"
GRATING_TEMPLATE = _StudentGrating()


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
