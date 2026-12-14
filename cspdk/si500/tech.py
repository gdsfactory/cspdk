"""Technology definitions."""

import sys
from collections.abc import Iterable
from functools import partial

import gdsfactory as gf
from gdsfactory.cross_section import (
    CrossSection,
    cross_section,
    get_cross_sections,
    port_names_electrical,
    port_types_electrical,
)
from gdsfactory.routing.route_bundle import ManhattanRoute
from gdsfactory.technology import (
    LayerLevel,
    LayerStack,
    LayerViews,
    LogicalLayer,
)
from gdsfactory.typings import (
    ComponentSpec,
    ConnectivitySpec,
    CrossSectionSpec,
    Floats,
    LayerSpec,
    LayerSpecs,
)

from cspdk._checks import check_min
from cspdk._layers import Si500Layers as LayerMapCornerstone
from cspdk._layers import register_layers
from cspdk.si500.config import PATH

nm = 1e-3


LAYER = LayerMapCornerstone
register_layers(LAYER)

# Trace the pad metal only. The TiN filament is a resistor between two nets.
CONNECTIVITY: list[ConnectivitySpec] = [("PAD", "PAD")]


def get_layer_stack(
    thickness_wg: float = 500 * nm,
    thickness_slab: float = 200 * nm,
    thickness_grating: float = 340 * nm,
    thickness_clad: float = 2.0,
    zmin_heater: float | None = None,
    thickness_heater: float = 150 * nm,
    zmin_metal: float | None = None,
    thickness_metal: float = 220 * nm,
) -> LayerStack:
    """Returns LayerStack.

    Based on the CORNERSTONE 500 nm SOI MPW #42 design guidelines: 500 nm Si
    core on 3 um BOX, 2 um SiO2 top cladding. Silicon Etch 2 (GDS layer 3,
    300 nm) defines the rib, leaving a 200 nm slab; Silicon Etch 1 (GDS
    layer 6, 160 nm) defines the grating teeth, leaving 340 nm of silicon.

    The heater filaments (GDS layer 39) and contact pads (GDS layer 41) sit
    on top of the 2 um top cladding, so both start 2.5 um above the BOX. The
    TiN and Al thicknesses use the nominal SOI500 process overview values.

    Args:
        thickness_wg: waveguide thickness in um.
        thickness_slab: slab thickness in um (500 nm - 300 nm rib etch).
        thickness_grating: residual Si thickness under the grating etch in um
            (500 nm - 160 nm grating etch).
        thickness_clad: top cladding thickness above the waveguide in um.
        zmin_heater: TiN heater bottom in um; defaults to the cladding top
            (thickness_wg + thickness_clad).
        thickness_heater: TiN thickness.
        zmin_metal: contact pad bottom in um; defaults to zmin_heater.
        thickness_metal: contact pad thickness.
    """
    if zmin_heater is None:
        zmin_heater = thickness_wg + thickness_clad
    if zmin_metal is None:
        zmin_metal = zmin_heater
    return LayerStack(
        layers=dict(
            core=LayerLevel(
                layer=LogicalLayer(layer=LAYER.WG) - LogicalLayer(layer=LAYER.GRA),
                thickness=thickness_wg,
                zmin=0.0,
                material="Si",
                info={"mesh_order": 1},
                sidewall_angle=10,
                width_to_z=0.5,
                derived_layer=LogicalLayer(layer=LAYER.WG),
            ),
            grating=LayerLevel(
                layer=LogicalLayer(layer=LAYER.WG) & LogicalLayer(layer=LAYER.GRA),
                thickness=thickness_grating,
                zmin=0.0,
                material="Si",
                info={"mesh_order": 1},
                sidewall_angle=10,
                width_to_z=0.5,
                derived_layer=LogicalLayer(layer=LAYER.GRA),
            ),
            slab=LayerLevel(
                layer=LogicalLayer(layer=LAYER.SLAB),
                thickness=thickness_slab,
                zmin=0.0,
                material="Si",
                info={"mesh_order": 1},
                sidewall_angle=10,
                width_to_z=0.5,
            ),
            heater=LayerLevel(
                layer=LogicalLayer(layer=LAYER.HEATER),
                thickness=thickness_heater,
                zmin=zmin_heater,
                material="TiN",
                info={"mesh_order": 1},
            ),
            metal=LayerLevel(
                layer=LogicalLayer(layer=LAYER.PAD),
                thickness=thickness_metal,
                zmin=zmin_metal,
                material="Al",
                info={"mesh_order": 2},
            ),
        )
    )


LAYER_STACK = get_layer_stack()
LAYER_VIEWS = gf.technology.LayerViews(PATH.lyp_yaml)


_ELLIPTICAL = {
    "xs_rc500": dict(wavelength=1.55),
    "xs_ro500": dict(wavelength=1.31),
}


class Tech:
    """Technology parameters."""

    radius_rc = 25
    radius_ro = 25
    width_rc = 0.45
    width_ro = 0.40

    # Nominal dimensions in µm shared by layouts and their SAX models.
    coupler_gap = 0.236
    mmi_width = 6.0
    mmi_taper_width = 1.6
    mmi_taper_length = 20.0
    mmi1x2_length = 37.5
    mmi1x2_gap = 1.47
    mmi2x2_length = 50.2
    mmi2x2_gap = 0.4

    # GDS 5 is for compatibility only. Si500 has no strip etch (42nd call, p. 8).
    width_slab = 5

    # Waveguide and grating mask limits in um.
    width_min = 0.35
    gap_min = 0.2
    grating_trench_min = 0.2
    grating_gap_min = 0.25
    grating_long_limits = (grating_trench_min, 0.35)  # width and gap above 20 um
    design_rules = "CORNERSTONE 42nd-call guideline, Table 2"


TECH = Tech()


############################
# Cross-sections functions
############################
xsection = gf.xsection


@xsection
def xs_rc500(
    width: float = TECH.width_rc,
    layer: LayerSpec = "WG",
    radius: float = TECH.radius_rc,
    radius_min: float = TECH.radius_rc,
    bbox_layers: LayerSpecs = ("SLAB",),
    bbox_offsets: Floats = (TECH.width_slab,),
    **kwargs,
) -> CrossSection:
    """Return C-band Rib cross_section (foundry 450 nm rib, R = 25 um)."""
    check_min("width", width, TECH.width_min, TECH.design_rules)
    kwargs.setdefault("main_section_name", "xs_rc500")
    return gf.cross_section.cross_section(
        width=width,
        layer=layer,
        radius=radius,
        radius_min=radius_min,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        **kwargs,
    )


@xsection
def xs_ro500(
    width: float = TECH.width_ro,
    layer: LayerSpec = "WG",
    radius: float = TECH.radius_ro,
    radius_min: float = TECH.radius_ro,
    bbox_layers: LayerSpecs = ("SLAB",),
    bbox_offsets: Floats = (TECH.width_slab,),
    **kwargs,
) -> CrossSection:
    """Return O-band Rib cross_section.

    No foundry basis: the 500 nm SOI platform is 1550 nm only.
    """
    check_min("width", width, TECH.width_min, TECH.design_rules)
    kwargs.setdefault("main_section_name", "xs_ro500")
    return gf.cross_section.cross_section(
        width=width,
        layer=layer,
        radius=radius,
        radius_min=radius_min,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        **kwargs,
    )


@xsection
def metal_routing(
    width: float = 10,
    layer: LayerSpec = "PAD",
    radius: float | None = None,
) -> CrossSection:
    """Return Metal Strip cross_section."""
    return cross_section(
        width=width,
        layer=layer,
        radius=radius,
        port_names=port_names_electrical,
        port_types=port_types_electrical,
    )


@xsection
def heater_metal_si500(
    width: float = 4,
    layer: LayerSpec = "HEATER",
    radius: float | None = None,
    port_names=port_names_electrical,
    port_types=port_types_electrical,
    **kwargs,
) -> CrossSection:
    """Return Metal Strip cross_section."""
    return gf.cross_section.cross_section(
        width=width,
        layer=layer,
        radius=radius,
        port_names=port_names,
        port_types=port_types,
        **kwargs,
    )


############################
# Routing functions
############################


def route_single(
    component: gf.Component,
    port1: gf.Port,
    port2: gf.Port,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    waypoints: list[tuple[float, float]] | None = None,
    port_type: str | None = None,
    allow_width_mismatch: bool = False,
    radius: float | None = None,
    route_width: float | None = None,
    cross_section: CrossSectionSpec = "xs_rc500",
    straight: ComponentSpec = "straight_rc",
    bend: ComponentSpec = "bend_circular_rc",
) -> ManhattanRoute:
    """Route two ports with a single route."""
    return gf.routing.route_single(
        component=component,
        port1=port1,
        port2=port2,
        start_straight_length=start_straight_length,
        end_straight_length=end_straight_length,
        cross_section=cross_section,
        waypoints=waypoints,
        port_type=port_type,
        allow_width_mismatch=allow_width_mismatch,
        radius=radius,
        route_width=route_width,
        straight=straight,
        bend=bend,
    )


def route_bundle(
    component: gf.Component,
    ports1: list[gf.Port],
    ports2: list[gf.Port],
    separation: float = 5.0,
    sort_ports: bool = False,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    min_straight_taper: float = 100.0,
    port_type: str | None = None,
    collision_check_layers: Iterable[LayerSpec] = (),
    on_collision: str | None = None,
    bboxes: list | None = None,
    allow_width_mismatch: bool = False,
    radius: float | None = None,
    route_width: float | list[float] | None = None,
    cross_section: CrossSectionSpec = "xs_rc500",
    straight: ComponentSpec = "straight_rc",
    bend: ComponentSpec = "bend_circular_rc",
    taper: ComponentSpec = "taper_rc",
) -> list[ManhattanRoute]:
    """Route two bundles of ports."""
    return gf.routing.route_bundle(
        component=component,
        ports1=ports1,
        ports2=ports2,
        separation=separation,
        sort_ports=sort_ports,
        start_straight_length=start_straight_length,
        end_straight_length=end_straight_length,
        min_straight_taper=min_straight_taper,
        port_type=port_type,
        collision_check_layers=tuple(collision_check_layers),
        on_collision=on_collision,
        bboxes=bboxes,
        allow_width_mismatch=allow_width_mismatch,
        radius=radius,
        route_width=route_width,
        cross_section=cross_section,
        straight=straight,
        bend=bend,
        taper=taper,
        sbend="bend_s",
    )


cross_sections = get_cross_sections(sys.modules[__name__])


routing_strategies = dict(
    route_single=route_single,
    route_single_rc=partial(
        route_single,
        straight="straight_rc",
        bend="bend_circular_rc",
        cross_section="xs_rc500",
    ),
    route_single_ro=partial(
        route_single,
        straight="straight_ro",
        bend="bend_circular_ro",
        cross_section="xs_ro500",
    ),
    route_bundle=route_bundle,
    route_bundle_rc=partial(
        route_bundle,
        straight="straight_rc",
        bend="bend_circular_rc",
        taper="taper_rc",
        cross_section="xs_rc500",
    ),
    route_bundle_ro=partial(
        route_bundle,
        straight="straight_ro",
        bend="bend_circular_ro",
        taper="taper_ro",
        cross_section="xs_ro500",
    ),
)


if __name__ == "__main__":
    from gdsfactory.technology.klayout_tech import KLayoutTechnology

    LAYER_VIEWS = LayerViews(PATH.lyp_yaml)
    # LAYER_VIEWS.to_lyp(PATH.lyp)

    t = KLayoutTechnology(
        name="Cornerstone_si500",
        layer_map=LAYER,
        layer_views=LAYER_VIEWS,
        layer_stack=LAYER_STACK,
        connectivity=CONNECTIVITY,
    )
    t.write_tech(tech_dir=PATH.klayout)
