"""Technology definitions."""

import sys
from collections.abc import Iterable
from functools import partial

import gdsfactory as gf
import klayout.db as kdb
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
from cspdk._layers import Si340Layers as LayerMapCornerstone
from cspdk._layers import register_layers
from cspdk.si340.config import PATH

nm = 1e-3


LAYER = LayerMapCornerstone
register_layers(LAYER)

# Trace the pad metal only. The TiN filament is a resistor between two nets.
CONNECTIVITY: list[ConnectivitySpec] = [("PAD", "PAD")]


def get_layer_stack(
    thickness_wg: float = 340 * nm,
    thickness_slab: float = 200 * nm,
    thickness_grating: float = 200 * nm,
    thickness_clad: float = 1.0,
    zmin_heater: float | None = None,
    thickness_heater: float = 150 * nm,
    zmin_metal: float | None = None,
    thickness_metal: float = 220 * nm,
) -> LayerStack:
    """Returns LayerStack.

    Based on the CORNERSTONE 340 nm SOI MPW #49 design guidelines: 340 nm Si
    core on 2 um BOX with a 1 um SiO2 top cladding. Silicon Etch 1 (140 nm,
    GDS layers 3, 4 and 6) leaves a 200 nm slab for rib waveguides and
    200 nm of silicon under the grating teeth; Silicon Etch 2 etches the
    remaining 200 nm to the BOX outside the rib protect layer (GDS layer 5).
    The heater filaments (GDS layer 39) sit on the top cladding and the
    contact pads (GDS layer 41) on top of the filaments.

    Args:
        thickness_wg: waveguide thickness in um.
        thickness_slab: slab thickness in um.
        thickness_grating: grating residual Si thickness in um.
        thickness_clad: top cladding thickness above the waveguide in um.
        zmin_heater: TiN heater bottom in um; defaults to the cladding top.
        thickness_heater: TiN thickness.
        zmin_metal: contact pad bottom in um; defaults to the heater top.
        thickness_metal: contact pad thickness.
    """
    if zmin_heater is None:
        zmin_heater = thickness_wg + thickness_clad
    if zmin_metal is None:
        zmin_metal = zmin_heater + thickness_heater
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


_GRATING_SC = dict(
    period=0.59, fill_factor=0.5508, grating_offset=2.697, wavelength=1.55
)
_GRATING_SO = dict(period=0.47, fill_factor=0.468, grating_offset=9.83, wavelength=1.31)


_ELLIPTICAL = {
    "xs_sc340": dict(wavelength=1.55, trenches_extra_angle=9.0),
    "xs_so340": dict(wavelength=1.31, trenches_extra_angle=11.0),
    "xs_rc340": dict(wavelength=1.55, trenches_extra_angle=9.0),
}


class Tech:
    """Technology parameters."""

    radius_sc = 10
    radius_so = 10
    radius_rc = 100
    width_sc = 0.45
    width_so = 0.40
    width_rc = 0.80

    width_slab = 5

    # Waveguide and grating mask limits in um.
    width_min = 0.35
    gap_min = 0.2
    slab_gap_min = 0.2
    grating_trench_min = 0.2
    grating_gap_min = 0.25
    grating_long_limits = (grating_trench_min, 0.35)  # width and gap above 20 um
    design_rules = "CORNERSTONE 49th-call guideline, p. 13"


TECH = Tech()


def fill_rib_notches(c: gf.Component, route: ManhattanRoute | None = None) -> None:
    """Fill subminimum notches where overlapping rib enclosures diverge."""
    slab = kdb.Region(c.kdb_cell.begin_shapes_rec(LAYER.SLAB)).merged()
    # Check the assembled outline. Keep the child cells and their netlist
    # intact and overlap the fill by one grid unit to avoid point contacts.
    gaps = slab.notch_check(c.kcl.to_dbu(TECH.slab_gap_min), ignore_angle=45)
    if gaps.is_empty():
        return
    fill = gaps.polygons(1).merged()
    if route is not None:
        # A new route must not modify unrelated devices elsewhere on the chip.
        added = kdb.Region()
        for inst in route.instances:
            mask = kdb.Region(inst.cell.kdb_cell.begin_shapes_rec(LAYER.SLAB))
            added.insert(mask.transformed(inst.trans))
        fill = fill.interacting(added)
    c.shapes(LAYER.SLAB).insert(fill)


############################
# Cross-sections functions
############################
xsection = gf.xsection


@xsection
def xs_sc340(
    width: float = TECH.width_sc,
    layer: LayerSpec = "WG",
    radius: float = TECH.radius_sc,
    radius_min: float = TECH.radius_sc,
    **kwargs,
) -> CrossSection:
    """Return Strip C-band cross_section."""
    check_min("width", width, TECH.width_min, TECH.design_rules)
    kwargs.setdefault("main_section_name", "xs_sc340")
    return gf.cross_section.cross_section(
        width=width,
        layer=layer,
        radius=radius,
        radius_min=radius_min,
        **kwargs,
    )


@xsection
def xs_so340(
    width: float = TECH.width_so,
    layer: LayerSpec = "WG",
    radius: float = TECH.radius_so,
    radius_min: float = TECH.radius_so,
    **kwargs,
) -> CrossSection:
    """Return Strip O-band cross_section."""
    check_min("width", width, TECH.width_min, TECH.design_rules)
    kwargs.setdefault("main_section_name", "xs_so340")
    return gf.cross_section.cross_section(
        width=width,
        layer=layer,
        radius=radius,
        radius_min=radius_min,
        **kwargs,
    )


@xsection
def xs_rc340(
    width: float = TECH.width_rc,
    layer: LayerSpec = "WG",
    radius: float = TECH.radius_rc,
    radius_min: float = TECH.radius_rc,
    bbox_layers: LayerSpecs = ("SLAB",),
    bbox_offsets: Floats = (TECH.width_slab,),
    **kwargs,
) -> CrossSection:
    """Return Rib C-band cross_section (foundry 800 nm rib, R = 100 um)."""
    check_min("width", width, TECH.width_min, TECH.design_rules)
    kwargs.setdefault("main_section_name", "xs_rc340")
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
def heater_metal_si340(
    width: float = 2.5,
    layer: LayerSpec = "HEATER",
    radius: float | None = None,
    port_names=port_names_electrical,
    port_types=port_types_electrical,
    **kwargs,
) -> CrossSection:
    """Return Heater metal cross_section."""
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
    cross_section: CrossSectionSpec = "xs_sc340",
    straight: ComponentSpec = "straight_sc",
    bend: ComponentSpec = "bend_circular_sc",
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


def route_rib_polyline(
    component: gf.Component,
    ports1: list[gf.Port],
    ports2: list[gf.Port],
    waypoints: list[tuple[float, float]],
    cross_section: CrossSectionSpec = "xs_rc340",
    layer: LayerSpec = "WG",
    bend_type: ComponentSpec = "bend_circular",
    radius: float | None = None,
    route_width: float | None = None,
) -> list[ManhattanRoute]:
    """Follow one schematic polyline including its endpoints, then close rib notches."""
    if gf.get_layer(layer) != gf.get_layer(gf.get_cross_section(cross_section).layer):
        raise ValueError("Route layer must match the waveguide cross-section.")
    (start,) = ports1
    (end,) = ports2
    route = gf.routing.route_single(
        component,
        start,
        end,
        cross_section=cross_section,
        bend=bend_type,
        straight="straight",
        radius=radius,
        route_width=route_width,
        waypoints=[kdb.DPoint(x, y) for x, y in waypoints],
        on_placer_error="error",
    )
    fill_rib_notches(component, route)
    return [route]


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
    cross_section: CrossSectionSpec = "xs_sc340",
    straight: ComponentSpec = "straight_sc",
    bend: ComponentSpec = "bend_circular_sc",
    taper: ComponentSpec = "taper_sc",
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
    route_rib_polyline=route_rib_polyline,
    route_single=route_single,
    route_single_sc=partial(
        route_single,
        straight="straight_sc",
        bend="bend_circular_sc",
        cross_section="xs_sc340",
    ),
    route_single_so=partial(
        route_single,
        straight="straight_so",
        bend="bend_circular_so",
        cross_section="xs_so340",
    ),
    route_single_rc=partial(
        route_single,
        straight="straight_rc",
        bend="bend_circular_rc",
        cross_section="xs_rc340",
    ),
    route_bundle=route_bundle,
    route_bundle_sc=partial(
        route_bundle,
        straight="straight_sc",
        bend="bend_circular_sc",
        taper="taper_sc",
        cross_section="xs_sc340",
    ),
    route_bundle_so=partial(
        route_bundle,
        straight="straight_so",
        bend="bend_circular_so",
        taper="taper_so",
        cross_section="xs_so340",
    ),
    route_bundle_rc=partial(
        route_bundle,
        straight="straight_rc",
        bend="bend_circular_rc",
        taper="taper_rc",
        cross_section="xs_rc340",
    ),
)


if __name__ == "__main__":
    from gdsfactory.technology.klayout_tech import KLayoutTechnology

    LAYER_VIEWS = LayerViews(PATH.lyp_yaml)

    t = KLayoutTechnology(
        name="Cornerstone_si340",
        layer_map=LAYER,
        layer_views=LAYER_VIEWS,
        layer_stack=LAYER_STACK,
        connectivity=CONNECTIVITY,
    )
    t.write_tech(tech_dir=PATH.klayout)
