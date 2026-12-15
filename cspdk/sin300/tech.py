"""Technology definitions."""

import sys
from collections.abc import Iterable
from functools import partial

import gdsfactory as gf
from gdsfactory.cross_section import CrossSectionSpec, get_cross_sections
from gdsfactory.routing.route_bundle import ManhattanRoute
from gdsfactory.technology import (
    LayerLevel,
    LayerStack,
    LayerViews,
    LogicalLayer,
)
from gdsfactory.typings import ComponentSpec, ConnectivitySpec, LayerSpec

from cspdk._checks import check_min
from cspdk._layers import SiN300Layers as LayerMapCornerstone
from cspdk._layers import register_layers
from cspdk.sin300.config import PATH

nm = 1e-3


LAYER = LayerMapCornerstone
register_layers(LAYER)

# Trace the pad metal only. The TiN filament is a resistor between two nets.
CONNECTIVITY: list[ConnectivitySpec] = [("PAD", "PAD")]


def get_layer_stack(
    thickness_nitride: float = 300 * nm,
    zmin_heater: float | None = None,
    thickness_heater: float = 150 * nm,
    zmin_metal: float | None = None,
    thickness_metal: float = 220 * nm,
    *,
    thickness_clad: float = 2.0,
) -> LayerStack:
    """Approximate the MPW 14 (pp. 4–6) stack above the buried oxide.

    The heater sits on the top cladding. The pad is a flat layer at the
    heater contact height, ignoring steps in the oxide away from the contact.

    Args:
        thickness_nitride: nitride thickness in um.
        zmin_heater: bottom of the TiN heater in um, by default the cladding top.
        thickness_heater: TiN thickness in um.
        zmin_metal: bottom of the pad in um, by default the heater top.
            To preserve an explicit height from v2.2.0, add thickness_metal
            (0.22 um by default) to the previous zmin_metal value.
        thickness_metal: contact pad thickness in um.
        thickness_clad: oxide thickness above the waveguide in um.
    """
    if zmin_heater is None:
        zmin_heater = thickness_nitride + thickness_clad
    if zmin_metal is None:
        zmin_metal = zmin_heater + thickness_heater
    return LayerStack(
        layers=dict(
            # GDS 204 is dark field: drawn shapes are etched through the SiN.
            nitride=LayerLevel(
                layer=LogicalLayer(layer=LAYER.NITRIDE)
                - LogicalLayer(layer=LAYER.NITRIDE_ETCH),
                thickness=thickness_nitride,
                zmin=0.0,
                material="SiN",
                info={"mesh_order": 2},
                sidewall_angle=10,
                width_to_z=0.5,
                derived_layer=LogicalLayer(layer=LAYER.NITRIDE),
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


class Tech:
    """Technology parameters."""

    radius_nc = 30
    radius_no = 30
    width_nc = 1.20
    width_no = 0.95
    fiber_angle_nc = 20.0
    fiber_angle_no = 7.0

    # Waveguide and grating mask limits in um.
    width_min = 0.25
    gap_min = 0.25
    grating_trench_min = 0.25
    grating_gap_min = 0.25
    grating_long_limits = (grating_trench_min, 0.35)  # width and gap above 20 um
    heater_width_min = 0.6  # GDS 39 minimum feature size
    pad_gap_min = 5.0  # GDS 39 and GDS 41 minimum gap
    design_rules = "CORNERSTONE SiN MPW-14 guideline, p. 12"


TECH = Tech()

_ELLIPTICAL = {
    "xs_nc": dict(wavelength=1.55, grating_line_width=0.343),
    "xs_no": dict(wavelength=1.31, grating_line_width=0.482),
}
# The original named C-band preset uses a narrower ridge than the generic cell.
_ELLIPTICAL_NC_WIDTH = 0.330


_GRATING_NC = dict(
    period=1.32, length_grating=43.455, wavelength=1.55, fiber_angle=Tech.fiber_angle_nc
)
_GRATING_NO = dict(
    period=0.964,
    length_grating=32.953,
    wavelength=1.31,
    fiber_angle=Tech.fiber_angle_no,
)


############################
# Cross-sections functions
############################

# will be filled after all cross sections are defined:
DEFAULT_CROSS_SECTION_NAMES: dict[str, str] = {}


def xs_nc(width=Tech.width_nc, radius=Tech.radius_nc, **kwargs) -> gf.CrossSection:
    """Returns nitride cband cross-section."""
    check_min("width", width, TECH.width_min, TECH.design_rules)
    kwargs["layer"] = kwargs.get("layer", LAYER.NITRIDE)
    kwargs["radius_min"] = kwargs.get("radius_min", radius)
    kwargs.setdefault("main_section_name", "xs_nc")
    xs = gf.cross_section.strip(width=width, radius=radius, **kwargs)
    if xs.name in DEFAULT_CROSS_SECTION_NAMES:
        xs._name = DEFAULT_CROSS_SECTION_NAMES[xs.name]
    return xs


def xs_no(width=Tech.width_no, radius=Tech.radius_no, **kwargs) -> gf.CrossSection:
    """Returns nitride oband cross-section."""
    check_min("width", width, TECH.width_min, TECH.design_rules)
    kwargs["layer"] = kwargs.get("layer", LAYER.NITRIDE)
    kwargs["radius_min"] = kwargs.get("radius_min", radius)
    kwargs.setdefault("main_section_name", "xs_no")
    xs = gf.cross_section.strip(width=width, radius=radius, **kwargs)
    if xs.name in DEFAULT_CROSS_SECTION_NAMES:
        xs._name = DEFAULT_CROSS_SECTION_NAMES[xs.name]
    return xs


def xs_nc_heater_metal(width=Tech.width_nc, **kwargs) -> gf.CrossSection:
    """Returns nitride cband cross-section with heater metal."""
    kwargs["layer"] = kwargs.get("layer", LAYER.NITRIDE)
    kwargs["heater_width"] = kwargs.get("heater_width", 2.5)
    kwargs["layer_heater"] = kwargs.get("layer_heater", LAYER.HEATER)
    kwargs["radius"] = kwargs.get("radius", 0)
    kwargs["radius_min"] = kwargs.get("radius_min", kwargs["radius"])
    xs = gf.cross_section.strip_heater_metal(width=width, **kwargs)
    if xs.name in DEFAULT_CROSS_SECTION_NAMES:
        xs._name = DEFAULT_CROSS_SECTION_NAMES[xs.name]
    return xs


def metal_routing(width=10.0, **kwargs) -> gf.CrossSection:
    """Returns a single-layer electrical routing cross-section."""
    kwargs["layer"] = kwargs.get("layer", LAYER.PAD)
    kwargs["port_names"] = kwargs.get(
        "port_names", gf.cross_section.port_names_electrical
    )
    kwargs["port_types"] = kwargs.get(
        "port_types", gf.cross_section.port_types_electrical
    )
    kwargs["radius"] = kwargs.get("radius", 0)
    kwargs["radius_min"] = kwargs.get("radius_min", kwargs["radius"])
    xs = gf.cross_section.cross_section(width=width, **kwargs)
    if xs.name in DEFAULT_CROSS_SECTION_NAMES:
        xs._name = DEFAULT_CROSS_SECTION_NAMES[xs.name]
    return xs


def heater_metal_sin300(width=4.0, **kwargs) -> gf.CrossSection:
    """Returns heater metal cross-section."""
    kwargs["layer"] = kwargs.get("layer", LAYER.HEATER)
    xs = metal_routing(width=width, **kwargs).copy()
    if xs.name in DEFAULT_CROSS_SECTION_NAMES:
        xs._name = DEFAULT_CROSS_SECTION_NAMES[xs.name]
    return xs


def populate_default_cross_section_names():
    """Populates default cross-section names."""
    xss = {k: v() for k, v in get_cross_sections(sys.modules[__name__]).items()}
    for k, xs in xss.items():
        xs._name = ""
        _k = xs.name
        xs._name = k
        DEFAULT_CROSS_SECTION_NAMES[_k] = xs.name


populate_default_cross_section_names()
cross_sections = get_cross_sections(sys.modules[__name__])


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
    cross_section: CrossSectionSpec = "xs_nc",
    straight: ComponentSpec = "straight_nc",
    bend: ComponentSpec = "bend_euler_nc",
) -> ManhattanRoute:
    """Route single optical path.

    Args:
        component: component to route.
        port1: port1.
        port2: port2.
        start_straight_length: start straight length.
        end_straight_length: end straight length.
        waypoints: waypoints.
        port_type: port type.
        allow_width_mismatch: allow width mismatch.
        radius: radius.
        route_width: route width.
        cross_section: cross section.
        straight: straight component.
        bend: bend component.

    """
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
    separation: float = 3.0,
    nort_ports: bool = False,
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
    cross_section: CrossSectionSpec = "xs_nc",
    straight: ComponentSpec = "straight_nc",
    bend: ComponentSpec = "bend_euler_nc",
    taper: ComponentSpec = "taper_nc",
) -> list[ManhattanRoute]:
    """Route bundle of optical paths."""
    return gf.routing.route_bundle(
        component=component,
        ports1=ports1,
        ports2=ports2,
        separation=separation,
        sort_ports=nort_ports,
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


# Explicit straight lengths avoid the upstream electrical router's handling of
# None as an empty list in the installed gdsfactory/kfactory versions.
route_single_metal = partial(
    gf.routing.route_single_electrical,
    cross_section="metal_routing",
    start_straight_length=0.0,
    end_straight_length=0.0,
)
route_bundle_metal = partial(
    gf.routing.route_bundle_electrical,
    cross_section="metal_routing",
)


routing_strategies = dict(
    route_single_metal=route_single_metal,
    route_bundle_metal=route_bundle_metal,
    route_single=route_single,
    route_single_nc=partial(
        route_single,
        straight="straight_nc",
        bend="bend_euler_nc",
        cross_section="xs_nc",
    ),
    route_single_no=partial(
        route_single,
        straight="straight_no",
        bend="bend_euler_no",
        cross_section="xs_no",
    ),
    route_bundle=route_bundle,
    route_bundle_nc=partial(
        route_bundle,
        straight="straight_nc",
        bend="bend_euler_nc",
        taper="taper_nc",
        cross_section="xs_nc",
    ),
    route_bundle_no=partial(
        route_bundle,
        straight="straight_no",
        bend="bend_euler_no",
        taper="taper_no",
        cross_section="xs_no",
    ),
)


if __name__ == "__main__":
    from gdsfactory.technology.klayout_tech import KLayoutTechnology

    LAYER_VIEWS = LayerViews(PATH.lyp_yaml)
    # LAYER_VIEWS.to_lyp(PATH.lyp)

    t = KLayoutTechnology(
        name="Cornerstone_sin300",
        layer_map=LAYER,
        layer_views=LAYER_VIEWS,
        layer_stack=LAYER_STACK,
        connectivity=CONNECTIVITY,
    )
    t.write_tech(tech_dir=PATH.klayout)

if __name__ == "__main__":
    print(type(LAYER.NITRIDE), LAYER.NITRIDE)
