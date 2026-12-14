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

from cspdk._checks import NITRIDE_LONG_WIDTH, check_min
from cspdk._layers import SiN200Layers as LayerMapCornerstone
from cspdk._layers import register_layers
from cspdk.sin200.config import PATH

nm = 1e-3


LAYER = LayerMapCornerstone
register_layers(LAYER)

# Trace the pad metal only. The TiN filament is a resistor between two nets.
CONNECTIVITY: list[ConnectivitySpec] = [("PAD", "PAD")]


def get_layer_stack(
    thickness_nitride: float = 200 * nm,
    thickness_cladding: float | None = None,
    thickness_heater: float = 150 * nm,
    thickness_metal: float = 220 * nm,
    zmin_heater: float | None = None,
    zmin_metal: float | None = None,
    *,
    thickness_clad: float | None = None,
) -> LayerStack:
    """Returns LayerStack.

    Per the SiN200-Visible MPW #4 design guidelines (section 5): 200 nm LPCVD SiN
    on a 2 um thermal BOX, fully etched to the BOX, under a 2 um SiO2 top
    cladding. Heater filaments (GDS 39) and heater contact pads (GDS 41) are
    both lifted off on top of the cladding, so they start at the same height.

    GDS 203 is light field (drawn SiN remains) and GDS 204 is dark field (drawn
    shapes are etched through the SiN, e.g. grating trenches), so the nitride
    level is NITRIDE minus NITRIDE_ETCH.

    The TiN and Al thicknesses use the nominal SiN200 process overview values.

    Args:
        thickness_nitride: nitride core thickness in um.
        thickness_cladding: Legacy positional or keyword spelling of thickness_clad.
        thickness_heater: heater filament (GDS 39) thickness in um.
        thickness_metal: heater contact pad (GDS 41) thickness in um.
        zmin_heater: bottom of the heater filaments in um; defaults to the top
            of the cladding (thickness_nitride + thickness_clad).
        zmin_metal: bottom of the contact pads in um; defaults to zmin_heater.
        thickness_clad: Oxide thickness above the nitride in µm. Defaults to 2.
    """
    if thickness_clad is not None and thickness_cladding is not None:
        raise ValueError("Specify only one of thickness_clad and thickness_cladding.")
    if thickness_clad is None:
        thickness_clad = 2.0 if thickness_cladding is None else thickness_cladding
    if zmin_heater is None:
        zmin_heater = thickness_nitride + thickness_clad
    if zmin_metal is None:
        zmin_metal = zmin_heater
    return LayerStack(
        layers=dict(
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

    radius_n780 = 60
    radius_n638 = 40
    radius_n520 = 30
    width_n780 = 0.50
    width_n638 = 0.36
    width_n520 = 0.27

    # Waveguide and grating mask limits in um.
    width_min = 0.2
    gap_min = 0.2
    grating_trench_min = 0.2
    grating_gap_min = 0.2
    grating_long_limits = (0.25, 0.35)  # width and gap above 20 um
    heater_width_min = 0.6  # GDS 39 minimum feature size
    pad_gap_min = 5.0  # GDS 39 and GDS 41 minimum gap
    design_rules = "CORNERSTONE visible SiN MPW-4 guideline, Table 3"


TECH = Tech()

# Visible MPW #4 template cells SiN200_<band>_TE_strip_GC. At 780 nm
# 22 degrees is the measured optimum (24 in simulation). At 638 nm the
# PDF gives the unetched fraction 0.47, the trench is 0.266 of 0.504 um.
_RECTANGULAR = {
    "xs_n780": dict(
        period=0.668,
        fill_factor=0.5,
        width_slab=6.0,
        width_grating=7.0,
        length_start=3.594,
        length_end=10.0,
        wavelength=0.78,
        fiber_angle=22.0,
    ),
    "xs_n638": dict(
        period=0.504,
        fill_factor=0.5278,
        width_slab=5.5,
        width_grating=6.5,
        length_start=3.538,
        length_end=10.0,
        wavelength=0.638,
        fiber_angle=18.0,
    ),
    "xs_n520": dict(
        period=0.417,
        fill_factor=0.5012,
        width_slab=5.0,
        width_grating=6.0,
        length_start=5.035,
        length_end=5.0,
        wavelength=0.52,
        fiber_angle=17.0,
    ),
}

_ELLIPTICAL = {
    name: dict(
        grating_line_width=width,
        neff=neff,
        wavelength=_RECTANGULAR[name]["wavelength"],
        fiber_angle=_RECTANGULAR[name]["fiber_angle"],
    )
    for name, width, neff in (
        ("xs_n780", 0.334, 1.7082),
        ("xs_n638", 0.238, 1.7118),
        ("xs_n520", 0.208, 1.6689),
    )
}


############################
# Cross-sections functions
############################

# will be filled after all cross sections are defined:
DEFAULT_CROSS_SECTION_NAMES: dict[str, str] = {}


def xs_n780(
    width=Tech.width_n780, radius=Tech.radius_n780, **kwargs
) -> gf.CrossSection:
    """Returns nitride 780nm cross-section."""
    check_min("width", width, TECH.width_min, TECH.design_rules)
    kwargs["layer"] = kwargs.get("layer", LAYER.NITRIDE)
    kwargs["radius_min"] = kwargs.get("radius_min", radius)
    kwargs.setdefault("main_section_name", "xs_n780")
    xs = gf.cross_section.strip(width=width, radius=radius, **kwargs)
    if xs.name in DEFAULT_CROSS_SECTION_NAMES:
        xs._name = DEFAULT_CROSS_SECTION_NAMES[xs.name]
    return xs


def xs_n638(
    width=Tech.width_n638, radius=Tech.radius_n638, **kwargs
) -> gf.CrossSection:
    """Returns nitride 638nm cross-section."""
    check_min("width", width, TECH.width_min, TECH.design_rules)
    kwargs["layer"] = kwargs.get("layer", LAYER.NITRIDE)
    kwargs["radius_min"] = kwargs.get("radius_min", radius)
    kwargs.setdefault("main_section_name", "xs_n638")
    xs = gf.cross_section.strip(width=width, radius=radius, **kwargs)
    if xs.name in DEFAULT_CROSS_SECTION_NAMES:
        xs._name = DEFAULT_CROSS_SECTION_NAMES[xs.name]
    return xs


def xs_n520(
    width=Tech.width_n520, radius=Tech.radius_n520, **kwargs
) -> gf.CrossSection:
    """Returns nitride 520nm cross-section."""
    check_min("width", width, TECH.width_min, TECH.design_rules)
    kwargs["layer"] = kwargs.get("layer", LAYER.NITRIDE)
    kwargs["radius_min"] = kwargs.get("radius_min", radius)
    kwargs.setdefault("main_section_name", "xs_n520")
    xs = gf.cross_section.strip(width=width, radius=radius, **kwargs)
    if xs.name in DEFAULT_CROSS_SECTION_NAMES:
        xs._name = DEFAULT_CROSS_SECTION_NAMES[xs.name]
    return xs


def xs_n520_350(width=NITRIDE_LONG_WIDTH, **kwargs) -> gf.CrossSection:
    """350 nm guide used by the 520 nm long-route tapers."""
    return xs_n520(width=width, **kwargs)


def xs_n520_360(width=0.36, **kwargs) -> gf.CrossSection:
    """360 nm guide used for the visible cutback and splitter tree."""
    return xs_n520(width=width, **kwargs)


def metal_routing(width=10.0, **kwargs) -> gf.CrossSection:
    """Returns metal routing cross-section."""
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


def heater_metal_sin200(width=2.0, **kwargs) -> gf.CrossSection:
    """Returns heater filament (GDS 39) cross-section.

    The 2 um default is the filament width of the foundry Heater.gds and the
    width recommended in the design guidelines (section 6.2).
    """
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


@gf.cell
def _tapered_straight(
    length: float, width: float, cross_section: CrossSectionSpec
) -> gf.Component:
    """Keep the port pitch and widths while widening the long run on layer 203."""
    c = gf.Component()
    # Keep a full-width middle even just above 20 µm. The path extruder
    # discards segments of one database unit or less.
    transition = min(10.0, gf.snap.snap_to_grid(length / 3))
    taper = gf.get_component(
        "taper",
        length=transition,
        width1=width,
        width2=NITRIDE_LONG_WIDTH,
        cross_section=cross_section,
    )
    middle = c << gf.get_component(
        "straight",
        length=gf.snap.snap_to_grid(length - 2 * transition),
        width=NITRIDE_LONG_WIDTH,
        cross_section=cross_section,
    )
    middle.dmovex(transition)
    for name in ("o1", "o2"):
        end = c << taper
        end.connect("o2", middle.ports[name])
        c.add_port(name, port=end.ports["o1"])
    c.info["length"] = length
    c.info["width"] = width
    return c


def _route_straight(
    length: float, cross_section: CrossSectionSpec, width: float | None = None
) -> gf.Component:
    """Select the taper pair per straight, leaving short runs and bends unchanged."""
    if width is None:
        width = gf.get_cross_section(cross_section).width
    if gf.snap.snap_to_grid(length) > 20 and width < NITRIDE_LONG_WIDTH:
        return _tapered_straight(length, width, cross_section)
    return gf.get_component(
        "straight", length=length, width=width, cross_section=cross_section
    )


def _use_n520_tapers(straight: ComponentSpec, cross_section: CrossSectionSpec) -> bool:
    """Cover the generic and 520 nm strategies without replacing custom factories."""
    return (
        straight in ("straight", "straight_n780", "straight_n520")
        and gf.get_cross_section(cross_section).sections[0].name == "xs_n520"
    )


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
    cross_section: CrossSectionSpec = "xs_n780",
    straight: ComponentSpec = "straight_n780",
    bend: ComponentSpec = "bend_euler_n780",
) -> ManhattanRoute:
    """Route single optical path."""
    if _use_n520_tapers(straight, cross_section):
        # route_single passes the width to the bend but omits it on straights.
        straight = partial(_route_straight, width=route_width)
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
    cross_section: CrossSectionSpec = "xs_n780",
    straight: ComponentSpec = "straight_n780",
    bend: ComponentSpec = "bend_euler_n780",
    taper: ComponentSpec | None = "taper_n780",
) -> list[ManhattanRoute]:
    """Route bundle of optical paths."""
    if _use_n520_tapers(straight, cross_section):
        straight = _route_straight
        # The straight handles widening. A second, fixed-width taper would
        # conflict with custom route widths and duplicate the transitions.
        if taper in ("taper_n780", "taper_n520"):
            taper = None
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


# Electrical routing on the contact-pad metal (GDS 41). Explicit straight
# lengths avoid the upstream electrical router's handling of None as an empty
# list in the installed gdsfactory/kfactory versions.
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
    route_single_n780=partial(
        route_single,
        straight="straight_n780",
        bend="bend_euler_n780",
        cross_section="xs_n780",
    ),
    route_single_n638=partial(
        route_single,
        straight="straight_n638",
        bend="bend_euler_n638",
        cross_section="xs_n638",
    ),
    route_single_n520=partial(
        route_single,
        straight="straight_n520",
        bend="bend_euler_n520",
        cross_section="xs_n520",
    ),
    route_bundle=route_bundle,
    route_bundle_n780=partial(
        route_bundle,
        straight="straight_n780",
        bend="bend_euler_n780",
        taper="taper_n780",
        cross_section="xs_n780",
    ),
    route_bundle_n638=partial(
        route_bundle,
        straight="straight_n638",
        bend="bend_euler_n638",
        taper="taper_n638",
        cross_section="xs_n638",
    ),
    route_bundle_n520=partial(
        route_bundle,
        straight="straight_n520",
        bend="bend_euler_n520",
        taper="taper_n520",
        cross_section="xs_n520",
    ),
)


if __name__ == "__main__":
    from gdsfactory.technology.klayout_tech import KLayoutTechnology

    LAYER_VIEWS = LayerViews(PATH.lyp_yaml)

    t = KLayoutTechnology(
        name="Cornerstone_sin200",
        layer_map=LAYER,
        layer_views=LAYER_VIEWS,
        layer_stack=LAYER_STACK,
        connectivity=CONNECTIVITY,
    )
    t.write_tech(tech_dir=PATH.klayout)
