"""Technology definitions."""

import re
from collections.abc import Callable
from functools import partial, wraps
from typing import Any

import gdsfactory as gf
from gdsfactory.cross_section import (
    CrossSection,
    port_names_electrical,
    port_types_electrical,
)
from gdsfactory.technology import (
    LayerLevel,
    LayerMap,
    LayerStack,
    LayerViews,
    LogicalLayer,
)
from gdsfactory.typings import (
    ConnectivitySpec,
    CrossSectionSpec,
    Floats,
    Layer,
    LayerSpec,
    LayerSpecs,
)

from cspdk.si220.config import PATH

nm = 1e-3


class LayerMapCornerstone(LayerMap):
    """Layer map for Cornerstone technology."""

    WG: Layer = (3, 0)  # type: ignore
    WG_DF: Layer = (4, 0)  # type: ignore
    SLAB: Layer = (5, 0)  # type: ignore
    FLOORPLAN: Layer = (99, 0)  # type: ignore
    HEATER: Layer = (39, 0)  # type: ignore
    GRA: Layer = (6, 0)  # type: ignore
    GRA_EBL: Layer = (60, 0)  # type: ignore
    LBL: Layer = (100, 0)  # type: ignore
    PAD: Layer = (41, 0)  # type: ignore

    # Integration layers of the Run 50 template, named after the CORNERSTONE 50th
    # call design guideline, section 5.2 (pp. 19-20) and Table 6 (pp. 21-22).
    # Integrated laser die (DC1550HP01)
    LASER_CONTACT: Layer = (43, 2)  # type: ignore  # laser bottom contacts (Ti/Pt/Au)
    LASER_TRENCH: Layer = (47, 2)  # type: ignore  # laser trench etch
    # Table 6 labels 143/1 "Physical PD Area"; section 5.2 and the template use it
    # for the physical laser area (the laser top n-contact).
    LASER_AREA: Layer = (143, 1)  # type: ignore  # information only
    LASER_WG: Layer = (144, 1)  # type: ignore  # laser waveguide, information only
    LASER_EXCLUSION: Layer = (151, 1)  # type: ignore  # laser exclusion zone
    # Flip-chip photodiode (FCI-InGaAs-300B1), information only
    PD_AREA: Layer = (140, 1)  # type: ignore  # physical PD area
    PD_ACTIVE: Layer = (147, 1)  # type: ignore  # PD active area
    PD_EXCLUSION: Layer = (150, 1)  # type: ignore  # PD exclusion zone
    # Graphene (single-layer graphene, SLG). The names of 163/2-166/2 follow
    # Table 6, which matches the template geometry: 163/2 and 164/2 are the narrow
    # Au strips on the 1st and 2nd graphene, 165/2 and 166/2 the Au/Ti pads that
    # feed them. Section 5.2 calls them "Au/Ti Metallization", "Au/Graphene
    # Metallization", "1st SLG Contact Pad" and "2nd SLG Contact Pad".
    GRAPHENE1: Layer = (161, 2)  # type: ignore  # 1st graphene channel formation
    GRAPHENE2: Layer = (162, 2)  # type: ignore  # 2nd graphene channel formation
    GRAPHENE_CONTACT1: Layer = (163, 2)  # type: ignore  # 1st Au/graphene contacts
    GRAPHENE_CONTACT2: Layer = (164, 2)  # type: ignore  # 2nd Au/graphene contacts
    GRAPHENE_PAD1: Layer = (165, 2)  # type: ignore  # 1st Au/Ti metallization (pads)
    GRAPHENE_PAD2: Layer = (166, 2)  # type: ignore  # 2nd Au/Ti metallization (pads)
    GRAPHENE_EXCLUSION: Layer = (169, 1)  # type: ignore  # graphene exclusion zone

    # labels for gdsfactory
    LABEL_SETTINGS: Layer = (100, 0)  # type: ignore
    LABEL_INSTANCE: Layer = (101, 0)  # type: ignore
    routing_error_marker: Layer = (1000, 0)  # type: ignore


LAYER = LayerMapCornerstone

# Trace the pad metal only. The TiN filament is a resistor between two nets.
CONNECTIVITY: list[ConnectivitySpec] = [("PAD", "PAD")]


def get_layer_stack(
    thickness_wg: float = 220 * nm,
    thickness_slab: float = 100 * nm,
    thickness_grating: float = 150 * nm,
    zmin_heater: float | None = None,
    thickness_heater: float = 150 * nm,
    zmin_metal: float | None = None,
    thickness_metal: float = 220 * nm,
    *,
    thickness_clad: float = 1.0,
) -> LayerStack:
    """Approximate the Run 50 (pp. 8–9) stack above the buried oxide.

    The heater sits on the top cladding. The pad is a flat layer at the
    heater contact height, ignoring steps in the oxide away from the contact.

    Args:
        thickness_wg: waveguide thickness in um.
        thickness_slab: slab thickness in um.
        thickness_grating: DUV grating residual Si thickness in um (220nm - 70nm etch).
        zmin_heater: bottom of the TiN heater in um, by default the cladding top.
        thickness_heater: TiN thickness in um.
        zmin_metal: bottom of the pad in um, by default the heater top.
            To preserve an explicit height from v2.2.0, add thickness_metal
            (0.22 um by default) to the previous zmin_metal value.
        thickness_metal: contact pad thickness in um.
        thickness_clad: oxide thickness above the waveguide in um.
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


class Tech:
    """Technology parameters."""

    radius = 10
    radius_strip = 10
    radius_min = 5
    radius_rib = 25
    radius_ro = 25
    width = 0.45
    width_rib = 0.45
    width_cband = 0.45
    width_oband = 0.40
    width_ro = 0.45

    width_slab = 5
    width_heater = 2.5
    width_metal = 10

    gap_strip = 0.27
    gap_rib = 0.27

    length_coupler = 14.5
    length_coupler_rib = 20.0
    length_coupler_oband = 20.0

    # coupler S-bend extent: dx along the coupler, dy = port pitch
    dx_coupler = 10.0
    dy_coupler = 4.0
    dx_coupler_rib = 16.0
    dy_coupler_rib = 3.5

    # Design-rule minimums checked by the cells (cspdk._checks.check_min), in um:
    gap_min = 0.2  # waveguide gap
    grating_trench_min = 0.2  # etch width on GDS 6
    grating_gap_min = 0.25  # unetched ridge between trenches
    # Graphene layers: each value is both the minimum width and the minimum gap.
    graphene1_min = 3.0  # 161/2, 1st graphene channel
    graphene2_min = 0.4  # 162/2, 2nd graphene channel
    graphene_contact1_min = 1.5  # 163/2
    graphene_contact2_min = 0.425  # 164/2
    graphene_pad_min = 10.0  # 165/2 and 166/2
    graphene_pad_max = 200.0  # 165/2 and 166/2, maximum feature length
    design_rules = "CORNERSTONE 50th-call guideline, Table 6"


TECH = Tech()

############################
# Cross-sections functions
############################

cross_sections: dict[str, Callable[..., CrossSection]] = {}
_cross_section_default_names: dict[str, str] = {}


def xsection(func: Callable[..., CrossSection]) -> Callable[..., CrossSection]:
    """Returns decorated to register a cross section function.

    Ensures that the cross-section name matches the name of the function that generated it when created using default parameters

    ```python
        @xsection
        def strip_cband(width=TECH.width_cband, radius=TECH.radius_strip):
            return gf.cross_section.cross_section(width=width, radius=radius)
    ```
    """
    default_xs = func()
    _cross_section_default_names[default_xs.name] = func.__name__

    @wraps(func)
    def newfunc(**kwargs: Any) -> CrossSection:
        xs = func(**kwargs)
        if xs.name in _cross_section_default_names:
            xs._name = _cross_section_default_names[xs.name]
        else:
            # Keep the factory in the name (not gdsfactory's anonymous xs_<hash>) so
            # netlists, and the models reading them, still know the band and type.
            xs._name = f"{func.__name__}_{xs.hash[:8]}"
        return xs

    cross_sections[func.__name__] = newfunc
    return newfunc


@xsection
def strip_cband(
    width: float = TECH.width_cband,
    layer: LayerSpec = "WG",
    radius: float = TECH.radius,
    radius_min: float = TECH.radius_min,
) -> CrossSection:
    """Return Strip cross_section."""
    return gf.cross_section.cross_section(
        width=width,
        main_section_name="core_cband",
        layer=layer,
        radius=radius,
        radius_min=radius_min,
    )


@xsection
def rib_cband(
    width: float = TECH.width_cband,
    layer: LayerSpec = "WG",
    radius: float = TECH.radius_rib,
    radius_min: float = TECH.radius_rib,
    bbox_layers: LayerSpecs = ("SLAB",),
    bbox_offsets: Floats = (TECH.width_slab,),
    **kwargs,
) -> CrossSection:
    """Return Rib cross_section."""
    return gf.cross_section.cross_section(
        width=width,
        main_section_name="core_cband",
        layer=layer,
        radius=radius,
        radius_min=radius_min,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        **kwargs,
    )


@xsection
def strip_oband(
    width: float = TECH.width_oband,
    layer: LayerSpec = "WG",
    radius: float = TECH.radius,
    radius_min: float = TECH.radius_min,
) -> CrossSection:
    """Return the O-band strip cross-section."""
    return gf.cross_section.cross_section(
        width=width,
        main_section_name="core_oband",
        layer=layer,
        radius=radius,
        radius_min=radius_min,
    )


@xsection
def rib_oband(
    width: float = TECH.width_oband,
    layer: LayerSpec = "WG",
    radius: float = TECH.radius_rib,
    radius_min: float = TECH.radius_rib,
    bbox_layers: LayerSpecs = ("SLAB",),
    bbox_offsets: Floats = (TECH.width_slab,),
    **kwargs,
) -> CrossSection:
    """Return the O-band rib cross-section."""
    return gf.cross_section.cross_section(
        width=width,
        main_section_name="core_oband",
        layer=layer,
        radius=radius,
        radius_min=radius_min,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        **kwargs,
    )


_OPTICAL_NAME = re.compile(
    r"^(?P<kind>strip|rib)_(?P<band>cband|oband)(_[0-9a-f]{8})?$"
)


def _is_slab(layer: LayerSpec) -> bool:
    if isinstance(layer, str):
        return layer == "SLAB"
    return tuple(layer) == (LAYER.SLAB.layer, LAYER.SLAB.datatype)


def _band_and_kind(cross_section: CrossSectionSpec) -> tuple[str, str]:
    """Return ``(band, kind)`` of an optical cross-section spec, e.g. ``("oband", "rib")``.

    Names from the si220 factories carry both, including customised ones such as
    ``strip_oband_325c89a2``. Other cross-section objects (e.g. copies, which gdsfactory
    names ``xs_<hash>``) are read from their data: the band from the ``core_<band>``
    main-section name and rib from a SLAB layer. Anything else is C-band strip.
    """
    if isinstance(cross_section, str):
        name = cross_section
    else:
        name = getattr(cross_section, "name", None) or getattr(
            cross_section, "__name__", ""
        )
    if match := _OPTICAL_NAME.match(name):
        return match["band"], match["kind"]
    if isinstance(cross_section, str):
        return "cband", "strip"

    xs = gf.get_cross_section(cross_section)
    band = "oband" if xs.sections[0].name == "core_oband" else "cband"
    slab_layers = [*(xs.bbox_layers or ()), *(s.layer for s in xs.sections[1:])]
    kind = "rib" if any(_is_slab(layer) for layer in slab_layers) else "strip"
    return band, kind


def get_band(cross_section: CrossSectionSpec) -> str:
    """Return the optical band, ``"cband"`` or ``"oband"``, of a cross-section spec."""
    return _band_and_kind(cross_section)[0]


def is_rib(cross_section: CrossSectionSpec) -> bool:
    """Return whether a cross-section spec selects rib geometry."""
    return _band_and_kind(cross_section)[1] == "rib"


@xsection
def strip_heater_metal(
    width: float = TECH.width,
    layer: LayerSpec = "WG",
    heater_width: float = TECH.width_heater,
    layer_heater: LayerSpec = "HEATER",
) -> CrossSection:
    """Returns strip cross_section with top heater metal."""
    return gf.cross_section.strip_heater_metal(
        width=width,
        layer=layer,
        heater_width=heater_width,
        layer_heater=layer_heater,
    )


@xsection
def metal_routing(
    width: float = 10,
    layer: LayerSpec = "PAD",
    radius: float | None = None,
) -> CrossSection:
    """Return Metal Strip cross_section."""
    return gf.cross_section.metal1(
        width=width,
        layer=layer,
        radius=radius,
        port_names=port_names_electrical,
        port_types=port_types_electrical,
    )


@xsection
def heater_metal(width=TECH.width_heater) -> CrossSection:
    """Heater cross-section."""
    return gf.cross_section.heater_metal(width=width, layer=LAYER.HEATER)


############################
# Routing functions
############################

route_single = partial(gf.routing.route_single, cross_section="strip_cband")
route_bundle = partial(
    gf.routing.route_bundle, cross_section="strip_cband", sbend="bend_s"
)


route_bundle_rib = partial(
    route_bundle,
    cross_section="rib_cband",
)
route_bundle_metal = partial(
    route_bundle,
    straight="straight_metal",
    bend="bend_metal",
    taper=None,
    cross_section="metal_routing",
    port_type="electrical",
)
route_bundle_metal_corner = partial(
    route_bundle,
    straight="straight_metal",
    bend="wire_corner",
    taper=None,
    cross_section="metal_routing",
    port_type="electrical",
)

route_bundle_sbend = partial(
    gf.routing.route_bundle_sbend,
    cross_section="strip_cband",
    bend_s=gf.components.bend_s,
)

route_bundle_sbend_metal = partial(
    gf.routing.route_bundle_sbend,
    cross_section="metal_routing",
    bend_s=gf.components.bend_s,
    port_name="e1",
)


routing_strategies = dict(
    route_bundle=route_bundle,
    route_bundle_rib=route_bundle_rib,
    route_bundle_metal=route_bundle_metal,
    route_bundle_metal_corner=route_bundle_metal_corner,
    route_bundle_sbend=route_bundle_sbend,
    route_bundle_sbend_metal=route_bundle_sbend_metal,
)

# A* routing is optional: doroutes is not a cspdk dependency, so the A*
# strategies only exist where the user has installed it. Cells are passed as
# callables because doroutes resolves names through kfactory's global factory
# registry, which holds whichever flavour registered a cell name last.
try:
    from doroutes import add_bundle_astar
except ImportError:
    gf.logger.info(
        "cspdk.si220: doroutes is not installed, so the route_astar and "
        "route_astar_metal routing strategies are unavailable"
    )
else:
    routing_strategies.update(
        route_astar=partial(
            add_bundle_astar,
            layers=["WG"],
            bend=partial(gf.get_component, "bend_euler"),
            straight=partial(gf.get_component, "straight"),
            grid_unit=500,
            spacing=3,
        ),
        route_astar_metal=partial(
            add_bundle_astar,
            layers=["PAD"],
            bend=partial(gf.get_component, "wire_corner"),
            straight=partial(gf.get_component, "straight_metal"),
            grid_unit=500,
            spacing=15,
        ),
    )

if __name__ == "__main__":
    from gdsfactory.technology.klayout_tech import KLayoutTechnology

    LAYER_VIEWS = LayerViews(PATH.lyp_yaml)
    # LAYER_VIEWS.to_lyp(PATH.lyp)

    t = KLayoutTechnology(
        name="Cornerstone_si220",
        layer_map=LAYER,
        layer_views=LAYER_VIEWS,
        layer_stack=LAYER_STACK,
        connectivity=CONNECTIVITY,
    )
    t.write_tech(tech_dir=PATH.klayout)
    # print(DEFAULT_CROSS_SECTION_NAMES)
    # print(strip_cband() is strip_cband())
    # print(strip_cband().name, strip_cband().name)
    # c = gf.c.bend_euler(cross_section="metal_routing")
    # c.pprint_ports()
