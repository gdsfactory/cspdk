"""This module contains the building blocks for the SiN200 technology."""

from functools import partial
from typing import Any

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.typings import (
    ComponentSpec,
    CrossSectionSpec,
    Ints,
    LayerSpec,
    Size,
)

from cspdk._cells import (
    _band_grating_coupler,
    _checked_mmi,
    _coupler,
    _grating_coupler_elliptical,
    _grating_coupler_rectangular,
    _heater,
    _resolve_profile_defaults,
    _resolve_taper_port,
    _taper,
)
from cspdk._checks import NITRIDE_LONG_WIDTH, check_min, check_nitride_run, check_radius
from cspdk._schematic import (
    coupler_straight_schematic,
    mzi_schematic,
    pad_schematic,
)
from cspdk.sin200._schematic import (
    bend_euler_schematic,
    bend_s_schematic,
    coupler_schematic,
    grating_coupler_elliptical_schematic,
    grating_coupler_rectangular_schematic,
    mmi1x2_schematic,
    mmi2x2_schematic,
    straight_schematic,
    taper_schematic,
    wire_corner_schematic,
)
from cspdk.sin200.tech import _ELLIPTICAL, _RECTANGULAR, LAYER, TECH

################
# Straights
################


@gf.cell(tags=["cells"], schematic_function=straight_schematic)
def straight(
    length: float = 10.0,
    cross_section: CrossSectionSpec = "xs_n780",
    width: float | None = None,
    **kwargs: Any,
) -> Component:
    """A straight waveguide.

    Args:
        length: the length of the waveguide.
        cross_section: a cross section or its name or a function generating a cross section.
        width: optional core width in µm.
        kwargs: additional arguments to pass to the straight function.
    """
    guide = gf.c.straight(
        length=length, cross_section=cross_section, width=width, **kwargs
    )
    check_nitride_run(length, guide.info["width"], TECH.design_rules)
    return guide


straight_n780 = partial(straight, cross_section="xs_n780")
straight_n638 = partial(straight, cross_section="xs_n638")
straight_n520 = partial(straight, cross_section="xs_n520")

################
# Bends
################


@gf.cell(tags=["cells"], schematic_function=wire_corner_schematic)
def wire_corner(
    cross_section: CrossSectionSpec = "metal_routing", **kwargs: Any
) -> gf.Component:
    """A wire corner.

    A wire corner is a bend for electrical routes.

    Args:
        cross_section: "metal_routing".
        **kwargs: additional arguments.
    """
    return gf.components.wire_corner(cross_section=cross_section, **kwargs)


@gf.cell(tags=["cells"], schematic_function=bend_s_schematic)
def bend_s(
    size: tuple[float, float] = (15.0, 1.8),
    cross_section: CrossSectionSpec = "xs_n780",
    allow_min_radius_violation: bool = True,
    width: float | None = None,
) -> Component:
    """An S-bend.

    Args:
        size: the width and height of the s-bend
        cross_section: a cross section or its name or a function generating a cross section.
        allow_min_radius_violation: if True, allows the s-bend to have a smaller radius than the minimum radius.
        width: waveguide width; defaults to the cross-section width.
    """
    return gf.components.bend_s(
        size=size,
        cross_section=cross_section,
        allow_min_radius_violation=allow_min_radius_violation,
        width=width,
    )


@gf.cell(tags=["cells"], schematic_function=bend_euler_schematic)
def bend_euler(
    radius: float | None = None,
    angle: float = 90.0,
    p: float = 0.5,
    width: float | None = None,
    cross_section: CrossSectionSpec = "xs_n780",
) -> Component:
    """An euler bend.

    Args:
        radius: the effective radius of the bend
        angle: the angle of the bend (usually 90 degrees)
        p: the fraction of the bend that's represented by a polar bend
        width: the width of the waveguide forming the bend
        cross_section: a cross section or its name or a function generating a cross section.
    """
    check_radius(radius)
    return gf.components.bend_euler(
        radius=radius,
        angle=angle,
        p=p,
        with_arc_floorplan=True,
        npoints=None,
        layer=None,
        width=width,
        cross_section=cross_section,
        allow_min_radius_violation=False,
    )


bend_euler_n780 = partial(bend_euler, cross_section="xs_n780")
bend_euler_n638 = partial(bend_euler, cross_section="xs_n638")
bend_euler_n520 = partial(bend_euler, cross_section="xs_n520")

################
# Transitions
################


@_resolve_taper_port
@gf.cell(tags=["cells"], schematic_function=taper_schematic)
def taper(
    length: float = 10.0,
    width1: float | None = None,
    width2: float | None = None,
    port: gf.Port | None = None,
    cross_section: CrossSectionSpec = "xs_n780",
) -> Component:
    """Linear taper between two waveguide widths.

    Args:
        length: taper length in µm.
        width1: input width in µm, defaulting to the cross-section width.
        width2: output width in µm, defaulting to the input width.
        port: use this port's width instead of width1.
        cross_section: waveguide cross-section.
    """
    return _taper(length, width1, width2, cross_section)


taper_n780 = partial(taper, cross_section="xs_n780")
taper_n638 = partial(taper, cross_section="xs_n638")
taper_n520 = partial(taper, cross_section="xs_n520")


################
# MMIs
################


@gf.cell(tags=["cells"], schematic_function=mmi1x2_schematic)
def mmi1x2(
    width: float | None = None,
    width_mmi: float = 4.3,
    width_taper: float = 1.8,
    length_taper: float = 40.0,
    length_mmi: float = 21.6,
    gap_mmi: float = 0.35,
    cross_section: CrossSectionSpec = "xs_n780",
) -> Component:
    """An mmi1x2.

    An mmi1x2 is a splitter that splits a single input to two outputs

    Args:
        width: the width of the waveguides connecting at the mmi ports
        width_taper: the width at the base of the mmi body
        length_taper: the length of the tapers going towards the mmi body
        length_mmi: the length of the mmi body
        width_mmi: the width of the mmi body
        gap_mmi: the gap between the tapers at the mmi body
        cross_section: a cross section or its name or a function generating a cross section.
    """
    return _checked_mmi(
        gf.c.mmi1x2,
        width_min=TECH.width_min,
        gap_min=TECH.gap_min,
        design_rules=TECH.design_rules,
        width=width,
        width_taper=width_taper,
        length_taper=length_taper,
        length_mmi=length_mmi,
        width_mmi=width_mmi,
        gap_mmi=gap_mmi,
        taper=taper,
        straight=straight,
        cross_section=cross_section,
    )


# dimensions from the Visible MPW #4 GDS template (tests/fixtures/foundry/sin200)
mmi1x2_n780 = partial(mmi1x2, cross_section="xs_n780")
mmi1x2_n638 = partial(
    mmi1x2,
    length_mmi=18.4,
    width_mmi=3.5,
    width_taper=1.4,
    gap_mmi=0.35,
    cross_section="xs_n638",
)
mmi1x2_n520 = partial(
    mmi1x2,
    length_mmi=21.6,
    width_mmi=3.4,
    width_taper=1.3,
    gap_mmi=0.4,
    cross_section="xs_n520",
)


@gf.cell(tags=["cells"], schematic_function=mmi2x2_schematic)
def mmi2x2(
    width: float | None = None,
    width_taper: float = 1.8,
    length_taper: float = 40.0,
    length_mmi: float = 88.0,
    width_mmi: float = 4.3,
    gap_mmi: float = 0.35,
    cross_section: CrossSectionSpec = "xs_n780",
) -> Component:
    """An mmi2x2.

    An mmi2x2 is a 2x2 splitter

    Args:
        width: the width of the waveguides connecting at the mmi ports
        width_taper: the width at the base of the mmi body
        length_taper: the length of the tapers going towards the mmi body
        length_mmi: the length of the mmi body
        width_mmi: the width of the mmi body
        gap_mmi: the gap between the tapers at the mmi body
        cross_section: a cross section or its name or a function generating a cross section.
    """
    return _checked_mmi(
        gf.c.mmi2x2,
        width_min=TECH.width_min,
        gap_min=TECH.gap_min,
        design_rules=TECH.design_rules,
        width=width,
        width_taper=width_taper,
        length_taper=length_taper,
        length_mmi=length_mmi,
        width_mmi=width_mmi,
        gap_mmi=gap_mmi,
        taper=taper,
        straight=straight,
        cross_section=cross_section,
    )


# dimensions from the Visible MPW #4 GDS template (tests/fixtures/foundry/sin200)
mmi2x2_n780 = partial(mmi2x2, cross_section="xs_n780")
mmi2x2_n638 = partial(
    mmi2x2,
    length_mmi=73.2,
    width_mmi=3.5,
    width_taper=1.4,
    gap_mmi=0.35,
    cross_section="xs_n638",
)
mmi2x2_n520 = partial(
    mmi2x2,
    length_mmi=84.8,
    width_mmi=3.4,
    width_taper=1.3,
    gap_mmi=0.4,
    cross_section="xs_n520",
)


##############################
# Evanescent couplers
##############################


@gf.cell(tags=["cells"], schematic_function=coupler_straight_schematic)
def coupler_straight(
    length: float = 20.0,
    gap: float = 0.236,
    cross_section: CrossSectionSpec = "xs_n780",
) -> Component:
    """The straight part of a coupler.

    Args:
        length: the length of the straight part of the coupler
        gap: the gap between the waveguides forming the straight part of the coupler
        cross_section: a cross section or its name or a function generating a cross section.
    """
    check_nitride_run(
        length,
        gf.get_cross_section(cross_section).width,
        TECH.design_rules,
        gap=gap,
    )
    check_min("gap", gap, TECH.gap_min, TECH.design_rules)
    return gf.c.coupler_straight(
        length=length,
        gap=gap,
        cross_section=cross_section,
    )


@gf.cell(tags=["cells"], schematic_function=coupler_schematic)
def coupler(
    gap: float = 0.236,
    length: float = 20.0,
    dy: float = 4.0,
    dx: float = 25.0,
    cross_section: CrossSectionSpec = "xs_n780",
) -> Component:
    """A symmetric directional coupler.

    Args:
        gap: the gap between the waveguides forming the straight part of the coupler
        length: the length of the coupler
        dy: port pitch at the outer ends in um
        dx: the length of the s-bend
        cross_section: a cross section or its name or a function generating a cross section.
    """
    check_nitride_run(
        length,
        gf.get_cross_section(cross_section).width,
        TECH.design_rules,
        gap=gap,
    )
    return _coupler(
        gap_min=TECH.gap_min,
        design_rules=TECH.design_rules,
        gap=gap,
        length=length,
        dy=dy,
        dx=dx,
        cross_section=cross_section,
    )


coupler_n780 = partial(coupler, cross_section="xs_n780")
coupler_n638 = partial(coupler, cross_section="xs_n638")
coupler_n520 = partial(coupler, cross_section="xs_n520")


##############################
# grating couplers Rectangular
##############################


_GRATING_PRESETS = {
    "xs_n520": "grating_coupler_rectangular_n520",
    "xs_n638": "grating_coupler_rectangular_n638",
    "xs_n780": "grating_coupler_rectangular_n780",
}


@_resolve_profile_defaults(_RECTANGULAR)
@gf.cell(tags=["cells"], schematic_function=grating_coupler_rectangular_schematic)
def grating_coupler_rectangular(
    period: float | None = None,
    n_periods: int = 30,
    fill_factor: float | None = None,
    length_taper: float = 200.0,
    width_slab: float | None = None,
    width_grating: float | None = None,
    length_start: float | None = None,
    length_end: float | None = None,
    wavelength: float | None = None,
    fiber_angle: float | None = None,
    cross_section: CrossSectionSpec = "xs_n780",
) -> Component:
    """A visible grating coupler with straight, parallel trenches on GDS 204.

    The input cross-section selects the Visible MPW #4 template for 780,
    638 or 520 nm. Explicit dimensions override individual template values.
    The slab extends ``length_end`` beyond the last trench as the pitch or
    trench count changes. The fibre port o2 stays centred over the trenches.

    Args:
        period: grating pitch in um.
        n_periods: number of etched trenches.
        fill_factor: etched trench width as a fraction of the period.
        length_taper: length of the taper from the waveguide to the slab.
        width_slab: width of the NITRIDE slab under the grating.
        width_grating: height (y extent) of the etched trenches.
        length_start: distance from the end of the taper to the first trench.
        length_end: slab length after the last trench.
        wavelength: centre wavelength in um.
        fiber_angle: fibre angle from vertical in degrees (foundry value).
        cross_section: waveguide cross-section at o1.
    """
    c = _grating_coupler_rectangular(
        period=period,
        n_periods=n_periods,
        fill_factor=fill_factor,
        length_taper=length_taper,
        width_grating=width_slab,
        teeth_overhang=(width_grating - width_slab) / 2,
        fiber_width=width_grating,
        grating_offset=length_start,
        length_end=length_end,
        wavelength=wavelength,
        fiber_angle=fiber_angle,
        cross_section=cross_section,
        layer_grating=LAYER.NITRIDE_ETCH,
        trench_min=TECH.grating_trench_min,
        long_limits=TECH.grating_long_limits,
        gap_min=TECH.grating_gap_min,
        design_rules=TECH.design_rules,
    )
    c.info["period"] = period
    return c


grating_coupler_rectangular_n780 = partial(
    grating_coupler_rectangular, cross_section="xs_n780"
)
grating_coupler_rectangular_n638 = partial(
    grating_coupler_rectangular,
    cross_section="xs_n638",
    period=_RECTANGULAR["xs_n638"]["period"],
    fill_factor=_RECTANGULAR["xs_n638"]["fill_factor"],
    width_slab=_RECTANGULAR["xs_n638"]["width_slab"],
    width_grating=_RECTANGULAR["xs_n638"]["width_grating"],
    length_start=_RECTANGULAR["xs_n638"]["length_start"],
    length_end=_RECTANGULAR["xs_n638"]["length_end"],
    wavelength=_RECTANGULAR["xs_n638"]["wavelength"],
    fiber_angle=_RECTANGULAR["xs_n638"]["fiber_angle"],
)
grating_coupler_rectangular_n520 = partial(
    grating_coupler_rectangular,
    cross_section="xs_n520",
    period=_RECTANGULAR["xs_n520"]["period"],
    fill_factor=_RECTANGULAR["xs_n520"]["fill_factor"],
    width_slab=_RECTANGULAR["xs_n520"]["width_slab"],
    width_grating=_RECTANGULAR["xs_n520"]["width_grating"],
    length_start=_RECTANGULAR["xs_n520"]["length_start"],
    length_end=_RECTANGULAR["xs_n520"]["length_end"],
    wavelength=_RECTANGULAR["xs_n520"]["wavelength"],
    fiber_angle=_RECTANGULAR["xs_n520"]["fiber_angle"],
)


##############################
# grating couplers elliptical
##############################


@_resolve_profile_defaults(_ELLIPTICAL)
@gf.cell(tags=["cells"], schematic_function=grating_coupler_elliptical_schematic)
def grating_coupler_elliptical(
    wavelength: float | None = None,
    grating_line_width: float | None = None,
    neff: float | None = None,
    fiber_angle: float | None = None,
    cross_section: CrossSectionSpec = "xs_n780",
) -> Component:
    """A focusing grating coupler with elliptical trenches (not a foundry cell).

    gdsfactory sets the pitch to ``wavelength / (neff - 1.443 sin(fiber_angle))``.
    The per-band ``neff`` defaults are chosen so that this pitch equals the
    foundry rectangular grating pitch (0.668/0.504/0.417 um) at the foundry
    fibre angle, and ``grating_line_width`` keeps the foundry unetched tooth
    width, so the elliptical and rectangular gratings share one design point.

    The fibre port marks the central trench on the optical axis.

    Args:
        wavelength: the center wavelength for which the grating is designed
        grating_line_width: width of the unetched SiN line in um. Leave more
            than one layout grid unit per period for the etched trench.
        neff: grating effective index used by the gdsfactory ellipse equation
        fiber_angle: fibre angle in degrees
        cross_section: a cross section or its name or a function generating a cross section.
    """
    return _grating_coupler_elliptical(
        trench_min=TECH.grating_trench_min,
        gap_min=TECH.grating_gap_min,
        design_rules=TECH.design_rules,
        wavelength=wavelength,
        grating_line_width=grating_line_width,
        fiber_angle=fiber_angle,
        neff=neff,
        layer_trench=LAYER.NITRIDE_ETCH,
        cross_section=cross_section,
    )


grating_coupler_elliptical_n780 = partial(
    grating_coupler_elliptical, cross_section="xs_n780"
)
grating_coupler_elliptical_n638 = partial(
    grating_coupler_elliptical,
    cross_section="xs_n638",
    wavelength=_ELLIPTICAL["xs_n638"]["wavelength"],
    grating_line_width=_ELLIPTICAL["xs_n638"]["grating_line_width"],
    neff=_ELLIPTICAL["xs_n638"]["neff"],
    fiber_angle=_ELLIPTICAL["xs_n638"]["fiber_angle"],
)
grating_coupler_elliptical_n520 = partial(
    grating_coupler_elliptical,
    cross_section="xs_n520",
    wavelength=_ELLIPTICAL["xs_n520"]["wavelength"],
    grating_line_width=_ELLIPTICAL["xs_n520"]["grating_line_width"],
    neff=_ELLIPTICAL["xs_n520"]["neff"],
    fiber_angle=_ELLIPTICAL["xs_n520"]["fiber_angle"],
)


################
# MZI
################

# TODO: (needs gdsfactory fix) currently function arguments need to be
# supplied as ComponentSpec strings, because when supplied as function they get
# serialized weirdly in the netlist


@gf.cell(tags=["cells"], schematic_function=mzi_schematic)
def mzi(
    delta_length: float = 10.0,
    bend: ComponentSpec = "bend_euler_n780",
    straight: ComponentSpec = "straight_n780",
    splitter: ComponentSpec = "mmi1x2_n780",
    combiner: ComponentSpec = "mmi2x2_n780",
    cross_section: CrossSectionSpec = "xs_n780",
) -> Component:
    """Route a 1×2 splitter into a 2×2 combiner.

    Args:
        delta_length: Extra length in µm on the lower arm, negative for the upper.
        bend: 90° bend for the arms.
        straight: Straight waveguide for the arms.
        splitter: Input splitter with outputs o2 and o3.
        combiner: Output coupler connected to the arms at o3 and o4.
        cross_section: Waveguide cross section for both arms.
    """
    return gf.c.mzi1x2_2x2(
        delta_length=delta_length,
        length_y=2.0,
        bend=bend,
        straight=straight,
        splitter=splitter,
        combiner=combiner,
        cross_section=cross_section,
    )


mzi_n780 = partial(
    mzi,
    straight="straight_n780",
    bend="bend_euler_n780",
    splitter="mmi1x2_n780",
    combiner="mmi2x2_n780",
    cross_section="xs_n780",
)

mzi_n638 = partial(
    mzi,
    straight="straight_n638",
    bend="bend_euler_n638",
    splitter="mmi1x2_n638",
    combiner="mmi2x2_n638",
    cross_section="xs_n638",
)

mzi_n520 = partial(
    mzi,
    straight="straight_n520",
    bend="bend_euler_n520",
    splitter="mmi1x2_n520",
    combiner="mmi2x2_n520",
    cross_section="xs_n520",
)


################
# Packaging
################


@gf.cell(tags=["cells"], schematic_function=pad_schematic)
def pad(size: Size = (100.0, 100.0)) -> Component:
    """A rectangular bond pad with four edge ports and a central probe pin.

    Args:
        size: Pad width and height in µm.
    """
    return gf.c.pad(layer=LAYER.PAD, size=size)


@gf.cell(tags=["cells"])
def heater(
    length: float = 200.0,
    width: float = 2.0,
    lead_height: float = 50.0,
    lead_width: float = 50.0,
    taper_height: float = 30.0,
    pad_size: float = 100.0,
    pad_offset: float = 40.0,
) -> Component:
    """The foundry heater; defaults reproduce Heater.gds (Visible MPW #4 template).

    A ``width`` x ``length`` filament (GDS 39) along x, centred on y = 0, with a
    lead at each end widening to ``lead_width`` and a contact pad (GDS 41) of
    side ``pad_size`` above each lead. The defaults are the 2 um x 200 um
    filament and 100 um pads at x = -10..90 and 110..210 um. Electrical ports
    ``e1`` (left) and ``e2`` (right) sit on the top edge of each pad.

    Args:
        length: filament length in um.
        width: filament width in um (2 um recommended, guidelines 6.2).
        lead_height: height of the leads above the filament in um.
        lead_width: width of the leads at the top in um.
        taper_height: height of the pad taper above the leads in um.
        pad_size: side of the square contact pads in um.
        pad_offset: distance from each filament end to its pad centre in um.
    """
    return _heater(
        width_min=TECH.heater_width_min,
        pad_gap_min=TECH.pad_gap_min,
        design_rules=TECH.design_rules,
        length=length,
        width=width,
        lead_height=lead_height,
        lead_width=lead_width,
        taper_height=taper_height,
        pad_size=pad_size,
        pad_offset=pad_offset,
        layer_heater=LAYER.HEATER,
        layer_pad=LAYER.PAD,
    )


@gf.cell(tags=["cells"])
def rectangle(layer: LayerSpec = LAYER.FLOORPLAN, **kwargs: Any) -> gf.Component:
    """A rectangle.

    Args:
        layer: LAYER.FLOORPLAN.
        **kwargs: additional arguments.
    """
    return gf.c.rectangle(layer=layer, **kwargs)


@gf.cell(tags=["cells"])
def compass(
    size: Size = (4.0, 2.0),
    layer: LayerSpec = "PAD",
    port_type: str | None = "electrical",
    port_inclusion: float = 0.0,
    port_orientations: Ints | None = (180, 90, 0, -90),
    auto_rename_ports: bool = True,
) -> gf.Component:
    """Rectangle with ports on each edge (north, south, east, and west).

    Args:
        size: rectangle size.
        layer: tuple (int, int).
        port_type: optical, electrical.
        port_inclusion: from edge.
        port_orientations: list of port_orientations to add. None does not add ports.
        auto_rename_ports: auto rename ports.
    """
    return gf.c.compass(
        size=size,
        layer=layer,
        port_type=port_type,
        port_inclusion=port_inclusion,
        port_orientations=port_orientations,
        auto_rename_ports=auto_rename_ports,
    )


def _loopback_cross_section(cross_section: CrossSectionSpec) -> CrossSectionSpec:
    """Keep the grating ports at their band width and taper into long routes."""
    xs = gf.get_cross_section(cross_section)
    if xs.width >= NITRIDE_LONG_WIDTH:
        return cross_section
    if isinstance(cross_section, str):
        return {
            "cross_section": cross_section,
            "settings": {"width": NITRIDE_LONG_WIDTH},
        }
    return xs.copy(width=NITRIDE_LONG_WIDTH)


@gf.cell(tags=["cells"])
def grating_coupler_array(
    pitch: float = 127.0,
    n: int = 6,
    cross_section: CrossSectionSpec = "xs_n780",
    centered: bool = True,
    grating_coupler: ComponentSpec | None = None,
    port_name: str = "o1",
    rotation: float = -90,
    straight_to_grating_spacing: float = 10.0,
    with_loopback: bool = False,
    radius: float | None = None,
    bend: ComponentSpec = "bend_euler",
    mirror_grating_coupler: bool = False,
) -> Component:
    """An array of grating couplers.

    Args:
        pitch: the pitch of the grating couplers
        n: the number of grating couplers
        centered: if True, centers the array around the origin.
        grating_coupler: the name of the grating coupler to use in the array.
        port_name: port name
        with_loopback: if True, adds a loopback between edge GCs. Only works for rotation = -90.
        rotation: rotation angle for each reference.
        straight_to_grating_spacing: spacing between the last grating coupler and the loopback.
        cross_section: a cross section or its name or a function generating a cross section.
        radius: the radius of the loopback.
        bend: the bend used in the loopback.
        mirror_grating_coupler: if True, mirrors the grating couplers.
    """
    if grating_coupler is None:
        grating_coupler = _band_grating_coupler(cross_section, _GRATING_PRESETS)
    if with_loopback:
        cross_section = _loopback_cross_section(cross_section)
    return gf.c.grating_coupler_array(
        grating_coupler=grating_coupler,
        pitch=pitch,
        n=n,
        with_loopback=with_loopback,
        rotation=rotation,
        straight_to_grating_spacing=straight_to_grating_spacing,
        port_name=port_name,
        centered=centered,
        cross_section=cross_section,
        radius=radius,
        bend=bend,
        mirror_grating_coupler=mirror_grating_coupler,
    )


@gf.cell(tags=["cells"])
def die_frame(
    size: Size = (11470.0, 15450.0),
    layer_floorplan: LayerSpec = "FLOORPLAN",
) -> Component:
    """The user-cell floorplan: 11.47 x 15.45 mm2 (MPW #4 guidelines 6.1).

    Args:
        size: die frame size (width, height) in um.
        layer_floorplan: cell outline layer (GDS 99).
    """
    # The undecorated function: this cell has gdsfactory's name and arguments, so
    # calling the decorated one would make kfactory duplicate it under its own name.
    return gf.c.die_frame.__wrapped__(size=size, layer_floorplan=layer_floorplan)


@gf.cell(tags=["cells"])
def die(cross_section: CrossSectionSpec = "xs_n780") -> Component:
    """A die template: the 11.47 x 15.45 mm2 user cell (MPW #4 guidelines 6.1).

    Args:
        cross_section: a cross section or its name or a function generating a cross section.
    """
    loopback = _loopback_cross_section(cross_section)
    width = gf.get_cross_section(cross_section).width
    edge_distance = 150.0
    if width < NITRIDE_LONG_WIDTH:
        # The frame aligns the outside of the loopback. Compensate for the
        # auto-taper and wider bend to keep the fibre array in place.
        transition = taper(width1=width, width2=NITRIDE_LONG_WIDTH)
        edge_distance += transition.xsize - (NITRIDE_LONG_WIDTH - width) / 2
    return gf.c.die_frame_with_pads(
        die_frame="die_frame",
        cross_section=loopback,
        edge_to_grating_distance=edge_distance,
        edge_to_pad_distance=150.0,
        grating_coupler=_band_grating_coupler(cross_section, _GRATING_PRESETS),
        grating_pitch=250.0,
        ngratings=14,
        npads=31,
        pad="pad",
        pad_pitch=300.0,
    )


die_n780 = partial(die, cross_section="xs_n780")
die_n638 = partial(die, cross_section="xs_n638")
die_n520 = partial(die, cross_section="xs_n520")


@gf.cell(tags=["cells"])
def array(
    component: ComponentSpec = "pad",
    columns: int = 6,
    rows: int = 1,
    add_ports: bool = True,
    size: Size | None = None,
    centered: bool = False,
    column_pitch: float = 150,
    row_pitch: float = 150,
) -> gf.Component:
    """An array of components.

    Args:
        component: the component of which to create an array
        columns: the number of components to place in the x-direction
        rows: the number of components to place in the y-direction
        add_ports: add ports to the component
        size: Optional x, y size. Overrides columns and rows.
        centered: center the array around the origin.
        row_pitch: the pitch between rows.
        column_pitch: the pitch between columns.
    """
    return gf.c.array(
        component=component,
        columns=columns,
        rows=rows,
        size=size,
        centered=centered,
        add_ports=add_ports,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
    )
