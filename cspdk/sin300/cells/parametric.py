"""Parametric SiN300 building blocks."""

import math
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
from cspdk._checks import check_min, check_nitride_run, check_radius
from cspdk._schematic import (
    coupler_straight_schematic,
    mzi_schematic,
    pad_schematic,
)
from cspdk.sin300._schematic import (
    bend_circular_schematic,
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
from cspdk.sin300.tech import (
    _ELLIPTICAL,
    _ELLIPTICAL_NC_WIDTH,
    _GRATING_NC,
    _GRATING_NO,
    LAYER,
    TECH,
    Tech,
)

__all__ = [
    "array",
    "bend_circular",
    "bend_circular_nc",
    "bend_circular_no",
    "bend_euler",
    "bend_euler_nc",
    "bend_euler_no",
    "bend_s",
    "compass",
    "coupler",
    "coupler_nc",
    "coupler_no",
    "coupler_straight",
    "die",
    "die_nc",
    "die_no",
    "grating_coupler_array",
    "grating_coupler_elliptical",
    "grating_coupler_elliptical_nc",
    "grating_coupler_elliptical_no",
    "grating_coupler_rectangular",
    "grating_coupler_rectangular_nc",
    "grating_coupler_rectangular_no",
    "heater",
    "mmi1x2",
    "mmi1x2_nc",
    "mmi1x2_no",
    "mmi2x2",
    "mmi2x2_nc",
    "mmi2x2_no",
    "mzi",
    "mzi_nc",
    "mzi_no",
    "pad",
    "rectangle",
    "straight",
    "straight_nc",
    "straight_no",
    "taper",
    "taper_nc",
    "taper_no",
    "wire_corner",
]

################
# Straights
################


@gf.cell(tags=["cells"], schematic_function=straight_schematic)
def straight(
    length: float = 10.0,
    cross_section: CrossSectionSpec = "xs_nc",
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


straight_nc = partial(straight, cross_section="xs_nc")
straight_no = partial(straight, cross_section="xs_no")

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
    cross_section: CrossSectionSpec = "xs_nc",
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
    cross_section: CrossSectionSpec = "xs_nc",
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


bend_euler_nc = partial(bend_euler, cross_section="xs_nc")
bend_euler_no = partial(bend_euler, cross_section="xs_no")


@gf.cell(tags=["cells"], schematic_function=bend_circular_schematic)
def bend_circular(
    radius: float = 80.0,
    angle: float = 90.0,
    npoints: int | None = None,
    cross_section: CrossSectionSpec = "xs_nc",
) -> Component:
    """A circular bend; defaults reproduce the foundry 90 degree bend.

    The MPW #14 standard components are circular bends of radius 80 um
    (1550 nm, ``bend_circular_nc``) and 60 um (1310 nm, ``bend_circular_no``),
    drawn with about 0.25 um segments: ``npoints`` defaults to
    ``radius * angle / 14.4``, which reproduces both template cells exactly.
    Routing keeps the ``bend_euler`` cells and the 30 um cross-section radius.

    Args:
        radius: centre-line radius in um. The inner edge must have positive radius.
        angle: bend angle in degrees.
        npoints: number of points along the arc (default: as the foundry cells).
        cross_section: a cross section or its name or a function generating a cross section.
    """
    xs = gf.get_cross_section(cross_section, radius=radius)
    if not math.isfinite(radius) or radius <= xs.width / 2:
        raise ValueError("Bend radius must exceed half the waveguide width.")
    xs.validate_radius(radius)
    if npoints is None:
        npoints = max(2, round(abs(radius * angle) / 14.4))
    if npoints < 2:
        raise ValueError("A circular bend requires at least two points.")
    path = gf.path.arc(radius=radius, angle=angle, npoints=npoints)
    c = path.extrude(xs)
    # Two points suffice for short arcs but collapse a half turn to a line.
    if not c.get_region(xs.layer).area():
        raise ValueError("Empty bend on the layout grid. Check angle and npoints.")
    c.info["length"] = abs(radius * angle) * math.pi / 180
    c.info["radius"] = radius
    return c


bend_circular_nc = partial(bend_circular, radius=80.0, cross_section="xs_nc")
bend_circular_no = partial(bend_circular, radius=60.0, cross_section="xs_no")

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
    cross_section: CrossSectionSpec = "xs_nc",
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


taper_nc = partial(
    taper,
    cross_section="xs_nc",
    length=10.0,
    width1=Tech.width_nc,
    width2=None,
)
taper_no = partial(
    taper,
    cross_section="xs_no",
    length=10.0,
    width1=Tech.width_no,
    width2=None,
)


################
# MMIs
################


@gf.cell(tags=["cells"], schematic_function=mmi1x2_schematic)
def mmi1x2(
    width: float | None = None,
    width_mmi: float = 12.0,
    width_taper: float = 5.5,
    length_taper: float = 50.0,
    length_mmi: float = 64.7,
    gap_mmi: float = 0.3,
    cross_section: CrossSectionSpec = "xs_nc",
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


# The MPW-14 template and the standard-components PDF put the outputs 2.9 um
# off-axis (a 0.3 um gap at the body); the older library GDS had 2.95 um.
mmi1x2_nc = partial(mmi1x2, length_mmi=64.7, cross_section="xs_nc")
# Dimensions from the foundry layout SiN300nm_1310nm_TE_STRIP_2x1_MMI.gds.
mmi1x2_no = partial(
    mmi1x2,
    length_mmi=42.0,
    width_mmi=8.0,
    width_taper=3.5,
    length_taper=30.0,
    gap_mmi=0.5,
    cross_section="xs_no",
)


@gf.cell(tags=["cells"], schematic_function=mmi2x2_schematic)
def mmi2x2(
    width: float | None = None,
    width_taper: float = 4.5,
    length_taper: float = 50.0,
    length_mmi: float = 232.0,
    width_mmi: float = 18.0,
    gap_mmi: float = 1.6,
    cross_section: CrossSectionSpec = "xs_nc",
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


mmi2x2_nc = partial(mmi2x2, length_mmi=232.0, cross_section="xs_nc")
# Dimensions from the foundry layout SiN300nm_1310nm_TE_STRIP_2x2_MMI.gds.
mmi2x2_no = partial(
    mmi2x2,
    length_mmi=126.0,
    width_mmi=12.0,
    width_taper=3.5,
    length_taper=30.0,
    gap_mmi=0.7,
    cross_section="xs_no",
)


##############################
# Evanescent couplers
##############################


@gf.cell(tags=["cells"], schematic_function=coupler_straight_schematic)
def coupler_straight(
    length: float = 20.0,
    gap: float = 0.25,
    cross_section: CrossSectionSpec = "xs_nc",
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
    gap: float = 0.25,
    length: float = 20.0,
    dy: float = 4.0,
    dx: float = 20.0,
    cross_section: CrossSectionSpec = "xs_nc",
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


coupler_nc = partial(coupler, cross_section="xs_nc")
coupler_no = partial(coupler, cross_section="xs_no")


##############################
# grating couplers Rectangular
##############################


_GRATING_PRESETS = {
    "xs_nc": "grating_coupler_rectangular_nc",
    "xs_no": "grating_coupler_rectangular_no",
}


@_resolve_profile_defaults({"xs_nc": _GRATING_NC, "xs_no": _GRATING_NO})
@gf.cell(tags=["cells"], schematic_function=grating_coupler_rectangular_schematic)
def grating_coupler_rectangular(
    period: float | None = None,
    n_periods: int = 30,
    length_taper: float = 200.0,
    wavelength: float | None = None,
    cross_section: CrossSectionSpec = "xs_nc",
    *,
    fill_factor: float = 0.5,
    width_grating: float = 10.0,
    length_grating: float | None = None,
    grating_offset: float = 0.342,
    teeth_overhang: float = 0.5,
    fiber_angle: float | None = None,
) -> Component:
    """A grating coupler with straight and parallel teeth.

    The cross-section selects the MPW 14 template at 1550 or 1310 nm.
    Both have a 200 um taper to a 10 um slab and 30 trenches starting
    0.342 um after the taper. Explicit dimensions override the template.

    Args:
        period: grating period in um.
        n_periods: number of etched trenches.
        length_taper: length of the taper from the waveguide to the slab in um.
        wavelength: centre wavelength in um.
        cross_section: a cross section or its name or a function generating a cross section.
        fill_factor: etched trench width as a fraction of the period.
        width_grating: width of the slab under the grating in um.
        length_grating: slab length after the taper in um.
        grating_offset: distance from the end of the taper to the first trench in um.
        teeth_overhang: how far the trenches extend beyond each side of the slab in um.
        fiber_angle: fibre angle in degrees. Defaults to 20° for C and 7° for O.
            This describes fibre alignment and does not change the mask.
    """
    return _grating_coupler_rectangular(
        trench_min=TECH.grating_trench_min,
        long_limits=TECH.grating_long_limits,
        gap_min=TECH.grating_gap_min,
        design_rules=TECH.design_rules,
        period=period,
        n_periods=n_periods,
        fill_factor=fill_factor,
        length_taper=length_taper,
        width_grating=width_grating,
        length_grating=length_grating,
        grating_offset=grating_offset,
        teeth_overhang=teeth_overhang,
        wavelength=wavelength,
        cross_section=cross_section,
        layer_grating=LAYER.NITRIDE_ETCH,
        fiber_angle=fiber_angle,
    )


grating_coupler_rectangular_nc = partial(
    grating_coupler_rectangular,
    cross_section="xs_nc",
    period=_GRATING_NC["period"],
    length_grating=_GRATING_NC["length_grating"],
    wavelength=_GRATING_NC["wavelength"],
    fiber_angle=_GRATING_NC["fiber_angle"],
)
grating_coupler_rectangular_no = partial(
    grating_coupler_rectangular,
    cross_section="xs_no",
    period=_GRATING_NO["period"],
    length_grating=_GRATING_NO["length_grating"],
    wavelength=_GRATING_NO["wavelength"],
    fiber_angle=_GRATING_NO["fiber_angle"],
)


##############################
# grating couplers elliptical
##############################


@_resolve_profile_defaults(_ELLIPTICAL, fallback="xs_nc")
@gf.cell(tags=["cells"], schematic_function=grating_coupler_elliptical_schematic)
def grating_coupler_elliptical(
    wavelength: float | None = None,
    grating_line_width: float | None = None,
    cross_section: CrossSectionSpec = "xs_nc",
) -> Component:
    """A grating coupler with curved but parallel teeth.

    The fibre port marks the central trench on the optical axis.

    Args:
        wavelength: Design wavelength in µm, inferred from the cross-section by default.
        grating_line_width: width of the unetched SiN line in um. Leave more
            than one layout grid unit per period for the etched trench.
        cross_section: a cross section or its name or a function generating a cross section.
    """
    return _grating_coupler_elliptical(
        trench_min=TECH.grating_trench_min,
        gap_min=TECH.grating_gap_min,
        design_rules=TECH.design_rules,
        wavelength=wavelength,
        grating_line_width=grating_line_width,
        fiber_angle=20.0,
        neff=1.6,
        layer_trench=LAYER.NITRIDE_ETCH,
        cross_section=cross_section,
    )


grating_coupler_elliptical_nc = partial(
    grating_coupler_elliptical,
    cross_section="xs_nc",
    grating_line_width=_ELLIPTICAL_NC_WIDTH,
)
grating_coupler_elliptical_no = partial(
    grating_coupler_elliptical, cross_section="xs_no"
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
    bend: ComponentSpec = "bend_euler_nc",
    straight: ComponentSpec = "straight_nc",
    splitter: ComponentSpec = "mmi1x2_nc",
    combiner: ComponentSpec = "mmi2x2_nc",
    cross_section: CrossSectionSpec = "xs_nc",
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


mzi_nc = partial(
    mzi,
    straight="straight_nc",
    bend="bend_euler_nc",
    splitter="mmi1x2_nc",
    combiner="mmi2x2_nc",
    cross_section="xs_nc",
)

mzi_no = partial(
    mzi,
    straight="straight_no",
    bend="bend_euler_no",
    splitter="mmi1x2_no",
    combiner="mmi2x2_no",
    cross_section="xs_no",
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
    width: float = 0.9,
    lead_height: float = 50.0,
    lead_width: float = 50.0,
    taper_height: float = 30.0,
    pad_size: float = 100.0,
    pad_offset: float = 40.0,
) -> Component:
    """The foundry heater; defaults reproduce the MPW #14 template's Heater cell.

    A ``width`` x ``length`` filament (GDS 39) along x, centred on y = 0, with a
    lead at each end widening to ``lead_width`` and a contact pad (GDS 41) of
    side ``pad_size`` above each lead. The template filament is 0.9 um wide;
    the MPW #14 guidelines (6.3) advise 2 um for high-load use. Electrical
    ports ``e1`` (left) and ``e2`` (right) sit on the top edge of each pad.

    Args:
        length: filament length in um.
        width: filament width in um.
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


@gf.cell(tags=["cells"])
def grating_coupler_array(
    pitch: float = 127.0,
    n: int = 6,
    cross_section: CrossSectionSpec = "xs_nc",
    centered: bool = True,
    grating_coupler: ComponentSpec | None = None,
    port_name: str = "o1",
    rotation: float = -90,
    straight_to_grating_spacing: float = 10.0,
    with_loopback: bool = False,
    radius: float | None = None,
) -> Component:
    """An array of grating couplers.

    Args:
        pitch: the pitch of the grating couplers
        n: the number of grating couplers
        centered: if True, centers the array around the origin.
        grating_coupler: the name of the grating coupler to use in the array.
        port_name: port name
        with_loopback: if True, adds a loopback between edge GCs. Only works for rotation = 90 for now.
        rotation: rotation angle for each reference.
        straight_to_grating_spacing: spacing between the last grating coupler and the loopback.
        cross_section: a cross section or its name or a function generating a cross section.
        radius: the radius of the loopback.
    """
    if grating_coupler is None:
        grating_coupler = _band_grating_coupler(cross_section, _GRATING_PRESETS)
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
    )


@gf.cell(tags=["cells"])
def die(cross_section: CrossSectionSpec = "xs_nc") -> Component:
    """A die template.

    Args:
        cross_section: a cross section or its name or a function generating a cross section.
    """
    grating_coupler = _band_grating_coupler(cross_section, _GRATING_PRESETS)
    return gf.c.die_frame_with_pads(
        die_frame=partial(
            gf.c.die_frame, size=(11470.0, 4900.0), layer_floorplan=LAYER.FLOORPLAN
        ),
        cross_section=cross_section,
        edge_to_grating_distance=150.0,
        edge_to_pad_distance=150.0,
        grating_coupler=grating_coupler,
        grating_pitch=250.0,
        ngratings=14,
        npads=31,
        pad="pad",
        pad_pitch=300.0,
    )


die_nc = partial(die, cross_section="xs_nc")
die_no = partial(die, cross_section="xs_no")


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
