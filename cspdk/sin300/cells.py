"""This module contains the building blocks for the SiN300 technology."""

import math
from functools import partial

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.cross_section import CrossSection
from gdsfactory.typings import (
    CrossSectionSpec,
    Ints,
    LayerSpec,
    Size,
)

from cspdk._cells import _grating_coupler_rectangular, _heater, _heater_gap
from cspdk._checks import check_min
from cspdk.sin300._schematic import (
    bend_circular_schematic,
    bend_euler_schematic,
    bend_s_schematic,
    coupler_schematic,
    coupler_straight_schematic,
    grating_coupler_elliptical_schematic,
    grating_coupler_rectangular_schematic,
    mmi1x2_schematic,
    mmi2x2_schematic,
    mzi_schematic,
    pad_schematic,
    straight_schematic,
    taper_schematic,
    wire_corner_schematic,
)
from cspdk.sin300.config import PATH
from cspdk.sin300.tech import LAYER, TECH, Tech

################
# Straights
################


@gf.cell(tags=["cells"], schematic_function=straight_schematic)
def straight(
    length: float = 10.0,
    cross_section: CrossSectionSpec = "xs_nc",
    **kwargs,
) -> Component:
    """A straight waveguide.

    Args:
        length: the length of the waveguide.
        cross_section: a cross section or its name or a function generating a cross section.
        kwargs: additional arguments to pass to the straight function.
    """
    return gf.c.straight(length=length, cross_section=cross_section, **kwargs)


straight_nc = partial(straight, cross_section="xs_nc")
straight_no = partial(straight, cross_section="xs_no")

################
# Bends
################


@gf.cell(tags=["cells"], schematic_function=wire_corner_schematic)
def wire_corner(cross_section="metal_routing", **kwargs) -> gf.Component:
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
        radius: bend radius in um.
        angle: bend angle in degrees.
        npoints: number of points along the arc (default: as the foundry cells).
        cross_section: a cross section or its name or a function generating a cross section.
    """
    if npoints is None:
        npoints = max(2, round(abs(radius * angle) / 14.4))
    xs = gf.get_cross_section(cross_section, radius=radius)
    path = gf.path.arc(radius=radius, angle=angle, npoints=npoints)
    c = path.extrude(xs)
    c.info["length"] = abs(radius * angle) * math.pi / 180
    c.info["radius"] = radius
    return c


bend_circular_nc = partial(bend_circular, radius=80.0, cross_section="xs_nc")
bend_circular_no = partial(bend_circular, radius=60.0, cross_section="xs_no")

################
# Transitions
################


@gf.cell(tags=["cells"], schematic_function=taper_schematic)
def taper(
    length: float = 10.0,
    width1: float | None = None,
    width2: float | None = None,
    port: gf.Port | None = None,
    cross_section: CrossSectionSpec = "xs_nc",
) -> Component:
    """A taper.

    A taper is a transition between two waveguide widths

    Args:
        length: the length of the taper
        width1: the input width of the taper (defaults to the cross-section width)
        width2: the output width of the taper (if not given, use port)
        port: the port (with certain width) to taper towards (if not given, use width2)
        cross_section: a cross section or its name or a function generating a cross section.
    """
    if width1 is None:
        width1 = gf.get_cross_section(cross_section).width
    return gf.c.taper(
        length=length,
        width1=width1,
        width2=width2,
        port=port,
        cross_section=cross_section,
    )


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
    check_min("gap_mmi", gap_mmi, TECH.gap_min, TECH.design_rules)
    return gf.c.mmi1x2(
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
# Dimensions from the bundled SiN300nm_1310nm_TE_STRIP_2x1_MMI.gds.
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
    check_min("gap_mmi", gap_mmi, TECH.gap_min, TECH.design_rules)
    return gf.c.mmi2x2(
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
# Dimensions from the bundled SiN300nm_1310nm_TE_STRIP_2x2_MMI.gds.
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
    """A coupler.

    a coupler is a 2x2 splitter

    Args:
        gap: the gap between the waveguides forming the straight part of the coupler
        length: the length of the coupler
        dy: the height of the s-bend
        dx: the length of the s-bend
        cross_section: a cross section or its name or a function generating a cross section.
    """
    check_min("gap", gap, TECH.gap_min, TECH.design_rules)
    return gf.c.coupler(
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


@gf.cell(tags=["cells"], schematic_function=grating_coupler_rectangular_schematic)
def grating_coupler_rectangular(
    period: float = 1.32,
    n_periods: int = 30,
    length_taper: float = 200.0,
    wavelength: float = 1.55,
    cross_section: CrossSectionSpec = "xs_nc",
    *,
    fill_factor: float = 0.5,
    width_grating: float = 10.0,
    length_grating: float = 43.455,
    grating_offset: float = 0.342,
    teeth_overhang: float = 0.5,
    fiber_angle: float = 20.0,
) -> Component:
    """A grating coupler with straight and parallel teeth.

    Defaults reproduce the MPW #14 template's SiN300_1550nm_TE_strip_GC exactly,
    and ``grating_coupler_rectangular_no`` its 1310 nm cell: a 200 um taper to a
    10 um slab, and 30 trenches (50% etched, 11 um tall) starting 0.342 um
    after the taper, as in the standard-components PDF.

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
        fiber_angle: fibre angle in degrees (PDF: 19-20 at 1550 nm, 7-11 at 1310 nm).
    """
    check_min(
        "period*(1-fill_factor)",
        period * (1 - fill_factor),
        TECH.grating_gap_min,
        TECH.design_rules,
    )
    return _grating_coupler_rectangular(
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
    period=1.32,
    wavelength=1.55,
    cross_section="xs_nc",
)

grating_coupler_rectangular_no = partial(
    grating_coupler_rectangular,
    period=0.964,
    length_grating=32.953,
    wavelength=1.31,
    cross_section="xs_no",
)


##############################
# grating couplers elliptical
##############################


@gf.cell(tags=["cells"], schematic_function=grating_coupler_elliptical_schematic)
def grating_coupler_elliptical(
    wavelength: float = 1.55,
    grating_line_width=0.343,
    cross_section="xs_nc",
) -> Component:
    """A grating coupler with curved but parallel teeth.

    Args:
        wavelength: the center wavelength for which the grating is designed
        grating_line_width: the line width of the grating
        cross_section: a cross section or its name or a function generating a cross section.
    """
    check_min(
        "grating_line_width",
        grating_line_width,
        TECH.grating_gap_min,
        TECH.design_rules,
    )
    return gf.c.grating_coupler_elliptical_trenches(
        polarization="te",
        wavelength=wavelength,
        grating_line_width=grating_line_width,
        taper_length=16.6,
        taper_angle=30.0,
        trenches_extra_angle=9.0,
        fiber_angle=20.0,
        neff=1.6,
        ncladding=1.443,
        layer_trench=LAYER.NITRIDE_ETCH,
        p_start=26,
        n_periods=30,
        end_straight_length=0.2,
        cross_section=cross_section,
    )


grating_coupler_elliptical_nc = partial(
    grating_coupler_elliptical,
    grating_line_width=0.66 / 2,
    wavelength=1.55,
    cross_section="xs_nc",
)

grating_coupler_elliptical_no = partial(
    grating_coupler_elliptical,
    grating_line_width=0.964 / 2,
    wavelength=1.31,
    cross_section="xs_no",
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
    bend="bend_euler_nc",
    straight="straight_nc",
    splitter="mmi1x2_nc",
    combiner="mmi2x2_nc",
    cross_section: CrossSectionSpec = "xs_nc",
) -> Component:
    """A Mach-Zehnder Interferometer.

    Args:
        delta_length: the difference in length between the upper and lower arms of the mzi
        bend: the name of the default bend of the mzi
        straight: the name of the default straight of the mzi
        splitter: the name of the default splitter of the mzi
        combiner: the name of the default combiner of the mzi
        cross_section: a cross section or its name or a function generating a cross section.
    """
    return gf.c.mzi(
        delta_length=delta_length,
        length_y=2.0,
        length_x=0.1,
        straight_y=None,
        straight_x_top=None,
        straight_x_bot=None,
        with_splitter=True,
        port_e1_splitter="o2",
        port_e0_splitter="o3",
        port_e1_combiner="o3",
        port_e0_combiner="o4",
        nbends=2,
        cross_section=cross_section,
        cross_section_x_top=None,
        cross_section_x_bot=None,
        mirror_bot=False,
        add_optical_ports_arms=False,
        min_length=10e-3,
        auto_rename_ports=True,
        bend=bend,
        straight=straight,
        splitter=splitter,
        combiner=combiner,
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
def pad() -> Component:
    """An electrical pad."""
    return gf.c.pad(layer=LAYER.PAD, size=(100.0, 100.0))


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
    check_min("width", width, TECH.heater_width_min, TECH.design_rules)
    check_min("lead_width", lead_width, TECH.heater_width_min, TECH.design_rules)
    check_min(
        "gap between the heater pads",
        _heater_gap(
            length=length,
            width=width,
            lead_width=lead_width,
            pad_size=pad_size,
            pad_offset=pad_offset,
        ),
        TECH.pad_gap_min,
        TECH.design_rules,
    )
    return _heater(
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


################
# Photodiodes
################
# Flip-chip InGaAs photodiode sites (OSI Optoelectronics FCI-InGaAs-300B1),
# imported from the MPW #14 GDS template and centred on the PD active area. The
# PD layers (140/1, 147/1, 150/1) are information only; the two contact pads on
# GDS 41 are the routing the PD is bonded to (design guidelines 5.1). Cathode
# above, anode below, as in the standard-components PDF.


def _add_photodiode_pads(c: Component) -> None:
    """Add the cathode (e1) and anode (e2) pad ports on the outer pad edges."""
    for name, center, orientation, width in (
        ("e1", (0, 325), 90, 202),
        ("e2", (0, -315), 270, 300),
    ):
        c.add_port(
            name,
            center=center,
            orientation=orientation,
            width=width,
            layer=LAYER.PAD,
            port_type="electrical",
        )


@gf.cell(tags=["fixed", "photodiode", "detector"])
def photodiode() -> Component:
    """Flip-chip InGaAs photodiode site with its contact pads and no waveguide.

    Cornerstone MPW #14 cell ``SiN300_PD_FCI300B1_Plain``.
    """
    c = gf.import_gds(PATH.gds / "SiN300_PD_FCI300B1_Plain.gds")
    _add_photodiode_pads(c)
    return c


@gf.cell(tags=["fixed", "photodiode", "detector"])
def photodiode_integrated() -> Component:
    """Flip-chip InGaAs photodiode fed by a grating coupler under its active area.

    Cornerstone MPW #14 cell ``SiN300_PD_FCI300B1_Integrated``: the 1550 nm
    grating coupler is centred on the active area, and light enters through the
    ``xs_nc`` strip waveguide port o1 at the east edge, (537, 0).
    """
    c = gf.import_gds(PATH.gds / "SiN300_PD_FCI300B1_Integrated.gds")
    c.add_port("o1", center=(537, 0), orientation=0, cross_section="xs_nc")
    _add_photodiode_pads(c)
    return c


@gf.cell(tags=["cells"])
def rectangle(layer=LAYER.FLOORPLAN, **kwargs) -> gf.Component:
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
    cross_section="xs_nc",
    centered=True,
    grating_coupler=None,
    port_name="o1",
    rotation=-90,
    straight_to_grating_spacing=10.0,
    with_loopback=False,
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
        if isinstance(cross_section, str):
            xs = cross_section
        elif callable(cross_section):
            xs = cross_section().name
        elif isinstance(cross_section, CrossSection):
            xs = cross_section.name
        else:
            xs = ""
        gcs = {
            "xs_nc": "grating_coupler_rectangular_nc",
            "xs_no": "grating_coupler_rectangular_no",
        }
        grating_coupler = gcs.get(xs, "grating_coupler_rectangular")
    assert grating_coupler is not None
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
def die(cross_section="xs_nc") -> Component:
    """A die template.

    Args:
        cross_section: a cross section or its name or a function generating a cross section.
    """
    if isinstance(cross_section, str):
        xs = cross_section
    elif callable(cross_section):
        xs = cross_section().name
    elif isinstance(cross_section, CrossSection):
        xs = cross_section.name
    else:
        xs = ""
    gcs = {
        "xs_nc": "grating_coupler_rectangular_nc",
        "xs_no": "grating_coupler_rectangular_no",
    }
    grating_coupler = gcs.get(xs, "grating_coupler_rectangular")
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
    component="pad",
    columns: int = 6,
    rows: int = 1,
    add_ports: bool = True,
    size=None,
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
