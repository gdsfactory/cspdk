"""Building blocks for the cspdk.ge_on_si library."""

from functools import partial
from typing import Any

import gdsfactory as gf
from gdsfactory.typings import ComponentSpec, CrossSectionSpec, LayerSpec, Size

from cspdk._bends import _tangent_bend
from cspdk._cells import _resolve_taper_port, _taper
from cspdk._checks import check_radius
from cspdk.ge_on_si._schematic import (
    bend_circular_schematic,
    bend_euler_schematic,
    bend_s_schematic,
    coupler_schematic,
    edge_coupler_schematic,
    straight_schematic,
    taper_schematic,
    ysplitter_schematic,
)
from cspdk.ge_on_si._ysplitter import (
    ARM_SPAN,
    COUPLER_LENGTHS,
    GAPS,
    OUTPUT_PITCH,
    TAPER_LENGTHS,
    arm_center,
)
from cspdk.ge_on_si.tech import LAYER, Tech


@gf.cell(tags=["cells"], schematic_function=straight_schematic)
def straight(
    length: float = 10.0,
    cross_section: CrossSectionSpec = "xs_rib",
    width: float | None = None,
    **kwargs: Any,
) -> gf.Component:
    """A straight waveguide.

    Args:
        length: the length of the waveguide.
        cross_section: a cross section or its name or a function generating a cross section.
        width: rib width in µm. Defaults to the cross-section width.
        kwargs: additional arguments to pass to the straight function.
    """
    return gf.c.straight(
        length=length, cross_section=cross_section, width=width, **kwargs
    )


@gf.cell(tags=["cells"], schematic_function=bend_s_schematic)
def bend_s(
    size: tuple[float, float] = (100.0, 5.0),
    cross_section: CrossSectionSpec = "xs_rib",
    allow_min_radius_violation: bool = True,
    width: float | None = None,
) -> gf.Component:
    """An S-bend.

    The default size keeps the minimum bend radius (~365 um) above the 300 um
    rib minimum; (80, 5) dipped to ~234 um.

    Args:
        size: the width and height of the s-bend.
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
    cross_section: CrossSectionSpec = "xs_rib",
) -> gf.Component:
    """An euler bend.

    Args:
        radius: the effective radius of the bend.
        angle: the angle of the bend (usually 90 degrees).
        p: the fraction of the bend that's represented by a polar bend.
        width: the width of the waveguide forming the bend.
        cross_section: a cross section or its name or a function generating a cross section.
    """
    check_radius(radius)
    if not 0 < abs(angle) < 360:
        raise ValueError(
            "Bend angle must be finite and between 0 and 360 degrees in magnitude"
        )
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


@gf.cell(tags=["cells"], schematic_function=bend_circular_schematic)
def bend_circular(
    radius: float | None = None,
    angle: float = 90.0,
    width: float | None = None,
    cross_section: CrossSectionSpec = "xs_rib",
) -> gf.Component:
    """A circular bend, matching the foundry reference bend geometry.

    The Ge_on_Si_3800nm_TE_RIB_90_Degree_Bend reference GDS is a circular arc
    with a 300 um center-line radius (the xs_rib default). This is the routing
    bend of the PDK.

    Args:
        radius: the radius of the bend (defaults to the cross-section radius).
        angle: the angle of the bend (usually 90 degrees).
        width: the width of the waveguide forming the bend.
        cross_section: a cross section or its name or a function generating a cross section.
    """
    check_radius(radius)
    xs = gf.get_cross_section(
        cross_section, **({"width": width} if width is not None else {})
    )
    return _tangent_bend(xs, radius, angle, steps=64, reference_radius=Tech.radius_rib)


@_resolve_taper_port
@gf.cell(tags=["cells"], schematic_function=taper_schematic)
def taper(
    length: float = 10.0,
    width1: float = Tech.width_rib,
    width2: float | None = None,
    port: gf.Port | None = None,
    cross_section: CrossSectionSpec = "xs_rib",
) -> gf.Component:
    """A linear taper, defaulting to a uniform 3.2 um rib.

    The SAX model supports the default rib and transitions between that
    rib and a 10 to 11 um facet in either direction.

    Args:
        length: the length of the taper.
        width1: the input width of the taper.
        width2: the output width of the taper (defaults to width1).
        port: optional port that sets the input width.
        cross_section: a cross section or its name or a function generating a cross section.
    """
    return _taper(length, width1, width2, cross_section)


@gf.cell(tags=["cells", "experimental"], schematic_function=edge_coupler_schematic)
def edge_coupler(
    taper_length: float = 500.0,
    facet_width: float = 10.5,
    facet_length: float = 50.0,
) -> gf.Component:
    """Experimental TE edge coupler at 3.8 um. Not foundry verified.

    Connect o1 to a 3.2 um rib and place o2 at the east or west die edge.
    The constant-width section spans the full 35 um dicing strip. The SAX
    estimate assumes adiabatic conversion into the fundamental facet mode.

    Args:
        taper_length: linear taper length in um, excluding the facet section.
        facet_width: facet width in um within the simulated 10 to 11 um sweep.
        facet_length: constant-width section in um, including the bleed.
    """
    if taper_length <= 0:
        raise ValueError("taper_length must be positive")
    if not 10 <= facet_width <= 11:
        raise ValueError("facet_width must be within the simulated 10 to 11 um range")
    if facet_length < 35:
        raise ValueError("facet_length must span the 35 um bleed")

    c = gf.Component()
    transition = c << taper(length=taper_length, width2=facet_width)
    facet = c << straight(length=facet_length, width=facet_width)
    facet.connect("o1", transition.ports["o2"])
    c.add_port("o1", port=transition.ports["o1"])
    c.add_port("o2", port=facet.ports["o2"])
    c.info["length"] = taper_length + facet_length
    c.info["verification"] = "Simulated mode overlap only. Not foundry verified."
    c.flatten()
    return c


def _fanout(gap: float) -> tuple[list[tuple[float, float]], float]:
    """Upper rib centreline at 1 um intervals and minimum cubic bend radius."""
    if not GAPS[0] <= gap <= GAPS[-1]:
        raise ValueError("gap must be within the simulated 0.7 to 1.0 um range")
    # The largest curvature is at the ends of the cubic, where the slope is zero.
    rise = OUTPUT_PITCH / 2 - arm_center(0, gap)
    radius = ARM_SPAN**2 / (6 * rise)
    gf.get_cross_section("xs_rib").validate_radius(radius)
    return [
        (i, arm_center(i / ARM_SPAN, gap)) for i in range(int(ARM_SPAN) + 1)
    ], radius


@gf.cell(
    basename="coupler_ge_on_si",
    tags=["cells", "experimental"],
    schematic_function=coupler_schematic,
)
def coupler(length: float = 155.0, gap: float = 1.0) -> gf.Component:
    """Experimental 3.8 um TE directional coupler on two 3.2 um ribs.

    Ports o1 and o2 are the lower and upper inputs. For launch at o1, o4
    is through and o3 is cross. The cubic approaches add 120 um at each end.
    As in the beam propagation model, the 3.2 um width is measured in y
    at fixed x. The width normal to the cubic drops to about 3.19 um.
    Scalar beam propagation predicts a near-even split for the defaults.
    This geometry awaits foundry validation.

    Args:
        length: straight interaction length in um, from 60 to 210.
        gap: edge-to-edge gap in um, from 0.7 to 1.
    """
    if not COUPLER_LENGTHS[0] <= length <= COUPLER_LENGTHS[1]:
        raise ValueError("length must be within the simulated 60 to 210 um range")
    fan, radius = _fanout(gap)
    xs = gf.get_cross_section("xs_rib")
    half = xs.width / 2
    arm = [(ARM_SPAN - x, y) for x, y in reversed(fan)]
    arm.extend((ARM_SPAN + length + x, y) for x, y in fan)
    upper = [(x, y + half) for x, y in arm]
    upper.extend((x, y - half) for x, y in reversed(arm))

    c = gf.Component()
    c.add_polygon(upper, layer=xs.layer)
    c.add_polygon([(x, -y) for x, y in upper], layer=xs.layer)
    end, y = arm[-1]
    for name, center, angle in (
        ("o1", (0, -y), 180),
        ("o2", (0, y), 180),
        ("o3", (end, y), 0),
        ("o4", (end, -y), 0),
    ):
        c.add_port(name, center=center, orientation=angle, cross_section=xs)
    c.info["min_bend_radius"] = radius
    c.info["verification"] = "Scalar beam propagation only. Not foundry verified."
    return c


@gf.cell(tags=["cells", "experimental"], schematic_function=ysplitter_schematic)
def ysplitter(taper_length: float = 40.0, gap: float = 0.8) -> gf.Component:
    """Experimental 3.8 um TE splitter. Scalar simulation only, not foundry verified.

    The input flare meets two 3.2 um ribs at a flat-ended notch. Mirrored
    cubic arms open to a 16 um pitch, with zero slope at both ends.
    The model and mask hold the width constant in y, giving a minimum
    width of about 3.19 um normal to each arm.

    Args:
        taper_length: input flare length in um, from 30 to 50.
        gap: notch width in um, from the MPW #7 minimum of 0.7 up to 1.
    """
    if not TAPER_LENGTHS[0] <= taper_length <= TAPER_LENGTHS[-1]:
        raise ValueError("taper_length must be within the simulated 30 to 50 um range")
    fan, radius = _fanout(gap)
    xs = gf.get_cross_section("xs_rib")
    half = xs.width / 2
    arm = [(taper_length + x, y) for x, y in fan]
    upper = [(0, half)]
    upper.extend((x, y + half) for x, y in arm)
    upper.extend((x, y - half) for x, y in reversed(arm))
    c = gf.Component()
    c.add_polygon(upper + [(x, -y) for x, y in reversed(upper)], layer=xs.layer)
    c.add_port("o1", center=(0, 0), orientation=180, cross_section=xs)
    x, y = arm[-1]
    c.add_port("o2", center=(x, y), orientation=0, cross_section=xs)
    c.add_port("o3", center=(x, -y), orientation=0, cross_section=xs)
    c.info["min_bend_radius"] = radius
    c.info["verification"] = "Scalar beam propagation only. Not foundry verified."
    return c


@gf.cell(tags=["cells"])
def rectangle(layer: LayerSpec = LAYER.FLOORPLAN, **kwargs: Any) -> gf.Component:
    """A rectangle.

    Args:
        layer: LAYER.FLOORPLAN.
        **kwargs: additional arguments.
    """
    return gf.c.rectangle(layer=layer, **kwargs)


@gf.cell(tags=["cells"])
def array(
    component: ComponentSpec = partial(straight, cross_section="xs_rib"),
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
        component: the component of which to create an array.
        columns: the number of components to place in the x-direction.
        rows: the number of components to place in the y-direction.
        add_ports: add ports to the component.
        size: Optional x, y size. Overrides columns and rows.
        centered: center the array around the origin.
        column_pitch: the pitch between columns.
        row_pitch: the pitch between rows.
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


@gf.cell(tags=["cells"])
def die(
    size: tuple[float, float] = (11470.0, 15450.0),
    bleed_width: float = 35.0,
) -> gf.Component:
    """The Ge-on-Si user cell outline, centred on the origin.

    Matches Cell0_Ge_on_Si_Institution_Name in the Cornerstone GDSII template
    and MPW-7 sec. 5.1/5.2: an 11.47 x 15.45 mm cell outline on layer 99 with
    35 um bleed (dicing) strips on layer 98 inside the east and west edges.
    Edge-coupler waveguides must extend fully into the bleed strips.

    Args:
        size: cell outline (width, height) in um.
        bleed_width: width of the east/west bleed strips in um.
    """
    c = gf.Component()
    w, h = size

    def full_height(x0: float, x1: float) -> list[tuple[float, float]]:
        return [(x0, -h / 2), (x1, -h / 2), (x1, h / 2), (x0, h / 2)]

    c.add_polygon(full_height(-w / 2, w / 2), layer=LAYER.FLOORPLAN)
    for x0, x1 in ((-w / 2, -w / 2 + bleed_width), (w / 2 - bleed_width, w / 2)):
        c.add_polygon(full_height(x0, x1), layer=LAYER.BLEED)
    return c
