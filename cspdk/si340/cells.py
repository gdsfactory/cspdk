"""This module contains the building blocks of the cspdk.si340 library.

Foundry-matched defaults follow the CORNERSTONE 340 nm SOI standard
components (49th call) and the reference GDS files in
``tests/fixtures/foundry/si340``.
The foundry library has strip (``_sc``/``_so``) MMIs, gratings and bends,
and only a rib (``_rc``) waveguide, 90 degree bend and rib-to-strip
transition. Rib MMIs and gratings reuse C-band strip geometry. The
directional couplers are PDK designs with longer approaches on the rib.
"""

import math
from functools import partial
from typing import Any

import gdsfactory as gf
import klayout.db as kdb
from gdsfactory.typings import (
    ComponentSpec,
    CrossSectionSpec,
    Ints,
    LayerSpec,
    Size,
)

from cspdk._bends import _tangent_bend
from cspdk._cells import (
    _band_grating_coupler,
    _checked_mmi,
    _coupler,
    _grating_coupler_elliptical,
    _grating_coupler_rectangular,
    _resolve_profile_defaults,
    _resolve_taper_port,
    _slab_offset,
    _taper,
    _template_slab,
)
from cspdk._checks import check_min, check_radius
from cspdk._schematic import (
    coupler_straight_schematic,
    mzi_schematic,
    pad_schematic,
)
from cspdk.si340._schematic import (
    bend_circular_schematic,
    bend_euler_schematic,
    bend_s_schematic,
    coupler_schematic,
    grating_coupler_elliptical_schematic,
    grating_coupler_rectangular_schematic,
    mmi1x2_schematic,
    mmi2x2_schematic,
    straight_schematic,
    taper_rib_to_strip_schematic,
    taper_schematic,
    wire_corner_schematic,
)
from cspdk.si340.tech import (
    _ELLIPTICAL,
    _GRATING_SC,
    _GRATING_SO,
    LAYER,
    TECH,
    Tech,
    fill_rib_notches,
)


def _rib_slab(
    c: gf.Component, cross_section: CrossSectionSpec, *, mirror: bool = False
) -> gf.Component:
    """Protect the rib trenches without masking nearby strip routes (49th call, p. 10)."""
    xs = gf.get_cross_section(cross_section)
    offset = _slab_offset(xs, LAYER.SLAB)
    if offset is None or gf.get_layer(xs.layer) != LAYER.WG:
        return c

    # The generic factories add rectangular enclosures. Work on a copy so
    # the cached component remains usable by other cells.
    if c.locked:
        c = c.dup()
    if c.insts:
        c.flatten()
    core = c.get_region(LAYER.WG, merge=True)
    # Integer sizing of shallow corners depends on polygon winding. Size
    # circular bends in the clockwise orientation of the reference mask.
    distance = c.kcl.to_dbu(offset)
    if mirror:
        slab = (
            core.transformed(kdb.Trans.M45).sized(distance).transformed(kdb.Trans.M45)
        )
    else:
        slab = core.sized(distance)
    shapes = c.shapes(LAYER.SLAB)
    shapes.clear()
    # Grating arrays use the full end enclosure to space the loopback.
    if not c.shapes(LAYER.GRA).is_empty():
        shapes.insert(slab)
        return c

    # End the slab at the mating faces so a subsequent transition can narrow it.
    bounds = slab.bbox()
    box = core.bbox()
    for port in c.ports.filter(port_type="optical"):
        if port.orientation == 180 and port.ix == box.left:
            bounds.left = port.ix
        elif port.orientation == 0 and port.ix == box.right:
            bounds.right = port.ix
        elif port.orientation == 90 and port.iy == box.top:
            bounds.top = port.iy
        elif port.orientation == 270 and port.iy == box.bottom:
            bounds.bottom = port.iy
    shapes.insert(slab & kdb.Region(bounds))
    return c


################
# Straights
################


@gf.cell(tags=["cells"], schematic_function=straight_schematic)
def straight(
    length: float = 10.0,
    cross_section: CrossSectionSpec = "xs_sc340",
    width: float | None = None,
    **kwargs: Any,
) -> gf.Component:
    """A straight waveguide.

    Args:
        length: the length of the waveguide.
        cross_section: a cross section or its name or a function generating a cross section.
        width: optional core width in µm.
        kwargs: additional arguments to pass to the straight function.
    """
    c = gf.c.straight(length=length, cross_section=cross_section, width=width, **kwargs)
    return _rib_slab(c, cross_section)


straight_sc = partial(straight, cross_section="xs_sc340")
straight_so = partial(straight, cross_section="xs_so340")
straight_rc = partial(straight, cross_section="xs_rc340")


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
    size: tuple[float, float] = (20.0, 1.8),
    cross_section: CrossSectionSpec = "xs_sc340",
    allow_min_radius_violation: bool = True,
    width: float | None = None,
) -> gf.Component:
    """An S-bend.

    Args:
        size: the width and height of the s-bend.
        cross_section: a cross section or its name or a function generating a cross section.
        allow_min_radius_violation: if True, allows the s-bend to have a smaller radius than the minimum radius.
        width: waveguide width; defaults to the cross-section width.
    """
    check_min("width", width, TECH.width_min, TECH.design_rules)
    c = gf.components.bend_s(
        size=size,
        cross_section=cross_section,
        allow_min_radius_violation=allow_min_radius_violation,
        width=width,
    )
    return _rib_slab(c, cross_section)


@gf.cell(tags=["cells"], schematic_function=bend_euler_schematic)
def bend_euler(
    radius: float | None = None,
    angle: float = 90.0,
    p: float = 0.5,
    width: float | None = None,
    cross_section: CrossSectionSpec = "xs_sc340",
) -> gf.Component:
    """An euler bend.

    Args:
        radius: the effective radius of the bend.
        angle: the angle of the bend (usually 90 degrees).
        p: the fraction of the bend that's represented by a polar bend.
        width: the width of the waveguide forming the bend.
        cross_section: a cross section or its name or a function generating a cross section.
    """
    check_min("width", width, TECH.width_min, TECH.design_rules)
    check_radius(radius)
    c = gf.components.bend_euler(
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
    return _rib_slab(c, cross_section)


bend_euler_sc = partial(bend_euler, cross_section="xs_sc340")
bend_euler_so = partial(bend_euler, cross_section="xs_so340")
bend_euler_rc = partial(bend_euler, cross_section="xs_rc340")


@gf.cell(tags=["cells"], schematic_function=bend_circular_schematic)
def bend_circular(
    radius: float | None = None,
    angle: float = 90.0,
    width: float | None = None,
    cross_section: CrossSectionSpec = "xs_sc340",
) -> gf.Component:
    """A circular bend, as the foundry 90 degree bends.

    The SOI340nm strip bends (R = 10 um) and rib bend (R = 100 um) are
    circular arcs, so this is the default bend for routing and the MZI. An
    Euler bend (``bend_euler``) with the same effective radius curves more
    tightly than the foundry radius.

    Args:
        radius: the radius of the bend; defaults to the cross-section radius.
        angle: the angle of the bend (usually 90 degrees).
        width: the width of the waveguide forming the bend.
        cross_section: a cross section or its name or a function generating a cross section.
    """
    check_min("width", width, TECH.width_min, TECH.design_rules)
    check_radius(radius)
    xs = gf.get_cross_section(cross_section)
    if _slab_offset(xs, LAYER.SLAB) is not None and gf.get_layer(xs.layer) == LAYER.WG:
        # The 100 um reference rib arc has 257 tangent intersections per edge.
        if width is not None:
            xs = xs.copy(width=width)
        c = _tangent_bend(xs, radius, angle, steps=257, reference_radius=Tech.radius_rc)
        return _rib_slab(c, xs, mirror=angle > 0)

    return gf.components.bend_circular(
        radius=radius,
        angle=angle,
        width=width,
        cross_section=cross_section,
        allow_min_radius_violation=False,
    )


bend_circular_sc = partial(bend_circular, cross_section="xs_sc340")
bend_circular_so = partial(bend_circular, cross_section="xs_so340")
bend_circular_rc = partial(bend_circular, cross_section="xs_rc340")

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
    cross_section: CrossSectionSpec = "xs_sc340",
) -> gf.Component:
    """Linear taper between two waveguide widths.

    Args:
        length: taper length in µm.
        width1: input width in µm, defaulting to the cross-section width.
        width2: output width in µm, defaulting to the input width.
        port: use this port's width instead of width1.
        cross_section: waveguide cross-section.
    """
    c = _taper(length, width1, width2, cross_section)
    return _rib_slab(c, cross_section)


taper_sc = partial(
    taper,
    cross_section="xs_sc340",
    length=10.0,
    width1=Tech.width_sc,
    width2=None,
)
taper_so = partial(
    taper,
    cross_section="xs_so340",
    length=10.0,
    width1=Tech.width_so,
    width2=None,
)
taper_rc = partial(
    taper,
    cross_section="xs_rc340",
    length=10.0,
    width1=Tech.width_rc,
    width2=None,
)


@gf.cell(tags=["cells"], schematic_function=taper_rib_to_strip_schematic)
def taper_rib_to_strip(
    length: float = 200.0,
    width_rib: float | None = None,
    width_strip: float | None = None,
    width_slab: float | None = None,
    cross_section_rib: CrossSectionSpec = "xs_rc340",
    cross_section_strip: CrossSectionSpec = "xs_sc340",
) -> gf.Component:
    """A rib (o1) to strip (o2) transition.

    Matches SOI340nm_1550nm_TE_RIB_to_STRIP: over 200 um the waveguide (GDS
    layer 3) tapers linearly from 0.8 to 0.45 um and the rib protect slab
    (GDS layer 5) from 10.8 um down to the 0.45 um strip. Use length=200.013
    to reproduce the exact drawn length of the reference GDS.

    Place it explicitly between xs_rc340 and xs_sc340 waveguides. It is not
    an automatic layer transition: both cross-sections are drawn on WG, and
    gdsfactory selects auto-tapers by port layer, which cannot tell a rib
    port from a strip port.

    Args:
        length: the length of the transition.
        width_rib: rib width at o1, taken from cross_section_rib by default.
        width_strip: strip width at o2, taken from cross_section_strip by default.
        width_slab: slab width at o1, including both rib slab offsets by default.
        cross_section_rib: the cross section of o1.
        cross_section_strip: the cross section of o2.
    """
    if not math.isfinite(length) or length <= 0:
        raise ValueError("Transition length must be positive and finite")
    xs_rib = gf.get_cross_section(cross_section_rib)
    xs_strip = gf.get_cross_section(cross_section_strip)
    if width_rib is not None:
        xs_rib = xs_rib.copy(width=width_rib)
    if width_strip is not None:
        xs_strip = xs_strip.copy(width=width_strip)
    width_rib, width_strip = xs_rib.width, xs_strip.width
    check_min("width_rib", width_rib, TECH.width_min, TECH.design_rules)
    check_min("width_strip", width_strip, TECH.width_min, TECH.design_rules)
    if width_slab is None:
        offset = _slab_offset(xs_rib, LAYER.SLAB)
        if offset is None:
            raise ValueError(
                "cross_section_rib must define a slab or specify width_slab"
            )
        width_slab = width_rib + 2 * offset
    if not math.isfinite(width_slab) or width_slab <= width_rib:
        raise ValueError("width_slab must be finite and exceed the rib width")

    c = gf.Component()
    for layer, width in ((LAYER.WG, width_rib), (LAYER.SLAB, width_slab)):
        c.add_polygon(
            [
                (0, -width / 2),
                (length, -width_strip / 2),
                (length, width_strip / 2),
                (0, width / 2),
            ],
            layer=layer,
        )
    c.add_port(
        name="o1",
        center=(0, 0),
        width=width_rib,
        orientation=180,
        layer=LAYER.WG,
        cross_section=xs_rib,
    )
    c.add_port(
        name="o2",
        center=(length, 0),
        width=width_strip,
        orientation=0,
        layer=LAYER.WG,
        cross_section=xs_strip,
    )
    c.info["length"] = length
    return c


################
# MMIs
################


@gf.cell(tags=["cells"], schematic_function=mmi1x2_schematic)
def mmi1x2(
    width: float | None = None,
    width_taper: float = 1.5,
    length_taper: float = 20.0,
    length_mmi: float = 34.7,
    width_mmi: float = 6.0,
    gap_mmi: float = 1.65,
    cross_section: CrossSectionSpec = "xs_sc340",
) -> gf.Component:
    """An mmi1x2.

    An mmi1x2 is a splitter that splits a single input to two outputs

    Args:
        width: the width of the waveguides connecting at the mmi ports.
        width_taper: the width at the base of the mmi body.
        length_taper: the length of the tapers going towards the mmi body.
        length_mmi: the length of the mmi body.
        width_mmi: the width of the mmi body.
        gap_mmi: the gap between the tapers at the mmi body.
        cross_section: a cross section or its name or a function generating a cross section.
    """
    c = _checked_mmi(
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
        straight=straight_sc,
        cross_section=cross_section,
    )
    return _rib_slab(c, cross_section)


# dimensions from the Cornerstone SOI 340nm standard components reference GDS
mmi1x2_sc = partial(mmi1x2, cross_section="xs_sc340")
mmi1x2_so = partial(mmi1x2, length_mmi=42.6, gap_mmi=1.51, cross_section="xs_so340")
# The January 2024 rib MMI has 450 nm ports. For the current 800 nm rib
# we reuse the C-band strip body and gap.
mmi1x2_rc = partial(mmi1x2, cross_section="xs_rc340")


@gf.cell(tags=["cells"], schematic_function=mmi2x2_schematic)
def mmi2x2(
    width: float | None = None,
    width_taper: float = 1.5,
    length_taper: float = 20.0,
    length_mmi: float = 46.5,
    width_mmi: float = 6.0,
    gap_mmi: float = 0.53,
    cross_section: CrossSectionSpec = "xs_sc340",
) -> gf.Component:
    """An mmi2x2.

    An mmi2x2 is a 2x2 splitter

    Args:
        width: the width of the waveguides connecting at the mmi ports.
        width_taper: the width at the base of the mmi body.
        length_taper: the length of the tapers going towards the mmi body.
        length_mmi: the length of the mmi body.
        width_mmi: the width of the mmi body.
        gap_mmi: the gap between the tapers at the mmi body.
        cross_section: a cross section or its name or a function generating a cross section.
    """
    c = _checked_mmi(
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
    return _rib_slab(c, cross_section)


# dimensions from the Cornerstone SOI 340nm standard components reference GDS
mmi2x2_sc = partial(mmi2x2, cross_section="xs_sc340")
mmi2x2_so = partial(mmi2x2, length_mmi=57.0, gap_mmi=0.50, cross_section="xs_so340")
# The January 2024 rib MMI has 450 nm ports. For the current 800 nm rib
# we reuse the C-band strip body and gap.
mmi2x2_rc = partial(mmi2x2, cross_section="xs_rc340")

##############################
# Evanescent couplers
##############################


@gf.cell(tags=["cells"], schematic_function=coupler_straight_schematic)
def coupler_straight(
    length: float = 20.0,
    gap: float = 0.236,
    cross_section: CrossSectionSpec = "xs_sc340",
) -> gf.Component:
    """The straight part of a coupler.

    Args:
        length: the length of the straight part of the coupler.
        gap: the gap between the waveguides forming the straight part of the coupler.
        cross_section: a cross section or its name or a function generating a cross section.
    """
    check_min("gap", gap, TECH.gap_min, TECH.design_rules)
    c = gf.c.coupler_straight(
        length=length,
        gap=gap,
        cross_section=cross_section,
    )
    return _rib_slab(c, cross_section)


# Only named rib guides need the longer approach for their 100 µm radius.
@_resolve_profile_defaults(
    {"xs_rc340": {"dx": 30.0}, "xs_sc340": {"dx": 15.0}, "xs_so340": {"dx": 15.0}},
    fallback="xs_sc340",
)
@gf.cell(tags=["cells"], schematic_function=coupler_schematic)
def coupler(
    gap: float = 0.236,
    length: float = 20.0,
    dy: float = 4.0,
    dx: float | None = None,
    cross_section: CrossSectionSpec = "xs_sc340",
) -> gf.Component:
    """A symmetric directional coupler.

    Args:
        gap: the gap between the waveguides forming the straight part of the coupler.
        length: the length of the coupler.
        dy: port pitch at the outer ends in um.
        dx: horizontal span of each S-bend in µm, 30 for rib or 15 for strip.
        cross_section: a cross section or its name or a function generating a cross section.
    """
    c = _coupler(
        gap_min=TECH.gap_min,
        design_rules=TECH.design_rules,
        gap=gap,
        length=length,
        dy=dy,
        dx=dx,
        cross_section=cross_section,
    )
    return _rib_slab(c, cross_section)


coupler_sc = partial(coupler, cross_section="xs_sc340")
coupler_so = partial(coupler, cross_section="xs_so340")
coupler_rc = partial(coupler, cross_section="xs_rc340")


##############################
# grating couplers Rectangular
##############################


# Straight-tooth gratings in the SOI 340 nm standard components template.
_GRATING_PRESETS = {
    "xs_sc340": "grating_coupler_rectangular_sc",
    "xs_so340": "grating_coupler_rectangular_so",
    "xs_rc340": "grating_coupler_rectangular_rc",
}


def _protect_grating(c: gf.Component) -> None:
    """Include the 49th-call rib protection on submission (pp. 12 and 16)."""
    # The January strip templates omit GDS5. Draw exactly what mask prep
    # merges into it, preserving the full etch along the input strip.
    protection = c.get_region(LAYER.GRA).sized(round(0.2 / c.kcl.dbu)).merged()
    if not (protection - c.get_region(LAYER.SLAB)).is_empty():
        c.shapes(LAYER.SLAB).insert(protection)


_rectangular_grating = partial(
    _grating_coupler_rectangular,
    layer_grating=LAYER.GRA,
    trench_min=TECH.grating_trench_min,
    long_limits=TECH.grating_long_limits,
    gap_min=TECH.grating_gap_min,
    design_rules=TECH.design_rules,
)


@_resolve_profile_defaults(
    {"xs_sc340": _GRATING_SC, "xs_rc340": _GRATING_SC, "xs_so340": _GRATING_SO}
)
@gf.cell(
    tags=["cells"],
    schematic_function=grating_coupler_rectangular_schematic,
    post_process=(_protect_grating,),
)
def grating_coupler_rectangular(
    period: float | None = None,
    n_periods: int = 60,
    fill_factor: float | None = None,
    length_taper: float = 350.0,
    width_grating: float = 10.0,
    length_grating: float = 42.0,
    grating_offset: float | None = None,
    teeth_overhang: float = 0.5,
    wavelength: float | None = None,
    cross_section: CrossSectionSpec = "xs_sc340",
) -> gf.Component:
    """A grating coupler with straight and parallel teeth.

    The O-band strip selects the 470 nm period template. The C-band strip
    and rib use the 590 nm period template. Explicit dimensions override
    individual template values. All three add 200 nm of rib protection.

    Args:
        period: the period of the grating.
        n_periods: the number of grating teeth.
        fill_factor: etched tooth width (GDS layer 6) as a fraction of the period.
        length_taper: the length of the taper tapering up to the grating.
        width_grating: the width of the waveguide under the grating.
        length_grating: the length of the full-width waveguide after the taper.
        grating_offset: distance from the end of the taper to the first tooth.
        teeth_overhang: how far the teeth extend beyond each side of the waveguide.
        wavelength: the center wavelength for which the grating is designed.
        cross_section: a cross section or its name or a function generating a cross section.
    """
    c = _rectangular_grating(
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
    )
    return _rib_slab(c, cross_section)


grating_coupler_rectangular_sc = partial(
    grating_coupler_rectangular, cross_section="xs_sc340"
)
grating_coupler_rectangular_so = partial(
    grating_coupler_rectangular,
    cross_section="xs_so340",
    period=_GRATING_SO["period"],
    fill_factor=_GRATING_SO["fill_factor"],
    grating_offset=_GRATING_SO["grating_offset"],
    wavelength=_GRATING_SO["wavelength"],
)
# The January 2024 strip and rib cells have identical C-band teeth.
grating_coupler_rectangular_rc = partial(
    grating_coupler_rectangular, cross_section="xs_rc340"
)


def _tm_grating(
    *, wavelength: float, width: float, length_taper: float, **teeth
) -> gf.Component:
    """Both archived TM bands share the same rib enclosure."""
    c = _rectangular_grating(
        length_taper=length_taper,
        **teeth,
        wavelength=wavelength,
        cross_section=gf.get_cross_section("xs_rc340", width=width),
        polarization="tm",
        fiber_angle=None,
    )
    _template_slab(
        c, LAYER.SLAB, length_taper, margin=5, shoulder=0.034, lower=4.932, upper=4.932
    )
    return c


@gf.cell(tags=["cells"], post_process=(_protect_grating,))
def grating_coupler_tm_rc(
    width: float = 0.45,
    period: float = 0.75,
    n_periods: int = 50,
    fill_factor: float = 0.5,
    length_taper: float = 350.0,
    width_grating: float = 10.0,
    length_grating: float = 42.0,
    grating_offset: float = 2.767,
    teeth_overhang: float = 0.5,
) -> gf.Component:
    """January 2024 1550 nm TM rib grating. Layout only.

    Args:
        width: Input rib width in µm.
        period: Trench pitch in µm.
        n_periods: Number of etched trenches.
        fill_factor: Etched fraction of each period.
        length_taper: Distance from the rib port to the grating region in µm.
        width_grating: Width of the expanded waveguide in µm.
        length_grating: Length of the uniform waveguide after the taper in µm.
        grating_offset: Distance from the taper end to the first trench in µm.
        teeth_overhang: Trench extension on each side of the waveguide in µm.
    """
    return _tm_grating(wavelength=1.55, **locals())


@gf.cell(tags=["cells"], post_process=(_protect_grating,))
def grating_coupler_tm_ro(
    width: float = 0.4,
    period: float = 0.56,
    n_periods: int = 60,
    fill_factor: float = 0.5,
    length_taper: float = 350.0,
    width_grating: float = 10.0,
    length_grating: float = 42.0,
    grating_offset: float = 6.525,
    teeth_overhang: float = 0.5,
) -> gf.Component:
    """January 2024 1310 nm TM rib grating. Layout only.

    Args:
        width: Input rib width in µm.
        period: Trench pitch in µm.
        n_periods: Number of etched trenches.
        fill_factor: Etched fraction of each period.
        length_taper: Distance from the rib port to the grating region in µm.
        width_grating: Width of the expanded waveguide in µm.
        length_grating: Length of the uniform waveguide after the taper in µm.
        grating_offset: Distance from the taper end to the first trench in µm.
        teeth_overhang: Trench extension on each side of the waveguide in µm.
    """
    return _tm_grating(wavelength=1.31, **locals())


##############################
# grating couplers elliptical
##############################


@_resolve_profile_defaults(_ELLIPTICAL, fallback="xs_sc340")
@gf.cell(
    tags=["cells"],
    schematic_function=grating_coupler_elliptical_schematic,
    post_process=(_protect_grating,),
)
def grating_coupler_elliptical(
    wavelength: float | None = None,
    grating_line_width: float = 0.35,
    cross_section: CrossSectionSpec = "xs_sc340",
    trenches_extra_angle: float | None = None,
) -> gf.Component:
    """TE grating with elliptical trenches and a 30 degree fan.

    The 350 nm default ridge width accounts for the SOI pre-DRC rule on
    narrow gaps longer than 20 µm. Changing the ridge width leaves the
    period fixed at a given wavelength. Simulate the passband before use,
    especially in the O-band.

    The fibre port marks the central trench on the optical axis.

    Args:
        wavelength: Design wavelength in µm, inferred from the cross-section by default.
        grating_line_width: Unetched ridge width between trenches in µm.
        cross_section: Input waveguide cross-section.
        trenches_extra_angle: Additional trench angle in degrees. The O-band
            strip uses 11 degrees to extend the trenches 200 nm beyond the
            waveguide. Other variants use 9 degrees.
    """
    c = _grating_coupler_elliptical(
        trench_min=TECH.grating_trench_min,
        gap_min=TECH.grating_gap_min,
        design_rules=TECH.design_rules,
        wavelength=wavelength,
        grating_line_width=grating_line_width,
        trenches_extra_angle=trenches_extra_angle,
        layer_trench=LAYER.GRA,
        # The elliptical generator positions the taper by its bounding box.
        taper=gf.c.taper,
        cross_section=cross_section,
    )
    return _rib_slab(c, cross_section)


grating_coupler_elliptical_sc = partial(
    grating_coupler_elliptical, cross_section="xs_sc340"
)
grating_coupler_elliptical_so = partial(
    grating_coupler_elliptical, cross_section="xs_so340"
)
grating_coupler_elliptical_rc = partial(
    grating_coupler_elliptical, cross_section="xs_rc340"
)


################
# MZI
################

# TODO: (needs gdsfactory fix) currently function arguments need to be
# supplied as gf.ComponentSpec strings, because when supplied as function they get
# serialized weirdly in the netlist


@gf.cell(
    tags=["cells"], schematic_function=mzi_schematic, post_process=(fill_rib_notches,)
)
def mzi(
    delta_length: float = 10.0,
    bend: ComponentSpec = "bend_circular_sc",
    straight: ComponentSpec = "straight_sc",
    splitter: ComponentSpec = "mmi1x2_sc",
    combiner: ComponentSpec = "mmi2x2_sc",
    cross_section: CrossSectionSpec = "xs_sc340",
) -> gf.Component:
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
        length_y=1.0,
        bend=bend,
        straight=straight,
        splitter=splitter,
        combiner=combiner,
        cross_section=cross_section,
    )


mzi_sc = partial(
    mzi,
    straight="straight_sc",
    bend="bend_circular_sc",
    splitter="mmi1x2_sc",
    combiner="mmi2x2_sc",
    cross_section="xs_sc340",
)

mzi_so = partial(
    mzi,
    straight="straight_so",
    bend="bend_circular_so",
    splitter="mmi1x2_so",
    combiner="mmi2x2_so",
    cross_section="xs_so340",
)

mzi_rc = partial(
    mzi,
    straight="straight_rc",
    bend="bend_circular_rc",
    splitter="mmi1x2_rc",
    combiner="mmi2x2_rc",
    cross_section="xs_rc340",
)


################
# Packaging
################


@gf.cell(tags=["cells"], schematic_function=pad_schematic)
def pad(size: Size = (100.0, 100.0)) -> gf.Component:
    """A rectangular bond pad with four edge ports and a central probe pin.

    Args:
        size: Pad width and height in µm.
    """
    return gf.c.pad(layer=LAYER.PAD, size=size)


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
    cross_section: CrossSectionSpec = "xs_sc340",
    centered: bool = True,
    grating_coupler: ComponentSpec | None = None,
    port_name: str = "o1",
    with_loopback: bool = False,
    rotation: float = -90,
    straight_to_grating_spacing: float = 10.0,
    radius: float | None = None,
) -> gf.Component:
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
        radius: optional radius for routing the loopback.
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
def die(cross_section: CrossSectionSpec = "xs_sc340") -> gf.Component:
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


die_sc = partial(die, cross_section="xs_sc340")
die_so = partial(die, cross_section="xs_so340")
die_rc = partial(die, cross_section="xs_rc340")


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
