"""Evanescent Couplers."""

import gdsfactory as gf
from gdsfactory.typings import ComponentSpec, CrossSectionSpec

from cspdk._cells import _coupler, _coupler_ring
from cspdk._checks import check_min
from cspdk.si220._schematic import coupler_ring_schematic, coupler_schematic
from cspdk.si220.tech import TECH, get_band, is_rib


@gf.cell(tags=["couplers"], schematic_function=coupler_schematic)
def coupler(
    length: float | None = None,
    gap: float = TECH.gap_strip,
    cross_section: CrossSectionSpec = "strip_cband",
) -> gf.Component:
    """Returns Symmetric coupler.

    Args:
        length: of coupling region in um.
        gap: of coupling region in um.
        cross_section: optical cross-section selecting the operating band.
    """
    if is_rib(cross_section):
        # rib bends need a longer, shallower S-bend to respect radius_min
        dx, dy = TECH.dx_coupler_rib, TECH.dy_coupler_rib
        default_length = TECH.length_coupler_rib
    else:
        dx, dy = TECH.dx_coupler, TECH.dy_coupler
        if get_band(cross_section) == "oband":
            default_length = TECH.length_coupler_oband
        else:
            default_length = TECH.length_coupler
    return _coupler(
        gap_min=TECH.gap_min,
        design_rules=TECH.design_rules,
        length=default_length if length is None else length,
        gap=gap,
        dy=dy,
        dx=dx,
        cross_section=cross_section,
    )


@gf.cell(tags=["couplers"], schematic_function=coupler_schematic)
def coupler_rib(
    length: float | None = None,
    gap: float = TECH.gap_rib,
    cross_section: CrossSectionSpec = "rib_cband",
) -> gf.Component:
    """Returns Symmetric coupler.

    Args:
        length: of coupling region in um.
        gap: of coupling region in um.
        cross_section: rib cross-section selecting the operating band.
    """
    if not is_rib(cross_section):
        raise ValueError(
            "coupler_rib requires a rib cross-section. Use coupler for strip guides."
        )
    length = length if length is not None else TECH.length_coupler_rib
    return _coupler(
        gap_min=TECH.gap_min,
        design_rules=TECH.design_rules,
        length=length,
        gap=gap,
        dy=TECH.dy_coupler_rib,
        dx=TECH.dx_coupler_rib,
        cross_section=cross_section,
    )


@gf.cell(tags=["couplers"], schematic_function=coupler_ring_schematic)
def coupler_ring(
    length_x: float = 4,
    gap: float = TECH.gap_strip,
    radius: float = TECH.radius_strip,
    bend: ComponentSpec = "bend_euler",
    straight: ComponentSpec = "straight",
    cross_section: str = "strip_cband",
    length_extension: float | None = 10,
) -> gf.Component:
    """Returns Coupler for ring.

    Args:
        length_x: length of the parallel coupled straight waveguides.
        gap: gap between for coupler.
        radius: for the bend and coupler.
        bend: 90 degrees bend spec.
        straight: straight spec.
        cross_section: cross_section spec.
        length_extension: bus extension per end in um. None selects radius + 3.
    """
    check_min("gap", gap, TECH.gap_min, TECH.design_rules)
    if length_extension is None:
        length_extension = radius + 3.0
    return _coupler_ring(
        length_x=length_x,
        gap=gap,
        radius=radius,
        bend=bend,
        straight=straight,
        cross_section=cross_section,
        length_extension=length_extension,
    )
