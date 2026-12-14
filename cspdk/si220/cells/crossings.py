"""Waveguide crossings drawn from the Cornerstone Run-50 foundry geometry."""

import math

import gdsfactory as gf
import kfactory as kf
from gdsfactory.typings import CrossSectionSpec

from cspdk._cells import _crossing
from cspdk._checks import check_min
from cspdk.si220._schematic import crossing_rib_schematic, crossing_schematic
from cspdk.si220.tech import TECH, get_band, is_rib

# Arm width profiles of the foundry crossings, as (distance from the centre,
# half-width) in um, from the arm tip to the corner where two arms meet on the
# diagonal (distance == half-width). Extracted from the cells
# SOI220_{band}_TE_{kind}_crossing of
# references/october-2026/CORNERSTONE-MPW-Run-50-GDSII-Template.gds; all four arms
# share the profile. The rib profiles start with a 5 um straight.
CROSSING_PROFILES: dict[tuple[str, str], tuple[tuple[float, float], ...]] = {
    ("cband", "strip"): (
        (4.62, 0.225),
        (4.235, 0.219),
        (3.85, 0.3),
        (3.465, 0.6),
        (3.08, 0.667),
        (2.695, 0.685),
        (2.31, 0.709),
        (1.925, 0.8),
        (1.54, 0.794),
        (1.155, 0.924),
        (0.924, 0.924),
    ),
    ("oband", "strip"): (
        (4.235, 0.2),
        (3.85, 0.3),
        (3.465, 0.6),
        (3.08, 0.584),
        (2.695, 0.584),
        (2.31, 0.653),
        (1.925, 0.714),
        (1.54, 0.85),
        (1.155, 0.925),
        (0.962, 0.962),
    ),
    ("cband", "rib"): (
        (9.62, 0.225),
        (4.62, 0.225),
        (4.235, 0.4),
        (3.85, 0.452),
        (3.465, 0.7),
        (3.08, 0.672),
        (2.695, 0.658),
        (2.31, 0.654),
        (1.925, 0.7),
        (1.54, 0.725),
        (1.155, 0.825),
        (0.844, 0.844),
    ),
    ("oband", "rib"): (
        (9.62, 0.2),
        (4.62, 0.2),
        (4.235, 0.36),
        (3.85, 0.5),
        (3.465, 0.595),
        (3.08, 0.603),
        (2.695, 0.6),
        (2.31, 0.689),
        (1.925, 0.728),
        (1.54, 0.725),
        (1.155, 0.825),
        (0.845, 0.845),
    ),
}


@gf.cell(tags=["crossings"], schematic_function=crossing_schematic)
def crossing(
    cross_section: CrossSectionSpec = "strip_cband", length_straight: float = 0.0
) -> gf.Component:
    """Return the foundry waveguide crossing for the cross-section's band and type.

    The four arms follow the Run 50 profile up to the final taper segment,
    which ends at the selected waveguide width. Rib crossings include 5 µm
    of straight at that width and a slab clipped to the arm ends. Only the
    standard cross-sections have measured loss data.

    Args:
        cross_section: strip or rib, C- or O-band cross-section.
        length_straight: Additional straight length in µm at each of the four ports.
    """
    band = get_band(cross_section)
    rib = is_rib(cross_section)
    profile = CROSSING_PROFILES[band, "rib" if rib else "strip"]
    xs = gf.get_cross_section(cross_section)
    check_min("width", xs.width, TECH.width_min, TECH.design_rules)
    # Widen both ends of the rib straight together. At the inner end, the
    # nearest corner on the next arm is the reflection across the diagonal.
    n_access = 2 if rib else 1
    tip = profile[n_access - 1][0]
    gap = math.sqrt(2) * (tip - gf.snap.snap_to_grid(xs.width / 2))
    check_min("crossing arm gap", gap, TECH.gap_min, TECH.design_rules)
    access = tuple((d, xs.width / 2) for d, _ in profile[:n_access])
    c = _crossing(access + profile[n_access:], xs.layer, length_straight)
    if rib:
        core = c.get_region(xs.layer)
        for layer, offset in zip(xs.bbox_layers, xs.bbox_offsets):
            slab = core.sized(c.kcl.to_dbu(offset)) & kf.kdb.Region(core.bbox())
            c.add_polygon(slab, layer=layer)
    return c


@gf.cell(tags=["crossings"], schematic_function=crossing_rib_schematic)
def crossing_rib(
    cross_section: CrossSectionSpec = "rib_cband", length_straight: float = 0.0
) -> gf.Component:
    """Return the foundry rib waveguide crossing for the cross-section's band.

    The default is rib. An explicit strip selection draws a strip crossing.

    Args:
        cross_section: strip or rib, C- or O-band cross-section.
        length_straight: Additional straight length in µm at each of the four ports.
    """
    return crossing(cross_section=cross_section, length_straight=length_straight)
