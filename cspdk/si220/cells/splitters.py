"""Si220 strip waveguide splitters."""

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec

from cspdk._checks import check_min
from cspdk.si220._schematic import ysplitter_schematic
from cspdk.si220.tech import TECH, is_rib


@gf.cell(tags=["splitter", "1x2"], schematic_function=ysplitter_schematic)
def ysplitter(
    cross_section: CrossSectionSpec = "strip_cband",
    length: float = 40.0,
    output_pitch: float = 20.0,
) -> gf.Component:
    """Symmetric 1x2 strip Y-splitter with a common input and two S-bends.

    The default geometry reproduces the Run 50 C- and O-band Y-splitters.
    Their sharp junction can trigger the minimum gap check near the split.
    The measured loss applies to the default geometry only.

    Args:
        cross_section: C- or O-band strip waveguide.
        length: horizontal distance from the input to the outputs in um.
        output_pitch: centre spacing in um, rounded to twice the layout grid.
    """
    if is_rib(cross_section):
        raise ValueError("ysplitter requires a strip cross-section")
    if length <= 0:
        raise ValueError("ysplitter length must be positive")

    xs = gf.get_cross_section(cross_section)
    check_min("output gap", output_pitch - xs.width, TECH.gap_min, TECH.design_rules)

    # The Run 50 arms are cubic Bezier S-bends sampled at 99 points.
    half_pitch = gf.snap.snap_to_grid(output_pitch / 2)
    arm = gf.c.bend_s(size=(length, half_pitch), npoints=99, cross_section=xs)
    c = gf.Component()
    upper = c << arm
    lower = (c << arm).dmirror_y()
    c.add_port("o1", port=upper.ports["o1"])
    c.add_port("o2", port=upper.ports["o2"])
    c.add_port("o3", port=lower.ports["o2"])
    c.flatten(merge=True)
    return c
