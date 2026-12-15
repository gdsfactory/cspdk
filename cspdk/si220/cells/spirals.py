"""Spirals and heated racetracks."""

import gdsfactory as gf
from gdsfactory.typings import (
    ComponentSpec,
    CrossSectionSpec,
    Floats,
)

from cspdk.si220._schematic import spiral_schematic


@gf.cell(tags=["spirals"], schematic_function=spiral_schematic)
def spiral(
    length: float = 100,
    cross_section: CrossSectionSpec = "strip_cband",
    spacing: float = 3,
    n_loops: int = 6,
) -> gf.Component:
    """Returns a spiral double (spiral in, and then out).

    Args:
        length: length of the spiral straight section.
        cross_section: cross_section component.
        spacing: spacing between the spiral loops.
        n_loops: number of loops.
    """
    return gf.c.spiral(
        length=length,
        cross_section=cross_section,
        spacing=spacing,
        n_loops=n_loops,
        bend="bend_euler",
        straight="straight",
    )


@gf.cell(tags=["spirals"], schematic_function=spiral_schematic)
def spiral_racetrack(
    min_radius: float | None = None,
    straight_length: float = 20.0,
    spacings: Floats = (2, 2, 3, 3, 2, 2),
    straight: ComponentSpec = "straight",
    bend: ComponentSpec = "bend_euler",
    bend_s: ComponentSpec = "bend_s",
    cross_section: CrossSectionSpec = "strip_cband",
    cross_section_s: CrossSectionSpec | None = None,
    extra_90_deg_bend: bool = False,
    allow_min_radius_violation: bool = False,
) -> gf.Component:
    """Returns Racetrack-Spiral.

    Args:
        min_radius: smallest radius in um.
        straight_length: length of the straight segments in um.
        spacings: space between the center of neighboring waveguides in um.
        straight: factory to generate the straight segments.
        bend: factory to generate the bend segments.
        bend_s: factory to generate the s-bend segments.
        cross_section: cross-section of the waveguides.
        cross_section_s: cross-section of the s bend waveguide (optional).
        extra_90_deg_bend: turn the output south, extending it past the
            western edge first when the spiral has an odd number of turns.
        allow_min_radius_violation: if True, will allow the s-bend to have a smaller radius than the minimum radius.
    """
    core = gf.c.spiral_racetrack(
        min_radius=min_radius,
        straight_length=straight_length,
        spacings=spacings,
        straight=straight,
        bend=bend,
        bend_s=bend_s,
        cross_section=cross_section,
        cross_section_s=cross_section_s,
        extra_90_deg_bend=False,
        allow_min_radius_violation=allow_min_radius_violation,
    )
    if not extra_90_deg_bend:
        return core

    c = gf.Component()
    spiral_ref = c << core
    output = spiral_ref.ports["o2"]
    length = core.info["length"]
    # The east-facing output is already below the coils. A west-facing
    # output sits above them and must clear the outer arc before turning.
    if output.orientation == 180:
        lead = c << gf.get_component(
            straight,
            length=output.dx - spiral_ref.dxmin + spacings[-1],
            cross_section=cross_section,
        )
        lead.connect("o1", output)
        output = lead.ports["o2"]
        length += lead.cell.info["length"]

    radius = min_radius or gf.get_cross_section(cross_section).radius
    assert radius is not None
    turn = c << gf.get_component(
        bend,
        angle=-90 if output.orientation == 0 else 90,
        radius=radius + sum(spacings),
        cross_section=cross_section,
    )
    turn.connect("o1", output)
    c.add_port("o1", port=spiral_ref.ports["o1"])
    c.add_port("o2", port=turn.ports["o2"])
    c.info["length"] = length + turn.cell.info["length"]
    return c


def _heater_pins(c: gf.Component) -> None:
    """Use the same logical terminals as the straight heaters, keeping all ports."""
    names = {pin.name for pin in c.pins}
    if names != {"top", "bot"}:
        raise ValueError(
            f"Expected top and bot pins on the GDSFactory spiral heater, got {names}."
        )
    c.pins["top"].name = "l"
    c.pins["bot"].name = "r"


@gf.cell(
    tags=["spirals"],
    schematic_function=spiral_schematic,
    post_process=(_heater_pins,),
)
def spiral_racetrack_heater(
    spacing: float = 4.0,
    num: int = 8,
    straight_length: float = 100,
    cross_section: CrossSectionSpec = "strip_cband",
) -> gf.Component:
    """Return a heated spiral racetrack based on https://doi.org/10.1364/OL.400230.

    Logical terminals ``l`` and ``r`` group the top_* and bot_* ports respectively.

    Args:
        spacing: center to center spacing between the waveguides.
        num: number of spiral loops.
        straight_length: length of the straight segments.
        cross_section: cross_section.
    """
    c = gf.c.spiral_racetrack_heater_metal(
        straight_length=straight_length,
        min_radius=None,
        spacing=spacing,
        num=num,
        straight="straight",
        bend="bend_euler",
        bend_s=gf.get_cell("bend_s"),
        waveguide_cross_section=cross_section,
        via_stack="via_stack_heater_mtop",
    ).dup()
    c.flatten()  # gflvs extracts the heater only from the cell's own polygons
    return c
