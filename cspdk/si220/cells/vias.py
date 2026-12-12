"""Si220 heater contacts."""

import gdsfactory as gf
from gdsfactory.typings import Size

from cspdk.si220._schematic import via_stack_schematic


@gf.cell(tags=["vias"], schematic_function=via_stack_schematic)
def via_stack_heater_mtop(size: Size = (20.0, 10.0)) -> gf.Component:
    """Overlap pad metal and heater film at a single contact.

    The four electrical ports access the same pad. There is no via layer.

    Args:
        size: contact width and height in um.
    """
    return gf.c.via_stack(
        size=size,
        layers=("HEATER", "PAD"),
        layer_offsets=None,
        vias=(None, None),
        layer_to_port_orientations=None,
        correct_size=True,
        slot_horizontal=False,
        slot_vertical=False,
        port_orientations=(180, 90, 0, -90),
    )
