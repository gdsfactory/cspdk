"""Launch at the west grating and read out at the east grating.

The reference joins the two grating ports directly. Elvis collapses the
two-port straight when comparing it with the GDS.
"""

import gdsfactory as gf

from cspdk.si220 import cells


def example(*, fixed: bool = False) -> tuple[gf.Component, dict]:
    """Build a through path with named fibres."""
    chip = gf.Component()
    grating = cells.grating_coupler_rectangular()
    west = chip.add_ref(grating, name="west")
    west.drotate(180)
    guide = chip << cells.straight(length=80)
    guide.connect("o1", west.ports["o1"])
    east = chip.add_ref(grating, name="east")
    east.connect("o1", guide.ports["o2"])
    chip.add_port("launch", port=west.ports["o2"])
    chip.add_port("readout", port=east.ports["o2"])

    expected = {
        "instances": {
            "west": {"component": "grating_coupler_rectangular"},
            "east": {"component": "grating_coupler_rectangular"},
        },
        "nets": [{"p1": "west,o1", "p2": "east,o1"}],
        "ports": {"launch": "west,o2", "readout": "east,o2"},
    }
    return chip, expected
