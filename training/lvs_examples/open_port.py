"""Find an unexported splitter output.

The schematic exposes both branches. Omitting the lower branch from the
layout interface leaves ``splitter,o3`` open and the external ``lower`` port
missing. Promote that port to fix both reports without changing the mask.
"""

import gdsfactory as gf

from cspdk.si220 import cells


def example(*, fixed: bool = False) -> tuple[gf.Component, dict]:
    """Compare the MMI interface against its three intended ports."""
    layout = gf.Component()
    splitter = layout.add_ref(cells.mmi1x2(), name="splitter")
    layout.add_port("in", port=splitter.ports["o1"])
    layout.add_port("upper", port=splitter.ports["o2"])
    if fixed:
        layout.add_port("lower", port=splitter.ports["o3"])

    expected = {
        "instances": {"splitter": {"component": "mmi1x2"}},
        "nets": [],
        "ports": {"in": "splitter,o1", "upper": "splitter,o2", "lower": "splitter,o3"},
    }
    return layout, expected
