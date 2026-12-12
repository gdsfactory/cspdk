"""The schematic lists a label that the layout omits.

LVS reports the missing ``label`` instance even though the optical path is
intact. Place the A1 label above the splitter to restore the intended layout.
"""

import gdsfactory as gf

from ._splitter import layout, schematic


def example(*, fixed: bool = False) -> tuple[gf.Component, dict]:
    """Compare the labelled schematic with and without the physical label."""
    return layout(label=fixed), schematic()
