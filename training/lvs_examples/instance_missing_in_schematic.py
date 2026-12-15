"""The layout includes an A1 label that the schematic omits.

LVS identifies ``label`` as an extra layout instance. Add its
``text_rectangular`` entry to the schematic. It has no ports to connect.
"""

import gdsfactory as gf

from ._splitter import layout, schematic


def example(*, fixed: bool = False) -> tuple[gf.Component, dict]:
    """Keep the layout and restore the label in the reference circuit."""
    return layout(), schematic(label=fixed)
