"""The grating and splitter touch but their schematic net is missing.

LVS finds a physical connection between ``launch,o1`` and ``splitter,o1``.
Add this pair to the reference nets to document the intended connection.
"""

import gdsfactory as gf

from ._splitter import layout, schematic


def example(*, fixed: bool = False) -> tuple[gf.Component, dict]:
    """Keep the layout and restore the link in the reference circuit."""
    return layout(), schematic(connected=fixed)
