"""A 5 µm gap separates the grating from the splitter.

LVS reports the missing net and an open at each end. Move the grating
east until ``launch,o1`` meets ``splitter,o1`` to clear all three errors.
"""

import gdsfactory as gf

from ._splitter import layout, schematic


def example(*, fixed: bool = False) -> tuple[gf.Component, dict]:
    """Close the gap while keeping the intended connection unchanged."""
    return layout(gap=0 if fixed else 5), schematic()
