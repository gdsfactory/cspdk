"""Find two swapped fibre names on an otherwise intact through path.

The polygons are identical to the passing reference. Restore launch to
the west grating and readout to the east grating.
"""

import gdsfactory as gf

from . import reference


def example(*, fixed: bool = False) -> tuple[gf.Component, dict]:
    """Swap only the external interface, keeping the reference unchanged."""
    chip, expected = reference.example()
    if not fixed:
        launch, readout = chip.ports["launch"], chip.ports["readout"]
        launch.name, readout.name = "readout", "launch"
    return chip, expected
